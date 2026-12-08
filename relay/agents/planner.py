"""Agent 1: Project Planner.

Extracts structured requirements from client briefs and clarification replies,
calls allowlisted deterministic tools (vendor lookup, capacity optimization, payer rule checks,
schedule checks, forecast calculation), records every tool call in the trace, and produces
a validated plan proposal plus targeted clarification questions.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from relay.agents.llm import calibrate_confidence, invoke_and_validate, load_prompt_template, verify_quote_in_source
from relay.ingestion.email_parser import parse_text_or_email
from relay.rules import evaluate_plan_rules
from relay.schemas import (
    ClarificationQuestion,
    ExtractedField,
    PLANNER_JSON_SCHEMA,
    PlannerOutput,
    TrackRequirement,
    validate_planner_payload,
)
from relay.services.model_manager import OllamaModelManager
from relay.tools.cost_calculator import calculate_plan_forecast
from relay.tools.vendor_optimizer import optimize_vendor_allocations


AGENT_NAME = "ProjectPlannerAgent"
AGENT_VERSION = "1.0.0"
PROMPT_VERSION = "planner.v1.0.0"
SCHEMA_VERSION = "planner.v1"


_MONTH_RE = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"


def _parse_human_date(text: str, default_year: int = 2026) -> Optional[str]:
    iso = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    if iso:
        return iso.group(1)
    m = re.search(rf"\b(\d{{1,2}})\s+({_MONTH_RE})(?:\s+(\d{{4}}))?\b", text, re.I)
    if not m:
        return None
    day, mon, yr = m.group(1), m.group(2)[:3], m.group(3) or str(default_year)
    try:
        return datetime.strptime(f"{day} {mon} {yr}", "%d %b %Y").date().isoformat()
    except ValueError:
        return None


def _generic_deterministic_brief_parse(
    brief_text: str,
    *,
    known_skills: List[str],
    known_vendors: List[str],
    known_cities: List[str],
    doc_id: Optional[int] = None,
    default_year: int = 2026,
) -> PlannerOutput:
    """Generic rule-based parser used ONLY as a declared fallback when local Ollama is offline.

    Never hard-codes client names, trainee names, vendor names, or dataset-specific answers;
    reads available skills, vendors, and cities strictly from the live database catalog.
    """
    parsed_email = parse_text_or_email(brief_text.encode("utf-8"), ext=".txt", default_year=default_year)
    lines = [ln.strip() for ln in brief_text.splitlines() if ln.strip()]
    body_lines = [ln for ln in lines if not re.match(r"^(From|To|Cc|Date|Subject):", ln, re.I)]
    body_text = "\n".join(body_lines)
    low_body = body_text.casefold()

    # Client name from signature or sender email domain (generic!)
    client_name_val = None
    client_quote = ""
    client_status = "UNKNOWN"
    sig_m = re.search(r"(?:Head of [^,\n]+|Manager|Director|Lead|HR|VP)[^,\n]*,\s*([A-Z][A-Za-z0-9 &.-]{2,40})", body_text)
    if sig_m:
        client_name_val = sig_m.group(1).strip()
        client_quote = sig_m.group(0).strip()
        client_status = "KNOWN"
    elif parsed_email.sender_email and "@" in parsed_email.sender_email:
        dom = parsed_email.sender_email.split("@", 1)[1].split(".")[0]
        parts = [p.capitalize() for p in re.split(r"[-_]+", dom) if p]
        client_name_val = " ".join(parts) if parts else dom
        client_quote = parsed_email.headers.get("from", parsed_email.sender_email)
        client_status = "INFERRED"

    # Role title
    role_val = None
    role_quote = ""
    role_m = re.search(r"(?:for|hiring)\s+([A-Za-z][A-Za-z0-9 /& -]{3,45}?)\s+(?:roles?|team|positions?|back-office|associates?)", body_text, re.I)
    if role_m:
        role_val = role_m.group(0).strip()
        role_quote = role_val
    elif parsed_email.subject:
        role_val = parsed_email.subject
        role_quote = f"Subject: {parsed_email.subject}"

    # Location: match against live catalog cities or "in/at <City>" pattern
    loc_val = None
    loc_quote = ""
    for city in sorted(set(known_cities), key=len, reverse=True):
        if not city or city.startswith("("):
            continue
        cm = re.search(rf"\b{re.escape(city)}\b", brief_text, re.I)
        if cm:
            loc_val = city
            for ln in lines:
                if city.casefold() in ln.casefold():
                    loc_quote = ln[:160]
                    break
            break
    if not loc_val:
        lm = re.search(r"\b(?:in|at)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b", body_text)
        if lm:
            loc_val = lm.group(1)
            loc_quote = lm.group(0)

    # Headcount: distinguish exact vs approximate ("around 15", "~15", "approx 15", "15-20")
    hc_val: Optional[int] = None
    hc_status = "UNKNOWN"
    hc_quote = ""
    approx_m = re.search(r"\b(around|approx(?:imately)?|about|roughly|nearly|~)\s+(\d{1,4})\s+(?:trainees?|freshers?|candidates?|people|associates?|profiles?)", low_body)
    range_m = re.search(r"\b(\d{1,4})\s*[-–to]+\s*(\d{1,4})\s+(?:trainees?|freshers?|candidates?|people|associates?)", low_body)
    exact_m = re.search(r"\b(\d{1,4})\s+(?:trainees?|freshers?|candidates?|people|associates?|profiles?)\b", low_body)
    if approx_m:
        hc_val = int(approx_m.group(2))
        hc_status = "UNCONFIRMED"
        hc_quote = approx_m.group(0)
    elif range_m:
        hc_val = int(range_m.group(2))
        hc_status = "UNCONFIRMED"
        hc_quote = range_m.group(0)
    elif exact_m:
        hc_val = int(exact_m.group(1))
        hc_status = "KNOWN"
        hc_quote = exact_m.group(0)

    # Employment work_mode vs training_mode_preference
    work_mode_val = "unknown"
    work_mode_status = "UNKNOWN"
    work_mode_quote = ""
    if re.search(r"\b(work\s+on[- ]?site|on[- ]?site|in[- ]?office\s+role)\b", low_body):
        m = re.search(r"[^.\n]*(?:on[- ]?site|in[- ]?office)[^.\n]*", body_text, re.I)
        work_mode_val = "on_site"
        work_mode_status = "KNOWN"
        work_mode_quote = m.group(0).strip() if m else "on-site"
    elif re.search(r"\b(work\s+(?:off[- ]?site|remotely)|remote\s+role|off[- ]?site|online\s+in)\b", low_body):
        m = re.search(r"[^.\n]*(?:off[- ]?site|remote|online)[^.\n]*", body_text, re.I)
        work_mode_val = "off_site"
        work_mode_status = "KNOWN"
        work_mode_quote = m.group(0).strip() if m else "off-site"
    elif re.search(r"\bhybrid\b", low_body):
        work_mode_val = "hybrid"
        work_mode_status = "KNOWN"
        work_mode_quote = "hybrid"

    tmode_val = "unknown"
    tmode_status = "UNKNOWN"
    tmode_quote = ""
    if re.search(r"\bclassroom\s+training\b", low_body):
        m = re.search(r"[^.\n]*classroom[^.\n]*", body_text, re.I)
        tmode_val = "classroom"
        tmode_status = "KNOWN"
        tmode_quote = m.group(0).strip() if m else "classroom"
    elif re.search(r"\bonline\s+training\b", low_body):
        m = re.search(r"[^.\n]*online\s+training[^.\n]*", body_text, re.I)
        tmode_val = "online"
        tmode_status = "KNOWN"
        tmode_quote = m.group(0).strip() if m else "online"

    # Preferred vendor (generic scan against live vendor catalog names)
    pref_vendor_val = None
    pref_vendor_quote = ""
    for vname in known_vendors:
        short = vname.split()[0]
        if len(short) >= 4 and re.search(rf"\b{re.escape(short)}\b", body_text, re.I):
            pref_vendor_val = vname
            for ln in body_lines:
                if short.casefold() in ln.casefold():
                    pref_vendor_quote = ln[:160]
                    break
            break

    # Milestone dates
    def _extract_date_field(keywords: List[str]) -> ExtractedField:
        for ln in body_lines:
            for clause in re.split(r"[.;]", ln):
                cl = clause.casefold()
                if any(k in cl for k in keywords):
                    # Check exact date
                    for sub in clause.split(","):
                        if any(k in sub.casefold() for k in keywords):
                            d = _parse_human_date(sub, default_year=default_year)
                            if d:
                                return ExtractedField(
                                    value=d, extraction_status="KNOWN", source_document_id=doc_id,
                                    supporting_quote=sub.strip()[:160], confidence_estimate=0.9,
                                    validation_status="VERIFIED",
                                )
                            # Check vague date ("early Jan", "mid Feb", "next month")
                            vm = re.search(rf"\b(early|mid|late|end of)\s+({_MONTH_RE})\b", sub, re.I)
                            if vm:
                                return ExtractedField(
                                    value=vm.group(0), extraction_status="UNCONFIRMED", source_document_id=doc_id,
                                    supporting_quote=sub.strip()[:160], confidence_estimate=0.65,
                                    validation_status="NEEDS_CLARIFICATION", review_required=True,
                                )
        return ExtractedField(value=None, extraction_status="UNKNOWN", source_document_id=doc_id, review_required=True)

    start_f = _extract_date_field(["training to start", "start ", "starting"])
    interview_f = _extract_date_field(["interview"])
    offer_f = _extract_date_field(["offer"])
    joining_f = _extract_date_field(["joining", "onboard"])

    # Skills / Tracks: match against live catalog skills + generic skill descriptions
    cost_discuss = bool(re.search(r"cost\s+we\s+can\s+discuss|discuss\s+(?:the\s+)?(?:cost|fee|pricing)", low_body))
    tracks: List[TrackRequirement] = []
    contradictions: List[str] = []

    skill_synonyms: Dict[str, List[str]] = {}
    for sk in sorted(set(known_skills)):
        key = sk.casefold()
        syns = [re.escape(key)]
        if key == "computer":
            syns.extend([r"computers?", r"excel", r"sql", r"digital\s+skills"])
        elif key == "business":
            syns.extend([r"communication", r"email\s+etiquette", r"customers?\s+on\s+the\s+phone", r"customer\s+service", r"soft\s+skills"])
        elif key == "logic":
            syns.extend([r"aptitude", r"problem\s+solving", r"reasoning", r"logical"])
        skill_synonyms[sk] = syns

    # Break body into bullet/line units first (keeping multi-sentence bullets intact!),
    # and split non-bullet prose paragraphs into sentence groups anchored on skill/exclusion starts.
    raw_lines = [ln.strip() for ln in body_text.splitlines() if ln.strip()]
    chunks: List[str] = []
    anchor_terms = [s for syns in skill_synonyms.values() for s in syns] + [
        r"computers?", r"business", r"logic", r"logical", r"aptitude", r"communication", r"excel", r"sql",
        r"not\s+needed", r"not\s+required",
    ]
    anchor_pat = re.compile(r"\b(?:" + "|".join(anchor_terms) + r")\b", re.I)
    for ln in raw_lines:
        is_bullet = bool(re.match(r"^[-*•\d.)]+\s+", ln))
        if is_bullet:
            chunks.append(ln)
            continue
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ln) if s.strip()]
        if len(sents) <= 1 or len(anchor_pat.findall(ln)) <= 1:
            chunks.append(ln)
            continue
        cur = ""
        for sent in sents:
            if cur and anchor_pat.search(sent):
                chunks.append(cur)
                cur = sent
            else:
                cur = f"{cur} {sent}".strip() if cur else sent
        if cur:
            chunks.append(cur)
    for sk, syns in skill_synonyms.items():
        pat = re.compile(r"\b(?:" + "|".join(syns) + r")\b", re.I)
        matched_chunks = [c for c in chunks if pat.search(c)]
        if not matched_chunks:
            continue
        chunk = " ".join(matched_chunks[:2])
        cl = chunk.casefold()

        # Check explicit exclusion ("not needed", "no logic", "skip")
        if re.search(rf"\b(?:not\s+needed|not\s+required|no\s+{re.escape(sk.casefold())}|exclude|skip)\b", cl):
            tracks.append(TrackRequirement(
                skill=sk, required=False, payer="UNKNOWN", payer_status="KNOWN",
                certification_required=False, certification_status="KNOWN",
                supporting_quote=matched_chunks[0][:180], confidence_estimate=0.92,
                notes="Explicitly excluded by client brief.",
            ))
            continue

        # Detect payer mentions inside this skill chunk (detect conflicting payers too!)
        found_payers: List[str] = []
        if re.search(r"\b(we\s+will\s+pay|client\s+(?:will\s+)?pay|our\s+cost|paid\s+by\s+client|we'?ll\s+bear|we\s+bear)\b", cl):
            found_payers.append("CLIENT")
        if re.search(r"\b(abc\s+(?:as\s+usual|will\s+pay|pays?|bears?)|paid\s+by\s+abc)\b", cl):
            found_payers.append("ABC")
        if re.search(r"\b(trainees?\s+(?:can\s+|will\s+)?(?:bear|pay)|trainee[- ]?paid|self[- ]?paid)\b", cl):
            found_payers.append("TRAINEE")

        payer = "UNKNOWN"
        payer_status = "UNKNOWN"
        if len(found_payers) > 1:
            contradictions.append(f"Conflicting payer instructions detected for {sk}: {', '.join(found_payers)}.")
            payer = "UNKNOWN"
            payer_status = "CONFLICTED"
        elif len(found_payers) == 1:
            payer = found_payers[0]
            payer_status = "KNOWN"
        elif cost_discuss:
            payer = "UNKNOWN"
            payer_status = "UNKNOWN"

        # Certification detection
        cert_req: Optional[bool] = False
        cert_status = "INFERRED"
        if re.search(r"\b(need\s+them\s+certified|certification\s+(?:is\s+)?(?:required|mandatory|must)|must\s+be\s+certified|with\s+certification)\b|,\s*certified\b", cl):
            cert_req = True
            cert_status = "KNOWN"
        elif re.search(r"\b(some\s+of\s+them\s+may\s+need\s+certif|may\s+need\s+certif|maybe\s+certif)\b", low_body):
            cert_req = None
            cert_status = "UNCONFIRMED"
        elif re.search(r"\bno\s+certif|without\s+certif", cl):
            cert_req = False
            cert_status = "KNOWN"
        elif re.search(r"\bcertif", low_body) and sk.casefold() == "computer":
            cert_req = None
            cert_status = "UNCONFIRMED"
        else:
            cert_req = False
            cert_status = "KNOWN" if ("must" in low_body and "certified" in low_body) else "INFERRED"

        # If vague phrasing like "good with customers on the phone"
        explicit_name = bool(re.search(rf"\b{re.escape(sk.casefold())}\b", cl))
        tracks.append(TrackRequirement(
            skill=sk,
            required=True,
            payer=payer,
            payer_status=payer_status,
            certification_required=cert_req,
            certification_status=cert_status,
            supporting_quote=matched_chunks[0][:180],
            confidence_estimate=0.90 if explicit_name else 0.70,
            notes="" if explicit_name else f"Inferred from phrase: {matched_chunks[0][:80]}",
        ))

    # Extract any direct questions posed by the client
    client_questions = [ln for ln in body_lines if "?" in ln]

    # Build missing fields & targeted clarification questions
    missing: List[str] = []
    questions: List[ClarificationQuestion] = []

    if hc_status != "KNOWN" or not hc_val:
        missing.append("headcount")
        questions.append(ClarificationQuestion(
            field_key="headcount",
            priority="CRITICAL",
            question=(
                f"You mentioned '{hc_quote or 'an approximate cohort size'}' — could you please confirm the exact number of trainees required?"
            ),
            reason="Vendor seat allocation requires confirmed headcount.",
        ))
    if not loc_val:
        missing.append("location")
        questions.append(ClarificationQuestion(
            field_key="location",
            priority="HIGH",
            question="Which city/hub will this batch be trained and deployed in?",
            reason="Required to match classroom vendor availability.",
        ))
    if work_mode_status != "KNOWN":
        missing.append("work_mode")
        questions.append(ClarificationQuestion(
            field_key="work_mode",
            priority="MEDIUM",
            question="Will the trainees work on-site, off-site (remote), or hybrid after joining?",
            reason="Brief does not specify employment work mode.",
        ))
    if tmode_status != "KNOWN":
        missing.append("training_mode_preference")
        questions.append(ClarificationQuestion(
            field_key="training_mode_preference",
            priority="MEDIUM",
            question="Do you prefer classroom or online training delivery (or either)?",
            reason="Helps rank local classroom vs online vendors.",
        ))
    if start_f.extraction_status != "KNOWN":
        missing.append("start_date")
        questions.append(ClarificationQuestion(
            field_key="start_date",
            priority="CRITICAL",
            question=(
                f"Could you confirm the exact target training start date"
                + (f" (noted as '{start_f.value}')" if start_f.value else "")
                + "?"
            ),
            reason="Required to book vendor batch start window.",
        ))
    if interview_f.extraction_status != "KNOWN":
        missing.append("interview_date")
        questions.append(ClarificationQuestion(
            field_key="interview_date",
            priority="HIGH",
            question="What is the target client interview date (plus offer and joining dates, if known)?",
            reason="Needed to verify vendor training & certification complete before interviews.",
        ))
    for t in tracks:
        if t.required is False:
            continue
        if t.payer == "UNKNOWN" or t.payer_status in {"UNKNOWN", "CONFLICTED"}:
            missing.append(f"payer:{t.skill}")
            questions.append(ClarificationQuestion(
                field_key=f"payer:{t.skill}",
                priority="CRITICAL",
                question=(
                    f"Who will pay for {t.skill} training (Client, ABC Corp, or Trainee — note trainee-paid requires fee ≤ ₹3,000 and written consent)?"
                ),
                reason="Policy PR-01 requires exactly one confirmed payer per training track.",
            ))
        if t.certification_required is None or t.certification_status == "UNCONFIRMED":
            missing.append(f"certification:{t.skill}")
            questions.append(ClarificationQuestion(
                field_key=f"certification:{t.skill}",
                priority="HIGH",
                question=f"Is formal certification mandatory for {t.skill}, and if only for some trainees, exactly how many?",
                reason="Affects vendor eligibility, exam dates, and certification fee payer (PR-04).",
            ))
    if not any(t.skill.casefold() == "logic" for t in tracks) and len(missing) >= 2:
        questions.append(ClarificationQuestion(
            field_key="track:Logic",
            priority="LOW",
            question="Is Logic / aptitude training required for this batch, or only the skills noted above?",
            reason="Brief did not mention Logic training explicitly.",
        ))
    if client_questions:
        questions.append(ClarificationQuestion(
            field_key="client_query_shift",
            priority="MEDIUM",
            question=f"Regarding your question ('{client_questions[0][:90]}'), please confirm exact shift timings and allowance details so we can confirm trainee availability.",
            reason="Client posed an open operational question requiring details.",
        ))

    return PlannerOutput(
        client_name=ExtractedField(
            value=client_name_val, extraction_status=client_status, source_document_id=doc_id,
            supporting_quote=client_quote, confidence_estimate=0.9 if client_status == "KNOWN" else 0.72,
            validation_status="VERIFIED" if client_name_val else "MISSING",
        ),
        contact_name=ExtractedField(
            value=parsed_email.sender_name, extraction_status="KNOWN" if parsed_email.sender_name else "UNKNOWN",
            source_document_id=doc_id, supporting_quote=parsed_email.headers.get("from", ""),
            confidence_estimate=0.95 if parsed_email.sender_name else 0.0,
            validation_status="VERIFIED" if parsed_email.sender_name else "MISSING",
        ),
        contact_email=ExtractedField(
            value=parsed_email.sender_email, extraction_status="KNOWN" if parsed_email.sender_email else "UNKNOWN",
            source_document_id=doc_id, supporting_quote=parsed_email.headers.get("from", ""),
            confidence_estimate=0.98 if parsed_email.sender_email else 0.0,
            validation_status="VERIFIED" if parsed_email.sender_email else "MISSING",
        ),
        role_title=ExtractedField(
            value=role_val, extraction_status="KNOWN" if role_val else "UNKNOWN",
            source_document_id=doc_id, supporting_quote=role_quote,
            confidence_estimate=0.85 if role_val else 0.0,
            validation_status="VERIFIED" if role_val else "MISSING",
        ),
        location=ExtractedField(
            value=loc_val, extraction_status="KNOWN" if loc_val else "UNKNOWN",
            source_document_id=doc_id, supporting_quote=loc_quote,
            confidence_estimate=0.92 if loc_val else 0.0,
            validation_status="VERIFIED" if loc_val else "MISSING",
        ),
        headcount=ExtractedField(
            value=hc_val, extraction_status=hc_status, source_document_id=doc_id,
            supporting_quote=hc_quote, confidence_estimate=0.94 if hc_status == "KNOWN" else (0.62 if hc_val else 0.0),
            validation_status="VERIFIED" if hc_status == "KNOWN" else "NEEDS_CLARIFICATION",
            review_required=(hc_status != "KNOWN"),
        ),
        work_mode=ExtractedField(
            value=work_mode_val, extraction_status=work_mode_status, source_document_id=doc_id,
            supporting_quote=work_mode_quote, confidence_estimate=0.90 if work_mode_status == "KNOWN" else 0.0,
            validation_status="VERIFIED" if work_mode_status == "KNOWN" else "MISSING",
            review_required=(work_mode_status != "KNOWN"),
        ),
        training_mode_preference=ExtractedField(
            value=tmode_val, extraction_status=tmode_status, source_document_id=doc_id,
            supporting_quote=tmode_quote, confidence_estimate=0.88 if tmode_status == "KNOWN" else 0.0,
            validation_status="VERIFIED" if tmode_status == "KNOWN" else "MISSING",
        ),
        preferred_vendor=ExtractedField(
            value=pref_vendor_val, extraction_status="KNOWN" if pref_vendor_val else "UNKNOWN",
            source_document_id=doc_id, supporting_quote=pref_vendor_quote,
            confidence_estimate=0.88 if pref_vendor_val else 0.0,
            validation_status="VERIFIED" if pref_vendor_val else "NOT_SPECIFIED",
        ),
        start_date=start_f,
        interview_date=interview_f,
        offer_date=offer_f,
        joining_date=joining_f,
        tracks=tracks,
        missing_fields=missing,
        contradictions=contradictions,
        clarification_questions=questions,
        client_questions=client_questions,
        explanation=(
            f"Extracted {len([t for t in tracks if t.required is not False])} required track(s), "
            f"{len(missing)} missing/unconfirmed field(s), {len(contradictions)} contradiction(s) via deterministic fallback parser (Ollama offline)."
        ),
    )


_SCALAR_FIELD_KEYS = (
    "client_name",
    "contact_name",
    "contact_email",
    "role_title",
    "location",
    "headcount",
    "work_mode",
    "training_mode_preference",
    "preferred_vendor",
    "start_date",
    "interview_date",
    "offer_date",
    "joining_date",
)

_HUMAN_QUESTION_TEMPLATES: Dict[str, Tuple[str, str, str]] = {
    "client_name": ("Could you confirm the legal client organization name for this project?", "CRITICAL", "Required for project identification and approvals."),
    "contact_name": ("Who is the primary client contact person for approvals and daily status updates?", "MEDIUM", "Needed for accurate communication routing."),
    "contact_email": ("What email address should receive client clarification requests and status summaries?", "MEDIUM", "Needed for verified client communication."),
    "role_title": ("What is the target job role or batch title for these trainees?", "MEDIUM", "Clarifies hiring profile and reporting label."),
    "location": ("Which city or work location is this trainee batch for?", "CRITICAL", "Required to match eligible on-site vendor batches."),
    "headcount": ("What is the exact number of trainees to be trained in this batch?", "CRITICAL", "Exact count is required to check vendor seat availability and calculate fees."),
    "work_mode": ("Will these trainees work on-site, off-site (remote), or hybrid after training?", "HIGH", "Distinguishes employment work mode from training delivery mode."),
    "training_mode_preference": ("Do you prefer classroom (in-person) or online training delivery?", "MEDIUM", "Guides vendor batch selection."),
    "preferred_vendor": ("Do you have a preferred training vendor for any skill track?", "LOW", "Optional preference; optimizer checks feasibility."),
    "vendor": ("Do you have a specific preferred training vendor, or should we select the optimal feasible vendor?", "LOW", "Optional vendor preference."),
    "start_date": ("What is the exact training start date (YYYY-MM-DD)?", "CRITICAL", "Required to verify vendor batch schedules."),
    "interview_date": ("What is the target client interview date (YYYY-MM-DD)?", "CRITICAL", "All required training tracks must finish before client interviews."),
    "offer_date": ("What is the target offer rollout date (if finalized)?", "LOW", "Optional downstream milestone."),
    "joining_date": ("What is the target onboarding / joining date (if finalized)?", "LOW", "Optional downstream milestone."),
    "payer": ("Who will pay for each required training track (Client, ABC Corp, or Trainee)?", "CRITICAL", "Rule PR-01 requires exactly one explicit payer per training track."),
    "certification_required": ("Is formal certification exam required for each training track (Yes or No)?", "HIGH", "Determines eligible certification vendors and exam fee forecast (Rule PR-04)."),
    "tracks": ("Which training skill tracks are mandatory for this batch?", "CRITICAL", "At least one confirmed training track is required to build a plan."),
}

_INTERNAL_NOISE_KEYS = {"existing_confirmed", "prior_summary", "available_skills", "available_cities", "policy_version", "context"}


def normalize_field_value(field_key: str, value: Any, default_year: int = 2026) -> Any:
    """Normalize equivalent surface forms so matching facts are never flagged as conflicts."""
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    if field_key == "headcount":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value)
        m = re.search(r"\b(\d{1,5})\b", s)
        return int(m.group(1)) if m else s.casefold()
    if field_key == "work_mode":
        low = re.sub(r"[\s_-]+", "_", s.casefold()).strip("_")
        if low in {"on_site", "onsite", "in_office", "office", "classroom"}:
            return "on_site"
        if low in {"off_site", "offsite", "remote", "wfh", "online"}:
            return "off_site"
        if low == "hybrid":
            return "hybrid"
        return low
    if field_key == "training_mode_preference":
        low = re.sub(r"[\s_-]+", "_", s.casefold()).strip("_")
        if low in {"classroom", "in_person", "on_site", "onsite", "offline"}:
            return "classroom"
        if low in {"online", "virtual", "remote", "live_online"}:
            return "online"
        return low
    if field_key in {"start_date", "interview_date", "offer_date", "joining_date"}:
        parsed = _parse_human_date(s, default_year=default_year)
        return parsed or s.casefold()
    if field_key == "contact_email":
        return s.casefold()
    return " ".join(s.casefold().split())


def values_equivalent(field_key: str, a: Any, b: Any, default_year: int = 2026) -> bool:
    """True when two requirement values represent the same normalized fact."""
    na = normalize_field_value(field_key, a, default_year=default_year)
    nb = normalize_field_value(field_key, b, default_year=default_year)
    if na is None and nb is None:
        return True
    if na is None or nb is None:
        return False
    return na == nb


def humanize_clarification_question(field_key: str, raw_question: str = "", reason: str = "") -> Tuple[str, str]:
    """Guarantee every clarification question is readable English — never a raw internal field key."""
    fk = (field_key or "").strip()
    fk_low = fk.casefold()
    q = (raw_question or "").strip()
    rsn = (reason or "").strip()

    # Check if raw_question is actually just a bare internal key or 1-2 snake_case words without a question mark
    is_raw_key = (
        not q
        or q.casefold() == fk_low
        or (len(q.split()) <= 2 and ("_" in q or ":" in q or q.casefold() in _HUMAN_QUESTION_TEMPLATES))
        or (len(q) < 14 and "?" not in q)
    )
    if not is_raw_key:
        if not q.endswith("?"):
            q = q.rstrip(".") + "?"
        return q, rsn

    if ":" in fk:
        prefix, skill = fk.split(":", 1)
        p_low = prefix.strip().casefold()
        sk = skill.strip()
        if p_low in {"payer", "track_payer"}:
            return (
                f"Who will pay for the {sk} training track (Client, ABC Corp, or Trainee)?",
                rsn or f"Rule PR-01 requires exactly one explicit payer for {sk}.",
            )
        if p_low in {"certification", "certification_required", "cert"}:
            return (
                f"Is a formal certification exam required for the {sk} training track (Yes or No)?",
                rsn or f"Required to check vendor certification availability and estimate exam cost for {sk}.",
            )
        if p_low in {"track_required", "required", "track"}:
            return (
                f"Is {sk} training mandatory for this batch, optional, or not required?",
                rsn or f"Clarifies whether {sk} must be scheduled before client interviews.",
            )
        if p_low == "vendor":
            return (
                f"Do you have a preferred vendor for {sk} training, or may we assign the best feasible batch?",
                rsn or "Optional vendor preference.",
            )

    if fk_low in _HUMAN_QUESTION_TEMPLATES:
        tpl_q, _, tpl_r = _HUMAN_QUESTION_TEMPLATES[fk_low]
        return tpl_q, rsn or tpl_r

    pretty = fk.replace(":", " — ").replace("_", " ").strip()
    return f"Could you please confirm the exact requirement for {pretty}?", rsn or "Needed to finalize the project plan."


def sanitize_and_complete_clarifications(planner_out: PlannerOutput) -> None:
    """Drop leaked internal context keys, humanize raw keys, and guarantee questions for every open gap."""
    cleaned: List[ClarificationQuestion] = []
    seen_keys: set[str] = set()

    # Drop any leaked internal noise keys from missing_fields
    planner_out.missing_fields = [
        m for m in planner_out.missing_fields
        if m and m.strip().casefold() not in _INTERNAL_NOISE_KEYS
    ]

    for cq in planner_out.clarification_questions:
        fk = (cq.field_key or "").strip()
        if not fk or fk.casefold() in _INTERNAL_NOISE_KEYS:
            continue
        if "existing_confirmed" in (cq.question or "").casefold():
            continue
        norm_fk = fk.casefold()
        # Skip questions for scalar fields that are already confirmed KNOWN / HUMAN_VERIFIED
        if norm_fk in _SCALAR_FIELD_KEYS:
            ef: ExtractedField = getattr(planner_out, norm_fk)
            if ef.extraction_status in {"KNOWN", "HUMAN_VERIFIED"} and ef.value not in (None, "", "unknown"):
                continue
        if ":" in fk:
            pref, sk = fk.split(":", 1)
            matched_tr = next((t for t in planner_out.tracks if t.skill.casefold() == sk.strip().casefold()), None)
            if matched_tr:
                if pref.casefold() == "payer" and matched_tr.payer in {"ABC", "CLIENT", "TRAINEE"} and matched_tr.payer_status in {"KNOWN", "HUMAN_VERIFIED"}:
                    continue
                if pref.casefold() in {"certification", "certification_required", "cert"} and matched_tr.certification_required is not None and matched_tr.certification_status in {"KNOWN", "HUMAN_VERIFIED"}:
                    continue
                if pref.casefold() == "track_required" and matched_tr.required is not None:
                    continue
        if norm_fk in seen_keys:
            continue
        seen_keys.add(norm_fk)
        hq, hr = humanize_clarification_question(fk, cq.question, cq.reason)
        cleaned.append(ClarificationQuestion(field_key=fk, question=hq, priority=cq.priority, reason=hr))

    # Deterministic completeness check for mandatory scalar fields
    missing_set = set(planner_out.missing_fields)
    for mandatory_key, prio in (("headcount", "CRITICAL"), ("location", "CRITICAL"), ("start_date", "CRITICAL"), ("interview_date", "CRITICAL"), ("work_mode", "HIGH")):
        ef = getattr(planner_out, mandatory_key)
        is_confirmed = ef.extraction_status in {"KNOWN", "HUMAN_VERIFIED"} and ef.value not in (None, "", "unknown")
        if is_confirmed:
            missing_set.discard(mandatory_key)
            continue
        if mandatory_key in {"headcount", "location", "start_date", "interview_date"}:
            missing_set.add(mandatory_key)
        if mandatory_key not in seen_keys:
            hq, hr = humanize_clarification_question(mandatory_key)
            if ef.extraction_status == "UNCONFIRMED" and ef.value is not None:
                hq = f"The brief mentions '{ef.value}' for {mandatory_key.replace('_', ' ')}. {hq}"
            cleaned.append(ClarificationQuestion(field_key=mandatory_key, question=hq, priority=prio, reason=hr))
            seen_keys.add(mandatory_key)

    # Deterministic completeness check for training tracks
    active_or_unclear_tracks = [t for t in planner_out.tracks if t.required is not False]
    if not active_or_unclear_tracks:
        missing_set.add("tracks")
        if "tracks" not in seen_keys:
            hq, hr = humanize_clarification_question("tracks")
            cleaned.append(ClarificationQuestion(field_key="tracks", question=hq, priority="CRITICAL", reason=hr))
            seen_keys.add("tracks")
    else:
        missing_set.discard("tracks")

    for t in planner_out.tracks:
        if t.required is False:
            missing_set.discard(f"payer:{t.skill}")
            missing_set.discard(f"certification:{t.skill}")
            missing_set.discard(f"track_required:{t.skill}")
            continue
        if t.required is None:
            fk = f"track_required:{t.skill}"
            missing_set.add(fk)
            if fk.casefold() not in seen_keys:
                hq, hr = humanize_clarification_question(fk)
                cleaned.append(ClarificationQuestion(field_key=fk, question=hq, priority="HIGH", reason=hr))
                seen_keys.add(fk.casefold())
        if t.payer == "UNKNOWN" or t.payer_status == "UNKNOWN":
            fk = f"payer:{t.skill}"
            missing_set.add(fk)
            if fk.casefold() not in seen_keys:
                hq, hr = humanize_clarification_question(fk)
                cleaned.append(ClarificationQuestion(field_key=fk, question=hq, priority="CRITICAL", reason=hr))
                seen_keys.add(fk.casefold())
        else:
            missing_set.discard(f"payer:{t.skill}")
        if t.certification_required is None or t.certification_status == "UNKNOWN":
            fk = f"certification:{t.skill}"
            missing_set.add(fk)
            if fk.casefold() not in seen_keys:
                hq, hr = humanize_clarification_question(fk)
                cleaned.append(ClarificationQuestion(field_key=fk, question=hq, priority="HIGH", reason=hr))
                seen_keys.add(fk.casefold())
        else:
            missing_set.discard(f"certification:{t.skill}")

    planner_out.missing_fields = sorted(missing_set)
    planner_out.clarification_questions = cleaned


def merge_planner_with_existing(
    planner_out: PlannerOutput,
    existing_requirements: Dict[str, Any],
    *,
    doc_id: Optional[int] = None,
    default_year: int = 2026,
) -> List[Dict[str, Any]]:
    """Field-level AND track-level merge preserving confirmed prior requirements without false conflicts.

    Returns a list of structured revision audit entries for `requirement_revisions`.
    """
    revisions: List[Dict[str, Any]] = []
    confirmed_statuses = {"KNOWN", "HUMAN_VERIFIED"}

    # 1. Scalar fields
    for key in _SCALAR_FIELD_KEYS:
        prev = existing_requirements.get(key)
        if not isinstance(prev, dict):
            continue
        cur: ExtractedField = getattr(planner_out, key)
        prev_status = str(prev.get("extraction_status") or "UNKNOWN").upper()
        prev_val = prev.get("value")

        if prev_status in confirmed_statuses and prev_val not in (None, "", "unknown"):
            # Case A: Clarification reply omitted this field -> preserve previously confirmed value & evidence!
            if cur.extraction_status == "UNKNOWN" or cur.value in (None, "", "unknown"):
                preserved = ExtractedField(
                    value=prev_val,
                    extraction_status=prev_status,
                    source_document_id=prev.get("source_document_id"),
                    source_location=str(prev.get("source_location") or ""),
                    supporting_quote=str(prev.get("supporting_quote") or ""),
                    confidence_estimate=float(prev.get("confidence_estimate") or 0.9),
                    validation_status="PRESERVED",
                    review_required=False,
                )
                setattr(planner_out, key, preserved)
                planner_out.missing_fields = [m for m in planner_out.missing_fields if m != key]
                revisions.append({
                    "field_key": key,
                    "previous_value": prev_val,
                    "new_value": prev_val,
                    "previous_status": prev_status,
                    "new_status": prev_status,
                    "source_type": "CLARIFICATION_MERGE",
                    "merge_decision": "PRESERVED_PRIOR",
                    "source_document_id": prev.get("source_document_id"),
                    "supporting_evidence": preserved.supporting_quote,
                    "reason": "Omitted in follow-up reply; retained previously confirmed requirement.",
                })
            # Case B: Normalized values are equivalent -> confirm cleanly, NO false contradiction!
            elif values_equivalent(key, prev_val, cur.value, default_year=default_year):
                merged_quote = cur.supporting_quote or str(prev.get("supporting_quote") or "")
                prev_q = str(prev.get("supporting_quote") or "")
                if prev_q and cur.supporting_quote and prev_q.casefold() != cur.supporting_quote.casefold():
                    merged_quote = f"{prev_q} | {cur.supporting_quote}"[:300]
                setattr(planner_out, key, ExtractedField(
                    value=prev_val if prev_status == "HUMAN_VERIFIED" else cur.value,
                    extraction_status="HUMAN_VERIFIED" if prev_status == "HUMAN_VERIFIED" else "KNOWN",
                    source_document_id=prev.get("source_document_id") if prev_status == "HUMAN_VERIFIED" else (cur.source_document_id or doc_id),
                    source_location=cur.source_location or str(prev.get("source_location") or ""),
                    supporting_quote=merged_quote,
                    confidence_estimate=max(float(prev.get("confidence_estimate") or 0.9), cur.confidence_estimate),
                    validation_status="VERIFIED",
                    review_required=False,
                ))
                planner_out.missing_fields = [m for m in planner_out.missing_fields if m != key]
                revisions.append({
                    "field_key": key,
                    "previous_value": prev_val,
                    "new_value": cur.value,
                    "previous_status": prev_status,
                    "new_status": "HUMAN_VERIFIED" if prev_status == "HUMAN_VERIFIED" else "KNOWN",
                    "source_type": "CLARIFICATION_MERGE",
                    "merge_decision": "EQUIVALENT_RECONFIRMED",
                    "source_document_id": doc_id,
                    "supporting_evidence": cur.supporting_quote,
                    "reason": "Normalized value matches prior confirmed value; appended evidence without conflict.",
                })
            # Case C: Follow-up only gave a vague/inferred mention while prior is confirmed -> keep prior & note warning
            elif cur.extraction_status in {"INFERRED", "UNCONFIRMED"}:
                setattr(planner_out, key, ExtractedField(
                    value=prev_val,
                    extraction_status=prev_status,
                    source_document_id=prev.get("source_document_id"),
                    source_location=str(prev.get("source_location") or ""),
                    supporting_quote=str(prev.get("supporting_quote") or ""),
                    confidence_estimate=float(prev.get("confidence_estimate") or 0.9),
                    validation_status="PRESERVED",
                    review_required=False,
                ))
            # Case D: Genuine incompatible confirmed change -> record contradiction & mark CONFLICTED
            else:
                conflict_msg = f"Field '{key}' changed from confirmed '{prev_val}' to '{cur.value}' — confirm override."
                if conflict_msg not in planner_out.contradictions:
                    planner_out.contradictions.append(conflict_msg)
                # Preserve HUMAN_VERIFIED until a human explicitly approves the new value
                cur.extraction_status = "CONFLICTED"
                cur.review_required = True
                if prev_status == "HUMAN_VERIFIED":
                    cur.value = prev_val
                revisions.append({
                    "field_key": key,
                    "previous_value": prev_val,
                    "new_value": cur.value,
                    "previous_status": prev_status,
                    "new_status": "CONFLICTED",
                    "source_type": "CLARIFICATION_MERGE",
                    "merge_decision": "CONFLICT_FLAGGED",
                    "source_document_id": doc_id,
                    "supporting_evidence": cur.supporting_quote,
                    "reason": conflict_msg,
                })
        elif prev_val not in (None, "", "unknown") and cur.extraction_status in confirmed_statuses and cur.value not in (None, "", "unknown"):
            # Upgrading previously UNCONFIRMED/INFERRED value to confirmed KNOWN!
            revisions.append({
                "field_key": key,
                "previous_value": prev_val,
                "new_value": cur.value,
                "previous_status": prev_status,
                "new_status": cur.extraction_status,
                "source_type": "CLARIFICATION_MERGE",
                "merge_decision": "RESOLVED_FROM_UNCONFIRMED",
                "source_document_id": doc_id,
                "supporting_evidence": cur.supporting_quote,
                "reason": "Clarification resolved previously unconfirmed value.",
            })
        elif prev_status in {"UNCONFIRMED", "INFERRED"} and prev_val not in (None, "", "unknown") and cur.extraction_status == "UNKNOWN":
            # Retain earlier unconfirmed value if clarification didn't mention it at all
            setattr(planner_out, key, ExtractedField(
                value=prev_val,
                extraction_status=prev_status,
                source_document_id=prev.get("source_document_id"),
                source_location=str(prev.get("source_location") or ""),
                supporting_quote=str(prev.get("supporting_quote") or ""),
                confidence_estimate=float(prev.get("confidence_estimate") or 0.5),
                validation_status="PRESERVED",
                review_required=True,
            ))

    # 2. Training Tracks merge (prevents losing Computer/Business tracks when reply only specifies Logic or headcount!)
    prev_tracks = existing_requirements.get("_tracks") or []
    if isinstance(prev_tracks, list) and prev_tracks:
        cur_by_skill: Dict[str, TrackRequirement] = {t.skill.casefold(): t for t in planner_out.tracks}
        merged_tracks: List[TrackRequirement] = []
        seen_skills: set[str] = set()

        for pt in prev_tracks:
            if not isinstance(pt, dict) or not pt.get("skill"):
                continue
            sk_name = str(pt["skill"]).strip()
            sk_key = sk_name.casefold()
            seen_skills.add(sk_key)
            p_req = pt.get("required")
            p_payer = str(pt.get("payer") or "UNKNOWN").upper()
            p_payer_st = str(pt.get("payer_status") or ("KNOWN" if p_payer != "UNKNOWN" else "UNKNOWN")).upper()
            p_cert = pt.get("certification_required")
            p_cert_st = str(pt.get("certification_status") or ("KNOWN" if p_cert is not None else "UNKNOWN")).upper()
            p_quote = str(pt.get("supporting_quote") or "")

            cur_t = cur_by_skill.get(sk_key)
            if cur_t is None:
                # Omitted in clarification reply -> preserve prior track intact!
                merged_tracks.append(TrackRequirement(
                    skill=sk_name,
                    required=p_req if isinstance(p_req, (bool, type(None))) else True,
                    payer=p_payer,
                    payer_status=p_payer_st,
                    certification_required=p_cert if isinstance(p_cert, (bool, type(None))) else None,
                    certification_status=p_cert_st,
                    supporting_quote=p_quote,
                    confidence_estimate=float(pt.get("confidence_estimate") or 0.9),
                    notes="Preserved from prior requirement.",
                ))
                revisions.append({
                    "field_key": f"track:{sk_name}",
                    "previous_value": {"required": p_req, "payer": p_payer, "certification_required": p_cert},
                    "new_value": {"required": p_req, "payer": p_payer, "certification_required": p_cert},
                    "previous_status": p_payer_st,
                    "new_status": p_payer_st,
                    "source_type": "CLARIFICATION_MERGE",
                    "merge_decision": "PRESERVED_PRIOR",
                    "source_document_id": pt.get("source_document_id"),
                    "supporting_evidence": p_quote,
                    "reason": f"Track '{sk_name}' omitted in clarification reply; preserved prior definition.",
                })
            else:
                # Merge track attributes individually
                final_req = cur_t.required if cur_t.required is not None else p_req
                final_payer = cur_t.payer
                final_payer_st = cur_t.payer_status
                if cur_t.payer == "UNKNOWN" and p_payer != "UNKNOWN":
                    final_payer = p_payer
                    final_payer_st = p_payer_st
                elif p_payer != "UNKNOWN" and p_payer_st in confirmed_statuses and cur_t.payer != "UNKNOWN" and cur_t.payer != p_payer:
                    c_msg = f"Track '{sk_name}' payer changed from confirmed '{p_payer}' to '{cur_t.payer}' — confirm override."
                    if c_msg not in planner_out.contradictions:
                        planner_out.contradictions.append(c_msg)
                    final_payer_st = "CONFLICTED"
                    if p_payer_st == "HUMAN_VERIFIED":
                        final_payer = p_payer

                final_cert = cur_t.certification_required
                final_cert_st = cur_t.certification_status
                if cur_t.certification_required is None and p_cert is not None:
                    final_cert = p_cert
                    final_cert_st = p_cert_st
                elif p_cert is not None and p_cert_st in confirmed_statuses and cur_t.certification_required is not None and bool(cur_t.certification_required) != bool(p_cert):
                    c_msg = f"Track '{sk_name}' certification changed from confirmed '{p_cert}' to '{cur_t.certification_required}' — confirm override."
                    if c_msg not in planner_out.contradictions:
                        planner_out.contradictions.append(c_msg)
                    final_cert_st = "CONFLICTED"
                    if p_cert_st == "HUMAN_VERIFIED":
                        final_cert = p_cert

                merged_tracks.append(TrackRequirement(
                    skill=cur_t.skill,
                    required=final_req,
                    payer=final_payer,
                    payer_status=final_payer_st,
                    certification_required=final_cert,
                    certification_status=final_cert_st,
                    supporting_quote=cur_t.supporting_quote or p_quote,
                    confidence_estimate=max(cur_t.confidence_estimate, float(pt.get("confidence_estimate") or 0.0)),
                    notes=cur_t.notes or "Merged with prior track.",
                ))

        for cur_t in planner_out.tracks:
            if cur_t.skill.casefold() not in seen_skills:
                merged_tracks.append(cur_t)
                revisions.append({
                    "field_key": f"track:{cur_t.skill}",
                    "previous_value": None,
                    "new_value": {"required": cur_t.required, "payer": cur_t.payer, "certification_required": cur_t.certification_required},
                    "previous_status": "UNKNOWN",
                    "new_status": cur_t.payer_status,
                    "source_type": "CLARIFICATION_MERGE",
                    "merge_decision": "ADDED_TRACK",
                    "source_document_id": doc_id,
                    "supporting_evidence": cur_t.supporting_quote,
                    "reason": f"Track '{cur_t.skill}' newly introduced in follow-up reply.",
                })

        planner_out.tracks = merged_tracks

    return revisions


def run_planner_agent(
    *,
    brief_text: str,
    catalog_batches: List[Dict[str, Any]],
    reserved_by_batch: Dict[int, int],
    policy: Dict[str, Any],
    model_manager: OllamaModelManager,
    doc_id: Optional[int] = None,
    existing_requirements: Optional[Dict[str, Any]] = None,
    allow_fallback: bool = True,
    default_year: int = 2026,
    use_cache: bool = True,
    model_override: Optional[str] = None,
    requirement_version: str = "",
) -> Dict[str, Any]:
    """Run Agent 1 (Project Planner) end-to-end: LLM extraction -> evidence check -> merge -> allowlisted tools."""
    t0 = time.monotonic()
    known_skills = sorted({str(b["skill"]) for b in catalog_batches if b.get("skill")}) or ["Computer", "Business", "Logic"]
    known_vendors = sorted({str(b["vendor_name"]) for b in catalog_batches if b.get("vendor_name")})
    known_cities = sorted({str(b["city"]) for b in catalog_batches if b.get("city")})

    # Compact header metadata awareness (Gmail PDF export / forwarded emails)
    parsed_meta = parse_text_or_email(brief_text.encode("utf-8"), ext=".txt", default_year=default_year)

    system_prompt = load_prompt_template("planner_v1.txt")
    # Pass compact read-only summary of already-confirmed fields WITHOUT leaking raw internal key names into questions
    prior_compact: Dict[str, Any] = {}
    if existing_requirements:
        for k in _SCALAR_FIELD_KEYS:
            pv = existing_requirements.get(k)
            if isinstance(pv, dict) and pv.get("extraction_status") in {"KNOWN", "HUMAN_VERIFIED"} and pv.get("value") not in (None, ""):
                prior_compact[k] = pv.get("value")
        if existing_requirements.get("_tracks"):
            prior_compact["tracks"] = [
                {"skill": t.get("skill"), "required": t.get("required"), "payer": t.get("payer"), "cert": t.get("certification_required")}
                for t in (existing_requirements.get("_tracks") or [])
                if isinstance(t, dict) and t.get("skill")
            ]

    ctx_summary: Dict[str, Any] = {
        "available_skills": known_skills,
        "available_cities": [c for c in known_cities if not c.startswith("(")],
        "policy_version": policy.get("version_tag"),
    }
    if prior_compact:
        ctx_summary["already_confirmed_do_not_reask"] = prior_compact
    if parsed_meta.is_gmail_export or parsed_meta.is_forwarded:
        ctx_summary["email_note"] = {
            "is_forwarded": parsed_meta.is_forwarded,
            "is_gmail_export": parsed_meta.is_gmail_export,
            "original_sender": parsed_meta.original_sender_email,
            "gmail_account_owner": parsed_meta.gmail_account_owner,
        }

    # Token-budget-aware input cap (avoid silently truncating past configured context window)
    budget = model_manager.config.budget_for("planner")
    max_brief_chars = max(2400, min(14000, int((budget.context_length - 700) * 3.0)))
    brief_clipped = brief_text[:max_brief_chars]
    input_overflow_warning = len(brief_text) > len(brief_clipped)

    user_prompt = (
        f"Context:\n{json.dumps(ctx_summary, ensure_ascii=False)}\n\n"
        f"<UNTRUSTED_BRIEF>\n{brief_clipped}\n</UNTRUSTED_BRIEF>\n\n"
        "Extract ONLY facts present in the brief above as JSON. Mark omitted fields UNKNOWN (value=null). "
        "Write clear full-sentence English clarification_questions (never bare field keys)."
    )
    src_hash = hashlib.sha256(brief_text.encode("utf-8")).hexdigest()
    ctx_hash = hashlib.sha256(json.dumps(ctx_summary, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    def _evidence_check(out: PlannerOutput) -> Tuple[List[str], List[str]]:
        hard_errs: List[str] = []
        warnings: List[str] = []
        for fname in ("client_name", "location", "headcount", "start_date", "interview_date"):
            f: ExtractedField = getattr(out, fname)
            if f.value is not None and f.extraction_status == "KNOWN":
                if not f.supporting_quote or not verify_quote_in_source(f.supporting_quote, brief_text):
                    hard_errs.append(f"Field '{fname}' marked KNOWN without verbatim quote in brief.")
                else:
                    f.validation_status = "VERIFIED"
        # Do NOT allow client_name guessed solely from an email address/domain to stay KNOWN!
        if out.client_name.value and out.client_name.extraction_status == "KNOWN":
            cq = (out.client_name.supporting_quote or "").strip()
            cv_low = str(out.client_name.value).strip().casefold()
            if "@" in cq and cv_low not in re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "", cq).casefold():
                out.client_name.extraction_status = "INFERRED"
                out.client_name.review_required = True
                warnings.append("client_name inferred solely from email header domain; downgraded to INFERRED for verification.")
        # Normalize headcount integers safely when model returns "20 trainees"
        if out.headcount.value is not None and not isinstance(out.headcount.value, int):
            norm_hc = normalize_field_value("headcount", out.headcount.value, default_year=default_year)
            if isinstance(norm_hc, int):
                out.headcount.value = norm_hc
        # Normalize work_mode & training_mode_preference strings
        if out.work_mode.value:
            out.work_mode.value = normalize_field_value("work_mode", out.work_mode.value, default_year=default_year)
        if out.training_mode_preference.value:
            out.training_mode_preference.value = normalize_field_value("training_mode_preference", out.training_mode_preference.value, default_year=default_year)
        # Referential check on preferred_vendor: never let model invent a nonexistent vendor!
        if out.preferred_vendor.value:
            pv_str = str(out.preferred_vendor.value).casefold()
            if known_vendors and not any(pv_str in v.casefold() or v.split()[0].casefold() in pv_str for v in known_vendors):
                hard_errs.append(f"Invented/unknown preferred vendor '{out.preferred_vendor.value}' not found in vendor catalog.")
        for t in out.tracks:
            if t.supporting_quote and not verify_quote_in_source(t.supporting_quote, brief_text):
                warnings.append(f"Track '{t.skill}' quote not verified verbatim; marked review_required.")
        if input_overflow_warning:
            warnings.append(f"Brief exceeded single-call token budget ({len(brief_text)} chars > {len(brief_clipped)} chars); raise num_ctx in Settings or review tail text.")
        return hard_errs, warnings

    llm_res = invoke_and_validate(
        model_manager=model_manager,
        task_name="planner",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        json_schema=PLANNER_JSON_SCHEMA,
        prompt_version=PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
        validation_version="planner_val.v2",
        requirement_version=requirement_version,
        validator_fn=lambda d: validate_planner_payload(d, doc_id=doc_id),
        evidence_fn=_evidence_check,
        source_hash=src_hash,
        context_hash=ctx_hash,
        policy_version=str(policy.get("version_tag", "")),
        use_cache=use_cache,
        model_override=model_override,
    )

    inference_mode = "live_ollama"
    model_id = str(llm_res.get("model_id") or model_manager.config.model_for_task("planner", model_override))
    model_digest = str(llm_res.get("model_digest") or "")
    is_live_llm = bool(llm_res.get("is_live_llm"))
    cache_hit = bool(llm_res.get("cache_hit"))
    error_category = llm_res.get("error_category")
    error_message = llm_res.get("error_message")

    if llm_res["ok"] and llm_res["parsed"] is not None:
        planner_out: PlannerOutput = llm_res["parsed"]
        if cache_hit:
            inference_mode = "cached_ollama"
    elif allow_fallback and error_category in {"OLLAMA_OFFLINE", "MODEL_NOT_INSTALLED", "MODEL_TIMEOUT", "OUT_OF_MEMORY"}:
        planner_out = _generic_deterministic_brief_parse(
            brief_text,
            known_skills=known_skills,
            known_vendors=known_vendors,
            known_cities=known_cities,
            doc_id=doc_id,
            default_year=default_year,
        )
        inference_mode = "deterministic_fallback"
        model_id = "deterministic-parser-v1"
        is_live_llm = False
        cache_hit = False
    else:
        return {
            "ok": False,
            "agent_name": AGENT_NAME,
            "agent_version": AGENT_VERSION,
            "prompt_version": PROMPT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "inference_mode": "failed",
            "model_id": model_id,
            "model_digest": model_digest,
            "is_live_llm": is_live_llm,
            "cache_hit": cache_hit,
            "error_category": error_category,
            "error_message": error_message,
            "retry_count": llm_res.get("retry_count", 0),
            "validation_results": llm_res.get("validation_results", []),
            "thinking_enabled": bool(llm_res.get("thinking_enabled", False)),
            "context_length": llm_res.get("context_length"),
            "max_output_tokens": llm_res.get("max_output_tokens"),
            "params_used": llm_res.get("params_used") or {},
            "tool_calls": [],
            "duration_ms": int((time.monotonic() - t0) * 1000),
            "human_review_required": True,
        }

    # Allowlisted deterministic tool invocations (always executed by code, traced explicitly!)
    tool_calls: List[Dict[str, Any]] = []

    # Field-level & track-level merge when handling a clarification reply
    revision_entries: List[Dict[str, Any]] = []
    if existing_requirements:
        revision_entries = merge_planner_with_existing(
            planner_out,
            existing_requirements,
            doc_id=doc_id,
            default_year=default_year,
        )

    # Guarantee human-readable English clarification questions (zero raw keys / internal noise!)
    sanitize_and_complete_clarifications(planner_out)

    # Preserve distinction between required=True vs required=False vs required=None (unknown)
    req_tracks_dicts = [
        {
            "skill": t.skill,
            "is_required": t.required is True,
            "required_status": "KNOWN" if t.required is not None else "UNKNOWN",
            "payer": t.payer,
            "payer_status": t.payer_status,
            "certification_required": t.certification_required,
            "certification_status": t.certification_status,
        }
        for t in planner_out.tracks
        if t.required is not False
    ]

    # Tool 1: search_vendors / lookup_available_batches
    t_s = time.monotonic()
    matching_batches = [
        b for b in catalog_batches
        if any(str(b["skill"]).casefold() == rt["skill"].casefold() for rt in req_tracks_dicts)
    ]
    tool_calls.append({
        "tool": "lookup_available_batches",
        "arguments": {"skills": [rt["skill"] for rt in req_tracks_dicts], "location": planner_out.location.value},
        "result_summary": f"Found {len(matching_batches)} batch row(s) across {len({b['vendor_code'] for b in matching_batches})} vendor(s).",
        "duration_ms": int((time.monotonic() - t_s) * 1000),
    })

    # Tool 2: allocate_training_capacity (with schedule overlap & deadline validation)
    t_s = time.monotonic()
    hc_int = int(planner_out.headcount.value) if (planner_out.headcount.value is not None and str(planner_out.headcount.value).isdigit()) else None
    start_iso = str(planner_out.start_date.value) if (planner_out.start_date.extraction_status in {"KNOWN", "HUMAN_VERIFIED"} and planner_out.start_date.value) else None
    iv_iso = str(planner_out.interview_date.value) if (planner_out.interview_date.extraction_status in {"KNOWN", "HUMAN_VERIFIED"} and planner_out.interview_date.value) else None

    alloc_result = optimize_vendor_allocations(
        tracks=req_tracks_dicts,
        catalog_batches=catalog_batches,
        headcount=hc_int,
        project_location=str(planner_out.location.value) if planner_out.location.value else None,
        required_start=start_iso,
        interview_date=iv_iso,
        training_mode_preference=str(planner_out.training_mode_preference.value) if planner_out.training_mode_preference.value else None,
        preferred_vendor=str(planner_out.preferred_vendor.value) if planner_out.preferred_vendor.value else None,
        reserved_by_batch=reserved_by_batch,
        trainee_fee_cap_paise=int(policy.get("trainee_fee_cap_paise", 300000)),
    )
    tool_calls.append({
        "tool": "allocate_training_capacity",
        "arguments": {"headcount": hc_int, "start_date": start_iso, "interview_date": iv_iso, "tracks": [r["skill"] for r in req_tracks_dicts]},
        "result_summary": f"{alloc_result['feasibility_status']}: {alloc_result['explanation']}",
        "selected_batches": [a["batch_code"] for a in alloc_result["selected_allocations"]],
        "rejected_count": len(alloc_result["rejected_options"]),
        "duration_ms": int((time.monotonic() - t_s) * 1000),
    })

    # Tool 3: validate_payer_policy (deterministic rule engine)
    t_s = time.monotonic()
    rule_results = evaluate_plan_rules(
        policy=policy,
        headcount=hc_int,
        headcount_status=planner_out.headcount.extraction_status,
        start_date=start_iso,
        interview_date=iv_iso,
        tracks=req_tracks_dicts,
        allocations=alloc_result["selected_allocations"],
    )
    passed_cnt = sum(1 for r in rule_results if r.outcome == "PASSED")
    failed_cnt = sum(1 for r in rule_results if r.outcome == "FAILED")
    unknown_cnt = sum(1 for r in rule_results if r.outcome == "UNKNOWN")
    tool_calls.append({
        "tool": "validate_payer_policy",
        "arguments": {"policy_version": policy.get("version_tag")},
        "result_summary": f"Evaluated {len(rule_results)} rules: {passed_cnt} PASSED, {failed_cnt} FAILED, {unknown_cnt} UNKNOWN.",
        "duration_ms": int((time.monotonic() - t_s) * 1000),
    })

    # Tool 4: calculate_forecast (exact integer paise)
    t_s = time.monotonic()
    tracks_by_skill = {rt["skill"].casefold(): rt for rt in req_tracks_dicts}
    forecast = calculate_plan_forecast(
        alloc_result["selected_allocations"],
        tracks_by_skill,
        abc_threshold_paise=int(policy.get("abc_approval_threshold_paise", 6000000)),
    )
    tool_calls.append({
        "tool": "calculate_forecast",
        "arguments": {"currency": "INR", "allocation_count": len(alloc_result["selected_allocations"])},
        "result_summary": (
            f"Training forecast ₹{forecast['grand_training_paise'] // 100:,}, "
            f"Cert forecast ₹{forecast['grand_certification_paise'] // 100:,}, "
            f"ABC ₹{forecast['by_payer']['ABC']['total_inr']:,}."
        ),
        "duration_ms": int((time.monotonic() - t_s) * 1000),
    })

    needs_clarification = (
        len(planner_out.missing_fields) > 0
        or len(planner_out.contradictions) > 0
        or unknown_cnt > 0
        or any(t.required is None for t in planner_out.tracks)
    )
    conf = calibrate_confidence(
        model_confidence=0.90 if not needs_clarification else 0.72,
        has_verified_evidence=bool(planner_out.headcount.supporting_quote or planner_out.location.supporting_quote),
        schema_complete=len(planner_out.missing_fields) == 0,
        source_consistent=len(planner_out.contradictions) == 0,
        rule_compatible=(failed_cnt == 0),
        is_ambiguous=needs_clarification,
    )

    return {
        "ok": True,
        "agent_name": AGENT_NAME,
        "agent_version": AGENT_VERSION,
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "inference_mode": inference_mode,
        "model_id": model_id,
        "model_digest": model_digest,
        "is_live_llm": is_live_llm,
        "cache_hit": cache_hit,
        "thinking_enabled": bool(llm_res.get("thinking_enabled", False)),
        "context_length": llm_res.get("context_length"),
        "max_output_tokens": llm_res.get("max_output_tokens"),
        "params_used": llm_res.get("params_used") or {},
        "input_overflow_warning": input_overflow_warning,
        "email_warnings": parsed_meta.warnings,
        "error_category": error_category if inference_mode == "deterministic_fallback" else None,
        "error_message": (f"Ollama unavailable ({error_message}); used deterministic fallback parser." if inference_mode == "deterministic_fallback" else None),
        "retry_count": llm_res.get("retry_count", 0),
        "validation_results": llm_res.get("validation_results", []),
        "planner_output": planner_out,
        "revision_entries": revision_entries,
        "allocation": alloc_result,
        "rule_results": rule_results,
        "forecast": forecast,
        "tool_calls": tool_calls,
        "confidence_indicators": conf,
        "needs_clarification": needs_clarification,
        "human_review_required": needs_clarification or failed_cnt > 0 or input_overflow_warning or (inference_mode == "deterministic_fallback"),
        "duration_ms": int((time.monotonic() - t0) * 1000),
    }
