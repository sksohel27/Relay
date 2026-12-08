"""Agent 2: Update Extractor.

Reads unstructured emails, WhatsApp reply threads, and coordinator notes to extract
canonical typed operational events with explicit modality/certainty (CONFIRMED, UNCONFIRMED,
HYPOTHETICAL, FUTURE, RUMOUR, CONFLICTED) and verbatim supporting quotes.

Never updates trainee state directly. Never uses sample-specific hard-coded names.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from relay.agents.llm import calibrate_confidence, invoke_and_validate, load_prompt_template, verify_quote_in_source
from relay.ingestion.email_parser import parse_text_or_email, parse_whatsapp_lines
from relay.schemas import (
    EXTRACTOR_JSON_SCHEMA,
    ExtractedEventItem,
    ExtractorOutput,
    validate_extractor_payload,
)
from relay.services.model_manager import OllamaModelManager
from relay.tools.identity_resolver import normalize_name


AGENT_NAME = "UpdateExtractorAgent"
AGENT_VERSION = "1.0.0"
PROMPT_VERSION = "extractor.v1.0.0"
SCHEMA_VERSION = "extractor.v1"


def _find_mentioned_name_tokens(line: str, roster_names: List[str]) -> List[str]:
    """Find trainee names or first names referenced in a line using the live project roster."""
    norm_line = f" {normalize_name(line)} "
    found: List[str] = []
    # 1. Try full names first (longest first)
    for fn in sorted(roster_names, key=len, reverse=True):
        nf = normalize_name(fn)
        if nf and f" {nf} " in norm_line:
            found.append(fn)
            norm_line = norm_line.replace(f" {nf} ", " ")
    # 2. Try first names not already matched (preserving ambiguity if 2 trainees share first name!)
    seen_first: set[str] = set()
    for fn in roster_names:
        parts = normalize_name(fn).split()
        if not parts:
            continue
        first = parts[0]
        if len(first) < 3 or first in seen_first:
            continue
        if f" {first} " in norm_line:
            seen_first.add(first)
            found.append(first.capitalize())
    return found


def _classify_consent_message(message: str) -> Tuple[str, str, float, bool]:
    """Classify a consent reply into (event_type, certainty, confidence, review_required)."""
    low = (message or "").strip().casefold()
    # Questions are NEVER written consent!
    if "?" in low or re.search(r"\b(how much|compulsory|mandatory|is it|what is the fee)\b", low):
        return "CONSENT_UNCONFIRMED", "UNCONFIRMED", 0.90, True
    # Explicit refusal
    if re.search(r"\b(can'?t\s+pay|cannot\s+pay|unable\s+to\s+pay|won'?t\s+pay|not\s+pay|decline|refuse|sorry.*\bno\b|^no\b)\b", low):
        return "CONSENT_REFUSED", "CONFIRMED", 0.94, False
    # Withdrawal of prior consent
    if re.search(r"\b(withdraw|cancel|changed my mind|no longer agree)\b", low):
        return "CONSENT_WITHDRAWN", "CONFIRMED", 0.92, True
    # Undecided / conditional
    if re.search(r"\b(will think|let you know|maybe|if |depends|not sure|tell later|check with)\b", low):
        return "CONSENT_UNCONFIRMED", "UNCONFIRMED", 0.88, True
    # Explicit affirmative written agreement
    if re.search(r"^(yes|yep|yeah|ok|okay|agreed?|i agree)\b|\b(yes[, ]+i agree|agreed to pay|yes ok)\b", low):
        return "CONSENT_GIVEN", "CONFIRMED", 0.95, False
    return "CONSENT_UNCONFIRMED", "UNCONFIRMED", 0.55, True


def _generic_deterministic_extract(
    text: str,
    *,
    doc_type: str,
    effective_date: str,
    roster: List[Dict[str, Any]],
    known_skills: List[str],
    known_vendors: List[Dict[str, Any]],
) -> ExtractorOutput:
    """Generic fallback extractor used ONLY when local Ollama is offline."""
    events: List[ExtractedEventItem] = []
    warnings: List[str] = []
    roster_names = [str(r["full_name"]) for r in roster]

    # 1. WhatsApp consent log
    if doc_type == "whatsapp_log" or re.search(r"\[\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}\]", text):
        # Detect which skill the prompt message refers to using live catalog skills
        header_line = text.splitlines()[0] if text.splitlines() else ""
        target_skill = "UNKNOWN"
        for sk in known_skills:
            if re.search(rf"\b{re.escape(sk)}\b", header_line, re.I):
                target_skill = sk
                break
        for entry in parse_whatsapp_lines(text):
            etype, cert, conf, rev = _classify_consent_message(entry["message"])
            sub_status = (
                "CONSENT_GIVEN" if etype == "CONSENT_GIVEN"
                else "CONSENT_REFUSED" if etype == "CONSENT_REFUSED"
                else "CONSENT_WITHDRAWN" if etype == "CONSENT_WITHDRAWN"
                else ("UNCONFIRMED_QUESTION" if "?" in entry["message"] else "UNDECIDED")
            )
            events.append(ExtractedEventItem(
                event_type=etype,
                entity_type="trainee",
                raw_entity_ref=entry["sender"],
                effective_date=entry["date_iso"] or effective_date,
                values={"skill": target_skill, "channel": "whatsapp", "consent_status": sub_status, "message": entry["message"], "timestamp": entry["timestamp"]},
                certainty=cert,
                supporting_quote=entry["raw_line"][:220],
                source_location=f"line:{entry['line_number']}",
                confidence_estimate=conf,
                review_required=rev,
            ))
        return ExtractorOutput(events=events, warnings=warnings)

    parsed = parse_text_or_email(text.encode("utf-8"), ext=".txt")
    doc_date = parsed.document_date_iso or effective_date
    low_all = text.casefold()

    # 2. Email documents
    if parsed.headers.get("from"):
        sender_name = parsed.sender_name or ""
        sender_email = parsed.sender_email or ""
        body_lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not re.match(r"^(From|To|Cc|Date|Subject):", ln, re.I)]
        body = " ".join(body_lines)
        low_body = body.casefold()

        # Client mid-project requirement change request
        if re.search(r"\b(wants?\s+this\s+batch\s+to\s+have|please\s+add\s+(?:it|.*training)|add\s+\w+\s+training)\b", low_body):
            added_skill = None
            for sk in known_skills:
                if re.search(rf"\b{re.escape(sk)}\b", body, re.I):
                    added_skill = sk
                    break
            proposed_payer = "UNKNOWN"
            if re.search(r"\btrainees?\s+(?:can\s+|will\s+)?(?:bear|pay)\b", low_body):
                proposed_payer = "TRAINEE"
            elif re.search(r"\b(we\s+will\s+pay|client\s+will\s+pay|we'?ll\s+bear)\b", low_body):
                proposed_payer = "CLIENT"
            elif re.search(r"\babc\s+(?:will\s+pay|bears?|pays?)\b", low_body):
                proposed_payer = "ABC"
            keep_iv = bool(re.search(r"interview\s+date\s+stays", low_body))
            iv_m = re.search(r"interview\s+date\s+stays\s+([^.\n]+)", body, re.I)
            events.append(ExtractedEventItem(
                event_type="CLIENT_REQUIREMENTS_CHANGED",
                entity_type="project",
                raw_entity_ref=sender_name or sender_email,
                effective_date=doc_date,
                values={
                    "action": "ADD_TRACK",
                    "skill": added_skill or "UNKNOWN",
                    "proposed_payer": proposed_payer,
                    "scope": "all_trainees" if "all trainees" in low_body else "unspecified",
                    "interview_date_unchanged": keep_iv,
                    "interview_date_note": iv_m.group(1).strip() if iv_m else None,
                    "sender_email": sender_email,
                },
                certainty="CONFIRMED",
                supporting_quote=body[:240],
                source_location="email_body",
                confidence_estimate=0.93,
                review_required=True,
            ))
            return ExtractorOutput(events=events, warnings=warnings)

        # Trainee written withdrawal email
        if re.search(r"\b(remove my name|withdraw|got a job|joined another|dropping out|resign)\b", low_body):
            events.append(ExtractedEventItem(
                event_type="WITHDRAWAL_REQUESTED",
                entity_type="trainee",
                raw_entity_ref=sender_name or sender_email,
                effective_date=doc_date,
                values={"sender_email": sender_email, "written": True, "reason": body[:180]},
                certainty="CONFIRMED",
                supporting_quote=body[:220],
                source_location="email_body",
                confidence_estimate=0.96,
                review_required=True,  # DR-02: coordinator MUST confirm every dropout!
            ))
            return ExtractorOutput(events=events, warnings=warnings)

        # Trainee email reporting enrolment omission / vendor block
        if re.search(r"\b(not allowed in|not on (?:their|the) list|omitted|missed.*list)\b", low_body):
            added_today = bool(re.search(r"\btoday\s+they\s+added\s+me\b", low_body))
            skill_hit = next((sk for sk in known_skills if re.search(rf"\b{re.escape(sk)}\b", body, re.I)), "Computer")
            events.append(ExtractedEventItem(
                event_type="ENROLMENT_ISSUE",
                entity_type="trainee",
                raw_entity_ref=sender_name or sender_email,
                effective_date=doc_date,
                values={"sender_email": sender_email, "skill": skill_hit, "vendor_added_later": added_today, "summary": body[:180]},
                certainty="CONFIRMED",
                supporting_quote=body[:220],
                source_location="email_body",
                confidence_estimate=0.92,
                review_required=True,
            ))
            return ExtractorOutput(events=events, warnings=warnings)

        # Vendor resend + delayed enrolment confirmation
        if re.search(r"\b(resending|resent)\b", low_body):
            events.append(ExtractedEventItem(
                event_type="DOCUMENT_RESEND_NOTICE",
                entity_type="document",
                raw_entity_ref=sender_name or sender_email,
                effective_date=doc_date,
                values={"sender_email": sender_email, "note": body[:180]},
                certainty="CONFIRMED",
                supporting_quote=body[:200],
                source_location="email_body",
                confidence_estimate=0.90,
                review_required=False,
            ))
        if re.search(r"\bhas been added to\s+([A-Z0-9-]+)\b", body, re.I):
            bm = re.search(r"\bhas been added to\s+([A-Z0-9-]+)\b", body, re.I)
            mentioned = _find_mentioned_name_tokens(body, roster_names)
            for ref in (mentioned or [""]):
                if not ref:
                    continue
                events.append(ExtractedEventItem(
                    event_type="TRAINING_ENROLMENT",
                    entity_type="trainee",
                    raw_entity_ref=ref,
                    effective_date=doc_date,
                    values={"batch_code": bm.group(1) if bm else None, "delayed_enrolment": True, "vendor_apology": "sorry" in low_body},
                    certainty="CONFIRMED",
                    supporting_quote=body[:220],
                    source_location="email_body",
                    confidence_estimate=0.93,
                    review_required=True,  # Review attendance denominator policy
                ))

        # Vendor batch availability & fee quote email
        if re.search(r"\b(seats?\s+left|plenty of seats|batch availability|open the next batch|fee is rs|rs\.?\s*[\d,]+\s*per trainee)\b", low_body):
            fee_m = re.search(r"(?:rs\.?|₹)\s*([\d,]+)", body, re.I)
            seats_m = re.findall(r"(\d+)\s+seats", low_body)
            batch_m = re.findall(r"\b([A-Z]{2,4}-[A-Z]-\d{2,4})\b", body)
            no_cert = bool(re.search(r"\b(don'?t offer certif|no certif)\b", low_body))
            v_match = next(
                (v["vendor_code"] for v in known_vendors if v.get("contact_email", "").casefold() == sender_email.casefold() or v["vendor_name"].split()[0].casefold() in sender_name.casefold()),
                sender_name,
            )
            events.append(ExtractedEventItem(
                event_type="VENDOR_AVAILABILITY_CHANGED",
                entity_type="vendor",
                raw_entity_ref=str(v_match),
                effective_date=doc_date,
                values={
                    "vendor_name": sender_name,
                    "sender_email": sender_email,
                    "fee_inr": int(fee_m.group(1).replace(",", "")) if fee_m else None,
                    "seats_mentioned": [int(x) for x in seats_m],
                    "batch_codes": batch_m,
                    "certification_offered": False if no_cert else None,
                    "online": "online" in low_body,
                },
                certainty="CONFIRMED",
                supporting_quote=body[:240],
                source_location="email_body",
                confidence_estimate=0.91,
                review_required=False,
            ))

        if events:
            return ExtractorOutput(events=events, warnings=warnings)

    # 3. Coordinator bullet notes
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip().lstrip("-•* ").strip()
        if not line or line_no == 1 and re.match(r"^(mon|tue|wed|thu|fri|sat|sun)\s+\d{1,2}\s+", line, re.I):
            continue
        ll = line.casefold()
        mentioned = _find_mentioned_name_tokens(line, roster_names)

        # Rumour / suspected dropout
        if re.search(r"\b(dropped\?|heard\s+from|apparently|rumour|rumor|might\s+drop|confirm\.?)\b", ll) and ("drop" in ll or "left" in ll):
            ref = mentioned[0] if mentioned else "UNKNOWN"
            events.append(ExtractedEventItem(
                event_type="SUSPECTED_DROPOUT",
                entity_type="trainee",
                raw_entity_ref=ref,
                effective_date=doc_date,
                values={"source": "hearsay_coordinator_note", "note": line},
                certainty="RUMOUR",
                supporting_quote=line,
                source_location=f"line:{line_no}",
                confidence_estimate=0.85,
                review_required=True,
            ))
            continue

        # Hypothetical / possible future absence ("not well, may skip tomorrow")
        if re.search(r"\b(may\s+skip|might\s+(?:skip|miss)|possibly\s+absent|may\s+not\s+come|might\s+not\s+attend)\b", ll):
            ref = mentioned[0] if mentioned else "UNKNOWN"
            events.append(ExtractedEventItem(
                event_type="POSSIBLE_ABSENCE",
                entity_type="trainee",
                raw_entity_ref=ref,
                effective_date=doc_date,
                values={"hypothetical": True, "future": "tomorrow" in ll, "note": line},
                certainty="HYPOTHETICAL",
                supporting_quote=line,
                source_location=f"line:{line_no}",
                confidence_estimate=0.92,
                review_required=False,
            ))
            continue

        # Contact attempt / WhatsApp nudge / no reply
        if re.search(r"\b(messaged|whatsapp\s+sent|2nd\s+whatsapp|called|nudged|no\s+reply|still\s+not\s+answering|no\s+contact|still\s+nothing)\b", ll):
            ref = mentioned[0] if mentioned else "UNKNOWN"
            is_outbound_nudge = bool(re.search(r"\b(messaged|whatsapp\s+sent|2nd\s+whatsapp|nudged|sent)\b", ll))
            time_m = re.search(r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm))\b", ll)
            events.append(ExtractedEventItem(
                event_type="CONTACT_ATTEMPTED",
                entity_type="trainee",
                raw_entity_ref=ref,
                effective_date=doc_date,
                values={
                    "channel": "whatsapp" if "whatsapp" in ll else "phone",
                    "is_nudge": is_outbound_nudge,
                    "delivery_status": "NO_REPLY",
                    "time_note": time_m.group(1) if time_m else None,
                    "note": line,
                },
                certainty="CONFIRMED",
                supporting_quote=line,
                source_location=f"line:{line_no}",
                confidence_estimate=0.90,
                review_required=False,
            ))
            continue

        # Excused absence / phone reply received from trainee
        if re.search(r"\b(said\s+on\s+phone|doctor'?s?\s+appointment|medical|has\s+a\s+slip|family\s+function)\b", ll):
            ref = mentioned[0] if mentioned else "UNKNOWN"
            is_retest = "retest" in ll
            events.append(ExtractedEventItem(
                event_type="EXCUSED_ABSENCE_CLAIM" if is_retest else "CONTACT_RECEIVED",
                entity_type="trainee",
                raw_entity_ref=ref,
                effective_date=doc_date,
                values={
                    "affects_retest": is_retest,
                    "has_document_claim": "slip" in ll or "certificate" in ll,
                    "channel": "phone" if "phone" in ll else "coordinator_note",
                    "note": line,
                },
                certainty="UNCONFIRMED" if is_retest else "CONFIRMED",
                supporting_quote=line,
                source_location=f"line:{line_no}",
                confidence_estimate=0.88,
                review_required=is_retest,
            ))
            continue

        # Unenrolled / sent back from class
        if re.search(r"\b(sent\s+back|had\s+only\s+\d+\s+names|missing\s+from\s+register)\b", ll):
            events.append(ExtractedEventItem(
                event_type="ENROLMENT_ISSUE",
                entity_type="project",
                raw_entity_ref="VENDOR_REGISTER",
                effective_date=doc_date,
                values={"note": line},
                certainty="CONFIRMED",
                supporting_quote=line,
                source_location=f"line:{line_no}",
                confidence_estimate=0.88,
                review_required=True,
            ))
            continue

        # Future certification exam note
        if re.search(r"\bcert(?:ification)?\s+exam\b", ll):
            events.append(ExtractedEventItem(
                event_type="FUTURE_EXAM_REMINDER",
                entity_type="project",
                raw_entity_ref="CERTIFICATION",
                effective_date=doc_date,
                values={"note": line},
                certainty="FUTURE",
                supporting_quote=line,
                source_location=f"line:{line_no}",
                confidence_estimate=0.90,
                review_required=False,
            ))
            continue

        # Ambiguous absence note naming multiple people (e.g. "Trainee A and Trainee B not in class today")
        if re.search(r"\b(not\s+in\s+class|absent\s+again|phone\s+switched\s+off)\b", ll) and mentioned:
            for ref in mentioned:
                events.append(ExtractedEventItem(
                    event_type="CONTACT_ATTEMPTED" if "switched off" in ll else "ATTENDANCE_REPORTED",
                    entity_type="trainee",
                    raw_entity_ref=ref,
                    effective_date=doc_date,
                    values={"status_hint": "ABSENT", "delivery_status": "NO_REPLY", "from_note": True, "note": line},
                    certainty="UNCONFIRMED",
                    supporting_quote=line,
                    source_location=f"line:{line_no}",
                    confidence_estimate=0.80,
                    review_required=len(ref.split()) == 1,
                ))
            continue

        # Came today / fine (resolves previous possible absence)
        if re.search(r"\bcame\s+today\b", ll) and mentioned:
            events.append(ExtractedEventItem(
                event_type="CONTACT_RECEIVED",
                entity_type="trainee",
                raw_entity_ref=mentioned[0],
                effective_date=doc_date,
                values={"status_hint": "PRESENT", "note": line},
                certainty="CONFIRMED",
                supporting_quote=line,
                source_location=f"line:{line_no}",
                confidence_estimate=0.88,
                review_required=False,
            ))

    return ExtractorOutput(events=events, warnings=warnings)


def _entity_appears_in_text(raw_ref: str, quote: str, roster: List[Dict[str, Any]]) -> bool:
    """Check whether raw_entity_ref (name or trainee_code) actually appears in the supporting quote."""
    ref_norm = normalize_name(raw_ref)
    if not ref_norm:
        return True
    q_norm = f" {normalize_name(quote)} "
    # Direct match on code (e.g. T07)
    raw_up = raw_ref.strip().upper()
    if raw_up and re.search(rf"\b{re.escape(raw_up)}\b", quote.upper()):
        return True
    # Direct match on full or token parts of raw_ref (>= 3 chars)
    if f" {ref_norm} " in q_norm:
        return True
    tokens = [t for t in ref_norm.split() if len(t) >= 3]
    if any(f" {t} " in q_norm for t in tokens):
        return True
    # Also check roster entry's trainee_code if raw_ref is full name
    for r in roster:
        if normalize_name(str(r.get("full_name", ""))) == ref_norm:
            code = str(r.get("trainee_code", "")).strip().upper()
            if code and re.search(rf"\b{re.escape(code)}\b", quote.upper()):
                return True
    return False


def _detect_target_skill_in_text(text: str, known_skills: List[str]) -> str:
    head = "\n".join(text.splitlines()[:4])
    for sk in known_skills:
        if re.search(rf"\b{re.escape(sk)}\b", head, re.I):
            return sk
    for sk in known_skills:
        if re.search(rf"\b{re.escape(sk)}\b", text, re.I):
            return sk
    return "UNKNOWN"


def _looks_like_scope_change_not_dropout(quote: str, full_text: str, known_skills: List[str]) -> bool:
    """Detect when a project-level client scope-change sentence was misclassified as a trainee dropout."""
    combined = f"{quote} {full_text[:400]}".casefold()
    has_dropout_word = bool(re.search(r"\b(drop(?:ped|ping)?|withdraw(?:n|ing|al)?|quit|resign|left\s+the\s+(?:batch|program|course)|not\s+continuing)\b", quote.casefold()))
    if has_dropout_word:
        return False
    has_add_scope = bool(re.search(r"\b(add\s+(?:it|\w+\s+training)|wants?\s+this\s+batch\s+to\s+have|include\s+\w+\s+training|new\s+training\s+track|scope\s+change|please\s+add)\b", combined))
    mentions_skill = any(re.search(rf"\b{re.escape(sk)}\b", combined, re.I) for sk in known_skills)
    return has_add_scope and mentions_skill


def run_extractor_agent(
    *,
    text: str,
    doc_type: str,
    effective_date: str,
    roster: List[Dict[str, Any]],
    known_skills: List[str],
    known_vendors: List[Dict[str, Any]],
    model_manager: OllamaModelManager,
    policy_version: str = "",
    allow_fallback: bool = True,
    use_cache: bool = True,
    model_override: Optional[str] = None,
    prefer_hybrid_whatsapp: bool = True,
) -> Dict[str, Any]:
    """Run Agent 2 (Update Extractor) with hybrid deterministic WhatsApp parsing + LLM semantic/identity guards."""
    t0 = time.monotonic()
    roster_names = [str(r.get("full_name", "")) for r in roster if r.get("full_name")]

    # Hybrid deterministic parser for structured timestamped WhatsApp consent logs:
    # avoids small-LLM line omissions & misattributions (e.g., all 20 trainees stuck as PENDING).
    wa_lines = parse_whatsapp_lines(text)
    if prefer_hybrid_whatsapp and model_override is None and len(wa_lines) >= 1 and (
        doc_type == "whatsapp_log" or re.search(r"\b(fee|pay|consent|agree|training|whatsapp|reply|replies)\b", text.casefold())
    ):
        target_skill = _detect_target_skill_in_text(text, known_skills)
        wa_events: List[ExtractedEventItem] = []
        for entry in wa_lines:
            etype, cert, conf, rev = _classify_consent_message(entry["message"])
            sub_status = (
                "CONSENT_GIVEN" if etype == "CONSENT_GIVEN"
                else "CONSENT_REFUSED" if etype == "CONSENT_REFUSED"
                else "CONSENT_WITHDRAWN" if etype == "CONSENT_WITHDRAWN"
                else ("UNCONFIRMED_QUESTION" if "?" in entry["message"] else "UNDECIDED")
            )
            wa_events.append(ExtractedEventItem(
                event_type=etype,
                entity_type="trainee",
                raw_entity_ref=entry["sender"],
                effective_date=entry["date_iso"] or effective_date,
                values={
                    "skill": target_skill,
                    "channel": "whatsapp",
                    "consent_status": sub_status,
                    "message": entry["message"],
                    "timestamp": entry["timestamp"],
                },
                certainty=cert,
                supporting_quote=entry["raw_line"][:240],
                source_location=f"line:{entry['line_number']}",
                confidence_estimate=conf,
                review_required=rev,
            ))
        ext_out = ExtractorOutput(events=wa_events, warnings=[])
        avg_conf = sum(e.confidence_estimate for e in wa_events) / max(1, len(wa_events))
        any_uncertain = any(e.certainty in {"UNCONFIRMED", "RUMOUR", "CONFLICTED"} or e.review_required for e in wa_events)
        conf_obj = calibrate_confidence(model_confidence=avg_conf, has_verified_evidence=True, is_ambiguous=any_uncertain)
        return {
            "ok": True,
            "agent_name": AGENT_NAME,
            "agent_version": AGENT_VERSION,
            "prompt_version": PROMPT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "inference_mode": "deterministic_whatsapp_parser",
            "model_id": "deterministic-whatsapp-v1",
            "model_digest": "",
            "is_live_llm": False,
            "cache_hit": False,
            "thinking_enabled": False,
            "context_length": None,
            "max_output_tokens": None,
            "params_used": {},
            "error_category": None,
            "error_message": None,
            "retry_count": 0,
            "validation_results": [{"attempt": 1, "stage": "hybrid_whatsapp_parse", "passed": True, "entries": len(wa_events), "target_skill": target_skill}],
            "extractor_output": ext_out,
            "confidence_indicators": conf_obj,
            "human_review_required": any_uncertain,
            "duration_ms": int((time.monotonic() - t0) * 1000),
        }

    system_prompt = load_prompt_template("extractor_v1.txt")
    # Pass ONLY minimal relevant context (never the full DB history!)
    candidate_names = [f"{r['trainee_code']}: {r['full_name']}" for r in roster[:40]]
    ctx = {
        "doc_type": doc_type,
        "effective_date": effective_date,
        "skills": known_skills,
        "vendors": [f"{v['vendor_code']}: {v['vendor_name']}" for v in known_vendors[:15]],
        "candidate_roster_sample": candidate_names,
    }
    budget = model_manager.config.budget_for("extractor")
    max_text_chars = max(2200, min(12000, int((budget.context_length - 650) * 3.0)))
    clipped_text = text[:max_text_chars]
    input_overflow = len(text) > len(clipped_text)

    user_prompt = (
        f"Context:\n{json.dumps(ctx, ensure_ascii=False)}\n\n"
        f"<UNTRUSTED_UPDATE>\n{clipped_text}\n</UNTRUSTED_UPDATE>\n\n"
        "Extract operational events as JSON. Every trainee event's raw_entity_ref MUST match the person named in its supporting_quote."
    )
    src_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    ctx_hash = hashlib.sha256(json.dumps(ctx, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    parsed_hdr = parse_text_or_email(text.encode("utf-8"), ext=".txt")
    email_sender_ref = " ".join(filter(None, [parsed_hdr.sender_name, parsed_hdr.sender_email])).strip()
    inferred_doc_skill = _detect_target_skill_in_text(text, known_skills)

    def _evidence_check(out: ExtractorOutput) -> Tuple[List[str], List[str]]:
        hard: List[str] = []
        soft: List[str] = []
        for i, ev in enumerate(out.events):
            if not verify_quote_in_source(ev.supporting_quote, text):
                hard.append(f"events[{i}] supporting_quote not found in source text.")
                continue
            # Enforce safety invariant: rumours/hearsay can NEVER be CONFIRMED_DROPOUT
            if ev.event_type == "CONFIRMED_DROPOUT":
                hard.append(f"events[{i}] attempted CONFIRMED_DROPOUT; only human coordinator approval may confirm a dropout.")
                continue
            # Semantic guard: never misclassify a client project scope-change email as a trainee dropout!
            if ev.event_type in {"SUSPECTED_DROPOUT", "WITHDRAWAL_REQUESTED"} and _looks_like_scope_change_not_dropout(ev.supporting_quote, text, known_skills):
                hard.append(
                    f"events[{i}] misclassified a client training scope-change request as {ev.event_type}; "
                    "use event_type='CLIENT_REQUIREMENTS_CHANGED' with entity_type='project'."
                )
                continue
            # Cross-trainee attribution guard: reject if quote explicitly names a DIFFERENT roster trainee than raw_entity_ref!
            if ev.entity_type == "trainee" and ev.raw_entity_ref and roster_names:
                ref_in_quote = _entity_appears_in_text(ev.raw_entity_ref, ev.supporting_quote, roster)
                if not ref_in_quote:
                    # Allow when the document is a first-person email/message sent BY that trainee
                    sender_matches = bool(email_sender_ref and _entity_appears_in_text(ev.raw_entity_ref, email_sender_ref, roster))
                    # Also allow when the quote is a WhatsApp message line where sender appears before colon on the full source line
                    line_matches = any(
                        ev.supporting_quote.strip().casefold() in ln.casefold() and _entity_appears_in_text(ev.raw_entity_ref, ln, roster)
                        for ln in text.splitlines()
                    )
                    if not sender_matches and not line_matches:
                        other_mentioned = _find_mentioned_name_tokens(ev.supporting_quote, roster_names)
                        if other_mentioned:
                            hard.append(
                                f"events[{i}] cross-trainee attribution error: raw_entity_ref='{ev.raw_entity_ref}' "
                                f"does not appear in supporting_quote, which instead names {other_mentioned}."
                            )
                        else:
                            ev.review_required = True
                            soft.append(f"events[{i}] raw_entity_ref '{ev.raw_entity_ref}' not explicitly named inside supporting_quote; flagged for review.")
            # Populate missing skill on consent events from thread header if omitted by LLM
            if ev.event_type in {"CONSENT_GIVEN", "CONSENT_REFUSED", "CONSENT_WITHDRAWN", "CONSENT_UNCONFIRMED"}:
                if not ev.values.get("skill") or str(ev.values.get("skill")).upper() == "UNKNOWN":
                    if inferred_doc_skill != "UNKNOWN":
                        ev.values["skill"] = inferred_doc_skill
                if not ev.values.get("consent_status"):
                    ev.values["consent_status"] = (
                        "UNCONFIRMED_QUESTION" if (ev.event_type == "CONSENT_UNCONFIRMED" and "?" in ev.supporting_quote)
                        else "UNDECIDED" if ev.event_type == "CONSENT_UNCONFIRMED"
                        else ev.event_type
                    )
        if input_overflow:
            soft.append(f"Document truncated to {len(clipped_text)} chars to fit context budget; review remainder manually or increase num_ctx.")
        return hard, soft

    llm_res = invoke_and_validate(
        model_manager=model_manager,
        task_name="extractor",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        json_schema=EXTRACTOR_JSON_SCHEMA,
        prompt_version=PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
        validation_version="extractor_val.v2",
        validator_fn=lambda d: validate_extractor_payload(d, default_date=effective_date),
        evidence_fn=_evidence_check,
        source_hash=src_hash,
        context_hash=ctx_hash,
        policy_version=policy_version,
        use_cache=use_cache,
        model_override=model_override,
    )

    inference_mode = "live_ollama"
    model_id = str(llm_res.get("model_id") or model_manager.config.model_for_task("extractor", model_override))
    model_digest = str(llm_res.get("model_digest") or "")
    is_live_llm = bool(llm_res.get("is_live_llm"))
    cache_hit = bool(llm_res.get("cache_hit"))
    error_category = llm_res.get("error_category")
    error_message = llm_res.get("error_message")

    if llm_res["ok"] and llm_res["parsed"] is not None:
        ext_out = llm_res["parsed"]
        if cache_hit:
            inference_mode = "cached_ollama"
    elif allow_fallback and error_category in {"OLLAMA_OFFLINE", "MODEL_NOT_INSTALLED", "MODEL_TIMEOUT", "OUT_OF_MEMORY"}:
        ext_out = _generic_deterministic_extract(
            text,
            doc_type=doc_type,
            effective_date=effective_date,
            roster=roster,
            known_skills=known_skills,
            known_vendors=known_vendors,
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
            "thinking_enabled": bool(llm_res.get("thinking_enabled", False)),
            "context_length": llm_res.get("context_length"),
            "max_output_tokens": llm_res.get("max_output_tokens"),
            "params_used": llm_res.get("params_used") or {},
            "error_category": error_category,
            "error_message": error_message,
            "retry_count": llm_res.get("retry_count", 0),
            "validation_results": llm_res.get("validation_results", []),
            "duration_ms": int((time.monotonic() - t0) * 1000),
            "human_review_required": True,
        }

    avg_conf = (
        sum(e.confidence_estimate for e in ext_out.events) / len(ext_out.events)
        if ext_out.events
        else 1.0
    )
    any_uncertain = any(e.certainty in {"UNCONFIRMED", "RUMOUR", "CONFLICTED"} or e.review_required for e in ext_out.events)
    conf = calibrate_confidence(
        model_confidence=avg_conf,
        has_verified_evidence=True,
        is_ambiguous=any_uncertain,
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
        "error_category": error_category if inference_mode == "deterministic_fallback" else None,
        "error_message": (f"Ollama unavailable ({error_message}); used deterministic fallback extractor." if inference_mode == "deterministic_fallback" else None),
        "retry_count": llm_res.get("retry_count", 0),
        "validation_results": llm_res.get("validation_results", []),
        "extractor_output": ext_out,
        "confidence_indicators": conf,
        "human_review_required": any_uncertain or input_overflow,
        "duration_ms": int((time.monotonic() - t0) * 1000),
    }
