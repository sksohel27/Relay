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
from relay.agents.planner import chunk_document_by_token_budget
from relay.ingestion.email_parser import parse_text_or_email, parse_whatsapp_lines
from relay.schemas import (
    EXTRACTOR_JSON_SCHEMA,
    ExtractedEventItem,
    ExtractorOutput,
    SemanticIntentValidationResult,
    build_semantic_intent_schema,
    validate_extractor_payload,
    validate_semantic_intent_payload,
)
from relay.services.model_manager import OllamaModelManager, estimate_tokens
from relay.tools.identity_resolver import normalize_name


AGENT_NAME = "UpdateExtractorAgent"
AGENT_VERSION = "1.0.0"
PROMPT_VERSION = "extractor.v1.3.0"
SCHEMA_VERSION = "extractor.v1"
INTENT_VALIDATOR_PROMPT_VERSION = "intent_validator.v1.0.0"
INTENT_VALIDATOR_SCHEMA_VERSION = "semantic_intent.v1"
INTENT_VALIDATOR_VALIDATION_VERSION = "semantic_intent_val.v1"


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
    # Conditional consent (NEVER auto-treat conditional 'yes, if...' as unconditional CONSENT_GIVEN)
    if re.search(r"\b(if\b|provided\s+that|subject\s+to|only\s+if|depends\s+on|as\s+long\s+as)\b", low):
        return "CONSENT_UNCONFIRMED", "UNCONFIRMED", 0.89, True
    # Undecided / deferring
    if re.search(r"\b(will think|let you know|maybe|not sure|tell later|check with)\b", low):
        return "CONSENT_UNCONFIRMED", "UNCONFIRMED", 0.88, True
    # Explicit affirmative written agreement
    if re.search(r"^(yes|yep|yeah|ok|okay|agreed?|i agree)\b|\b(yes[, ]+i agree|agreed to pay|yes ok)\b", low):
        return "CONSENT_GIVEN", "CONFIRMED", 0.95, False
    return "CONSENT_UNCONFIRMED", "UNCONFIRMED", 0.55, True


def _consent_substatus_for(event_type: str, message: str) -> str:
    if event_type == "CONSENT_GIVEN":
        return "CONSENT_GIVEN"
    if event_type == "CONSENT_REFUSED":
        return "CONSENT_REFUSED"
    if event_type == "CONSENT_WITHDRAWN":
        return "CONSENT_WITHDRAWN"
    low = (message or "").casefold()
    if "?" in low or re.search(r"\b(how much|compulsory|mandatory|is it|what is the fee)\b", low):
        return "UNCONFIRMED_QUESTION"
    if re.search(r"\b(if\b|provided\s+that|subject\s+to|only\s+if|depends\s+on|as\s+long\s+as)\b", low):
        return "CONDITIONAL"
    return "UNDECIDED"


def _extract_inr_paise_mention(text: str) -> Optional[int]:
    m = re.search(r"(?:rs\.?|inr|₹)\s*([\d,]+)", text or "", re.I)
    if not m:
        return None
    try:
        return int(m.group(1).replace(",", "")) * 100
    except ValueError:
        return None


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

    # 1. WhatsApp consent log (only when bracketed WhatsApp message lines exist)
    wa_entries = parse_whatsapp_lines(text) if (doc_type == "whatsapp_log" or re.search(r"\[\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}\]", text)) else []
    if wa_entries:
        header_line = text.splitlines()[0] if text.splitlines() else ""
        target_skill = "UNKNOWN"
        for sk in known_skills:
            if re.search(rf"\b{re.escape(sk)}\b", header_line, re.I):
                target_skill = sk
                break
        header_fee_paise = _extract_inr_paise_mention(header_line)
        for entry in wa_entries:
            etype, cert, conf, rev = _classify_consent_message(entry["message"])
            sub_status = _consent_substatus_for(etype, entry["message"])
            msg_fee_paise = _extract_inr_paise_mention(entry["message"]) or header_fee_paise
            vals: Dict[str, Any] = {
                "skill": target_skill,
                "channel": "whatsapp",
                "consent_status": sub_status,
                "message": entry["message"],
                "timestamp": entry["timestamp"],
            }
            if msg_fee_paise is not None:
                vals["quoted_fee_paise"] = msg_fee_paise
            events.append(ExtractedEventItem(
                event_type=etype,
                entity_type="trainee",
                raw_entity_ref=entry["sender"],
                effective_date=entry["date_iso"] or effective_date,
                values=vals,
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

        # Client mid-project requirement change request (generalized across add/remove/modify/hypothetical)
        is_personal_trainee_msg = doc_type in {"trainee_email", "vendor_email"} or bool(re.search(
            r"\b(remove\s+my\s+name|my\s+training|my\s+(?:enrolment|enrollment)|i\s+have\s+got\s+a\s+job|i\s+got\s+a\s+job|sorry\s+for\s+not\s+informing|withdraw(?:ing)?\s+(?:my|from))\b",
            low_body,
        ))
        is_tentative = bool(re.search(
            r"(?:\?|might\s+want|may\s+want|thinking\s+of|considering\s+(?:adding|dropping|changing)|what\s+if|could\s+we|would\s+it\s+be\s+possible|heard\s+from|rumou?r|tentative|not\s+confirmed)",
            low_body,
        ))
        has_client_req_signal = bool(re.search(
            r"\b(wants?\s+this\s+batch\s+to\s+have|please\s+add\b|add\s+\w+\s+training|include\s+\w+\s+training|"
            r"(?:might|may)\s+want\s+\w+\s+training|thinking\s+of\s+(?:adding|dropping|changing)|considering\s+(?:adding|dropping|changing)|could\s+we\s+check|"
            r"remove\s+\w+\s+training|drop\s+\w+\s+training|cancel\s+\w+\s+training|no\s+longer\s+need|not\s+needed|not\s+required|"
            r"change\s+payer|payer\s+(?:change|to|for)|will\s+pay\s+for|shift\s+cost|"
            r"certification\s+(?:is\s+)?(?:mandatory|required|optional|not\s+required)|"
            r"delivery\s+mode|switch\s+to\s+(?:online|classroom|hybrid)|conduct\s+(?:it\s+)?online|"
            r"interview\s+date|postpone|reschedule\s+(?:start|interview)|"
            r"headcount|increase\s+batch\s+to|reduce\s+batch\s+to|prefer\s+vendor)\b",
            low_body,
        ))
        if not is_personal_trainee_msg and has_client_req_signal and (
            doc_type in {"client_email", "clarification_reply"}
            or re.search(r"\b(client|batch|interview\s+date|training|payer|certification|headcount)\b", low_body)
        ):
            matched_skill = next(
                (sk for sk in known_skills if re.search(rf"\b{re.escape(sk)}\b", body, re.I)),
                None,
            )
            if not matched_skill:
                m_sk = re.search(r"\b(?:add|remove|drop|cancel|for)\s+([A-Z][A-Za-z0-9+/#-]{2,24})\s+(?:training|course|track|skills?|certification)\b", body)
                if m_sk:
                    matched_skill = m_sk.group(1).strip()

            operation = "CORRECTION"
            is_req_val: Optional[bool] = None
            cert_req_val: Optional[bool] = None
            mode_val: Optional[str] = None
            headcount_val: Optional[int] = None
            new_iv_date: Optional[str] = None
            new_start_date: Optional[str] = None
            preferred_vendor_val: Optional[str] = None

            if re.search(r"\b(remove|drop|cancel|no\s+longer\s+need|discontinue)\b", low_body) and matched_skill:
                operation = "REMOVE_TRACK"
                is_req_val = False
            elif re.search(r"\b(wants?\s+this\s+batch\s+to\s+have|please\s+add\b|add\s+\w+\s+training|include\s+\w+\s+training)\b", low_body):
                operation = "ADD_TRACK"
                is_req_val = True
            elif re.search(r"\b(?:certification|cert)\b", low_body) and re.search(r"\b(mandatory|required|not\s+required|optional|waive)\b", low_body):
                operation = "MODIFY_CERTIFICATION"
                cert_req_val = not bool(re.search(r"\b(not\s+required|optional|no\s+certification|waive)\b", low_body))
            elif re.search(r"\b(change\s+payer|payer\s+to|will\s+pay\s+for|shift\s+cost|bear\s+the\s+cost)\b", low_body):
                operation = "MODIFY_PAYER"
            elif re.search(r"\b(online|classroom|hybrid)\b", low_body) and re.search(r"\b(mode|switch|deliver|conduct|move)\b", low_body):
                operation = "MODIFY_MODE"
                m_md = re.search(r"\b(online|classroom|hybrid)\b", low_body)
                mode_val = m_md.group(1).lower() if m_md else None
            elif re.search(r"\b(interview\s+date|start\s+date|postpone|reschedule)\b", low_body) and re.search(r"\b(move|shift|change|postpone|reschedule|to\s+\d{4}-\d{2}-\d{2})\b", low_body):
                operation = "MODIFY_DATES"
                dates_iso = re.findall(r"\b(20\d{2}-\d{2}-\d{2})\b", body)
                if dates_iso:
                    if "interview" in low_body:
                        new_iv_date = dates_iso[-1]
                    else:
                        new_start_date = dates_iso[0]
            elif re.search(r"\b(headcount|trainees)\b", low_body) and re.search(r"\b(increase|reduce|change|update|now)\b", low_body):
                operation = "MODIFY_HEADCOUNT"
                hm = re.search(r"\b(\d{1,3})\s+trainees?\b", low_body) or re.search(r"\bheadcount\s+(?:to|is|=)\s*(\d{1,3})\b", low_body)
                if hm:
                    headcount_val = int(hm.group(1))
            elif re.search(r"\bprefer\s+vendor\b|\buse\s+vendor\b", low_body):
                operation = "MODIFY_VENDOR_PREFERENCE"
                vm = next((v["vendor_name"] for v in known_vendors if v["vendor_name"].casefold() in low_body), None)
                preferred_vendor_val = vm

            proposed_payer = "UNKNOWN"
            if re.search(r"\btrainees?\s+(?:can\s+|will\s+|to\s+)?(?:bear|pay)\b|\btrainee[- ]paid\b", low_body):
                proposed_payer = "TRAINEE"
            elif re.search(r"\b(we\s+will\s+pay|client\s+will\s+pay|we'?ll\s+bear|client[- ]paid)\b", low_body):
                proposed_payer = "CLIENT"
            elif re.search(r"\babc\s+(?:will\s+pay|bears?|pays?)\b|\babc[- ]paid\b", low_body):
                proposed_payer = "ABC"
            keep_iv = bool(re.search(r"interview\s+date\s+stays", low_body))
            iv_m = re.search(r"interview\s+date\s+stays\s+([^.\n]+)", body, re.I)
            certainty = "HYPOTHETICAL" if is_tentative else "CONFIRMED"
            events.append(ExtractedEventItem(
                event_type="CLIENT_REQUIREMENTS_CHANGED",
                entity_type="project",
                raw_entity_ref=sender_name or sender_email,
                effective_date=doc_date,
                values={
                    "operation": operation,
                    "action": operation,
                    "skill": matched_skill or "UNKNOWN",
                    "proposed_payer": proposed_payer,
                    "is_required": is_req_val,
                    "certification_required": cert_req_val,
                    "delivery_mode": mode_val,
                    "headcount": headcount_val,
                    "interview_date": new_iv_date,
                    "start_date": new_start_date,
                    "preferred_vendor": preferred_vendor_val,
                    "scope": "all_trainees" if "all trainees" in low_body else "unspecified",
                    "interview_date_unchanged": keep_iv,
                    "interview_date_note": iv_m.group(1).strip() if iv_m else None,
                    "sender_email": sender_email,
                },
                certainty=certainty,
                supporting_quote=body[:240],
                source_location="email_body",
                confidence_estimate=0.65 if is_tentative else 0.93,
                review_required=True,
            ))
            return ExtractorOutput(events=events, warnings=warnings)

        # Trainee written withdrawal email (conservative pre-check only; never certifies ambiguous text when offline)
        if re.search(
            r"\b(remove\s+my\s+name|withdraw(?:ing|n|al)?|drop(?:ping)?\s+out|resign(?:ing|ed)?|opt(?:ing)?\s+out|discontinu(?:e|ing)|quit(?:ting)?|cancel\s+my\s+(?:enrolment|enrollment|registration|participation|nomination|training)|(?:cannot|can'?t|unable\s+to)\s+continue)\b",
            low_body,
        ):
            ok_wd, wd_reason = validate_written_withdrawal_quote(body[:240], text)
            events.append(ExtractedEventItem(
                event_type="WITHDRAWAL_REQUESTED",
                entity_type="trainee",
                raw_entity_ref=sender_name or sender_email,
                effective_date=doc_date,
                values={
                    "sender_email": sender_email,
                    "written": True,
                    "reason": body[:180],
                    "deterministic_precheck_passed": bool(ok_wd),
                    "precheck_reason": wd_reason,
                },
                certainty="CONFIRMED" if ok_wd else "UNCONFIRMED",
                supporting_quote=body[:240],
                source_location="email_body",
                confidence_estimate=0.92 if ok_wd else 0.45,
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
        if re.search(r"\b(seats?\s+(?:left|available|remaining)|plenty of seats|batch availability|open the next batch|fee is rs|rs\.?\s*[\d,]+\s*per trainee|₹\s*[\d,]+)\b", low_body):
            fee_m = re.search(r"(?:rs\.?|inr|₹)\s*([\d,]+)", body, re.I)
            seats_m = re.findall(r"(\d+)\s+seats", low_body)
            batch_m = re.findall(r"\b([A-Z0-9]{2,6}(?:-[A-Z0-9]{1,6}){1,2})\b", body)
            no_cert = bool(re.search(r"\b(don'?t offer certif|no certif|certification not offered)\b", low_body))
            yes_cert = bool(re.search(r"\b(offer(?:s|ing)?\s+certif|certification\s+(?:included|offered|available))\b", low_body)) and not no_cert
            skill_hit = next((sk for sk in known_skills if re.search(rf"\b{re.escape(sk)}\b", body, re.I)), "UNKNOWN")
            v_match = next(
                (v["vendor_code"] for v in known_vendors if v.get("contact_email", "").casefold() == sender_email.casefold() or v["vendor_name"].split()[0].casefold() in sender_name.casefold() or v["vendor_name"].split()[0].casefold() in low_body),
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
                    "skill": skill_hit,
                    "fee_inr": int(fee_m.group(1).replace(",", "")) if fee_m else None,
                    "seats_mentioned": [int(x) for x in seats_m],
                    "batch_codes": batch_m,
                    "certification_offered": False if no_cert else (True if yes_cert else None),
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


def _looks_like_no_contact_not_dropout(quote: str) -> bool:
    """Detect unanswered contact attempts / phone-switched-off notes misclassified as dropout or withdrawal."""
    ql = (quote or "").casefold()
    has_outreach_or_silence = bool(re.search(
        r"\b(not\s+answering|no\s+reply|no\s+response|not\s+reachable|phone\s+switched\s+off|switched\s+off|"
        r"didn'?t\s+pick|did\s+not\s+pick|whatsapp\s+sent|2nd\s+whatsapp|nudged?|messaged|called\s+again|still\s+nothing)\b",
        ql,
    ))
    has_explicit_dropout_cue = bool(re.search(
        r"\b(drop(?:ped|ping)?|withdraw(?:n|ing|al)?|quit(?:ting)?|resign(?:ed|ing)?|opt(?:ing)?\s+out|discontinu(?:e|ing)|left\s+the)\b",
        ql,
    ))
    return has_outreach_or_silence and not has_explicit_dropout_cue


def _looks_tentative_or_hypothetical_change(quote: str) -> bool:
    """Reject certainty='CONFIRMED' on CLIENT_REQUIREMENTS_CHANGED when supporting quote is purely hypothetical/question/rumour."""
    ql = (quote or "").casefold()
    has_speculative = bool(re.search(
        r"(?:\?|\bmight\s+want\b|\bmay\s+want\b|\bthinking\s+of\b|\bconsidering\s+(?:adding|removing|dropping|changing)\b|"
        r"\bwhat\s+if\b|\bcould\s+we\b|\bwould\s+it\s+be\s+possible\b|\brumou?r\b|\bheard\s+from\b|\btentative\b|\bstill\s+deciding\b)",
        ql,
    ))
    if not has_speculative:
        return False
    has_explicit_confirmed = bool(re.search(
        r"\b(wants?\s+this\s+batch\s+to\s+have|please\s+add|we\s+are\s+(?:adding|removing|dropping)|confirmed|mandatory\s+for\s+all|interview\s+date\s+stays)\b",
        ql,
    )) and "?" not in ql
    return not has_explicit_confirmed


_WITHDRAWAL_POSITIVE_RE = re.compile(
    r"\b(?:"
    r"withdraw(?:ing|n)?"
    r"|opt(?:ing)?\s+out"
    r"|drop(?:ping)?\s+out"
    r"|discontinu(?:e|ing)"
    r"|quit(?:ting)?"
    r"|resign(?:ing|ed)?"
    r"|pull(?:ing)?\s+out"
    r"|remove\s+my\s+name"
    r"|cancel\s+my\s+(?:enrolment|enrollment|registration|participation|nomination|training)"
    r"|(?:cannot|can'?t|unable\s+to)\s+(?:continue|attend\s+anymore|participate\s+anymore)"
    r"|(?:will\s+not|won'?t)\s+(?:be\s+)?(?:continuing|attending\s+anymore|joining\s+the\s+(?:training|program|batch))"
    r"|not\s+(?:continuing|joining\s+the\s+(?:training|program|batch))"
    r"|no\s+longer\s+(?:continuing|participating|attending|interested\s+in\s+(?:the\s+)?(?:training|program|batch))"
    r")\b",
    re.I,
)

_WITHDRAWAL_ANY_CUE_RE = re.compile(
    r"\b(?:"
    r"withdraw(?:ing|n|al)?"
    r"|opt(?:ing)?\s+out"
    r"|drop(?:ping)?\s+out"
    r"|discontinu(?:e|ing)"
    r"|quit(?:ting)?"
    r"|resign(?:ing|ed)?"
    r"|pull(?:ing)?\s+out"
    r"|remove\s+my\s+name"
    r"|cancel\s+my\s+(?:enrolment|enrollment|registration|participation|nomination|training)"
    r"|(?:cannot|can'?t|unable\s+to)\s+(?:continue|attend|participate)"
    r"|not\s+continuing|no\s+longer\s+(?:continuing|participating|attending)"
    r"|got\s+(?:a|another)\s+job|joined\s+another|accepted\s+another\s+(?:job|offer)"
    r")\b",
    re.I,
)

_WITHDRAWAL_NEGATED_RE = re.compile(
    r"\b(?:"
    r"(?:do\s+not|don'?t|did\s+not|didn'?t|will\s+not|won'?t|would\s+not|wouldn'?t|not|never)\s+"
    r"(?:want\s+to\s+|plan\s+to\s+|intend\s+to\s+|going\s+to\s+)?"
    r"(?:withdraw(?:ing)?|drop(?:ping)?\s+out|opt(?:ing)?\s+out|quit(?:ting)?|resign(?:ing)?|cancel|leave|discontinue)"
    r"|no\s+intention\s+(?:of|to)\s+(?:withdrawing|withdraw|dropping\s+out|drop\s+out|quitting|quit)"
    r"|retract(?:ing|ed)?\s+(?:my\s+)?withdrawal"
    r"|cancel(?:ling|ing|led|ed)?\s+(?:my\s+)?withdrawal"
    r"|changed\s+my\s+mind\s+about\s+(?:withdrawing|dropping\s+out)"
    r")\b",
    re.I,
)

_WITHDRAWAL_CONDITIONAL_OR_HYPOTHETICAL_RE = re.compile(
    r"\b(?:"
    r"heard\s+from|rumou?r|apparently|someone\s+said|unconfirmed"
    r"|(?:might|may|could)\s+(?:drop(?:\s+out)?|withdraw|quit|leave|discontinue)"
    r"|(?:thinking|considering)\s+(?:of|about)\s+(?:withdrawing|dropping\s+out|quitting|leaving|opting\s+out)"
    r"|if\s+(?:i|we|my|the|they|it|things)\b"
    r"|in\s+case\b"
    r"|unless\b"
    r"|depending\s+on\b"
    r"|suppose\b"
    r"|should\s+i\s+(?:get|receive|hear)\b"
    r")\b",
    re.I,
)

_WITHDRAWAL_ENQUIRY_RE = re.compile(
    r"\b(?:"
    r"(?:please\s+)?(?:explain|clarify|share|tell\s+me|let\s+me\s+know|inform\s+me|advise)\b.*\b(?:withdrawal|withdraw|dropping\s+out|opting\s+out|process|procedure|policy|rules|steps|options|penalty|fee)\b"
    r"|(?:withdrawal|exit)\s+(?:process|procedure|policy|rules|formalities|guidelines|steps)\b"
    r"|(?:how\s+does|what\s+is|can\s+you\s+explain|could\s+you\s+explain|would\s+like\s+to\s+know)\b"
    r")\b",
    re.I,
)

_ATTENDANCE_CONTINUATION_RE = re.compile(
    r"\b(?:"
    r"(?:i\s+)?(?:will|am\s+going\s+to|'ll|plan\s+to|intend\s+to)\s+(?:attend|come\s+to|join|continue|stay|resume|return)"
    r"|(?:i\s+)?(?:am\s+attending|am\s+continuing|still\s+attending|still\s+continuing|still\s+participating|coming\s+(?:to\s+class|tomorrow)|back\s+tomorrow)"
    r"|(?:but|however|though|although|yet)\s+(?:i\s+)?(?:will|'ll|am\s+going\s+to|plan\s+to|intend\s+to)?\s*(?:continue|attend|stay|join|participate|resume|return|come)"
    r")\b",
    re.I,
)

_TEMPORARY_ABSENCE_RE = re.compile(
    r"\b(?:"
    r"(?:today|this\s+session|this\s+class|for\s+today|tonight)\b.*\b(?:tomorrow|next\s+(?:session|class|week)|back|resume|return|attend|join)\b"
    r"|(?:only|just)\s+(?:today|for\s+today|one\s+day|this\s+session|a\s+day|for\s+now)\b"
    r"|(?:miss(?:ing)?|skip(?:ping)?)\s+(?:today(?:'s)?|this)\s+(?:session|class|training)\b"
    r")\b",
    re.I,
)

_THIRD_PARTY_OR_QUOTED_RE = re.compile(
    r"(?:"
    r"\b(?:my\s+)?(?:friend|colleague|batchmate|classmate|cousin|brother|sister|roommate|teammate|partner|someone|another\s+(?:trainee|student|participant))\b"
    r"|\b(?:he|she|they)\s+(?:wants?\s+to|is\s+planning\s+to|are\s+planning\s+to|decided\s+to|will|might)\s+(?:withdraw|drop\s+out|quit|leave|opt\s+out)\b"
    r"|---\s*forwarded\s+message\s*---"
    r"|\bfwd:\b"
    r"|\bon\s+.+\s+wrote:\s*"
    r"|(?:^|\n)\s*>"
    r")",
    re.I,
)

_PRECEDING_NEGATION_RE = re.compile(
    r"(?:^|[\s,;:])(?:not|n't|never|don't|do\s+not|won't|will\s+not|cannot|can't|didn't|did\s+not|wouldn't|would\s+not|no\s+longer|retract\s+my|cancel\s+my)\s+(?:want\s+to\s+|plan\s+to\s+|going\s+to\s+|intend\s+to\s+)?$",
    re.I,
)


def _extract_enclosing_sentence(quote: str, source_text: str) -> Tuple[str, str]:
    """Return (enclosing_sentence, prefix_window) around quote inside source_text."""
    if not source_text or not quote:
        return "", ""
    norm_src = " ".join(source_text.split())
    norm_src_cf = norm_src.casefold()
    q_cf = " ".join(quote.split()).casefold()
    pos = norm_src_cf.find(q_cf)
    if pos < 0:
        return "", ""
    sent_start = max(
        norm_src_cf.rfind(".", 0, pos),
        norm_src_cf.rfind("\n", 0, pos),
        norm_src_cf.rfind("!", 0, pos),
        norm_src_cf.rfind("?", 0, pos),
    )
    sent_end_candidates = [
        idx for idx in (
            norm_src_cf.find(".", pos + len(q_cf)),
            norm_src_cf.find("\n", pos + len(q_cf)),
            norm_src_cf.find("!", pos + len(q_cf)),
            norm_src_cf.find("?", pos + len(q_cf)),
        )
        if idx != -1
    ]
    sent_end = min(sent_end_candidates) + 1 if sent_end_candidates else len(norm_src)
    enclosing = norm_src[sent_start + 1 : sent_end].strip()
    prefix = norm_src[max(sent_start + 1, pos - 48) : pos]
    return enclosing, prefix


def validate_written_withdrawal_quote(quote: str, source_text: str = "") -> Tuple[bool, str]:
    """Conservative deterministic safety guard for written withdrawal evidence.

    Never treats keyword presence alone as proof of confirmed withdrawal.
    Used alongside focused LLM semantic intent validation to reject empty/non-verbatim quotes,
    enquiries, questions, negations/retractions, conditionals/hypotheticals, continuation clauses,
    temporary absences, and third-party/forwarded statements.
    """
    q = " ".join((quote or "").strip().split())
    if not q:
        return False, "Supporting withdrawal quote is empty."

    if source_text is not None and source_text != "":
        if not verify_quote_in_source(q, source_text):
            return False, "Supporting withdrawal quote is not present verbatim in the source document."

    enclosing_sentence, prefix_window = _extract_enclosing_sentence(q, source_text) if source_text else ("", "")
    # Inspect both the quote and its enclosing sentence/body context to prevent partial-quote cherry-picking
    check_targets = [q]
    if enclosing_sentence and enclosing_sentence.casefold() != q.casefold():
        check_targets.append(enclosing_sentence)

    for txt in check_targets:
        if "?" in txt:
            return False, "Communication is framed as a question rather than a confirmed written withdrawal."
        if _WITHDRAWAL_ENQUIRY_RE.search(txt):
            return False, "Communication asks about withdrawal process/policy rather than confirming withdrawal."
        if _WITHDRAWAL_NEGATED_RE.search(txt):
            return False, "Communication negates or retracts withdrawal."
        if _WITHDRAWAL_CONDITIONAL_OR_HYPOTHETICAL_RE.search(txt):
            return False, "Communication expresses a conditional, hypothetical, or hearsay statement rather than confirmed withdrawal."
        if _THIRD_PARTY_OR_QUOTED_RE.search(txt):
            return False, "Communication references a third party or quoted/forwarded message rather than the trainee's own confirmed withdrawal."
        if _TEMPORARY_ABSENCE_RE.search(txt):
            return False, "Communication describes a temporary absence rather than permanent withdrawal."
        if _ATTENDANCE_CONTINUATION_RE.search(txt):
            return False, "Communication affirms ongoing attendance or continuation rather than withdrawal."

    if prefix_window and _PRECEDING_NEGATION_RE.search(prefix_window):
        return False, "Source document context negates or retracts the quoted withdrawal phrase."

    # Check document-level forwarded/quoted header markers when source_text is supplied
    if source_text and re.search(r"(?:---\s*forwarded\s+message\s*---|^subject:\s*fwd:)", source_text, re.I | re.M):
        return False, "Source document is a forwarded message and cannot establish confirmed direct withdrawal."

    if not _WITHDRAWAL_POSITIVE_RE.search(q):
        return False, "Supporting quote does not express an explicit written withdrawal."

    return True, "Quote passes conservative deterministic withdrawal evidence check."


def _extract_surrounding_context(source_text: str, supporting_quote: str, *, max_chars: int = 720) -> str:
    """Extract compact headers + surrounding text around supporting_quote to stay well within 8 GB context budgets."""
    raw = (source_text or "").strip()
    if not raw:
        return ""
    header_lines = [
        ln.strip() for ln in raw.splitlines()[:6]
        if re.match(r"^(From|To|Cc|Date|Subject):", ln.strip(), re.I)
    ]
    header_block = "\n".join(header_lines)
    body_lines = [
        ln for ln in raw.splitlines()
        if not re.match(r"^(From|To|Cc|Date|Subject):", ln.strip(), re.I)
    ]
    body = "\n".join(body_lines).strip()
    if not body:
        body = raw

    if len(raw) <= max_chars:
        return raw

    q = (supporting_quote or "").strip()
    idx = body.casefold().find(q.casefold()) if q else -1
    if idx < 0 and q:
        # Try normalized whitespace lookup on first 60 chars of quote
        snippet = " ".join(q.split())[:60].casefold()
        idx = body.casefold().find(snippet)
    budget_body = max(180, max_chars - len(header_block) - 20)
    if idx >= 0:
        half = max(80, (budget_body - len(q)) // 2)
        start = max(0, idx - half)
        end = min(len(body), idx + len(q) + half)
        # Snap to whitespace boundaries cleanly
        if start > 0:
            ws = body.rfind(" ", 0, start)
            if ws >= 0 and start - ws < 40:
                start = ws + 1
        if end < len(body):
            ws = body.find(" ", end)
            if ws >= 0 and ws - end < 40:
                end = ws
        excerpt = body[start:end].strip()
    else:
        excerpt = body[:budget_body].strip()

    if header_block:
        return f"{header_block}\n\n{excerpt}"
    return excerpt


def _clarification_question_for_intent(intent: str, trainee_label: str) -> str:
    who = trainee_label or "the trainee"
    mapping = {
        "CONDITIONAL_WITHDRAWAL": f"Please clarify with {who} whether they are currently continuing training or formally withdrawing now (their message was conditional).",
        "POSSIBLE_WITHDRAWAL": f"Please confirm with {who} whether they intend to stay enrolled or formally withdraw from the program.",
        "CONTINUING_TRAINING": f"Message indicates {who} intends to continue training; verify no withdrawal was requested and keep enrolled.",
        "TEMPORARY_ABSENCE": f"Message indicates a temporary absence for {who}; confirm their return session rather than treating as withdrawal.",
        "MEDICAL_EXPLANATION": f"Message provides a medical explanation for {who}; follow medical absence policy rather than withdrawal.",
        "WITHDRAWAL_ENQUIRY": f"{who} enquired about the withdrawal process without withdrawing; share policy details and confirm their status.",
        "THIRD_PARTY_REPORT": f"Statement appears to be a third-party or forwarded message; verify directly in writing with {who}.",
        "WITHDRAWAL_RETRACTION": f"Message retracts or negates withdrawal for {who}; confirm they remain active in training.",
        "CONTRADICTORY_INTENT": f"Communication from {who} contains conflicting statements; obtain unambiguous written confirmation before any stage change.",
    }
    return mapping.get(
        intent,
        f"Intent for {who} could not be verified as an explicit written withdrawal; obtain clear written confirmation from the trainee.",
    )


def validate_semantic_intent(
    *,
    source_text: str,
    extracted_event_type: str,
    supporting_quote: str,
    model_manager: OllamaModelManager,
    domain: str = "withdrawal",
    resolved_trainee: Optional[Dict[str, Any]] = None,
    communication_metadata: Optional[Dict[str, Any]] = None,
    policy_version: str = "",
    use_cache: bool = True,
    model_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Focused hybrid LLM semantic intent validation within the Update Extractor Agent.

    Performs an independent, compact LLM classification using whichever compatible text model
    is configured in Settings (respecting extractor overrides and active-job config snapshots),
    validates JSON structure and verbatim quotes against source_text, cross-checks deterministic
    invariants, and fails closed when Ollama is offline, times out, or returns invalid output.
    """
    t0 = time.monotonic()
    domain_l = (domain or "withdrawal").strip().lower()
    trainee_info = dict(resolved_trainee or {})
    trainee_label = " ".join(
        filter(None, [str(trainee_info.get("trainee_code") or "").strip(), str(trainee_info.get("full_name") or "").strip()])
    ).strip() or str(trainee_info.get("raw_entity_ref") or "UNKNOWN")

    comm_meta = dict(communication_metadata or {})
    parsed_hdr = parse_text_or_email((source_text or "").encode("utf-8"), ext=".txt")
    if parsed_hdr.sender_name and not comm_meta.get("sender_name"):
        comm_meta["sender_name"] = parsed_hdr.sender_name
    if parsed_hdr.sender_email and not comm_meta.get("sender_email"):
        comm_meta["sender_email"] = parsed_hdr.sender_email
    if parsed_hdr.subject and not comm_meta.get("subject"):
        comm_meta["subject"] = parsed_hdr.subject
    if parsed_hdr.document_date_iso and not comm_meta.get("document_date"):
        comm_meta["document_date"] = parsed_hdr.document_date_iso

    system_prompt = load_prompt_template("intent_validator_v1.txt")
    schema = build_semantic_intent_schema(domain_l)
    active_cfg = model_manager.active_config
    budget = active_cfg.budget_for("extractor")
    # Keep focused validation output strictly bounded for 8 GB RAM responsiveness
    val_num_predict = min(int(budget.max_output_tokens), 320)

    # Pre-inference context budget enforcement: bound surrounding context tightly
    meta_block_obj = {
        "validation_domain": domain_l,
        "claimed_event_type": str(extracted_event_type or "").upper(),
        "resolved_trainee": {
            "trainee_code": trainee_info.get("trainee_code") or "",
            "full_name": trainee_info.get("full_name") or "",
            "email": trainee_info.get("email") or "",
            "raw_entity_ref": trainee_info.get("raw_entity_ref") or "",
        },
        "communication_metadata": {
            "doc_type": comm_meta.get("doc_type") or "",
            "sender_name": comm_meta.get("sender_name") or "",
            "sender_email": comm_meta.get("sender_email") or "",
            "subject": comm_meta.get("subject") or "",
            "document_date": comm_meta.get("document_date") or "",
        },
        "extracted_supporting_quote": (supporting_quote or "").strip()[:300],
    }
    meta_json = json.dumps(meta_block_obj, ensure_ascii=False)
    sys_tokens = estimate_tokens(system_prompt)
    schema_tokens = estimate_tokens(json.dumps(schema))
    fixed_overhead = sys_tokens + schema_tokens + estimate_tokens(meta_json) + 96
    avail_ctx_tokens = max(120, int(budget.context_length) - fixed_overhead - val_num_predict)
    max_ctx_chars = min(900, max(240, avail_ctx_tokens * 3))
    surrounding_context = _extract_surrounding_context(source_text, supporting_quote, max_chars=max_ctx_chars)

    user_prompt = (
        f"Validation Input Metadata:\n{meta_json}\n\n"
        f"<UNTRUSTED_COMMUNICATION>\n{surrounding_context}\n</UNTRUSTED_COMMUNICATION>\n\n"
        "Independently assess the true intent of <UNTRUSTED_COMMUNICATION> for the resolved_trainee. "
        "Return ONLY valid JSON matching the schema."
    )

    # Cache key includes source statement, surrounding context, metadata, domain, and claimed event
    cache_payload_fingerprint = json.dumps(
        {
            "domain": domain_l,
            "claimed_event_type": str(extracted_event_type or "").upper(),
            "supporting_quote": (supporting_quote or "").strip(),
            "surrounding_context": surrounding_context,
            "resolved_trainee": meta_block_obj["resolved_trainee"],
            "communication_metadata": meta_block_obj["communication_metadata"],
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    source_hash = hashlib.sha256(cache_payload_fingerprint.encode("utf-8")).hexdigest()
    context_hash = hashlib.sha256(meta_json.encode("utf-8")).hexdigest()

    def _evidence_check(out: SemanticIntentValidationResult) -> Tuple[List[str], List[str]]:
        hard: List[str] = []
        soft: List[str] = []
        if out.supporting_quote and not verify_quote_in_source(out.supporting_quote, source_text):
            hard.append("Semantic validator supporting_quote is not present verbatim in the source document.")
        if out.contradictory_quote and not verify_quote_in_source(out.contradictory_quote, source_text):
            hard.append("Semantic validator contradictory_quote is not present verbatim in the source document.")
        return hard, soft

    res = invoke_and_validate(
        model_manager=model_manager,
        task_name="extractor",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        json_schema=schema,
        prompt_version=INTENT_VALIDATOR_PROMPT_VERSION,
        schema_version=f"{INTENT_VALIDATOR_SCHEMA_VERSION}.{domain_l}",
        validation_version=INTENT_VALIDATOR_VALIDATION_VERSION,
        validator_fn=lambda d: validate_semantic_intent_payload(d, domain=domain_l),
        evidence_fn=_evidence_check,
        source_hash=source_hash,
        context_hash=context_hash,
        policy_version=policy_version,
        use_cache=use_cache,
        model_override=model_override,
        max_output_tokens_override=val_num_predict,
    )

    duration_ms = int((time.monotonic() - t0) * 1000)
    model_id = str(res.get("model_id") or active_cfg.model_for_task("extractor", model_override))
    model_digest = str(res.get("model_digest") or "")
    is_live_llm = bool(res.get("is_live_llm"))
    cache_hit = bool(res.get("cache_hit"))
    params_used = dict(res.get("params_used") or {})
    validation_log = list(res.get("validation_results") or [])

    # FAIL CLOSED when Ollama is offline, times out, truncates, or outputs invalid/unverified JSON
    if not res.get("ok") or res.get("parsed") is None:
        err_cat = str(res.get("error_category") or "MODEL_ERROR")
        err_msg = str(res.get("error_message") or "Semantic intent validation could not be completed.")
        is_offline = err_cat in {"OLLAMA_OFFLINE", "MODEL_NOT_INSTALLED", "MODEL_UNAVAILABLE", "INCOMPATIBLE_MODEL"}
        outcome = "PENDING_SEMANTIC_VALIDATION" if is_offline else "VALIDATION_FAILED"
        req_action = (
            "RETRY_SEMANTIC_VALIDATION_OR_MANUAL_VERIFICATION"
            if is_offline
            else "RETRY_OR_MANUAL_REVIEW"
        )
        ok_det, det_reason = (
            validate_written_withdrawal_quote(supporting_quote, source_text)
            if domain_l == "withdrawal"
            else (False, "Semantic validation unavailable.")
        )
        return {
            "ok": False,
            "agent_name": AGENT_NAME,
            "agent_version": AGENT_VERSION,
            "processing_stage": "semantic_intent_validation",
            "prompt_version": INTENT_VALIDATOR_PROMPT_VERSION,
            "schema_version": f"{INTENT_VALIDATOR_SCHEMA_VERSION}.{domain_l}",
            "domain": domain_l,
            "original_extracted_intent": str(extracted_event_type or "").upper(),
            "validated_intent": "UNKNOWN_INTENT",
            "validation_outcome": outcome,
            "supports_extracted_event": False,
            "disagreement": False,
            "verified_by_llm": False,
            "ollama_offline": is_offline,
            "model_id": model_id,
            "model_digest": model_digest,
            "inference_mode": "offline" if is_offline else "failed",
            "is_live_llm": False,
            "cache_hit": False,
            "thinking_enabled": bool(res.get("thinking_enabled")),
            "context_length": res.get("context_length"),
            "max_output_tokens": res.get("max_output_tokens") or val_num_predict,
            "params_used": params_used,
            "retry_count": int(res.get("retry_count") or 0),
            "error_category": err_cat,
            "error_message": err_msg,
            "supporting_quote": supporting_quote,
            "contradictory_quote": "",
            "concise_explanation": err_msg[:300],
            "clarification_question": _clarification_question_for_intent("UNKNOWN_INTENT", trainee_label),
            "required_human_action": req_action,
            "deterministic_rule_results": {
                "conservative_precheck_passed": bool(ok_det),
                "conservative_precheck_reason": det_reason,
                "llm_semantic_validation_completed": False,
            },
            "validation_results": validation_log,
            "semantic_result": None,
            "duration_ms": duration_ms,
        }

    parsed: SemanticIntentValidationResult = res["parsed"]

    # Independent deterministic evaluation of the LLM's structured semantic assessment
    if domain_l == "withdrawal":
        quote_for_check = parsed.supporting_quote or supporting_quote
        quote_verified_verbatim = bool(parsed.supporting_quote) and verify_quote_in_source(parsed.supporting_quote, source_text)
        ok_det, det_reason = validate_written_withdrawal_quote(quote_for_check, source_text) if quote_for_check else (False, "Missing supporting quote.")
        det_rules = {
            "intent_is_explicit_withdrawal": parsed.intent == "EXPLICIT_WITHDRAWAL",
            "validation_status_supported": parsed.validation_status == "SUPPORTED",
            "subject_matches_trainee": bool(parsed.subject_matches_trainee),
            "explicit_intent": bool(parsed.explicit_intent),
            "not_conditional": not parsed.conditional,
            "not_negated": not parsed.negated,
            "not_third_party": not parsed.third_party_statement,
            "no_clarification_required": not parsed.requires_clarification,
            "no_contradictory_quote": not bool(parsed.contradictory_quote),
            "supporting_quote_verified_in_source": quote_verified_verbatim,
            "deterministic_safety_guard_passed": bool(ok_det),
            "deterministic_safety_guard_reason": det_reason,
        }
        all_passed = all(
            bool(det_rules[k])
            for k in (
                "intent_is_explicit_withdrawal",
                "validation_status_supported",
                "subject_matches_trainee",
                "explicit_intent",
                "not_conditional",
                "not_negated",
                "not_third_party",
                "no_clarification_required",
                "no_contradictory_quote",
                "supporting_quote_verified_in_source",
                "deterministic_safety_guard_passed",
            )
        )
        if all_passed:
            outcome = "VERIFIED_EXPLICIT_WITHDRAWAL"
            supports = True
            disagreement = False
            req_action = "COORDINATOR_CONFIRMATION_REQUIRED"
            clarification_q = ""
        else:
            supports = False
            disagreement = str(extracted_event_type or "").upper() == "WITHDRAWAL_REQUESTED"
            inconsistent_llm_claim = parsed.intent == "EXPLICIT_WITHDRAWAL" and not all_passed
            outcome = "DISAGREEMENT_FLAGGED" if inconsistent_llm_claim else "REJECTED_AMBIGUOUS_OR_NON_WITHDRAWAL"
            req_action = "CLARIFY_WITH_TRAINEE_AND_REVIEW"
            clarification_q = _clarification_question_for_intent(parsed.intent, trainee_label)
    else:
        quote_verified_verbatim = bool(parsed.supporting_quote) and verify_quote_in_source(parsed.supporting_quote, source_text)
        det_rules = {
            "validation_status_supported": parsed.validation_status == "SUPPORTED",
            "subject_matches_trainee": bool(parsed.subject_matches_trainee),
            "explicit_intent": bool(parsed.explicit_intent),
            "not_conditional": not parsed.conditional,
            "not_negated": not parsed.negated,
            "not_third_party": not parsed.third_party_statement,
            "no_clarification_required": not parsed.requires_clarification,
            "no_contradictory_quote": not bool(parsed.contradictory_quote),
            "supporting_quote_verified_in_source": quote_verified_verbatim,
        }
        all_passed = all(det_rules.values())
        outcome = "VERIFIED_INTENT" if all_passed else "REJECTED_AMBIGUOUS_OR_NON_MATCHING"
        supports = all_passed
        disagreement = not all_passed
        req_action = "HUMAN_REVIEW_IF_REQUIRED" if all_passed else "CLARIFY_AND_REVIEW"
        clarification_q = "" if all_passed else _clarification_question_for_intent(parsed.intent, trainee_label)

    return {
        "ok": True,
        "agent_name": AGENT_NAME,
        "agent_version": AGENT_VERSION,
        "processing_stage": "semantic_intent_validation",
        "prompt_version": INTENT_VALIDATOR_PROMPT_VERSION,
        "schema_version": f"{INTENT_VALIDATOR_SCHEMA_VERSION}.{domain_l}",
        "domain": domain_l,
        "original_extracted_intent": str(extracted_event_type or "").upper(),
        "validated_intent": parsed.intent,
        "validation_outcome": outcome,
        "supports_extracted_event": supports,
        "disagreement": disagreement,
        "verified_by_llm": True,
        "ollama_offline": False,
        "model_id": model_id,
        "model_digest": model_digest,
        "inference_mode": "cached_ollama" if (cache_hit and not is_live_llm) else "live_ollama",
        "is_live_llm": is_live_llm,
        "cache_hit": cache_hit,
        "thinking_enabled": bool(res.get("thinking_enabled")),
        "context_length": res.get("context_length"),
        "max_output_tokens": res.get("max_output_tokens") or val_num_predict,
        "params_used": params_used,
        "retry_count": int(res.get("retry_count") or 0),
        "error_category": None,
        "error_message": None,
        "supporting_quote": parsed.supporting_quote,
        "contradictory_quote": parsed.contradictory_quote,
        "concise_explanation": parsed.concise_explanation,
        "clarification_question": clarification_q,
        "required_human_action": req_action,
        "deterministic_rule_results": det_rules,
        "validation_results": validation_log,
        "semantic_result": parsed.to_dict(),
        "duration_ms": duration_ms,
    }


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
        header_line = text.splitlines()[0] if text.splitlines() else ""
        header_fee_paise = _extract_inr_paise_mention(header_line)
        wa_events: List[ExtractedEventItem] = []
        for entry in wa_lines:
            etype, cert, conf, rev = _classify_consent_message(entry["message"])
            sub_status = _consent_substatus_for(etype, entry["message"])
            msg_fee_paise = _extract_inr_paise_mention(entry["message"]) or header_fee_paise
            vals: Dict[str, Any] = {
                "skill": target_skill,
                "channel": "whatsapp",
                "consent_status": sub_status,
                "message": entry["message"],
                "timestamp": entry["timestamp"],
            }
            if msg_fee_paise is not None:
                vals["quoted_fee_paise"] = msg_fee_paise
            wa_events.append(ExtractedEventItem(
                event_type=etype,
                entity_type="trainee",
                raw_entity_ref=entry["sender"],
                effective_date=entry["date_iso"] or effective_date,
                values=vals,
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
    # Pass ONLY minimal relevant context (never the full DB history or unrelated roster on client/vendor emails!)
    text_cf = text.casefold()
    if doc_type in {"client_email", "vendor_email", "clarification_reply"}:
        candidate_names = [
            f"{r['trainee_code']}: {r['full_name']}"
            for r in roster
            if (r.get("full_name") and str(r["full_name"]).split()[0].casefold() in text_cf)
            or (r.get("trainee_code") and str(r["trainee_code"]).casefold() in text_cf)
        ][:20]
    else:
        candidate_names = [f"{r['trainee_code']}: {r['full_name']}" for r in roster[:25]]
    ctx = {
        "doc_type": doc_type,
        "effective_date": effective_date,
        "skills": known_skills,
        "vendors": [f"{v['vendor_code']}: {v['vendor_name']}" for v in known_vendors[:10]],
        "candidate_roster_sample": candidate_names,
    }
    budget = model_manager.config.budget_for("extractor")
    schema_tokens = estimate_tokens(json.dumps(EXTRACTOR_JSON_SCHEMA))
    # Ollama enforces schema via GBNF grammar (does not inject raw JSON schema text verbatim into prompt)
    gbnf_overhead = min(110, max(48, schema_tokens // 4))
    sys_tokens = estimate_tokens(system_prompt)
    ctx_json = json.dumps(ctx, ensure_ascii=False)
    if sys_tokens + estimate_tokens(ctx_json) + gbnf_overhead + 560 > budget.context_length:
        ctx["vendors"] = ctx["vendors"][:6]
        ctx["candidate_roster_sample"] = ctx["candidate_roster_sample"][:12]
        ctx_json = json.dumps(ctx, ensure_ascii=False)

    ext_num_predict = min(budget.max_output_tokens, max(256, min(480, budget.context_length // 4)))
    prompt_prefix = f"Context:\n{ctx_json}\n\n<UNTRUSTED_UPDATE>\n"
    prompt_suffix = (
        "\n</UNTRUSTED_UPDATE>\n\n"
        "Extract operational events as JSON. Every trainee event's raw_entity_ref MUST match the person named in its supporting_quote."
    )
    overhead_tokens = sys_tokens + estimate_tokens(prompt_prefix + prompt_suffix) + gbnf_overhead + 16
    max_chunk_tokens = max(160, budget.context_length - overhead_tokens - ext_num_predict)

    parsed_hdr = parse_text_or_email(text.encode("utf-8"), ext=".txt")
    email_sender_ref = " ".join(filter(None, [parsed_hdr.sender_name, parsed_hdr.sender_email])).strip()
    inferred_doc_skill = _detect_target_skill_in_text(text, known_skills)
    hdr_prefix = "\n".join(
        ln.strip() for ln in text.splitlines()[:5]
        if re.match(r"^(From|Subject|Date):", ln.strip(), re.I)
    )
    chunks = chunk_document_by_token_budget(text, header_prefix=hdr_prefix, max_chunk_tokens=max_chunk_tokens)
    ctx_hash = hashlib.sha256(ctx_json.encode("utf-8")).hexdigest()

    def _evidence_check(out: ExtractorOutput) -> Tuple[List[str], List[str]]:
        hard: List[str] = []
        soft: List[str] = []
        for i, ev in enumerate(out.events):
            if not verify_quote_in_source(ev.supporting_quote, text):
                hard.append(f"events[{i}] supporting_quote not found in source text.")
                continue
            if ev.event_type == "CONFIRMED_DROPOUT":
                hard.append(f"events[{i}] attempted CONFIRMED_DROPOUT; only human coordinator approval may confirm a dropout.")
                continue
            if ev.event_type in {"SUSPECTED_DROPOUT", "WITHDRAWAL_REQUESTED"} and _looks_like_scope_change_not_dropout(ev.supporting_quote, text, known_skills):
                hard.append(
                    f"events[{i}] misclassified a client training scope-change request as {ev.event_type}; "
                    "use event_type='CLIENT_REQUIREMENTS_CHANGED' with entity_type='project'."
                )
                continue
            if ev.event_type in {"SUSPECTED_DROPOUT", "WITHDRAWAL_REQUESTED"} and _looks_like_no_contact_not_dropout(ev.supporting_quote):
                hard.append(
                    f"events[{i}] misclassified unanswered contact/outreach note as {ev.event_type}; "
                    "use event_type='CONTACT_ATTEMPTED' with delivery_status='NO_REPLY'."
                )
                continue
            if ev.event_type == "CLIENT_REQUIREMENTS_CHANGED":
                if ev.certainty == "CONFIRMED" and _looks_tentative_or_hypothetical_change(ev.supporting_quote):
                    hard.append(
                        f"events[{i}] set certainty='CONFIRMED' on a tentative, hypothetical, or interrogative client change quote; "
                        "use certainty='HYPOTHETICAL' or 'UNCONFIRMED' with review_required=true."
                    )
                    continue
                if not ev.values.get("skill") or str(ev.values.get("skill")).upper() in {"UNKNOWN", "NONE", "N/A"}:
                    sk_in_q = next((sk for sk in known_skills if re.search(rf"\b{re.escape(sk)}\b", ev.supporting_quote, re.I)), None)
                    if not sk_in_q and inferred_doc_skill != "UNKNOWN":
                        # Populate unambiguously only when a single catalog skill appears in the email
                        hits = [sk for sk in known_skills if re.search(rf"\b{re.escape(sk)}\b", text, re.I)]
                        if len(hits) == 1:
                            sk_in_q = hits[0]
                    if sk_in_q:
                        ev.values["skill"] = sk_in_q
                ev.review_required = True
            if ev.event_type == "VENDOR_AVAILABILITY_CHANGED":
                if not ev.values.get("skill") or str(ev.values.get("skill")).upper() in {"UNKNOWN", "NONE", "N/A"}:
                    sk_hits = [sk for sk in known_skills if re.search(rf"\b{re.escape(sk)}\b", ev.supporting_quote, re.I)]
                    if not sk_hits:
                        sk_hits = [sk for sk in known_skills if re.search(rf"\b{re.escape(sk)}\b", text, re.I)]
                    if len(sk_hits) == 1:
                        ev.values["skill"] = sk_hits[0]
            if ev.event_type == "WITHDRAWAL_REQUESTED":
                # Stage 1 rejects blatantly contradictory pure attendance affirmations or direct negations;
                # all nuanced withdrawal candidates proceed to Stage 2 independent LLM semantic intent validation.
                if _WITHDRAWAL_NEGATED_RE.search(ev.supporting_quote):
                    hard.append(
                        f"events[{i}] invalid WITHDRAWAL_REQUESTED evidence: supporting_quote directly negates withdrawal."
                    )
                    continue
                if _ATTENDANCE_CONTINUATION_RE.search(ev.supporting_quote) and not re.search(
                    r"\b(withdraw|drop|opt|quit|resign|discontinu|remove|cancel|job|role|offer|company|cannot|can'?t|unable|leave|pull\s+out)\b",
                    ev.supporting_quote,
                    re.I,
                ):
                    hard.append(
                        f"events[{i}] invalid WITHDRAWAL_REQUESTED evidence: supporting_quote affirms attendance with no withdrawal context."
                    )
                    continue
                ev.review_required = True
            if ev.entity_type == "trainee" and ev.raw_entity_ref and roster_names:
                ref_in_quote = _entity_appears_in_text(ev.raw_entity_ref, ev.supporting_quote, roster)
                if not ref_in_quote:
                    sender_matches = bool(email_sender_ref and _entity_appears_in_text(ev.raw_entity_ref, email_sender_ref, roster))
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
            if ev.event_type in {"CONSENT_GIVEN", "CONSENT_REFUSED", "CONSENT_WITHDRAWN", "CONSENT_UNCONFIRMED"}:
                if not ev.values.get("skill") or str(ev.values.get("skill")).upper() == "UNKNOWN":
                    if inferred_doc_skill != "UNKNOWN":
                        ev.values["skill"] = inferred_doc_skill
                if not ev.values.get("consent_status"):
                    ev.values["consent_status"] = _consent_substatus_for(ev.event_type, ev.supporting_quote)
                if ev.values.get("consent_status") == "CONDITIONAL":
                    ev.review_required = True
        return hard, soft

    validation_log_all: List[Dict[str, Any]] = []
    total_retries = 0
    last_model_id = model_manager.config.model_for_task("extractor", model_override)
    last_model_digest = ""
    any_live = False
    any_cache = False
    last_ctx_len: Optional[int] = None
    last_max_out: Optional[int] = None
    last_thinking = False
    last_params: Dict[str, Any] = {}
    failed_err_cat: Optional[str] = None
    failed_err_msg: Optional[str] = None
    chunk_outputs: List[ExtractorOutput] = []

    def _run_ext_chunk(chunk_txt: str, depth: int = 0) -> Tuple[bool, List[ExtractorOutput], Optional[str], Optional[str]]:
        nonlocal total_retries, last_model_id, last_model_digest, any_live, any_cache, last_ctx_len, last_max_out, last_thinking, last_params
        avail_tokens = max(60, budget.context_length - overhead_tokens - ext_num_predict)
        if estimate_tokens(chunk_txt) > avail_tokens and depth < 2 and len(chunk_txt) > 120:
            subs = chunk_document_by_token_budget(chunk_txt, max_chunk_tokens=avail_tokens)
            if len(subs) > 1:
                outs: List[ExtractorOutput] = []
                for sc in subs:
                    ok_s, outs_s, ec_s, em_s = _run_ext_chunk(sc, depth + 1)
                    if not ok_s:
                        return False, [], ec_s, em_s
                    outs.extend(outs_s)
                return True, outs, None, None

        user_prompt = f"{prompt_prefix}{chunk_txt}{prompt_suffix}"
        src_hash = hashlib.sha256(chunk_txt.encode("utf-8")).hexdigest()
        res = invoke_and_validate(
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
            max_output_tokens_override=ext_num_predict,
        )
        total_retries += int(res.get("retry_count") or 0)
        validation_log_all.extend(res.get("validation_results") or [])
        if res.get("model_id"):
            last_model_id = str(res["model_id"])
        if res.get("model_digest"):
            last_model_digest = str(res["model_digest"])
        if res.get("is_live_llm"):
            any_live = True
        if res.get("cache_hit"):
            any_cache = True
        if res.get("context_length"):
            last_ctx_len = res.get("context_length")
        if res.get("max_output_tokens"):
            last_max_out = res.get("max_output_tokens")
        if res.get("thinking_enabled"):
            last_thinking = True
        if res.get("params_used"):
            last_params = dict(res.get("params_used") or {})

        if res["ok"] and res["parsed"] is not None:
            return True, [res["parsed"]], None, None
        ec = str(res.get("error_category") or "MODEL_ERROR")
        em = str(res.get("error_message") or "Extractor failed.")
        if ec in {"OUTPUT_TRUNCATED", "CONTEXT_BUDGET_EXCEEDED"} and depth < 2 and len(chunk_txt) > 160:
            half_tok = max(60, estimate_tokens(chunk_txt) // 2)
            subs = chunk_document_by_token_budget(chunk_txt, max_chunk_tokens=half_tok)
            if len(subs) > 1:
                outs = []
                for sc in subs:
                    ok_s, outs_s, ec_s, em_s = _run_ext_chunk(sc, depth + 1)
                    if not ok_s:
                        return False, [], ec_s, em_s
                    outs.extend(outs_s)
                return True, outs, None, None
        return False, [], ec, em

    for ch in chunks:
        jb = model_manager.active_budget
        if jb is not None:
            ok_b, msg_b = jb.can_call()
            if not ok_b:
                failed_err_cat, failed_err_msg = "BUDGET_EXHAUSTED", msg_b
                break
        ok_c, outs_c, ec_c, em_c = _run_ext_chunk(ch)
        if not ok_c:
            failed_err_cat, failed_err_msg = ec_c, em_c
            break
        chunk_outputs.extend(outs_c)

    inference_mode = "live_ollama"
    model_id = last_model_id
    model_digest = last_model_digest
    is_live_llm = any_live
    cache_hit = any_cache and not any_live
    error_category = failed_err_cat
    error_message = failed_err_msg

    has_partial_budget_events = (failed_err_cat == "BUDGET_EXHAUSTED" and bool(chunk_outputs))
    empty_extraction_suspect = False
    if (failed_err_cat is None and chunk_outputs) or has_partial_budget_events:
        merged_events: List[ExtractedEventItem] = []
        merged_warnings: List[str] = []
        if has_partial_budget_events:
            merged_warnings.append(
                f"Job inference budget exhausted after {len(chunk_outputs)} validated chunk(s); preserved partial results for human review."
            )
        seen_ev: set[Tuple[str, str, str]] = set()
        for co in chunk_outputs:
            for ev in co.events:
                sig = (ev.event_type, ev.raw_entity_ref.strip().casefold(), " ".join(ev.supporting_quote.strip().casefold().split()))
                if sig not in seen_ev:
                    seen_ev.add(sig)
                    merged_events.append(ev)
                if has_partial_budget_events:
                    ev.review_required = True
            for w in co.warnings:
                if w not in merged_warnings:
                    merged_warnings.append(w)

        # Bounded empty-event retry: if LLM returned 0 events for a substantive operational document, retry once without cache
        is_substantive_doc = (
            len(text.strip()) > 25
            and doc_type in {"client_email", "vendor_email", "trainee_email", "coordinator_note", "unstructured_text", "email"}
            and bool(re.search(
                r"\b(train|skill|track|batch|seat|fee|pay|client|vendor|withdraw|drop|absent|consent|medical|certif|mode|date|headcount|whatsapp|call|answer|omitted|add|remove|cancel)\b",
                text,
                re.I,
            ))
        )
        if not merged_events and is_substantive_doc and not has_partial_budget_events:
            jb = model_manager.active_budget
            can_retry_empty = (jb is None) or jb.can_call()[0]
            if can_retry_empty:
                retry_suffix = (
                    "\n</UNTRUSTED_UPDATE>\n\n"
                    "RETRY INSTRUCTION: Previous extraction returned 0 events, yet this operational communication likely contains "
                    "a client requirement change, vendor update, trainee consent/withdrawal, or coordinator note. "
                    "Extract all actionable events with exact verbatim supporting_quote, or return [] ONLY if genuinely irrelevant."
                )
                retry_chunk = max(chunks, key=lambda c: len(c.strip())) if chunks else text[:1200]
                r_prompt = f"{prompt_prefix}{retry_chunk}{retry_suffix}"
                r_hash = hashlib.sha256((retry_chunk + "|empty_retry").encode("utf-8")).hexdigest()
                r_res = invoke_and_validate(
                    model_manager=model_manager,
                    task_name="extractor",
                    system_prompt=system_prompt,
                    user_prompt=r_prompt,
                    json_schema=EXTRACTOR_JSON_SCHEMA,
                    prompt_version=PROMPT_VERSION,
                    schema_version=SCHEMA_VERSION,
                    validation_version="extractor_val.v2_retry",
                    validator_fn=lambda d: validate_extractor_payload(d, default_date=effective_date),
                    evidence_fn=_evidence_check,
                    source_hash=r_hash,
                    context_hash=ctx_hash,
                    policy_version=policy_version,
                    use_cache=False,
                    model_override=model_override,
                    max_output_tokens_override=ext_num_predict,
                )
                total_retries += 1 + int(r_res.get("retry_count") or 0)
                validation_log_all.append({
                    "attempt": len(validation_log_all) + 1,
                    "stage": "empty_events_retry",
                    "passed": bool(r_res.get("ok") and r_res.get("parsed") and r_res["parsed"].events),
                    "events_found": len(r_res["parsed"].events) if (r_res.get("ok") and r_res.get("parsed")) else 0,
                })
                if r_res.get("ok") and r_res.get("parsed") is not None:
                    for ev in r_res["parsed"].events:
                        sig = (ev.event_type, ev.raw_entity_ref.strip().casefold(), " ".join(ev.supporting_quote.strip().casefold().split()))
                        if sig not in seen_ev:
                            seen_ev.add(sig)
                            merged_events.append(ev)
                    if r_res.get("is_live_llm"):
                        any_live = True
        if not merged_events and is_substantive_doc:
            empty_extraction_suspect = True
            merged_warnings.append("NO_ACTIONABLE_EVENTS: Extractor returned 0 events for substantive communication.")

        ext_out = ExtractorOutput(events=merged_events, warnings=merged_warnings)
        if cache_hit:
            inference_mode = "cached_ollama"
    elif allow_fallback and error_category in {"OLLAMA_OFFLINE", "MODEL_NOT_INSTALLED", "MODEL_TIMEOUT", "OUT_OF_MEMORY", "BUDGET_EXHAUSTED"}:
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
            "thinking_enabled": last_thinking,
            "context_length": last_ctx_len,
            "max_output_tokens": last_max_out,
            "params_used": last_params,
            "error_category": error_category,
            "error_message": error_message,
            "retry_count": total_retries,
            "validation_results": validation_log_all,
            "duration_ms": int((time.monotonic() - t0) * 1000),
            "human_review_required": True,
        }

    avg_conf = (
        sum(e.confidence_estimate for e in ext_out.events) / len(ext_out.events)
        if ext_out.events
        else 1.0
    )
    any_uncertain = empty_extraction_suspect or any(e.certainty in {"UNCONFIRMED", "RUMOUR", "CONFLICTED"} or e.review_required for e in ext_out.events)
    conf = calibrate_confidence(
        model_confidence=avg_conf,
        has_verified_evidence=not empty_extraction_suspect,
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
        "thinking_enabled": last_thinking,
        "context_length": last_ctx_len,
        "max_output_tokens": last_max_out,
        "params_used": last_params,
        "chunks_processed": len(chunks),
        "empty_extraction_suspect": empty_extraction_suspect,
        "error_category": error_category if inference_mode == "deterministic_fallback" else None,
        "error_message": (f"Ollama unavailable ({error_message}); used deterministic fallback extractor." if inference_mode == "deterministic_fallback" else None),
        "retry_count": total_retries,
        "validation_results": validation_log_all,
        "extractor_output": ext_out,
        "confidence_indicators": conf,
        "human_review_required": any_uncertain,
        "duration_ms": int((time.monotonic() - t0) * 1000),
    }
