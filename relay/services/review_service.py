"""Human Review Queue service for ambiguous identities, conflicting attendance, rumours, and policy ambiguities."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from relay.agents.extractor import validate_written_withdrawal_quote
from relay.agents.llm import verify_quote_in_source
from relay.approvals import ROLE_AUTHORITY, VALID_ROLES, compute_content_hash, record_approval
from relay.database import Database, rows_to_dicts, utc_now_iso
from relay.ingestion.email_parser import parse_text_or_email
from relay.rules import count_working_days_between
from relay.tools.identity_resolver import normalize_name


def open_review_item(
    db: Database,
    *,
    project_id: int,
    category: str,
    severity: str,
    title: str,
    description: str,
    idempotency_key: str,
    entity_type: Optional[str] = None,
    entity_id: Optional[str] = None,
    source_document_id: Optional[int] = None,
    evidence_quote: Optional[str] = None,
    options: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[bool, int]:
    with db.write() as conn:
        existing = conn.execute(
            "SELECT id FROM review_items WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if existing:
            return False, int(existing["id"])
        cur = conn.execute(
            """
            INSERT INTO review_items (
                project_id, category, severity, title, description,
                entity_type, entity_id, source_document_id, evidence_quote,
                options_json, status, idempotency_key, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)
            """,
            (
                project_id, category, severity, title[:220], description[:1000],
                entity_type, str(entity_id) if entity_id is not None else None,
                source_document_id, (evidence_quote or "")[:500] if evidence_quote else None,
                json.dumps(options or [], ensure_ascii=False), idempotency_key, utc_now_iso(),
            ),
        )
        return True, int(cur.lastrowid)


_CATEGORY_META: Dict[str, Tuple[str, str]] = {
    "DROPOUT_CONFIRMATION": ("Dropout / Withdrawal", "DR-01 / DR-02 / PR-06"),
    "CONFLICTING_RECORD": ("Conflicting Record", "DQ-01 Attendance Integrity"),
    "AMBIGUOUS_IDENTITY": ("Identity Resolution", "ID-01 Roster Verification"),
    "POLICY_AMBIGUITY": ("Retest / Policy Review", "PR-07 (Max 1 Free Retest)"),
    "VENDOR_ISSUE": ("Vendor Register / Enrolment", "VN-01 Attendance & Enrolment"),
    "UNCERTAIN_EVENT": ("Uncertain / Unconfirmed", "PR-02B / DR-01 Certainty Gate"),
    "OCR_REVIEW": ("OCR Verification", "ING-02 Selective OCR Review"),
    "PROMPT_INJECTION": ("Security / Untrusted Text", "SEC-01 Data Isolation"),
    "PENDING_INFERENCE": ("Pending Model Extraction", "LLM-01 Inference Failure"),
    "UNSUPPORTED_DOCUMENT": ("Quarantined Upload", "ING-01 Upload Validation"),
}


def list_review_items(db: Database, project_id: int, status: Optional[str] = None) -> List[Dict[str, Any]]:
    with db.read() as conn:
        if status and status != "ALL":
            rows = conn.execute(
                """
                SELECT ri.*, sd.filename AS source_filename, sd.logical_name AS source_logical_name
                FROM review_items ri
                LEFT JOIN source_documents sd ON sd.id = ri.source_document_id
                WHERE ri.project_id = ? AND ri.status = ?
                ORDER BY CASE ri.severity WHEN 'CRITICAL' THEN 1 WHEN 'HIGH' THEN 2 WHEN 'MEDIUM' THEN 3 ELSE 4 END, ri.id DESC
                """,
                (project_id, status.upper()),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT ri.*, sd.filename AS source_filename, sd.logical_name AS source_logical_name
                FROM review_items ri
                LEFT JOIN source_documents sd ON sd.id = ri.source_document_id
                WHERE ri.project_id = ?
                ORDER BY CASE ri.status WHEN 'OPEN' THEN 0 ELSE 1 END,
                         CASE ri.severity WHEN 'CRITICAL' THEN 1 WHEN 'HIGH' THEN 2 WHEN 'MEDIUM' THEN 3 ELSE 4 END,
                         ri.id DESC
                """,
                (project_id,),
            ).fetchall()
        raw_items = rows_to_dicts(rows)

        # Batch-load compact trainee snapshots for trainee-linked review items
        tids = sorted({
            int(d["entity_id"])
            for d in raw_items
            if d.get("entity_type") == "trainee" and str(d.get("entity_id") or "").isdigit()
        })
        snap_map: Dict[int, Dict[str, Any]] = {}
        if tids:
            ph = ",".join("?" for _ in tids)
            t_rows = conn.execute(
                f"""
                SELECT t.id, t.trainee_code, t.full_name, pm.overall_stage
                FROM trainees t
                JOIN project_memberships pm ON pm.trainee_id = t.id AND pm.project_id = t.project_id
                WHERE t.project_id = ? AND t.id IN ({ph})
                """,
                [project_id, *tids],
            ).fetchall()
            for tr in t_rows:
                snap_map[int(tr["id"])] = {
                    "trainee_id": int(tr["id"]),
                    "trainee_code": tr["trainee_code"],
                    "full_name": tr["full_name"],
                    "overall_stage": tr["overall_stage"],
                    "tracks": [],
                    "attempts": [],
                    "open_alerts": 0,
                }
            for tts in conn.execute(
                f"""
                SELECT tts.trainee_id, tt.skill, tts.sessions_present, tts.sessions_held, tts.attendance_pct_bp, tts.assessment_state, tts.track_state
                FROM trainee_track_states tts JOIN training_tracks tt ON tt.id = tts.training_track_id
                WHERE tts.project_id = ? AND tts.trainee_id IN ({ph})
                """,
                [project_id, *tids],
            ).fetchall():
                s = snap_map.get(int(tts["trainee_id"]))
                if s is not None:
                    s["tracks"].append({
                        "skill": tts["skill"],
                        "present": int(tts["sessions_present"] or 0),
                        "held": int(tts["sessions_held"] or 0),
                        "pct": round(int(tts["attendance_pct_bp"] or 0) / 100.0, 1),
                        "assessment_state": tts["assessment_state"],
                        "track_state": tts["track_state"],
                    })
            for aa in conn.execute(
                f"""
                SELECT aa.trainee_id, tt.skill, aa.attempt_number, aa.score, aa.raw_score, aa.outcome, aa.exam_date
                FROM assessment_attempts aa JOIN training_tracks tt ON tt.id = aa.training_track_id
                WHERE aa.project_id = ? AND aa.trainee_id IN ({ph})
                ORDER BY aa.attempt_number ASC
                """,
                [project_id, *tids],
            ).fetchall():
                s = snap_map.get(int(aa["trainee_id"]))
                if s is not None:
                    s["attempts"].append(dict(aa))
            for al in conn.execute(
                f"SELECT trainee_id, COUNT(*) AS c FROM alerts WHERE project_id = ? AND status = 'OPEN' AND trainee_id IN ({ph}) GROUP BY trainee_id",
                [project_id, *tids],
            ).fetchall():
                s = snap_map.get(int(al["trainee_id"]))
                if s is not None:
                    s["open_alerts"] = int(al["c"] or 0)

    out = []
    for d in raw_items:
        d["options"] = json.loads(d.pop("options_json") or "[]")
        d["resolution"] = json.loads(d["resolution_json"]) if d.get("resolution_json") else None
        lbl, rule = _CATEGORY_META.get(str(d.get("category") or ""), ("General Review", "GOV-01"))
        d["category_label"] = lbl
        d["applicable_rule"] = rule
        d["source_filename"] = d.get("source_logical_name") or d.get("source_filename")
        if d.get("entity_type") == "trainee" and str(d.get("entity_id") or "").isdigit():
            d["trainee_snapshot"] = snap_map.get(int(d["entity_id"]))
        else:
            d["trainee_snapshot"] = None
        if not d["options"]:
            cat = str(d.get("category") or "")
            if cat == "PENDING_INFERENCE" and d.get("source_document_id"):
                d["options"] = [
                    {"action": "REQUEST_MORE_INFO", "label": "Flag for manual follow-up"},
                    {"action": "DISMISS", "label": "Dismiss"},
                ]
            else:
                d["options"] = [{"action": "DISMISS", "label": "Acknowledge / Dismiss"}]
        out.append(d)
    return out


_PERMITTED_ACTIONS_BY_CATEGORY: Dict[str, set[str]] = {
    "DROPOUT_CONFIRMATION": {"CONFIRM_DROPOUT", "CONTINUE_TRAINING", "REQUEST_MORE_INFO", "DISMISS"},
    "CONFLICTING_RECORD": {"RESOLVE_ATTENDANCE_CONFLICT", "REQUEST_MORE_INFO", "DISMISS"},
    "AMBIGUOUS_IDENTITY": {"APPROVE_ALIAS", "REQUEST_MORE_INFO", "DISMISS"},
    "POLICY_AMBIGUITY": {
        "MARK_NOT_CLEARED",
        "ALLOW_EXCUSED_RETEST_RESCHEDULE",
        "CONFIRM_ELIGIBLE_RETEST",
        "ACCEPT_EXPLANATION",
        "REJECT_EXPLANATION",
        "REQUEST_MORE_INFO",
        "DISMISS",
    },
    "VENDOR_ISSUE": {"EXCLUDE_VENDOR_OMISSION", "REQUEST_MORE_INFO", "DISMISS"},
    "UNCERTAIN_EVENT": {
        "CONFIRM_ELIGIBLE_RETEST",
        "ACCEPT_EXPLANATION",
        "REJECT_EXPLANATION",
        "CONTINUE_TRAINING",
        "REQUEST_MORE_INFO",
        "DISMISS",
    },
    "OCR_REVIEW": {"CORRECT_OCR_TEXT", "REQUEST_MORE_INFO", "DISMISS"},
    "PROMPT_INJECTION": {"REQUEST_MORE_INFO", "DISMISS"},
    "PENDING_INFERENCE": {"REQUEST_MORE_INFO", "DISMISS"},
    "UNSUPPORTED_DOCUMENT": {"REQUEST_MORE_INFO", "DISMISS"},
    "LOW_CONFIDENCE": {"CONTINUE_TRAINING", "REQUEST_MORE_INFO", "DISMISS"},
    "PLAN_CHANGE": {"REQUEST_MORE_INFO", "DISMISS"},
}


_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_VALID_WITHDRAWAL_EVENT_STATES = {"VALIDATED", "NEEDS_REVIEW", "APPROVED", "APPLIED"}

_DISALLOWED_WITHDRAWAL_DOC_TYPES = {
    "coordinator_note",
    "coordinator_notes",
    "vendor_email",
    "client_email",
    "client_brief",
    "clarification_reply",
    "attendance_csv",
    "test_results_csv",
    "retest_results_csv",
    "roster_csv",
    "vendors_csv",
    "vendor_batches_csv",
    "generic_csv",
    "policy_doc",
    "reference_doc",
}

_SUPERSEDING_WITHDRAWAL_EVENT_TYPES = {
    "WITHDRAWAL_CANCELLED",
    "WITHDRAWAL_RETRACTED",
    "WITHDRAWAL_CORRECTION",
}

_CONTINUATION_OR_RETRACTION_RE = re.compile(
    r"\b(?:"
    r"retract(?:ed|ing)?\s+(?:my\s+)?withdrawal"
    r"|cancel(?:led|ed|ling|ing)?\s+(?:my\s+)?withdrawal"
    r"|continuing\s+(?:the\s+)?(?:training|batch|program|tomorrow)"
    r"|will\s+attend|am\s+attending|coming\s+tomorrow|came\s+today|not\s+withdrawing|staying\s+in\s+the\s+batch"
    r")\b",
    re.I,
)


def _load_source_document_text(conn: Any, doc_row: Dict[str, Any]) -> str:
    """Return authoritative source text from source_documents.content_text or extracted_document_pages."""
    text = str(doc_row.get("content_text") or "").strip()
    if text:
        return text
    pages = conn.execute(
        """
        SELECT extracted_text FROM extracted_document_pages
        WHERE document_id = ? AND review_status != 'FAILED'
        ORDER BY page_number ASC, extraction_version DESC
        """,
        (int(doc_row["id"]),),
    ).fetchall()
    return "\n".join(str(p["extracted_text"] or "").strip() for p in pages if str(p["extracted_text"] or "").strip())


def _identity_matches_trainee(
    raw_ref: str,
    *,
    trainee_row: Dict[str, Any],
    aliases: List[str],
) -> bool:
    """Check whether raw_entity_ref is consistent with the target trainee's code, name, email, or approved aliases."""
    ref_s = (raw_ref or "").strip()
    if not ref_s:
        return True
    ref_cf = ref_s.casefold()
    ref_norm = normalize_name(ref_s)
    t_code = str(trainee_row.get("trainee_code") or "").strip().casefold()
    t_name = str(trainee_row.get("full_name") or "").strip()
    t_name_norm = normalize_name(t_name)
    t_email = str(trainee_row.get("email") or "").strip().casefold()

    if t_code and ref_cf == t_code:
        return True
    if t_email and (ref_cf == t_email or t_email in ref_cf):
        return True
    if ref_norm and t_name_norm:
        if ref_norm == t_name_norm or ref_norm in t_name_norm or t_name_norm in ref_norm:
            return True
        ref_tokens = {tok for tok in ref_norm.split() if len(tok) >= 3}
        name_tokens = {tok for tok in t_name_norm.split() if len(tok) >= 3}
        if ref_tokens and name_tokens and (ref_tokens & name_tokens):
            return True
    for al in aliases:
        al_norm = normalize_name(al)
        if al_norm and ref_norm and (ref_norm == al_norm or ref_norm in al_norm or al_norm in ref_norm):
            return True
    return False


def verify_written_withdrawal_event(
    conn: Any,
    *,
    project_id: int,
    trainee_row: Dict[str, Any],
    event_row: Dict[str, Any],
    eval_date: str,
    contacts_up_to_eval: List[Dict[str, Any]],
    all_contacts: Optional[List[Dict[str, Any]]] = None,
    manual_verification: bool = False,
    manual_verification_note: str = "",
) -> Tuple[bool, str, Dict[str, Any]]:
    """Independently verify all DR-01(a) written withdrawal invariants for a single WITHDRAWAL_REQUESTED event.

    Enforces:
      - Valid event type, CONFIRMED certainty, and valid event_state.
      - Hybrid semantic intent validation outcome (hard-rejects rejected/disagreed/failed verdicts;
        requires explicit authorized manual verification with documented note when Ollama was offline).
      - Correct trainee identity (entity_type, entity_id, raw_entity_ref, sender authority).
      - Valid source document belonging to the same project with appropriate written source authority.
      - Verified event_evidence row (verified_in_source=1, matching source_document_id, non-empty quote).
      - Live verbatim verification and conservative deterministic withdrawal check against source document text.
      - Effective date on or before eval_date.
      - No explicit superseding cancellation/correction or inbound contact on/before eval_date
        (future inbound contacts after eval_date NEVER invalidate a valid historical decision).
    """
    tid = int(trainee_row["id"])
    ev_id = int(event_row["id"])

    if str(event_row.get("event_type") or "").upper() != "WITHDRAWAL_REQUESTED":
        return False, "Event is not a WITHDRAWAL_REQUESTED record.", {}
    if str(event_row.get("entity_type") or "").lower() != "trainee" or str(event_row.get("entity_id") or "") != str(tid):
        return False, f"Withdrawal event #{ev_id} does not match trainee #{tid}.", {}
    if str(event_row.get("certainty") or "").upper() != "CONFIRMED":
        return False, f"Withdrawal event #{ev_id} certainty is '{event_row.get('certainty')}', not CONFIRMED.", {}
    ev_state = str(event_row.get("event_state") or "").upper()
    if ev_state not in _VALID_WITHDRAWAL_EVENT_STATES:
        return False, f"Withdrawal event #{ev_id} has invalid event_state '{ev_state}' for dropout confirmation.", {}

    # Parse event payload safely
    try:
        payload_obj = json.loads(event_row.get("payload_json") or "{}")
        if not isinstance(payload_obj, dict):
            payload_obj = {}
    except Exception:
        payload_obj = {}

    # Source authority check on payload flags
    if payload_obj.get("written") is False:
        return False, f"Withdrawal event #{ev_id} is marked non-written and cannot satisfy DR-01(a).", {}
    payload_source = str(payload_obj.get("source") or "").casefold()
    if any(tok in payload_source for tok in ("hearsay", "rumour", "rumor", "verbal", "third_party")):
        return False, f"Withdrawal event #{ev_id} originates from non-authoritative source '{payload_source}'.", {}

    # Verify trainee identity consistency against raw_entity_ref and aliases
    alias_rows = conn.execute(
        "SELECT alias_text FROM trainee_aliases WHERE project_id = ? AND trainee_id = ?",
        (project_id, tid),
    ).fetchall()
    aliases = [str(r["alias_text"] or "") for r in alias_rows]
    raw_ref = str(event_row.get("raw_entity_ref") or "").strip()
    if raw_ref and not _identity_matches_trainee(raw_ref, trainee_row=trainee_row, aliases=aliases):
        return False, (
            f"Withdrawal event #{ev_id} raw_entity_ref '{raw_ref}' does not match trainee "
            f"{trainee_row.get('trainee_code') or tid} ({trainee_row.get('full_name')})."
        ), {}

    # Verify source document exists, belongs to this project, and has appropriate source authority
    src_doc_id = event_row.get("source_document_id")
    if src_doc_id is None:
        return False, f"Withdrawal event #{ev_id} lacks a linked source document.", {}
    doc_row_raw = conn.execute(
        "SELECT * FROM source_documents WHERE id = ? AND project_id = ?",
        (int(src_doc_id), project_id),
    ).fetchone()
    if not doc_row_raw:
        return False, f"Withdrawal event #{ev_id} references missing or cross-project source document #{src_doc_id}.", {}
    doc_row = dict(doc_row_raw)
    doc_type_cf = str(doc_row.get("doc_type") or "").strip().casefold()
    if doc_type_cf in _DISALLOWED_WITHDRAWAL_DOC_TYPES:
        return False, (
            f"Source document #{src_doc_id} has non-authoritative doc_type '{doc_row.get('doc_type')}' "
            "for written trainee withdrawal (DR-01a requires written trainee communication)."
        ), {}

    source_text = _load_source_document_text(conn, doc_row)
    if not source_text:
        return False, f"Source document #{src_doc_id} contains no verifiable text content.", {}

    # Check email sender authority when source document has an email From: header
    sender_email = str(payload_obj.get("sender_email") or "").strip().casefold()
    parsed_email = parse_text_or_email(source_text.encode("utf-8"), ext=".txt")
    if parsed_email.sender_email:
        sender_email = parsed_email.sender_email.strip().casefold()
    if sender_email:
        # Reject if sender email belongs to a DIFFERENT trainee in the project
        other_tr = conn.execute(
            "SELECT id, trainee_code, full_name FROM trainees WHERE project_id = ? AND lower(COALESCE(email, '')) = ? AND id != ?",
            (project_id, sender_email, tid),
        ).fetchone()
        if other_tr:
            return False, (
                f"Withdrawal source document #{src_doc_id} was sent by a different trainee "
                f"({other_tr['trainee_code']} {other_tr['full_name']}), not trainee #{tid}."
            ), {}
        # Reject if sender email belongs to a vendor contact or client contact
        vendor_hit = conn.execute(
            "SELECT vendor_name FROM vendors WHERE lower(COALESCE(contact_email, '')) = ?",
            (sender_email,),
        ).fetchone()
        if vendor_hit:
            return False, (
                f"Withdrawal source document #{src_doc_id} was sent by vendor '{vendor_hit['vendor_name']}', "
                "lacking written trainee withdrawal authority."
            ), {}
        client_hit = conn.execute(
            """
            SELECT c.name FROM clients c
            JOIN projects p ON p.client_id = c.id
            WHERE p.id = ? AND lower(COALESCE(c.primary_contact_email, '')) = ?
            """,
            (project_id, sender_email),
        ).fetchone()
        if client_hit:
            return False, (
                f"Withdrawal source document #{src_doc_id} was sent by client contact '{client_hit['name']}', "
                "lacking written trainee withdrawal authority."
            ), {}

    # Require verified event_evidence belonging to the exact same source_document_id with verified_in_source = 1
    ev_rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT id, source_document_id, source_location, supporting_quote, verified_in_source
            FROM event_evidence
            WHERE event_id = ?
            ORDER BY id ASC
            """,
            (ev_id,),
        ).fetchall()
    ]
    if not ev_rows:
        return False, f"Withdrawal event #{ev_id} has no supporting event_evidence record.", {}

    verified_quote: Optional[str] = None
    last_ev_err = f"Withdrawal event #{ev_id} has no verified supporting evidence (verified_in_source=1 required)."
    for er in ev_rows:
        if int(er.get("source_document_id") or 0) != int(src_doc_id):
            last_ev_err = (
                f"Withdrawal event #{ev_id} evidence references source document #{er.get('source_document_id')}, "
                f"which does not match event source document #{src_doc_id}."
            )
            continue
        if int(er.get("verified_in_source") or 0) != 1:
            last_ev_err = (
                f"Withdrawal event #{ev_id} supporting evidence is unverified (verified_in_source=0) "
                "and cannot authorize dropout."
            )
            continue
        q_text = str(er.get("supporting_quote") or "").strip()
        if not q_text:
            last_ev_err = f"Withdrawal event #{ev_id} supporting evidence quote is empty."
            continue
        if not verify_quote_in_source(q_text, source_text):
            last_ev_err = (
                f"Withdrawal event #{ev_id} supporting quote is not verified in source document #{src_doc_id} "
                "(source text contradicts or omits the claimed quote)."
            )
            continue
        ok_sem, sem_msg = validate_written_withdrawal_quote(q_text, source_text)
        if not ok_sem:
            last_ev_err = f"Withdrawal event #{ev_id} evidence does not support written withdrawal: {sem_msg}"
            continue
        verified_quote = q_text
        break

    if verified_quote is None:
        return False, last_ev_err, {}

    # Hybrid semantic intent validation gate (when semantic_validation metadata is recorded on the event)
    sem_val = payload_obj.get("semantic_validation") if isinstance(payload_obj.get("semantic_validation"), dict) else None
    semantic_summary: Dict[str, Any] = {
        "present": sem_val is not None,
        "validation_outcome": "LEGACY_UNVALIDATED" if sem_val is None else str(sem_val.get("validation_outcome") or ""),
        "validated_intent": None if sem_val is None else str(sem_val.get("validated_intent") or ""),
        "verified_by_llm": False,
        "manual_verification_used": False,
    }
    if sem_val is not None:
        sem_outcome = str(sem_val.get("validation_outcome") or "").strip().upper()
        sem_intent = str(sem_val.get("validated_intent") or "").strip().upper()
        sem_result = sem_val.get("semantic_result") if isinstance(sem_val.get("semantic_result"), dict) else {}
        semantic_summary["model_id"] = sem_val.get("model_id")

        if sem_outcome in {"REJECTED_AMBIGUOUS_OR_NON_WITHDRAWAL", "DISAGREEMENT_FLAGGED", "VALIDATION_FAILED"}:
            expl = str(sem_val.get("concise_explanation") or "Communication does not establish confirmed explicit withdrawal.")
            return False, (
                f"Semantic intent validation blocked withdrawal event #{ev_id} "
                f"(outcome={sem_outcome}, intent={sem_intent or 'UNKNOWN_INTENT'}): {expl}"
            ), {}

        if sem_outcome == "VERIFIED_EXPLICIT_WITHDRAWAL":
            # Independently verify internal consistency and verbatim source quote on stored semantic result
            sem_quote = str(sem_result.get("supporting_quote") or sem_val.get("supporting_quote") or "").strip()
            sem_contra = str(sem_result.get("contradictory_quote") or sem_val.get("contradictory_quote") or "").strip()
            sem_consistent = (
                sem_intent == "EXPLICIT_WITHDRAWAL"
                and str(sem_result.get("validation_status") or "").upper() == "SUPPORTED"
                and sem_result.get("subject_matches_trainee") is True
                and sem_result.get("explicit_intent") is True
                and sem_result.get("conditional") is False
                and sem_result.get("negated") is False
                and sem_result.get("third_party_statement") is False
                and sem_result.get("requires_clarification") is False
                and not sem_contra
                and bool(sem_quote)
                and verify_quote_in_source(sem_quote, source_text)
            )
            if not sem_consistent:
                return False, (
                    f"Semantic intent validation record for withdrawal event #{ev_id} failed deterministic "
                    "consistency or verbatim source verification and cannot authorize dropout."
                ), {}
            semantic_summary["verified_by_llm"] = bool(sem_val.get("verified_by_llm", True))
        elif sem_outcome == "PENDING_SEMANTIC_VALIDATION":
            note_clean = (manual_verification_note or "").strip()
            if not (manual_verification and len(note_clean) >= 10):
                return False, (
                    f"Semantic intent validation is pending for withdrawal event #{ev_id} (local Ollama was offline). "
                    "Retry semantic validation once Ollama is online, or submit explicit authorized manual verification "
                    "(manual_verification=true with a documented verification note)."
                ), {}
            semantic_summary["manual_verification_used"] = True
            semantic_summary["manual_verification_note"] = note_clean[:240]
        else:
            return False, (
                f"Withdrawal event #{ev_id} has unrecognized semantic validation outcome '{sem_outcome}' and cannot authorize dropout."
            ), {}

    # Effective date validation: must be a valid ISO date strictly on/before eval_date
    w_date = str(event_row.get("effective_at") or "")[:10]
    if not _ISO_DATE_RE.match(w_date):
        return False, f"Withdrawal event #{ev_id} has invalid effective date '{event_row.get('effective_at')}'.", {}

    if w_date > eval_date:
        extra_note = ""
        if all_contacts is not None:
            later_any = max(
                (
                    str(c.get("effective_at") or "")[:10]
                    for c in all_contacts
                    if c.get("direction") == "INBOUND" and c.get("delivery_status") == "REPLIED"
                ),
                default="",
            )
            if later_any and later_any > w_date:
                extra_note = f" (Also superseded by later inbound contact on {later_any}.)"
        return False, (
            f"Written withdrawal dated {w_date} is after current project date {eval_date} and cannot qualify yet.{extra_note}"
        ), {}

    # Superseding inbound contact check STRICTLY on/before eval_date (NEVER use future contacts after eval_date!)
    inbound_up_to_eval = [
        c for c in contacts_up_to_eval
        if c.get("direction") == "INBOUND" and c.get("delivery_status") == "REPLIED"
    ]
    last_reply_as_of_eval = max((str(c.get("effective_at") or "")[:10] for c in inbound_up_to_eval), default="")
    if last_reply_as_of_eval and last_reply_as_of_eval > w_date:
        return False, (
            f"Earlier written withdrawal ({w_date}) was superseded by inbound contact on {last_reply_as_of_eval}."
        ), {}

    # Explicit superseding cancellation / retraction / correction event on/before eval_date
    later_events = conn.execute(
        """
        SELECT ue.id, ue.event_type, ue.effective_at, ue.certainty, ue.event_state, ue.payload_json,
               (SELECT ee.supporting_quote FROM event_evidence ee WHERE ee.event_id = ue.id AND ee.verified_in_source = 1 LIMIT 1) AS ev_quote
        FROM update_events ue
        WHERE ue.project_id = ? AND ue.entity_type = 'trainee' AND ue.entity_id = ?
          AND ue.id != ?
          AND ue.event_state NOT IN ('REJECTED', 'SUPERSEDED')
          AND substr(COALESCE(ue.effective_at, ''), 1, 10) != ''
          AND substr(ue.effective_at, 1, 10) <= ?
          AND (
              substr(ue.effective_at, 1, 10) > ?
              OR (substr(ue.effective_at, 1, 10) = ? AND ue.id > ?)
          )
        ORDER BY ue.effective_at DESC, ue.id DESC
        """,
        (project_id, str(tid), ev_id, eval_date, w_date, w_date, ev_id),
    ).fetchall()
    for le in later_events:
        le_type = str(le["event_type"] or "").upper()
        le_date = str(le["effective_at"] or "")[:10]
        if le_type in _SUPERSEDING_WITHDRAWAL_EVENT_TYPES:
            return False, (
                f"Earlier written withdrawal ({w_date}) was explicitly cancelled or corrected by "
                f"{le_type} event #{le['id']} on {le_date}."
            ), {}
        if le_type == "CONTACT_RECEIVED" and str(le["certainty"] or "").upper() == "CONFIRMED":
            le_text = f"{le['ev_quote'] or ''} {le['payload_json'] or ''}"
            if le_date > w_date or _CONTINUATION_OR_RETRACTION_RE.search(le_text):
                return False, (
                    f"Earlier written withdrawal ({w_date}) was superseded by confirmed trainee contact "
                    f"event #{le['id']} on {le_date}."
                ), {}

    return True, "Verified written withdrawal evidence (DR-01a).", {
        "basis": "WRITTEN_WITHDRAWAL",
        "withdrawal_event_id": ev_id,
        "source_document_id": int(src_doc_id),
        "withdrawal_date": w_date,
        "verified_quote": verified_quote[:240],
        "semantic_validation": semantic_summary,
    }


def _validate_dropout_evidence_live(
    conn: Any,
    *,
    project_id: int,
    item: Dict[str, Any],
    action_u: str,
    payload: Dict[str, Any],
    reviewer_name: str,
    reviewer_role: str,
    eff_date: str,
    policy: Dict[str, Any],
    comments: str = "",
) -> Tuple[bool, str, Dict[str, Any]]:
    """Independently verify category, action, identity, membership, role, and live DR-01 dropout evidence."""
    category = str(item.get("category") or "").strip().upper()
    if category != "DROPOUT_CONFIRMATION":
        return False, f"Invalid review category '{category}' for dropout confirmation.", {"rule_id": "DR-01", "blocked": True}
    if action_u != "CONFIRM_DROPOUT":
        return False, f"Invalid action '{action_u}' for dropout confirmation.", {"rule_id": "DR-01", "blocked": True}

    name_s = (reviewer_name or "").strip()
    role_u = (reviewer_role or "").strip().upper()
    allowed_roles = ROLE_AUTHORITY.get("DROPOUT_CONFIRMATION", {"COORDINATOR", "ACCOUNT_LEAD", "ADMIN"})
    if not name_s:
        return False, "Coordinator confirmation failed: reviewer_name is required.", {"rule_id": "DR-02", "blocked": True}
    if role_u not in VALID_ROLES or role_u not in allowed_roles:
        return False, f"Role '{role_u}' lacks coordinator confirmation authority for dropout (allowed: {sorted(allowed_roles)}).", {"rule_id": "DR-02", "blocked": True}

    if item.get("entity_type") != "trainee" or not item.get("entity_id") or not str(item["entity_id"]).isdigit():
        return False, "Cannot confirm dropout: review item does not reference a valid trainee identity.", {"rule_id": "DR-01", "blocked": True}
    tid = int(item["entity_id"])
    if payload.get("trainee_id") is not None:
        try:
            payload_tid = int(payload["trainee_id"])
        except (TypeError, ValueError):
            return False, "Invalid trainee_id in confirmation payload.", {"rule_id": "DR-01", "blocked": True}
        if payload_tid != tid:
            return False, f"Trainee identity mismatch: review targets trainee #{tid}, payload specified #{payload_tid}.", {"rule_id": "DR-01", "blocked": True}

    tr_row = conn.execute(
        "SELECT id, trainee_code, full_name, email FROM trainees WHERE id = ? AND project_id = ?",
        (tid, project_id),
    ).fetchone()
    if not tr_row:
        return False, f"Cannot confirm dropout: trainee #{tid} not found in project #{project_id}.", {"rule_id": "DR-01", "blocked": True}
    trainee_dict = dict(tr_row)

    mem_row = conn.execute(
        "SELECT overall_stage FROM project_memberships WHERE project_id = ? AND trainee_id = ?",
        (project_id, tid),
    ).fetchone()
    if not mem_row:
        return False, f"Cannot confirm dropout: trainee #{tid} has no active project membership.", {"rule_id": "DR-01", "blocked": True}
    if mem_row["overall_stage"] == "DROPPED":
        return False, f"Trainee #{tid} is already in DROPPED stage.", {"rule_id": "DR-01", "blocked": True}

    eval_date = str(eff_date or "")[:10]

    # Load live contact history strictly on/before eval_date (future-dated contacts NEVER qualify or invalidate!)
    all_contacts = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM contact_events WHERE project_id = ? AND trainee_id = ? ORDER BY effective_at ASC",
            (project_id, tid),
        ).fetchall()
    ]
    contacts = [
        c for c in all_contacts
        if str(c.get("effective_at") or "")[:10] and str(c.get("effective_at") or "")[:10] <= eval_date
    ]
    future_contacts_skipped = len(all_contacts) - len(contacts)
    inbound_replies = [c for c in contacts if c["direction"] == "INBOUND" and c["delivery_status"] == "REPLIED"]
    last_reply_date = max((str(c["effective_at"] or "")[:10] for c in inbound_replies), default="")

    # Pathway DR-01(a): Live confirmed written withdrawal event on/before eval_date with verified evidence, not superseded
    all_withdrawals = [
        dict(r)
        for r in conn.execute(
            """
            SELECT * FROM update_events
            WHERE project_id = ? AND event_type = 'WITHDRAWAL_REQUESTED'
              AND entity_type = 'trainee' AND entity_id = ?
            ORDER BY effective_at DESC, id DESC
            """,
            (project_id, str(tid)),
        ).fetchall()
    ]

    valid_withdrawal_proof: Optional[Dict[str, Any]] = None
    stale_withdrawal_reason = ""
    item_doc_id = item.get("source_document_id")

    for w in all_withdrawals:
        # If the review item is anchored to a specific source document, require the withdrawal evidence
        # to belong to that document when evaluating that document's event (or a newer verified doc).
        if item_doc_id is not None and w.get("source_document_id") is not None:
            if int(w["source_document_id"]) != int(item_doc_id):
                # Only allow a different source doc if the review item's own doc has no conflicting withdrawal
                same_doc_events = [x for x in all_withdrawals if x.get("source_document_id") == item_doc_id]
                if same_doc_events:
                    continue
        manual_verif = bool(payload.get("manual_verification"))
        manual_note = str(payload.get("manual_verification_note") or comments or "").strip()
        ok_w, reason_w, proof_w = verify_written_withdrawal_event(
            conn,
            project_id=project_id,
            trainee_row=trainee_dict,
            event_row=w,
            eval_date=eval_date,
            contacts_up_to_eval=contacts,
            all_contacts=all_contacts,
            manual_verification=manual_verif,
            manual_verification_note=manual_note,
        )
        if ok_w:
            valid_withdrawal_proof = proof_w
            break
        if not stale_withdrawal_reason:
            stale_withdrawal_reason = reason_w

    if valid_withdrawal_proof is not None:
        return True, "Verified written withdrawal evidence (DR-01a).", {
            **valid_withdrawal_proof,
            "prev_stage": mem_row["overall_stage"],
        }

    # Pathway DR-01(b): >= drop_wd consecutive working days without contact as of eval_date after >= drop_nudges outbound nudges on/before eval_date
    drop_wd = int(policy.get("dropout_no_contact_working_days", 3))
    drop_nudges = int(policy.get("dropout_min_nudges", 2))
    working_days = policy.get("working_days", [0, 1, 2, 3, 4])
    holidays = policy.get("holidays", [])

    outbound_after_reply = [
        c for c in contacts
        if c["direction"] == "OUTBOUND"
        and c["delivery_status"] in {"SENT", "DELIVERED", "NO_REPLY"}
        and (not last_reply_date or str(c["effective_at"] or "")[:10] > last_reply_date)
    ]
    if len(outbound_after_reply) >= drop_nudges:
        first_nudge_date = min(str(c["effective_at"] or "")[:10] for c in outbound_after_reply)
        wd_silent = count_working_days_between(
            first_nudge_date, eval_date, working_days=working_days, holidays=holidays, inclusive_start=True
        )
        if wd_silent >= drop_wd:
            return True, "Verified 3+ working days no-contact after 2+ outbound nudges (DR-01b).", {
                "basis": "NO_CONTACT_3WD_2NUDGES",
                "outbound_nudges": len(outbound_after_reply),
                "first_nudge_date": first_nudge_date,
                "working_days_no_contact": wd_silent,
                "prev_stage": mem_row["overall_stage"],
            }
        stale_wd_reason = (
            f"Only {wd_silent} working day(s) elapsed since first nudge on {first_nudge_date} as of {eval_date} "
            f"(requires {drop_wd} working days)."
        )
    else:
        future_note = (
            f" ({future_contacts_skipped} future-dated contact event(s) after {eval_date} excluded.)"
            if future_contacts_skipped > 0
            else ""
        )
        stale_wd_reason = (
            f"Only {len(outbound_after_reply)} qualifying outbound nudge(s) on/before {eval_date} after last reply "
            f"(requires {drop_nudges}).{future_note}"
        )

    reason_detail = stale_withdrawal_reason or stale_wd_reason or "No qualifying written withdrawal or 3-working-day/2-nudge no-contact evidence found."
    return False, (
        f"Dropout confirmation blocked (DR-01 / DR-02): trainee #{tid} lacks current qualifying dropout evidence. {reason_detail}"
    ), {"rule_id": "DR-01", "blocked": True}


def resolve_review_item(
    db: Database,
    *,
    review_id: int,
    action: str,
    payload: Dict[str, Any],
    reviewer_name: str,
    reviewer_role: str,
    comments: str = "",
) -> Tuple[bool, str, Dict[str, Any]]:
    """Resolve an open review item transactionally with full approval audit record, live DR-01 validation, and strict PR-07 enforcement."""
    now = utc_now_iso()
    policy = db.get_active_policy()
    action_u = str(action or "").strip().upper()
    effect_notes: List[str] = []

    with db.write() as conn:
        row = conn.execute("SELECT * FROM review_items WHERE id = ?", (review_id,)).fetchone()
        if not row:
            return False, f"Review item {review_id} not found.", {}
        item = dict(row)
        if item["status"] != "OPEN":
            return False, f"Review item {review_id} is already {item['status']}.", item

        project_id = int(item["project_id"])
        category = str(item["category"] or "").strip().upper()
        permitted_actions = _PERMITTED_ACTIONS_BY_CATEGORY.get(category, {"REQUEST_MORE_INFO", "DISMISS"})
        if action_u not in permitted_actions:
            return False, (
                f"Action '{action_u}' is not permitted for review category '{category}'. "
                f"Allowed: {sorted(permitted_actions)}."
            ), {"blocked": True}

        proj_sim = conn.execute("SELECT simulated_date FROM projects WHERE id = ?", (project_id,)).fetchone()
        eff_date = (proj_sim["simulated_date"] if proj_sim and proj_sim["simulated_date"] else now[:10])

        # STRICT PR-07 CHECK inside atomic transaction: NEVER allow scheduling a 2nd graded retest if Attempt #2 already graded!
        if action_u in {"ALLOW_EXCUSED_RETEST_RESCHEDULE", "CONFIRM_ELIGIBLE_RETEST", "ACCEPT_EXPLANATION"} and item.get("entity_id") and str(item["entity_id"]).isdigit():
            tid_chk = int(item["entity_id"])
            track_chk = int(payload.get("training_track_id") or 0)
            if track_chk:
                a2_rows = conn.execute(
                    "SELECT attempt_number, outcome, score FROM assessment_attempts WHERE project_id = ? AND trainee_id = ? AND training_track_id = ? AND attempt_number >= 2",
                    (project_id, tid_chk, track_chk),
                ).fetchall()
            else:
                a2_rows = conn.execute(
                    "SELECT attempt_number, outcome, score FROM assessment_attempts WHERE project_id = ? AND trainee_id = ? AND attempt_number >= 2",
                    (project_id, tid_chk),
                ).fetchall()
            for a2 in a2_rows:
                if str(a2["outcome"] or "").upper() in {"FAIL", "PASS"} and a2["score"] is not None:
                    if action_u in {"ALLOW_EXCUSED_RETEST_RESCHEDULE", "CONFIRM_ELIGIBLE_RETEST"}:
                        return False, (
                            f"Strict PR-07 policy violation: trainee already completed Attempt #{a2['attempt_number']} "
                            f"with graded outcome {a2['outcome']} (score {a2['score']}). A second graded retest is prohibited."
                        ), {"rule_id": "PR-07", "blocked": True}

        # STRICT DR-01 / DR-02 LIVE DROPOUT EVIDENCE VERIFICATION BEFORE APPROVAL OR STATE MUTATION!
        dropout_proof: Dict[str, Any] = {}
        if action_u == "CONFIRM_DROPOUT":
            ok_dr, msg_dr, proof_dr = _validate_dropout_evidence_live(
                conn,
                project_id=project_id,
                item=item,
                action_u=action_u,
                payload=payload,
                reviewer_name=reviewer_name,
                reviewer_role=reviewer_role,
                eff_date=eff_date,
                policy=policy,
                comments=comments,
            )
            if not ok_dr:
                return False, msg_dr, proof_dr
            dropout_proof = proof_dr

        # Validate specific action payload invariants before recording approval
        if action_u == "RESOLVE_ATTENDANCE_CONFLICT":
            chosen_status = str(payload.get("status", "PRESENT")).upper()
            tid_c = int(payload.get("trainee_id") or item.get("entity_id") or 0)
            track_id_c = int(payload.get("training_track_id") or 0)
            session_date_c = str(payload.get("session_date") or "")
            if not (tid_c and track_id_c and session_date_c and chosen_status in {"PRESENT", "ABSENT", "EXCUSED"}):
                return False, "Attendance conflict resolution requires valid trainee_id, training_track_id, session_date, and status.", {}
        elif action_u == "APPROVE_ALIAS":
            if not (int(payload.get("trainee_id") or 0) and str(payload.get("alias_text") or "").strip()):
                return False, "APPROVE_ALIAS requires trainee_id and alias_text.", {}

        target_type = "DROPOUT_CONFIRMATION" if (category == "DROPOUT_CONFIRMATION" and action_u == "CONFIRM_DROPOUT") else "CONFLICT_RESOLUTION"
        decision = (
            "CHANGES_REQUESTED" if action_u == "REQUEST_MORE_INFO"
            else ("REJECTED" if action_u in {"DISMISS", "REJECT_EXPLANATION"} else "APPROVED")
        )
        content_h = compute_content_hash({"review_id": review_id, "category": category, "action": action_u, "payload": payload})
        ok_app, app_id, app_msg = record_approval(
            db,
            project_id=project_id,
            target_type=target_type,
            target_id=f"review:{review_id}",
            target_version="1",
            expected_content_hash=content_h,
            actual_content_hash=content_h,
            reviewer_name=reviewer_name,
            reviewer_role=reviewer_role,
            decision=decision,
            comments=comments or f"Action={action_u}",
            evidence={"action": action_u, "payload": payload, **({"dropout_proof": dropout_proof} if dropout_proof else {})},
            conn=conn,
        )
        if not ok_app:
            return False, app_msg, {}

        if action_u == "CONFIRM_DROPOUT":
            tid = int(item["entity_id"])
            prev_stage = str(dropout_proof.get("prev_stage") or "ENROLLED")
            reason = payload.get("reason") or comments or item["title"]
            conn.execute(
                """
                UPDATE project_memberships
                SET overall_stage = 'DROPPED', stage_updated_at = ?, dropout_reason = ?,
                    dropout_confirmed_by = ?, dropout_confirmed_at = ?
                WHERE project_id = ? AND trainee_id = ?
                """,
                (now, reason, reviewer_name, now, project_id, tid),
            )
            conn.execute(
                """
                UPDATE trainee_track_states SET track_state = 'DROPPED', updated_at = ?
                WHERE project_id = ? AND trainee_id = ?
                """,
                (now, project_id, tid),
            )
            conn.execute(
                """
                INSERT INTO trainee_stage_history (project_id, trainee_id, from_stage, to_stage, reason, approved_by, effective_at, recorded_at)
                VALUES (?, ?, ?, 'DROPPED', ?, ?, ?, ?)
                """,
                (project_id, tid, prev_stage, f"Coordinator-confirmed dropout ({dropout_proof.get('basis')}): {reason}", f"{reviewer_name} ({reviewer_role})", eff_date, now),
            )
            conn.execute(
                "UPDATE alerts SET status = 'RESOLVED', resolution_evidence = ?, resolved_at = ? WHERE project_id = ? AND trainee_id = ? AND status = 'OPEN'",
                (f"Dropout confirmed by {reviewer_name} (approval #{app_id}). No fee refund per PR-06.", now, project_id, tid),
            )
            effect_notes.append(f"Trainee #{tid} transitioned {prev_stage} -> DROPPED (fees retained per PR-06; basis={dropout_proof.get('basis')}).")

        elif action_u == "RESOLVE_ATTENDANCE_CONFLICT":
            chosen_status = str(payload.get("status", "PRESENT")).upper()
            tid = int(payload.get("trainee_id") or item.get("entity_id") or 0)
            track_id = int(payload.get("training_track_id") or 0)
            session_date = str(payload.get("session_date") or "")
            conn.execute(
                """
                UPDATE attendance_records SET record_state = 'SUPERSEDED'
                WHERE project_id = ? AND trainee_id = ? AND training_track_id = ? AND session_date = ? AND record_state IN ('CONFLICTED','ACCEPTED')
                """,
                (project_id, tid, track_id, session_date),
            )
            idem = f"att_resolved:{project_id}:{track_id}:{tid}:{session_date}:{review_id}"
            conn.execute(
                """
                INSERT OR REPLACE INTO attendance_records (
                    project_id, trainee_id, training_track_id, session_date, status, raw_status,
                    source_document_id, record_state, idempotency_key, effective_at, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'ACCEPTED', ?, ?, ?)
                """,
                (project_id, tid, track_id, session_date, chosen_status, f"RESOLVED:{chosen_status}", item.get("source_document_id"), idem, session_date, now),
            )
            effect_notes.append(f"Attendance for trainee #{tid} on {session_date} resolved to {chosen_status}.")

        elif action_u == "APPROVE_ALIAS":
            tid = int(payload.get("trainee_id") or 0)
            alias_text = str(payload.get("alias_text") or "").strip()
            vendor_scope = str(payload.get("vendor_scope") or "ANY")
            conn.execute(
                """
                INSERT OR REPLACE INTO trainee_aliases
                (project_id, trainee_id, alias_text, normalized_alias, vendor_scope, source_document_id, approved_by, approved_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (project_id, tid, alias_text, normalize_name(alias_text), vendor_scope, item.get("source_document_id"), reviewer_name, now),
            )
            effect_notes.append(f"Approved alias '{alias_text}' -> trainee #{tid} (scope={vendor_scope}).")

        elif action_u in {"MARK_NOT_CLEARED", "ALLOW_EXCUSED_RETEST_RESCHEDULE", "CONFIRM_ELIGIBLE_RETEST", "ACCEPT_EXPLANATION", "REJECT_EXPLANATION"} and item.get("entity_id"):
            tid = int(item["entity_id"])
            track_id = int(payload.get("training_track_id") or 0)
            if action_u in {"MARK_NOT_CLEARED", "REJECT_EXPLANATION"}:
                cur_m = conn.execute(
                    "SELECT overall_stage FROM project_memberships WHERE project_id = ? AND trainee_id = ?",
                    (project_id, tid),
                ).fetchone()
                prev_stage = cur_m["overall_stage"] if cur_m else "IN_TRAINING"
                if track_id:
                    conn.execute(
                        "UPDATE trainee_track_states SET assessment_state = 'NOT_CLEARED', track_state = 'FAILED_NOT_CLEARED', updated_at = ? WHERE project_id = ? AND trainee_id = ? AND training_track_id = ?",
                        (now, project_id, tid, track_id),
                    )
                else:
                    conn.execute(
                        "UPDATE trainee_track_states SET assessment_state = 'NOT_CLEARED', track_state = 'FAILED_NOT_CLEARED', updated_at = ? WHERE project_id = ? AND trainee_id = ? AND assessment_state IN ('RETEST_ABSENT_REVIEW','RETEST_FAILED','FAILED_AWAITING_RETEST')",
                        (now, project_id, tid),
                    )
                conn.execute(
                    "UPDATE project_memberships SET overall_stage = 'NOT_CLEARED', stage_updated_at = ? WHERE project_id = ? AND trainee_id = ?",
                    (now, project_id, tid),
                )
                if prev_stage != "NOT_CLEARED":
                    conn.execute(
                        """
                        INSERT INTO trainee_stage_history (project_id, trainee_id, from_stage, to_stage, reason, approved_by, effective_at, recorded_at)
                        VALUES (?, ?, ?, 'NOT_CLEARED', ?, ?, ?, ?)
                        """,
                        (project_id, tid, prev_stage, f"Strict PR-07 / reviewer decision ({action_u}): {comments or item['title']}", f"{reviewer_name} ({reviewer_role})", eff_date, now),
                    )
                effect_notes.append(f"Trainee #{tid} marked NOT_CLEARED by {reviewer_name} (approval #{app_id}).")
            else:
                if track_id:
                    conn.execute(
                        "UPDATE trainee_track_states SET assessment_state = 'FAILED_AWAITING_RETEST', track_state = 'RETEST_PENDING', updated_at = ? WHERE project_id = ? AND trainee_id = ? AND training_track_id = ?",
                        (now, project_id, tid, track_id),
                    )
                else:
                    conn.execute(
                        "UPDATE trainee_track_states SET assessment_state = 'FAILED_AWAITING_RETEST', track_state = 'RETEST_PENDING', updated_at = ? WHERE project_id = ? AND trainee_id = ? AND assessment_state = 'RETEST_ABSENT_REVIEW'",
                        (now, project_id, tid),
                    )
                effect_notes.append(f"Authorized single excused retest reschedule for trainee #{tid} (approval #{app_id}).")

        elif action_u == "CONTINUE_TRAINING":
            effect_notes.append(f"Reviewer confirmed trainee continues training ({comments or 'verified active'}).")

        elif action_u == "REQUEST_MORE_INFO":
            effect_notes.append(f"Logged follow-up information request ({comments or 'pending supporting evidence'}). Review kept OPEN.")

        elif action_u == "EXCLUDE_VENDOR_OMISSION" and item.get("entity_id"):
            tid = int(item["entity_id"])
            track_id = int(payload.get("training_track_id") or 0)
            session_date = str(payload.get("session_date") or "")
            if track_id and session_date:
                conn.execute(
                    "UPDATE attendance_records SET status = 'EXCUSED', record_state = 'ACCEPTED' WHERE project_id = ? AND trainee_id = ? AND training_track_id = ? AND session_date = ? AND status = 'MISSING_FROM_REGISTER'",
                    (project_id, tid, track_id, session_date),
                )
            effect_notes.append(f"Vendor omission on {session_date} marked EXCUSED for trainee #{tid}.")

        elif action_u == "CORRECT_OCR_TEXT":
            page_id = int(payload.get("page_id") or 0)
            corrected_text = str(payload.get("corrected_text") or "")
            if page_id:
                conn.execute(
                    "UPDATE extracted_document_pages SET extracted_text = ?, review_status = 'VERIFIED' WHERE id = ?",
                    (corrected_text, page_id),
                )
                effect_notes.append(f"Updated OCR text on page #{page_id} and marked VERIFIED.")

        new_status = (
            "OPEN" if action_u == "REQUEST_MORE_INFO"
            else ("DISMISSED" if action_u == "DISMISS" else "RESOLVED")
        )
        conn.execute(
            """
            UPDATE review_items
            SET status = ?, resolution_json = ?, resolved_by = ?, resolved_role = ?, resolved_at = ?
            WHERE id = ?
            """,
            (
                new_status,
                json.dumps({
                    "action": action_u,
                    "payload": payload,
                    "comments": comments,
                    "approval_id": app_id,
                    "effects": effect_notes,
                    **({"dropout_proof": dropout_proof} if dropout_proof else {}),
                }),
                reviewer_name if new_status != "OPEN" else None,
                reviewer_role if new_status != "OPEN" else None,
                now if new_status != "OPEN" else None,
                review_id,
            ),
        )

    return True, " ".join(effect_notes) or f"Review item #{review_id} marked {action_u}.", {
        "approval_id": app_id,
        "status": new_status,
        "effects": effect_notes,
        **({"dropout_proof": dropout_proof} if dropout_proof else {}),
    }

