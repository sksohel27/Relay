"""Day-by-Day Project Runner (18-step deterministic pipeline with semantic idempotency)."""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from relay.agents.drafter import run_drafter_agent
from relay.agents.extractor import run_extractor_agent, validate_semantic_intent
from relay.config import RelayConfig
from relay.database import Database, rows_to_dicts, safe_storage_copy, utc_now_iso
from relay.ingestion.classifier import extract_date_from_filename, validate_upload_bytes
from relay.ingestion.csv_parser import normalize_attendance_code, stream_csv_rows
from relay.ingestion.email_parser import parse_text_or_email, scan_prompt_injection
from relay.ingestion.ocr import enrich_pdf_pages_with_selective_ocr, ocr_single_image
from relay.ingestion.pdf_parser import extract_pdf_pages
from relay.ledger import get_financial_summary
from relay.rules import evaluate_attendance_eligibility, evaluate_retest_eligibility, evaluate_score
from relay.schemas import ExtractedEventItem, ExtractorOutput
from relay.services.communication_service import create_draft
from relay.services.model_manager import OllamaModelManager
from relay.services.review_service import open_review_item
from relay.services.risk_service import evaluate_project_risks
from relay.states import compute_derived_overall_stage, step_sequence_to_stage, validate_certification_attempt
from relay.tools.cost_calculator import format_inr
from relay.tools.identity_resolver import resolve_trainee_identity
from relay.tools.schedule_checker import resolve_relative_enrolment_date
from relay.tracing import record_agent_trace
from relay.versioning import (
    _refresh_proposed_version,
    propose_add_track_version,
    reconcile_client_requirement_change,
    reconcile_pending_consents_for_track,
    reconcile_vendor_availability_event,
    store_or_apply_trainee_consent,
)


def _resolve_track_for_csv(
    tracks: List[Dict[str, Any]],
    allocs: List[Dict[str, Any]],
    *,
    filename: str,
    batch_code: Optional[str] = None,
    test_label: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[int], str]:
    """Generically match a CSV upload to its active training track & batch_code (zero hard-coded names)."""
    bc_up = (batch_code or "").strip().upper()
    if bc_up:
        for a in allocs:
            if str(a.get("batch_code", "")).upper() == bc_up:
                tr = next((t for t in tracks if int(t["id"]) == int(a["training_track_id"])), None)
                return tr, int(a["vendor_batch_id"]), str(a["vendor_code"])

    hay = f"{filename} {test_label or ''}".casefold()
    # Match by batch code substring inside test_label
    for a in allocs:
        if a.get("batch_code") and str(a["batch_code"]).casefold() in hay:
            tr = next((t for t in tracks if int(t["id"]) == int(a["training_track_id"])), None)
            return tr, int(a["vendor_batch_id"]), str(a["vendor_code"])
    # Match by skill name
    for t in tracks:
        if str(t["skill"]).casefold() in hay:
            a = next((x for x in allocs if int(x["training_track_id"]) == int(t["id"])), None)
            return t, (int(a["vendor_batch_id"]) if a else None), (str(a["vendor_code"]) if a else "ANY")
    # Match by vendor name prefix in live catalog allocations
    for a in allocs:
        v_first = str(a.get("vendor_name", "")).split()[0].casefold()
        if len(v_first) >= 4 and v_first in hay:
            tr = next((t for t in tracks if int(t["id"]) == int(a["training_track_id"])), None)
            return tr, int(a["vendor_batch_id"]), str(a["vendor_code"])
    return None, None, "ANY"


def _run_withdrawal_semantic_validation(
    db: Database,
    *,
    run_id: str,
    project_id: int,
    job_id: Optional[str],
    doc_id: int,
    logical_name: str,
    d_type: str,
    text_content: str,
    ev: Any,
    resolved_tid: Optional[int],
    resolved_label: str,
    roster: List[Dict[str, Any]],
    model_manager: OllamaModelManager,
    policy_ver: str,
    use_cache: bool = True,
    model_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Run independent LLM semantic intent validation for a WITHDRAWAL_REQUESTED event and record an execution trace."""
    tr_row = next((r for r in roster if resolved_tid is not None and int(r["id"]) == int(resolved_tid)), None)
    resolved_trainee = {
        "trainee_code": str(tr_row.get("trainee_code") or "") if tr_row else "",
        "full_name": str(tr_row.get("full_name") or "") if tr_row else "",
        "email": str(tr_row.get("email") or "") if tr_row else "",
        "raw_entity_ref": ev.raw_entity_ref,
    }
    comm_meta = {
        "doc_type": d_type,
        "sender_email": str(ev.values.get("sender_email") or ""),
        "document_date": str(ev.effective_date or ""),
    }
    sem_res = validate_semantic_intent(
        source_text=text_content,
        extracted_event_type=ev.event_type,
        supporting_quote=ev.supporting_quote,
        model_manager=model_manager,
        domain="withdrawal",
        resolved_trainee=resolved_trainee,
        communication_metadata=comm_meta,
        policy_version=policy_ver,
        use_cache=use_cache,
        model_override=model_override,
    )
    outcome = str(sem_res.get("validation_outcome") or "VALIDATION_FAILED")
    if outcome == "VERIFIED_EXPLICIT_WITHDRAWAL":
        proc_status = "CACHED_OLLAMA" if (sem_res.get("cache_hit") and not sem_res.get("is_live_llm")) else "OK"
    elif outcome in {"REJECTED_AMBIGUOUS_OR_NON_WITHDRAWAL", "DISAGREEMENT_FLAGGED"}:
        proc_status = "DISAGREEMENT"
    elif sem_res.get("ollama_offline"):
        proc_status = "OLLAMA_OFFLINE"
    else:
        proc_status = "FAILED"

    trace_id = record_agent_trace(
        db,
        run_id=run_id,
        project_id=project_id,
        job_id=job_id,
        processing_stage="semantic_intent_validation",
        agent_name=sem_res["agent_name"],
        agent_version=sem_res["agent_version"],
        model_id=str(sem_res["model_id"]),
        model_digest=str(sem_res.get("model_digest", "")),
        prompt_version=str(sem_res["prompt_version"]),
        schema_version=str(sem_res["schema_version"]),
        input_reference=f"doc:{doc_id}:{logical_name}",
        input_summary=f"Semantic intent validation for {ev.event_type} ({resolved_label})",
        output_payload={
            "original_extracted_intent": sem_res["original_extracted_intent"],
            "validated_intent": sem_res["validated_intent"],
            "actual_model_used": sem_res["model_id"],
            "supporting_evidence": sem_res.get("supporting_quote", ""),
            "contradictory_evidence": sem_res.get("contradictory_quote", ""),
            "validation_outcome": outcome,
            "disagreement": bool(sem_res.get("disagreement")),
            "concise_explanation": sem_res.get("concise_explanation", ""),
            "clarification_question": sem_res.get("clarification_question", ""),
            "deterministic_rule_results": sem_res.get("deterministic_rule_results", {}),
            "required_human_action": sem_res.get("required_human_action", ""),
            "processing_time_ms": int(sem_res.get("duration_ms", 0)),
            "cache_hit": bool(sem_res.get("cache_hit")),
        },
        validation_results=sem_res.get("validation_results", []),
        retry_count=int(sem_res.get("retry_count", 0)),
        processing_status=proc_status,
        human_review_required=True,
        cache_hit=bool(sem_res.get("cache_hit")),
        is_live_llm=bool(sem_res.get("is_live_llm")),
        execution_duration_ms=int(sem_res.get("duration_ms", 0)),
        error_category=sem_res.get("error_category"),
        error_message=sem_res.get("error_message"),
        thinking_enabled=False,
        context_length=sem_res.get("context_length"),
        max_output_tokens=sem_res.get("max_output_tokens"),
        params_used=sem_res.get("params_used"),
    )

    sem_record = {
        "validation_outcome": outcome,
        "original_extracted_intent": sem_res["original_extracted_intent"],
        "validated_intent": sem_res["validated_intent"],
        "supports_extracted_event": bool(sem_res.get("supports_extracted_event")),
        "disagreement": bool(sem_res.get("disagreement")),
        "verified_by_llm": bool(sem_res.get("verified_by_llm")),
        "ollama_offline": bool(sem_res.get("ollama_offline")),
        "model_id": sem_res["model_id"],
        "model_digest": sem_res.get("model_digest", ""),
        "cache_hit": bool(sem_res.get("cache_hit")),
        "supporting_quote": sem_res.get("supporting_quote", ""),
        "contradictory_quote": sem_res.get("contradictory_quote", ""),
        "concise_explanation": sem_res.get("concise_explanation", ""),
        "clarification_question": sem_res.get("clarification_question", ""),
        "required_human_action": sem_res.get("required_human_action", ""),
        "deterministic_rule_results": sem_res.get("deterministic_rule_results", {}),
        "semantic_result": sem_res.get("semantic_result"),
        "error_category": sem_res.get("error_category"),
        "error_message": sem_res.get("error_message"),
        "trace_id": trace_id,
    }
    ev.values["semantic_validation"] = sem_record
    ev.review_required = True

    if outcome == "VERIFIED_EXPLICIT_WITHDRAWAL":
        ev.certainty = "CONFIRMED"
    elif outcome == "PENDING_SEMANTIC_VALIDATION":
        # Preserve CONFIRMED only if conservative deterministic pre-check passed (still gated in review_service!)
        pre_ok = bool(sem_res.get("deterministic_rule_results", {}).get("conservative_precheck_passed"))
        if not pre_ok or ev.certainty != "CONFIRMED":
            ev.certainty = "UNCONFIRMED"
    else:
        # Disagreement, non-withdrawal intent, or validation failure MUST NOT remain CONFIRMED
        ev.certainty = "UNCONFIRMED"

    return sem_record


def _open_withdrawal_review_item(
    db: Database,
    *,
    project_id: int,
    doc_id: int,
    ev: Any,
    resolved_tid: Optional[int],
    resolved_label: str,
    sem_record: Dict[str, Any],
) -> Tuple[bool, int]:
    """Route a WITHDRAWAL_REQUESTED event conservatively based on independent semantic intent validation."""
    outcome = str(sem_record.get("validation_outcome") or "VALIDATION_FAILED")
    validated_intent = str(sem_record.get("validated_intent") or "UNKNOWN_INTENT")
    expl = str(sem_record.get("concise_explanation") or "").strip()
    clar_q = str(sem_record.get("clarification_question") or "").strip()
    contra_q = str(sem_record.get("contradictory_quote") or "").strip()
    det_pre_ok = bool((sem_record.get("deterministic_rule_results") or {}).get("conservative_precheck_passed"))

    if resolved_tid is not None and outcome == "VERIFIED_EXPLICIT_WITHDRAWAL":
        return open_review_item(
            db,
            project_id=project_id,
            category="DROPOUT_CONFIRMATION",
            severity="CRITICAL",
            title=f"Confirm written withdrawal: {resolved_label}",
            description=(
                f"Written withdrawal received on {ev.effective_date} and independently verified as "
                f"EXPLICIT_WITHDRAWAL by {sem_record.get('model_id')}. {expl} "
                "Requires explicit coordinator confirmation (DR-02). Training fees remain non-refundable (PR-06)."
            ),
            entity_type="trainee",
            entity_id=str(resolved_tid),
            source_document_id=doc_id,
            evidence_quote=ev.supporting_quote,
            idempotency_key=f"drop_written:{project_id}:{resolved_tid}",
            options=[
                {"action": "CONFIRM_DROPOUT", "label": "Confirm DROPPED (no fee refund)", "payload": {"reason": "Verified written withdrawal"}},
                {"action": "CONTINUE_TRAINING", "label": "Keep enrolled / hold"},
                {"action": "REQUEST_MORE_INFO", "label": "Request clarification from trainee"},
                {"action": "DISMISS", "label": "Dismiss"},
            ],
        )

    if resolved_tid is not None and outcome == "PENDING_SEMANTIC_VALIDATION" and det_pre_ok and ev.certainty == "CONFIRMED":
        return open_review_item(
            db,
            project_id=project_id,
            category="DROPOUT_CONFIRMATION",
            severity="CRITICAL",
            title=f"Confirm written withdrawal (semantic validation pending): {resolved_label}",
            description=(
                f"Written withdrawal received on {ev.effective_date}. Local Ollama was offline so semantic intent "
                "validation is PENDING_SEMANTIC_VALIDATION. Retry validation when Ollama is online, or confirm ONLY "
                "with explicit authorized manual verification (DR-01a / DR-02). Training fees remain non-refundable (PR-06)."
            ),
            entity_type="trainee",
            entity_id=str(resolved_tid),
            source_document_id=doc_id,
            evidence_quote=ev.supporting_quote,
            idempotency_key=f"drop_written:{project_id}:{resolved_tid}",
            options=[
                {"action": "CONFIRM_DROPOUT", "label": "Confirm DROPPED (requires manual verification note)", "payload": {"reason": "Written withdrawal email"}},
                {"action": "REQUEST_MORE_INFO", "label": "Retry semantic validation / verify with trainee"},
                {"action": "DISMISS", "label": "Hold / verify with trainee"},
            ],
        )

    # Disagreement, conditional/enquiry/temporary/continuing/third-party/retracted intent, offline ambiguous text, or validation failure:
    # NEVER open DROPOUT_CONFIRMATION — preserve source evidence and open UNCERTAIN_EVENT for clarification/review!
    contra_part = f' Contradictory quote: "{contra_q}".' if contra_q else ""
    clar_part = f" Suggested clarification: {clar_q}" if clar_q else ""
    disagree_tag = "Disagreement flagged between extraction and semantic validation. " if sem_record.get("disagreement") else ""
    return open_review_item(
        db,
        project_id=project_id,
        category="UNCERTAIN_EVENT",
        severity="HIGH",
        title=f"Unverified withdrawal communication ({validated_intent}): {resolved_label}",
        description=(
            f"{disagree_tag}Semantic validation outcome: {outcome} (intent={validated_intent}). "
            f"{expl}{contra_part}{clar_part} Dropout confirmation is blocked until verified explicit withdrawal evidence exists."
        ),
        entity_type="trainee",
        entity_id=str(resolved_tid) if resolved_tid is not None else None,
        source_document_id=doc_id,
        evidence_quote=ev.supporting_quote,
        idempotency_key=f"uncertain_wd:{project_id}:{resolved_tid or ev.raw_entity_ref.lower()}:{doc_id}",
        options=[
            {"action": "CONTINUE_TRAINING", "label": "Keep trainee active / continuing training"},
            {"action": "REQUEST_MORE_INFO", "label": "Request written clarification from trainee"},
            {"action": "DISMISS", "label": "Mark reviewed (no withdrawal)"},
        ],
    )


def recalculate_project_states(db: Database, project_id: int, project_date: str, policy: Dict[str, Any]) -> Dict[str, Any]:
    """Recompute attendance ratios (basis points), test eligibility, certification eligibility, and valid overall lifecycle transitions."""
    min_att_default = int(policy.get("min_attendance_pct", 80))
    policy_ver = str(policy.get("version_tag", "v1.0.0-abc-default"))
    now = utc_now_iso()
    transitions_applied = 0
    regression_reviews = 0

    with db.read() as conn:
        proj = dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        active_pv_id = proj.get("active_plan_version_id")
        if active_pv_id:
            active_tracks = rows_to_dicts(conn.execute(
                """
                SELECT tt.*, pvt.payer AS active_payer, pvt.certification_required AS active_cert
                FROM plan_version_tracks pvt JOIN training_tracks tt ON tt.id = pvt.training_track_id
                WHERE pvt.plan_version_id = ?
                """,
                (active_pv_id,),
            ).fetchall())
        else:
            active_tracks = rows_to_dicts(conn.execute(
                "SELECT *, payer AS active_payer, certification_required AS active_cert FROM training_tracks WHERE project_id = ? AND is_required = 1",
                (project_id,),
            ).fetchall())

        trainees = rows_to_dicts(conn.execute(
            """
            SELECT t.id, t.trainee_code, t.full_name, pm.overall_stage
            FROM trainees t JOIN project_memberships pm ON pm.trainee_id = t.id AND pm.project_id = t.project_id
            WHERE t.project_id = ?
            """,
            (project_id,),
        ).fetchall())
        sessions_rows = rows_to_dicts(conn.execute(
            "SELECT training_track_id, vendor_batch_id, session_date FROM training_sessions WHERE project_id = ? ORDER BY session_date ASC",
            (project_id,),
        ).fetchall())
        att_rows = rows_to_dicts(conn.execute(
            "SELECT * FROM attendance_records WHERE project_id = ? AND record_state IN ('ACCEPTED','CONFLICTED') ORDER BY id ASC",
            (project_id,),
        ).fetchall())
        attempt_rows = rows_to_dicts(conn.execute(
            "SELECT * FROM assessment_attempts WHERE project_id = ? ORDER BY attempt_number ASC, id ASC",
            (project_id,),
        ).fetchall())
        cert_rows = rows_to_dicts(conn.execute(
            "SELECT * FROM certification_records WHERE project_id = ?",
            (project_id,),
        ).fetchall())
        existing_tts = rows_to_dicts(conn.execute(
            "SELECT * FROM trainee_track_states WHERE project_id = ?",
            (project_id,),
        ).fetchall())
        explicit_nc_tids = {
            int(r["entity_id"])
            for r in conn.execute(
                """
                SELECT entity_id FROM review_items
                WHERE project_id = ? AND entity_type = 'trainee' AND status = 'RESOLVED'
                  AND (resolution_json LIKE '%"MARK_NOT_CLEARED"%' OR resolution_json LIKE '%"REJECT_EXPLANATION"%')
                """,
                (project_id,),
            ).fetchall()
            if str(r["entity_id"] or "").isdigit()
        }
        alloc_cert_dates = {
            int(r["training_track_id"]): r["cert_exam_date"]
            for r in conn.execute(
                """
                SELECT va.training_track_id, vb.cert_exam_date
                FROM vendor_allocations va JOIN vendor_batches vb ON vb.id = va.vendor_batch_id
                WHERE va.plan_version_id = ? AND va.allocation_status = 'ACTIVE'
                """,
                (active_pv_id or -1,),
            ).fetchall()
            if r["cert_exam_date"]
        }

    # Index sessions both by (track_id, vendor_batch_id) for accurate multi-batch denominators and by track_id fallback
    sessions_by_track_batch: Dict[Tuple[int, int], List[str]] = {}
    sessions_by_track: Dict[int, List[str]] = {}
    for s in sessions_rows:
        tk_id = int(s["training_track_id"])
        sd_str = str(s["session_date"])
        if sd_str not in sessions_by_track.setdefault(tk_id, []):
            sessions_by_track[tk_id].append(sd_str)
        if s.get("vendor_batch_id") is not None:
            key_tb = (tk_id, int(s["vendor_batch_id"]))
            if sd_str not in sessions_by_track_batch.setdefault(key_tb, []):
                sessions_by_track_batch[key_tb].append(sd_str)

    att_by_key: Dict[Tuple[int, int], Dict[str, List[Dict[str, Any]]]] = {}
    for ar in att_rows:
        key = (int(ar["trainee_id"]), int(ar["training_track_id"]))
        att_by_key.setdefault(key, {}).setdefault(str(ar["session_date"]), []).append(ar)

    attm_by_key: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    for at in attempt_rows:
        attm_by_key.setdefault((int(at["trainee_id"]), int(at["training_track_id"])), []).append(at)

    cert_by_key = {(int(c["trainee_id"]), int(c["training_track_id"])): c for c in cert_rows}
    tts_by_key = {(int(x["trainee_id"]), int(x["training_track_id"])): x for x in existing_tts}

    updates_tts: List[Tuple[Any, ...]] = []
    updates_cert: List[Tuple[Any, ...]] = []
    stage_changes: List[Tuple[int, str, str, str]] = []
    regress_items: List[Tuple[int, str, str]] = []

    for tr in trainees:
        tid = int(tr["id"])
        cur_stage = tr["overall_stage"]
        if cur_stage == "DROPPED":
            continue

        derived_tracks_view: List[Dict[str, Any]] = []
        for tk in active_tracks:
            track_id = int(tk["id"])
            cert_req = bool(tk["active_cert"])
            min_att = int(tk.get("min_attendance_pct") or min_att_default)

            prev_tts = tts_by_key.get((tid, track_id))
            assigned_bid = int(prev_tts["vendor_batch_id"]) if (prev_tts and prev_tts.get("vendor_batch_id") is not None) else None
            if assigned_bid is not None and (track_id, assigned_bid) in sessions_by_track_batch:
                held_dates = sessions_by_track_batch[(track_id, assigned_bid)]
            elif assigned_bid is not None and any(k[0] == track_id for k in sessions_by_track_batch):
                # Multi-batch track where only another sibling batch has held sessions so far
                held_dates = []
            else:
                held_dates = sessions_by_track.get(track_id, [])
            sessions_held = len(held_dates)

            enrol_eff = (prev_tts.get("enrolled_effective_date") if prev_tts else None) or ""
            sessions_enrolled = sum(1 for d in held_dates if (not enrol_eff or d >= enrol_eff)) if held_dates else 0

            per_date = att_by_key.get((tid, track_id), {})
            present = absent = missing = conflicted = excused = 0
            for d in held_dates:
                recs = per_date.get(d, [])
                if not recs:
                    continue
                if any(r["record_state"] == "CONFLICTED" or r["status"] == "CONFLICTED" for r in recs):
                    conflicted += 1
                else:
                    st = recs[-1]["status"]
                    if st == "PRESENT":
                        present += 1
                    elif st == "ABSENT":
                        absent += 1
                    elif st == "MISSING_FROM_REGISTER":
                        missing += 1
                    elif st == "EXCUSED":
                        excused += 1

            eff_held = max(0, sessions_held - excused)
            eff_enrolled = max(0, sessions_enrolled - excused)
            pct_held_bp, pct_enrol_bp, elig_status, _ = evaluate_attendance_eligibility(
                sessions_held=eff_held,
                sessions_enrolled=eff_enrolled,
                sessions_present=present,
                sessions_missing=missing,
                sessions_conflicted=conflicted,
                min_attendance_pct=min_att,
                policy_version=policy_ver,
            )

            # Assessment state machine — NEVER mark NOT_CLEARED while retest is PENDING_REVIEW without explicit reviewer sign-off!
            attempts = attm_by_key.get((tid, track_id), [])
            primary = next((a for a in attempts if int(a["attempt_number"]) == 1), None)
            retest = next((a for a in attempts if int(a["attempt_number"]) == 2), None)
            retest_outcome = str(retest["outcome"]).upper() if retest else ""
            ast = "NOT_STARTED"
            if (
                prev_tts
                and prev_tts.get("assessment_state") == "NOT_CLEARED"
                and (tid in explicit_nc_tids or retest_outcome == "FAIL")
            ):
                ast = "NOT_CLEARED"
            else:
                if primary:
                    p_out = str(primary["outcome"]).upper()
                    if p_out == "PASS":
                        ast = "PASSED"
                    elif p_out == "FAIL":
                        ast = "FAILED_AWAITING_RETEST"
                    elif p_out == "ABSENT":
                        ast = "ABSENT_AWAITING_REVIEW"
                if retest:
                    if retest_outcome == "PASS":
                        ast = "RETEST_PASSED"
                    elif retest_outcome == "FAIL":
                        ast = "RETEST_FAILED"
                    elif retest_outcome in {"ABSENT", "PENDING_REVIEW", "EXCUSED_ABSENCE"}:
                        ast = "RETEST_ABSENT_REVIEW"

            # Certification state machine (TR-04: requires PASS/RETEST_PASSED first!)
            c_rec = cert_by_key.get((tid, track_id))
            if not cert_req:
                c_state = "NOT_REQUIRED"
            elif c_rec and c_rec["status"] in {"PASSED", "FAILED", "SAT_PENDING_RESULT"}:
                c_state = c_rec["status"]
            else:
                chk = validate_certification_attempt(ast, True)
                if chk.allowed:
                    c_exam_date = alloc_cert_dates.get(track_id)
                    c_state = "SCHEDULED" if c_exam_date else "ELIGIBLE"
                else:
                    c_state = "NOT_ELIGIBLE"
                updates_cert.append((project_id, tid, track_id, alloc_cert_dates.get(track_id), c_state, now))

            # Track state
            if ast == "NOT_CLEARED" or ast == "RETEST_FAILED" or c_state == "FAILED":
                t_state = "FAILED_NOT_CLEARED"
            elif ast in {"PASSED", "RETEST_PASSED"}:
                if cert_req:
                    t_state = "CERTIFIED" if c_state == "PASSED" else "CERTIFICATION_PENDING"
                else:
                    t_state = "COMPLETED"
            elif ast in {"FAILED_AWAITING_RETEST", "RETEST_ABSENT_REVIEW"}:
                t_state = "RETEST_PENDING"
            elif missing > 0 and present == 0 and absent == 0:
                t_state = "ENROLMENT_ISSUE"
            elif present > 0 or absent > 0 or conflicted > 0:
                t_state = "IN_TRAINING"
            else:
                t_state = "ENROLLED"

            prev_enrol = (prev_tts.get("enrolment_status") if prev_tts else None) or "PENDING"
            if prev_enrol == "CONFIRMED":
                enrol_st = "CONFIRMED"
            elif missing > 0 and present == 0 and absent == 0:
                enrol_st = "DELAYED_ISSUE"
            else:
                enrol_st = prev_enrol
            updates_tts.append((
                t_state, enrol_st, sessions_held, sessions_enrolled, present, absent, missing, conflicted,
                pct_held_bp, pct_enrol_bp, elig_status, ast, c_state, now, project_id, tid, track_id,
            ))
            derived_tracks_view.append({
                "skill": tk["skill"],
                "certification_required": cert_req,
                "sessions_present": present,
                "sessions_absent": absent,
                "track_state": t_state,
                "assessment_state": ast,
                "certification_state": c_state,
            })

        target_stage, reason, reg_review = compute_derived_overall_stage(cur_stage, derived_tracks_view)
        if reg_review:
            regress_items.append((tid, f"{tr['trainee_code']} {tr['full_name']}", reason))
        elif target_stage != cur_stage:
            steps = step_sequence_to_stage(cur_stage, target_stage)
            prev_s = cur_stage
            for nxt_s in steps:
                stage_changes.append((tid, prev_s, nxt_s, reason))
                prev_s = nxt_s

    with db.write() as conn:
        for row_u in updates_tts:
            conn.execute(
                """
                UPDATE trainee_track_states
                SET track_state = ?, enrolment_status = ?, sessions_held = ?, sessions_enrolled = ?,
                    sessions_present = ?, sessions_absent = ?, sessions_missing = ?, sessions_conflicted = ?,
                    attendance_pct_bp = ?, attendance_enrolled_pct_bp = ?, eligibility_status = ?,
                    assessment_state = ?, certification_state = ?, updated_at = ?
                WHERE project_id = ? AND trainee_id = ? AND training_track_id = ?
                """,
                row_u,
            )
        for cu in updates_cert:
            conn.execute(
                """
                INSERT INTO certification_records (project_id, trainee_id, training_track_id, exam_date, status, sat_exam, fee_charged, updated_at)
                VALUES (?, ?, ?, ?, ?, 0, 0, ?)
                ON CONFLICT(project_id, trainee_id, training_track_id)
                DO UPDATE SET exam_date = COALESCE(excluded.exam_date, certification_records.exam_date),
                              status = CASE WHEN certification_records.status IN ('PASSED','FAILED','SAT_PENDING_RESULT') THEN certification_records.status ELSE excluded.status END,
                              updated_at = excluded.updated_at
                """,
                cu,
            )
        for tid, from_s, to_s, reason in stage_changes:
            conn.execute(
                "UPDATE project_memberships SET overall_stage = ?, stage_updated_at = ? WHERE project_id = ? AND trainee_id = ?",
                (to_s, now, project_id, tid),
            )
            conn.execute(
                """
                INSERT INTO trainee_stage_history (project_id, trainee_id, from_stage, to_stage, reason, effective_at, recorded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (project_id, tid, from_s, to_s, reason, project_date, now),
            )
            transitions_applied += 1

    for tid, label, reason in regress_items:
        open_review_item(
            db, project_id=project_id, category="POLICY_AMBIGUITY", severity="HIGH",
            title=f"Stage review needed for {label}",
            description=reason, entity_type="trainee", entity_id=str(tid),
            idempotency_key=f"stage_regress:{project_id}:{tid}:{active_pv_id}",
            options=[{"action": "DISMISS", "label": "Keep current stage"}],
        )
        regression_reviews += 1

    return {"transitions_applied": transitions_applied, "regression_reviews": regression_reviews}


def _update_source_doc_status_and_diagnostics(
    db: Database,
    doc_id: int,
    extraction_status: str,
    diagnostics: Dict[str, Any],
) -> None:
    """Persist granular extraction_status and diagnostics without failing on pre-008 DBs."""
    now = utc_now_iso()
    diag_json = json.dumps(diagnostics, default=str)
    with db.write() as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(source_documents)").fetchall()}
        if "processing_diagnostics_json" in cols and "last_processed_at" in cols:
            conn.execute(
                """
                UPDATE source_documents
                SET extraction_status = ?, processing_diagnostics_json = ?, last_processed_at = ?
                WHERE id = ?
                """,
                (extraction_status, diag_json, now, doc_id),
            )
        else:
            row = conn.execute("SELECT metadata_json FROM source_documents WHERE id = ?", (doc_id,)).fetchone()
            meta = json.loads((row["metadata_json"] if row else None) or "{}")
            meta["processing_diagnostics"] = diagnostics
            meta["last_processed_at"] = now
            conn.execute(
                "UPDATE source_documents SET extraction_status = ?, metadata_json = ? WHERE id = ?",
                (extraction_status, json.dumps(meta, default=str), doc_id),
            )


def _apply_extracted_events_for_document(
    db: Database,
    *,
    config: RelayConfig,
    model_manager: OllamaModelManager,
    run_id: str,
    project_id: int,
    job_id: Optional[str],
    doc_id: int,
    logical_name: str,
    d_type: str,
    text_content: str,
    eff_date: str,
    proj: Dict[str, Any],
    client: Dict[str, Any],
    active_pv: Optional[Dict[str, Any]],
    roster: List[Dict[str, Any]],
    aliases: List[Dict[str, Any]],
    allocs: List[Dict[str, Any]],
    policy: Dict[str, Any],
    policy_ver: str,
    ext_res: Dict[str, Any],
    temporal_context: Optional[Dict[str, Any]] = None,
    generate_daily_drafts: bool = True,
    use_cache: bool = True,
    model_override: Optional[str] = None,
    allow_reprocess_existing: bool = False,
) -> Dict[str, Any]:
    """Shared deterministic event persistence, plan/vendor/consent reconciliation, and honest status classification.

    Used identically by run_daily_batch, reprocess_source_document, and recover_project_documents.
    """
    extracted_items: List[ExtractedEventItem] = list(ext_res["extractor_output"].events)
    now = utc_now_iso()
    events_created = 0
    events_applied = 0
    skipped_dups = 0
    reviews_opened = 0
    drafts_created = 0
    consents_applied = 0
    consents_deferred = 0
    vendor_updates_applied = 0
    plan_revision_created = False
    plan_revision_failed = False
    plan_change_proposed: Optional[Dict[str, Any]] = None
    refreshed_versions: List[int] = []
    warnings: List[str] = list(ext_res.get("warnings") or [])
    errors: List[str] = []
    touched_consents = False

    for ev in extracted_items:
        resolved_tid: Optional[int] = None
        resolved_label = ev.raw_entity_ref
        id_match = None
        if ev.entity_type == "trainee" and ev.raw_entity_ref and ev.raw_entity_ref != "UNKNOWN":
            id_match = resolve_trainee_identity(
                roster=roster,
                aliases=aliases,
                email=ev.values.get("sender_email"),
                name=ev.raw_entity_ref,
            )
            if id_match.status == "MATCHED":
                resolved_tid = id_match.trainee_id
                resolved_label = f"{id_match.trainee_code} {id_match.matched_name}"

        sem_record: Optional[Dict[str, Any]] = None
        if ev.event_type == "WITHDRAWAL_REQUESTED":
            sem_record = _run_withdrawal_semantic_validation(
                db,
                run_id=run_id,
                project_id=project_id,
                job_id=job_id,
                doc_id=doc_id,
                logical_name=logical_name,
                d_type=d_type,
                text_content=text_content,
                ev=ev,
                resolved_tid=resolved_tid,
                resolved_label=resolved_label,
                roster=roster,
                model_manager=model_manager,
                policy_ver=policy_ver,
                use_cache=use_cache,
                model_override=model_override,
            )

        canon_key_raw = f"{project_id}|{ev.event_type}|{resolved_tid or ev.raw_entity_ref.lower()}|{ev.effective_date}|{ev.supporting_quote[:80].lower()}"
        canon_key = hashlib.sha256(canon_key_raw.encode("utf-8")).hexdigest()[:32]
        ev_state = (
            "UNCONFIRMED" if ev.certainty in {"HYPOTHETICAL", "FUTURE", "RUMOUR", "UNCONFIRMED"}
            else ("NEEDS_REVIEW" if ev.review_required else "VALIDATED")
        )
        updated_existing = False
        with db.write() as conn:
            existing_ev = conn.execute("SELECT id FROM update_events WHERE canonical_event_key = ?", (canon_key,)).fetchone()
            if existing_ev:
                skipped_dups += 1
                if ev.event_type == "WITHDRAWAL_REQUESTED" and sem_record is not None:
                    conn.execute(
                        "UPDATE update_events SET payload_json = ?, certainty = ?, event_state = ?, review_required = ? WHERE id = ?",
                        (json.dumps(ev.values, default=str), ev.certainty, ev_state, 1 if ev.review_required else 0, int(existing_ev["id"])),
                    )
                    updated_existing = True
                elif not allow_reprocess_existing:
                    continue
            else:
                cur_ev = conn.execute(
                    """
                    INSERT INTO update_events (
                        project_id, run_id, canonical_event_key, event_type, entity_type,
                        entity_id, raw_entity_ref, effective_at, payload_json, certainty,
                        event_state, confidence_estimate, review_required, source_document_id, ingested_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        project_id, run_id, canon_key, ev.event_type, ev.entity_type,
                        str(resolved_tid) if resolved_tid is not None else ev.raw_entity_ref,
                        ev.raw_entity_ref, ev.effective_date or eff_date, json.dumps(ev.values, default=str),
                        ev.certainty, ev_state, ev.confidence_estimate, 1 if ev.review_required else 0, doc_id, now,
                    ),
                )
                ev_id = int(cur_ev.lastrowid)
                conn.execute(
                    "INSERT INTO event_evidence (event_id, source_document_id, source_location, supporting_quote, verified_in_source) VALUES (?, ?, ?, ?, 1)",
                    (ev_id, doc_id, ev.source_location, ev.supporting_quote),
                )
                events_created += 1

        # Route each canonical event type deterministically — idempotent even on recovery!
        if ev.event_type == "SUSPECTED_DROPOUT":
            cand_opts = []
            if id_match and id_match.status == "AMBIGUOUS":
                desc = f"Unconfirmed hearsay note: \"{ev.supporting_quote}\". Also ambiguous name '{ev.raw_entity_ref}' ({id_match.reason}). No trainee stage changed."
                cand_opts = [
                    {"action": "DISMISS", "label": f"Keep active — verify with {c['trainee_code']} {c['full_name']}"}
                    for c in id_match.candidates[:2]
                ]
            else:
                desc = f"Unconfirmed hearsay: \"{ev.supporting_quote}\". Handbook DR-01 prohibits dropping based on hearsay."
            cand_opts.append({"action": "DISMISS", "label": "Mark rumour reviewed (no drop)"})
            is_nr, _ = open_review_item(
                db, project_id=project_id, category="UNCERTAIN_EVENT", severity="HIGH",
                title=f"Unconfirmed dropout rumour: '{ev.raw_entity_ref}' ({eff_date})",
                description=desc, entity_type="trainee",
                entity_id=str(resolved_tid) if resolved_tid else None,
                source_document_id=doc_id, evidence_quote=ev.supporting_quote,
                idempotency_key=f"rumour_drop:{project_id}:{ev.raw_entity_ref.lower()}:{eff_date}",
                options=cand_opts,
            )
            reviews_opened += int(is_nr)

        elif ev.event_type == "POSSIBLE_ABSENCE":
            pass

        elif ev.event_type == "WITHDRAWAL_REQUESTED":
            if not existing_ev or updated_existing or allow_reprocess_existing:
                is_nr, _ = _open_withdrawal_review_item(
                    db,
                    project_id=project_id,
                    doc_id=doc_id,
                    ev=ev,
                    resolved_tid=resolved_tid,
                    resolved_label=resolved_label,
                    sem_record=sem_record or {},
                )
                reviews_opened += int(is_nr)

        elif ev.event_type in {"CONTACT_ATTEMPTED", "CONTACT_RECEIVED"} and resolved_tid is not None:
            direction = "INBOUND" if ev.event_type == "CONTACT_RECEIVED" else "OUTBOUND"
            channel = str(ev.values.get("channel") or "whatsapp")
            deliv = "REPLIED" if direction == "INBOUND" else str(ev.values.get("delivery_status") or "NO_REPLY")
            if direction == "OUTBOUND" and not ev.values.get("is_nudge", True):
                continue
            idem_c = f"contact:{project_id}:{resolved_tid}:{direction}:{channel}:{ev.effective_date}:{ev.supporting_quote[:25]}"
            with db.write() as conn:
                cur_c = conn.execute(
                    """
                    INSERT OR IGNORE INTO contact_events (project_id, trainee_id, direction, channel, delivery_status, summary, source_document_id, effective_at, idempotency_key)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (project_id, resolved_tid, direction, channel, deliv, ev.supporting_quote[:240], doc_id, ev.effective_date, idem_c),
                )
                if cur_c.rowcount > 0:
                    events_applied += 1

        elif ev.event_type == "TRAINING_ENROLMENT" and resolved_tid is not None and ev.values.get("delayed_enrolment"):
            bc = ev.values.get("batch_code")
            m_alloc = next((a for a in allocs if bc and str(a["batch_code"]).upper() == str(bc).upper()), None)
            if m_alloc:
                resolved_date, rel_status, rel_reason = resolve_relative_enrolment_date(
                    ev.supporting_quote,
                    source_date=ev.effective_date or eff_date,
                    batch_start_date=m_alloc.get("start_date"),
                    batch_end_date=m_alloc.get("end_date"),
                    sessions_schedule=m_alloc.get("sessions_schedule"),
                    working_days=policy.get("working_days"),
                    holidays=policy.get("holidays"),
                    timezone_name=config.timezone,
                )
                if resolved_date and rel_status in {"RESOLVED_EXPLICIT", "RESOLVED_RELATIVE", "DEFAULT_SOURCE"}:
                    with db.write() as conn:
                        conn.execute(
                            "UPDATE trainee_track_states SET enrolled_effective_date = ?, updated_at = ? WHERE project_id = ? AND trainee_id = ? AND training_track_id = ?",
                            (resolved_date, now, project_id, resolved_tid, m_alloc["training_track_id"]),
                        )
                        events_applied += 1
                else:
                    is_nr, _ = open_review_item(
                        db, project_id=project_id, category="CONFLICTING_RECORD", severity="MEDIUM",
                        title=f"Confirm delayed enrolment date: {resolved_label} ({m_alloc.get('batch_code')})",
                        description=f"{rel_reason} Source quote: \"{ev.supporting_quote}\"",
                        entity_type="trainee", entity_id=str(resolved_tid),
                        source_document_id=doc_id, evidence_quote=ev.supporting_quote,
                        idempotency_key=f"delay_date_rev:{project_id}:{resolved_tid}:{m_alloc['training_track_id']}:{ev.effective_date}",
                        options=[{"action": "DISMISS", "label": "Confirm manually in trainee record"}],
                    )
                    reviews_opened += int(is_nr)

        elif ev.event_type == "EXCUSED_ABSENCE_CLAIM" and resolved_tid is not None and ev.values.get("affects_retest"):
            is_nr, _ = open_review_item(
                db, project_id=project_id, category="POLICY_AMBIGUITY", severity="HIGH",
                title=f"Medical excuse claim for missed retest: {resolved_label}",
                description=f"Coordinator note cites doctor's appointment / slip: \"{ev.supporting_quote}\". Verify slip before granting reschedule or marking NOT_CLEARED.",
                entity_type="trainee", entity_id=str(resolved_tid),
                source_document_id=doc_id, evidence_quote=ev.supporting_quote,
                idempotency_key=f"exc_retest:{project_id}:{resolved_tid}",
                options=[
                    {"action": "ALLOW_EXCUSED_RETEST_RESCHEDULE", "label": "Approve excused retest reschedule"},
                    {"action": "MARK_NOT_CLEARED", "label": "Mark NOT_CLEARED (strict PR-07)"},
                ],
            )
            reviews_opened += int(is_nr)

        elif ev.event_type == "ATTENDANCE_REPORTED" and id_match and id_match.status == "AMBIGUOUS":
            is_nr, _ = open_review_item(
                db, project_id=project_id, category="AMBIGUOUS_IDENTITY", severity="MEDIUM",
                title=f"Ambiguous name '{ev.raw_entity_ref}' in note ({eff_date})",
                description=f"{id_match.reason} Quote: \"{ev.supporting_quote}\". Cross-check against vendor attendance sheets.",
                source_document_id=doc_id, evidence_quote=ev.supporting_quote,
                idempotency_key=f"amb_note:{project_id}:{ev.raw_entity_ref.lower()}:{eff_date}",
                options=[{"action": "DISMISS", "label": "Verified against vendor attendance sheet"}],
            )
            reviews_opened += int(is_nr)

        elif ev.event_type in {"CONSENT_GIVEN", "CONSENT_REFUSED", "CONSENT_WITHDRAWN", "CONSENT_UNCONFIRMED"}:
            if resolved_tid is None:
                cand_opts = []
                if id_match and getattr(id_match, "candidates", None):
                    cand_opts = [
                        {
                            "action": "APPROVE_ALIAS",
                            "label": f"Match to {c['trainee_code']} {c['full_name']}",
                            "payload": {"trainee_id": c["trainee_id"], "alias_text": ev.raw_entity_ref, "vendor_scope": "ANY"},
                        }
                        for c in id_match.candidates[:3]
                    ]
                cand_opts.append({"action": "DISMISS", "label": "Ignore unmatched sender"})
                is_nr, _ = open_review_item(
                    db, project_id=project_id, category="AMBIGUOUS_IDENTITY", severity="HIGH",
                    title=f"Unmatched consent sender: '{ev.raw_entity_ref}' ({eff_date})",
                    description=(
                        f"Could not uniquely match consent reply sender '{ev.raw_entity_ref}' to a roster trainee "
                        f"({id_match.reason if id_match else 'no match'}). Quote: \"{ev.supporting_quote}\""
                    ),
                    source_document_id=doc_id, evidence_quote=ev.supporting_quote,
                    idempotency_key=f"amb_cons:{project_id}:{doc_id}:{ev.raw_entity_ref.lower()}:{ev.effective_date}",
                    options=cand_opts,
                )
                reviews_opened += int(is_nr)
                continue

            c_status = str(ev.values.get("consent_status") or ev.event_type)
            q_fee_raw = ev.values.get("quoted_fee_paise")
            q_fee_paise = int(q_fee_raw) if isinstance(q_fee_raw, (int, float)) else None
            c_res = store_or_apply_trainee_consent(
                db,
                project_id=project_id,
                trainee_id=resolved_tid,
                trainee_label=resolved_label,
                skill=str(ev.values.get("skill") or ""),
                consent_status=c_status,
                channel=str(ev.values.get("channel") or "whatsapp"),
                quote=ev.supporting_quote,
                effective_at=str(ev.values.get("timestamp") or ev.effective_date or eff_date),
                source_document_id=doc_id,
                quoted_fee_paise=q_fee_paise,
            )
            if c_res.get("deferred"):
                consents_deferred += 1
                events_applied += int(bool(c_res.get("applied")))
            elif c_res.get("applied"):
                consents_applied += 1
                events_applied += 1
                touched_consents = True
            reviews_opened += int(bool(c_res.get("review_opened")))

        elif ev.event_type == "VENDOR_AVAILABILITY_CHANGED":
            v_res = reconcile_vendor_availability_event(
                db,
                project_id=project_id,
                raw_entity_ref=ev.raw_entity_ref,
                values=ev.values,
                certainty=ev.certainty,
                run_id=run_id,
            )
            if v_res.get("applied"):
                events_applied += 1
                vendor_updates_applied += max(
                    1,
                    int(v_res.get("updated_skills", 0))
                    + int(v_res.get("updated_batches", 0))
                    + len(v_res.get("refreshed_plan_versions", [])),
                )
                for vnum in v_res.get("refreshed_plan_versions", []):
                    if vnum not in refreshed_versions:
                        refreshed_versions.append(vnum)
            elif ev.certainty != "CONFIRMED":
                is_nr, _ = open_review_item(
                    db, project_id=project_id, category="UNCERTAIN_EVENT", severity="MEDIUM",
                    title=f"Tentative vendor update ({eff_date}): {ev.raw_entity_ref}",
                    description=f"Ignored non-confirmed vendor availability change ({ev.certainty}): \"{ev.supporting_quote}\"",
                    source_document_id=doc_id, evidence_quote=ev.supporting_quote,
                    idempotency_key=f"vend_uncert:{project_id}:{doc_id}:{ev.raw_entity_ref.lower()}",
                    options=[{"action": "DISMISS", "label": "Acknowledge tentative vendor note"}],
                )
                reviews_opened += int(is_nr)
            else:
                warnings.append(str(v_res.get("reason") or "Vendor update could not be matched to catalog."))

        elif ev.event_type == "CLIENT_REQUIREMENTS_CHANGED":
            if ev.certainty != "CONFIRMED":
                is_nr, _ = open_review_item(
                    db, project_id=project_id, category="UNCERTAIN_EVENT", severity="MEDIUM",
                    title=f"Unconfirmed client requirement enquiry ({eff_date})",
                    description=(
                        f"Client communication has certainty={ev.certainty}; active plan preserved and no draft revision created: "
                        f"\"{ev.supporting_quote}\""
                    ),
                    source_document_id=doc_id, evidence_quote=ev.supporting_quote,
                    idempotency_key=f"client_uncert:{project_id}:{doc_id}:{ev.supporting_quote[:40].lower()}",
                    options=[
                        {"action": "REQUEST_MORE_INFO", "label": "Request written client confirmation"},
                        {"action": "DISMISS", "label": "Ignore non-confirmed remark"},
                    ],
                )
                reviews_opened += int(is_nr)
                continue

            op_name = str(ev.values.get("operation") or ev.values.get("action") or "")
            ok_v, msg_v, pv_info = reconcile_client_requirement_change(
                db,
                project_id=project_id,
                operation=op_name,
                values=ev.values,
                certainty=ev.certainty,
                supporting_quote=ev.supporting_quote,
                effective_date=eff_date,
                source_document_id=doc_id,
                run_id=run_id,
            )
            if ok_v and pv_info and pv_info.get("plan_version_id"):
                plan_change_proposed = pv_info
                plan_revision_created = True
                events_applied += 1
                if generate_daily_drafts and active_pv:
                    pv_sum = pv_info.get("summary") or {}
                    skill_lbl = str(pv_sum.get("added_skill") or pv_sum.get("modified_skill") or ev.values.get("skill") or "Scope")
                    findings = [
                        f"- Plan v{active_pv['version_number']} remains ACTIVE (immutable per PV-01); Plan v{pv_info['version_number']} created in status {pv_info['status']}.",
                        f"- Estimated cost delta: {pv_sum.get('incremental_cost_display', 'Rs 0')} ({pv_sum.get('active_headcount', 0)} active trainees).",
                    ]
                    if pv_sum.get("schedule_note"):
                        findings.append(f"- {pv_sum['schedule_note']}")
                    for rj in (pv_sum.get("allocation") or {}).get("rejected_options", [])[:3]:
                        findings.append(f"- Rejected vendor option {rj.get('vendor_name')} ({rj.get('batch_code')}): {'; '.join(rj.get('rejection_reasons', []))}")
                    dr = run_drafter_agent(
                        purpose="PLAN_CHANGE_SUMMARY",
                        recipient_role="CLIENT",
                        recipient_name=client.get("primary_contact_name") or client["name"],
                        project_code=proj["project_code"],
                        project_title=proj["title"],
                        verified_facts={"skill": skill_lbl, "findings_text": "\n".join(findings)},
                        unresolved_items=pv_sum.get("hard_blockers", []),
                        fact_ids=[f"plan:v{pv_info['version_number']}", f"doc:{doc_id}"],
                        model_manager=model_manager,
                        policy_version=policy_ver,
                        allow_fallback=config.allow_deterministic_fallback,
                    )
                    if dr["ok"] and dr.get("draft"):
                        d_ok, _ = create_draft(
                            db, project_id=project_id, purpose="PLAN_CHANGE_SUMMARY", recipient_role="CLIENT",
                            recipient_ref=f"client:{client['id']}", recipient_name=client.get("primary_contact_name") or client["name"],
                            recipient_contact=client.get("primary_contact_email") or "",
                            subject=dr["draft"].subject, body=dr["draft"].body,
                            supporting_fact_ids=dr["draft"].supporting_fact_ids,
                            idempotency_key=f"draft_pv{pv_info['version_number']}_client:{project_id}",
                            inference_mode=dr["inference_mode"],
                        )
                        drafts_created += int(d_ok)
            else:
                plan_revision_failed = True
                errors.append(msg_v)
                is_nr, _ = open_review_item(
                    db, project_id=project_id, category="POLICY_AMBIGUITY", severity="HIGH",
                    title=f"Client requirement change failed reconciliation: {logical_name}",
                    description=f"{msg_v}. Source quote: \"{ev.supporting_quote[:250]}\"",
                    entity_type="source_document", entity_id=str(doc_id),
                    source_document_id=doc_id, evidence_quote=ev.supporting_quote,
                    idempotency_key=f"plan_rev_fail:{project_id}:{doc_id}:{ev.supporting_quote[:40].lower()}",
                    options=[{"action": "DISMISS", "label": "Resolve plan revision manually"}],
                )
                reviews_opened += int(is_nr)

    # Refresh any open proposed plan versions after consent replies arrive
    if d_type == "whatsapp_log" or touched_consents:
        with db.read() as conn:
            pend_vs = rows_to_dicts(conn.execute(
                """
                SELECT id, version_number, summary_json FROM plan_versions
                WHERE project_id = ? AND status IN ('BLOCKED','DRAFT','AWAITING_APPROVAL')
                  AND id != COALESCE(?, -1)
                ORDER BY version_number DESC
                """,
                (project_id, proj.get("active_plan_version_id")),
            ).fetchall())
        for pend_v in pend_vs:
            ps = json.loads(pend_v["summary_json"] or "{}")
            ok_r, _, _ = _refresh_proposed_version(db, project_id, int(pend_v["id"]), str(ps.get("proposed_payer") or "UNKNOWN"), run_id=run_id)
            if ok_r and int(pend_v["version_number"]) not in refreshed_versions:
                refreshed_versions.append(int(pend_v["version_number"]))

    # Determine honest granular document extraction_status
    if plan_revision_failed:
        doc_status = "PLAN_REVISION_FAILED"
    elif ext_res.get("validation_results") and any(
        isinstance(vr, dict) and vr.get("status") == "FAILED" for vr in ext_res["validation_results"]
    ) and len(extracted_items) == 0:
        doc_status = "VALIDATION_FAILED"
    elif plan_revision_created:
        doc_status = "PLAN_REVISION_GENERATED"
    elif len(extracted_items) == 0:
        doc_status = "NO_ACTIONABLE_EVENTS"
        if ext_res.get("empty_extraction_suspect") and d_type == "client_email":
            is_nr, _ = open_review_item(
                db, project_id=project_id, category="UNCERTAIN_EVENT", severity="HIGH",
                title=f"No events extracted from client email: {logical_name}",
                description=(
                    f"Extractor returned 0 actionable events despite requirement/change keywords in '{logical_name}'. "
                    "Review document or re-extract without cache."
                ),
                entity_type="source_document", entity_id=str(doc_id),
                source_document_id=doc_id, evidence_quote=text_content[:250],
                idempotency_key=f"empty_client:{project_id}:{doc_id}",
                options=[{"action": "DISMISS", "label": "Acknowledge informational email"}],
            )
            reviews_opened += int(is_nr)
    elif events_applied > 0 or vendor_updates_applied > 0:
        doc_status = "EXTRACTED_APPLIED"
    elif consents_deferred > 0 or reviews_opened > 0 or any(ev.review_required for ev in extracted_items):
        doc_status = "NEEDS_REVIEW"
    else:
        doc_status = "EXTRACTED_APPLIED"

    diagnostics = {
        "model_id": ext_res.get("model_id"),
        "prompt_version": ext_res.get("prompt_version"),
        "schema_version": ext_res.get("schema_version"),
        "inference_mode": ext_res.get("inference_mode"),
        "cache_hit": bool(ext_res.get("cache_hit")),
        "retry_count": int(ext_res.get("retry_count", 0)),
        "empty_extraction_suspect": bool(ext_res.get("empty_extraction_suspect")),
        "event_count": len(extracted_items),
        "events_created": events_created,
        "events_applied": events_applied,
        "duplicate_events_skipped": skipped_dups,
        "consents_applied": consents_applied,
        "consents_deferred": consents_deferred,
        "vendor_updates_applied": vendor_updates_applied,
        "plan_revision_created": plan_revision_created,
        "plan_version_number": plan_change_proposed.get("version_number") if plan_change_proposed else None,
        "refreshed_plan_versions": refreshed_versions,
        "plan_revision_failed": plan_revision_failed,
        "reviews_opened": reviews_opened,
        "warnings": warnings,
        "errors": errors,
        "temporal_context": temporal_context or {},
    }
    _update_source_doc_status_and_diagnostics(db, doc_id, doc_status, diagnostics)

    return {
        "extraction_status": doc_status,
        "diagnostics": diagnostics,
        "events_created": events_created,
        "events_applied": events_applied,
        "duplicate_events_skipped": skipped_dups,
        "consents_applied": consents_applied,
        "consents_deferred": consents_deferred,
        "vendor_updates_applied": vendor_updates_applied,
        "reviews_opened": reviews_opened,
        "drafts_created": drafts_created,
        "plan_change_proposed": plan_change_proposed,
        "refreshed_plan_versions": refreshed_versions,
    }


def run_daily_batch(
    *,
    db: Database,
    config: RelayConfig,
    model_manager: OllamaModelManager,
    project_id: int,
    project_date: str,
    files: List[Dict[str, Any]],  # [{"filename": str, "bytes": bytes, "logical_name": str?, "doc_type": str?, "column_mapping": dict?, "status_mapping": dict?}]
    day_label: str = "",
    job_id: Optional[str] = None,
    generate_daily_drafts: bool = True,
    progress_callback: Optional[Callable[[str, int, str], None]] = None,
) -> Dict[str, Any]:
    """Execute the deterministic 18-step day-by-day project runner on an uploaded batch of files."""
    def _emit(stage: str, pct: int, detail: str) -> None:
        if progress_callback is not None:
            try:
                progress_callback(stage, pct, detail)
            except Exception:
                pass

    t_start = time.monotonic()
    run_id = f"run_{uuid.uuid4().hex[:12]}"
    started_at = utc_now_iso()
    _emit("initializing_run", 12, f"Loading project state for {day_label or project_date}")
    policy = db.get_active_policy()
    policy_ver = str(policy.get("version_tag", "v1.0.0-abc-default"))

    with db.read() as conn:
        proj_row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj_row:
            return {"ok": False, "error": "Project not found."}
        proj = dict(proj_row)
        client = dict(conn.execute("SELECT * FROM clients WHERE id = ?", (proj["client_id"],)).fetchone())
        if not proj.get("active_plan_version_id"):
            return {
                "ok": False,
                "error": "No approved active plan exists for this project. Human approval is required before daily execution (Scenario B #3).",
            }
        active_pv = dict(conn.execute("SELECT * FROM plan_versions WHERE id = ?", (proj["active_plan_version_id"],)).fetchone())
        tracks = rows_to_dicts(conn.execute(
            """
            SELECT tt.*, pvt.payer AS active_payer, pvt.certification_required AS active_cert
            FROM plan_version_tracks pvt JOIN training_tracks tt ON tt.id = pvt.training_track_id
            WHERE pvt.plan_version_id = ?
            """,
            (active_pv["id"],),
        ).fetchall())
        allocs = rows_to_dicts(conn.execute(
            """
            SELECT va.*, tt.skill, v.vendor_code, v.vendor_name, v.contact_email, vb.batch_code, vb.start_date, vb.end_date, vb.test_day, vb.cert_exam_date
            FROM vendor_allocations va
            JOIN training_tracks tt ON tt.id = va.training_track_id
            JOIN vendors v ON v.id = va.vendor_id
            JOIN vendor_batches vb ON vb.id = va.vendor_batch_id
            WHERE va.plan_version_id = ? AND va.allocation_status = 'ACTIVE'
            """,
            (active_pv["id"],),
        ).fetchall())
        roster = rows_to_dicts(conn.execute("SELECT * FROM trainees WHERE project_id = ? ORDER BY trainee_code ASC", (project_id,)).fetchall())
        aliases = rows_to_dicts(conn.execute("SELECT * FROM trainee_aliases WHERE project_id = ?", (project_id,)).fetchall())
        known_vendors = rows_to_dicts(conn.execute("SELECT * FROM vendors WHERE project_scope IN ('GLOBAL', ?)", (proj["project_code"],)).fetchall())
        all_skills = sorted({
            str(r["skill"])
            for r in conn.execute(
                "SELECT skill FROM vendor_skills UNION SELECT skill FROM training_tracks WHERE project_id = ?",
                (project_id,),
            ).fetchall()
            if r["skill"]
        })

    # Advance simulated project clock safely (never regress backward on out-of-order late file!)
    with db.write() as conn:
        new_sim = max(str(proj["simulated_date"]), str(project_date))
        conn.execute("UPDATE projects SET simulated_date = ?, updated_at = ? WHERE id = ?", (new_sim, started_at, project_id))
        conn.execute(
            """
            INSERT INTO run_logs (id, project_id, job_id, run_type, project_date, plan_version_id, status, documents_total, started_at)
            VALUES (?, ?, ?, 'DAILY_RUN', ?, ?, 'IN_PROGRESS', ?, ?)
            """,
            (run_id, project_id, job_id, project_date, active_pv["id"], len(files), started_at),
        )

    docs_processed = 0
    docs_duplicate = 0
    docs_quarantined = 0
    events_created = 0
    events_applied = 0
    reviews_opened = 0
    drafts_created = 0
    file_reports: List[Dict[str, Any]] = []
    plan_change_proposed: Optional[Dict[str, Any]] = None
    unstructured_queue: List[Tuple[int, str, str, str, str, Dict[str, Any]]] = []  # (doc_id, filename, doc_type, text, eff_date, temporal_ctx)

    # Sort CSVs before unstructured notes/emails so attendance & test facts are visible when notes/emails reference them
    sorted_files = sorted(files, key=lambda f: (0 if str(f.get("filename", "")).lower().endswith(".csv") else 1, str(f.get("filename", ""))))
    total_files = max(1, len(sorted_files))

    for file_idx, f_spec in enumerate(sorted_files, start=1):
        fname = str(f_spec.get("filename") or "upload.txt")
        logical_name = str(f_spec.get("logical_name") or fname)
        pct_ingest = 15 + int((file_idx - 1) * 33 / total_files)
        _emit("ingesting_files", pct_ingest, f"Processing file {file_idx}/{total_files}: {logical_name}")
        raw_bytes: bytes = f_spec["bytes"]
        col_map = f_spec.get("column_mapping")
        status_map = f_spec.get("status_mapping")
        v = validate_upload_bytes(fname, raw_bytes, config, override_doc_type=f_spec.get("doc_type"))

        if not v.is_valid:
            docs_quarantined += 1
            is_new_rev, _ = open_review_item(
                db, project_id=project_id, category="UNSUPPORTED_DOCUMENT", severity="HIGH",
                title=f"Quarantined invalid upload: {fname}",
                description=v.error_message or "File failed content validation.",
                idempotency_key=f"bad_file:{project_id}:{v.sha256_hash}:{fname}",
                options=[{"action": "DISMISS", "label": "Acknowledge quarantined file"}],
            )
            reviews_opened += int(is_new_rev)
            file_reports.append({"filename": logical_name, "status": "QUARANTINED", "reason": v.error_message, "sha256": v.sha256_hash[:12]})
            continue

        # Determine semantic effective date (filename date -> content date -> project_date)
        eff_date = v.effective_date or project_date
        batch_hint = v.batch_code_hint or ""
        text_content = ""
        injection_flags: List[Dict[str, str]] = []
        date_warnings: List[str] = list(v.warnings)

        if v.mime_type == "application/pdf":
            # File-level semantic deduplication BEFORE invoking OCR
            with db.read() as conn:
                pdf_dup = conn.execute(
                    """
                    SELECT id, logical_name, effective_date FROM source_documents
                    WHERE project_id = ? AND sha256_hash = ? AND COALESCE(effective_date,'') = ? AND COALESCE(batch_code,'') = ? AND is_duplicate = 0
                    LIMIT 1
                    """,
                    (project_id, v.sha256_hash, eff_date, batch_hint),
                ).fetchone()
            if pdf_dup:
                storage_p = safe_storage_copy(raw_bytes, config.uploads_dir, project_id, v.sha256_hash, v.safe_filename)
                with db.write() as conn:
                    conn.execute(
                        """
                        INSERT INTO source_documents (project_id, filename, logical_name, doc_type, mime_type, byte_size, sha256_hash, storage_path, effective_date, batch_code, day_label, is_duplicate, duplicate_of_id, extraction_status, content_text, metadata_json, ingested_at)
                        VALUES (?, ?, ?, 'pdf_document', ?, ?, ?, ?, ?, ?, ?, 1, ?, 'DUPLICATE_IGNORED', '', '{}', ?)
                        """,
                        (project_id, v.safe_filename, logical_name, v.mime_type, v.byte_size, v.sha256_hash, storage_p, eff_date, batch_hint, day_label, int(pdf_dup["id"]), utc_now_iso()),
                    )
                docs_duplicate += 1
                file_reports.append({
                    "filename": logical_name, "doc_type": "pdf_document", "effective_date": eff_date,
                    "status": "DUPLICATE_SKIPPED", "duplicate_of": pdf_dup["logical_name"], "sha256": v.sha256_hash[:12],
                    "warnings": [f"Duplicate PDF upload of '{pdf_dup['logical_name']}' for {eff_date}; OCR & events skipped."],
                })
                continue

            pages, pdf_meta, pdf_err = extract_pdf_pages(raw_bytes, config)
            if pdf_err:
                docs_quarantined += 1
                is_new_rev, _ = open_review_item(
                    db, project_id=project_id, category="OCR_REVIEW", severity="HIGH",
                    title=f"PDF extraction failed: {logical_name}",
                    description=pdf_err,
                    idempotency_key=f"pdf_err:{project_id}:{v.sha256_hash}",
                    options=[{"action": "DISMISS", "label": "Acknowledge PDF error"}],
                )
                reviews_opened += int(is_new_rev)
                file_reports.append({"filename": logical_name, "status": "QUARANTINED", "reason": pdf_err, "sha256": v.sha256_hash[:12]})
                continue
            pages = enrich_pdf_pages_with_selective_ocr(raw_bytes, pages, config=config, model_manager=model_manager)
            verified_text = "\n\n".join(p.extracted_text for p in pages if p.extracted_text and p.review_status == "OK").strip()
            all_text = "\n\n".join(p.extracted_text for p in pages if p.extracted_text).strip()
            pdf_inj = scan_prompt_injection(all_text)
            needs_any_rev = any(p.review_status in {"NEEDS_REVIEW", "FAILED"} for p in pages)
            storage_p = safe_storage_copy(raw_bytes, config.uploads_dir, project_id, v.sha256_hash, v.safe_filename)
            pending_page_reviews: List[Tuple[int, Any]] = []
            with db.write() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO source_documents (project_id, filename, logical_name, doc_type, mime_type, byte_size, sha256_hash, storage_path, effective_date, batch_code, day_label, extraction_status, content_text, metadata_json, ingested_at)
                    VALUES (?, ?, ?, 'pdf_document', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (project_id, v.safe_filename, logical_name, v.mime_type, v.byte_size, v.sha256_hash, storage_p, eff_date, batch_hint, day_label, "NEEDS_REVIEW" if needs_any_rev else "PARSED", all_text, json.dumps({**pdf_meta, "injection_flags": pdf_inj}), utc_now_iso()),
                )
                doc_id = int(cur.lastrowid)
                for p in pages:
                    cur_pg = conn.execute(
                        """
                        INSERT INTO extracted_document_pages (document_id, page_number, document_sha256, extraction_method, extracted_text, table_json, coordinates_json, quality_indicators_json, model_id, ocr_duration_ms, warnings_json, review_status, extraction_version, source_ref, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                        """,
                        (doc_id, p.page_number, v.sha256_hash, p.extraction_method, p.extracted_text, json.dumps(p.table_data) if p.table_data else None, json.dumps(p.coordinates) if p.coordinates else None, json.dumps(p.quality_indicators), p.model_id, p.ocr_duration_ms, json.dumps(p.warnings), p.review_status, p.source_ref, utc_now_iso()),
                    )
                    if p.review_status in {"NEEDS_REVIEW", "FAILED"}:
                        pending_page_reviews.append((int(cur_pg.lastrowid), p))
            for pg_id, p in pending_page_reviews:
                is_nr, _ = open_review_item(
                    db, project_id=project_id, category="OCR_REVIEW", severity="MEDIUM",
                    title=f"OCR review required: {logical_name} page {p.page_number}",
                    description="; ".join(p.warnings) or "Scanned/uncertain page requires visual verification before applying extracted events.",
                    entity_type="document_page", entity_id=str(pg_id),
                    source_document_id=doc_id, evidence_quote=p.extracted_text[:250],
                    idempotency_key=f"ocr_rev:{project_id}:{v.sha256_hash}:p{p.page_number}",
                    options=[{"action": "CORRECT_OCR_TEXT", "label": "Save verified text", "payload": {"page_id": pg_id}}, {"action": "DISMISS", "label": "Approve as-is"}],
                )
                reviews_opened += int(is_nr)
            if pdf_inj:
                is_nr, _ = open_review_item(
                    db, project_id=project_id, category="PROMPT_INJECTION", severity="CRITICAL",
                    title=f"Suspicious instruction-like text in PDF {logical_name}",
                    description=f"Detected {len(pdf_inj)} potential prompt-injection pattern(s) in PDF/OCR text.",
                    source_document_id=doc_id, evidence_quote=pdf_inj[0]["snippet"],
                    idempotency_key=f"inj:{project_id}:{v.sha256_hash}",
                    options=[{"action": "DISMISS", "label": "Confirm text reviewed & neutralized"}],
                )
                reviews_opened += int(is_nr)
            docs_processed += 1
            # Only feed verified (review_status == 'OK') page text directly to semantic event extraction!
            if verified_text:
                unstructured_queue.append((doc_id, logical_name, "unstructured_text", verified_text, eff_date, {}))
            file_reports.append({
                "filename": logical_name, "doc_type": "pdf_document", "pages": len(pages),
                "status": "NEEDS_OCR_REVIEW" if needs_any_rev and not verified_text else "PROCESSED",
                "enqueued_for_extraction": bool(verified_text), "sha256": v.sha256_hash[:12],
            })
            continue

        if v.mime_type in {"image/png", "image/jpeg"}:
            # File-level semantic deduplication BEFORE invoking OCR
            with db.read() as conn:
                img_dup = conn.execute(
                    """
                    SELECT id, logical_name, effective_date FROM source_documents
                    WHERE project_id = ? AND sha256_hash = ? AND COALESCE(effective_date,'') = ? AND COALESCE(batch_code,'') = ? AND is_duplicate = 0
                    LIMIT 1
                    """,
                    (project_id, v.sha256_hash, eff_date, batch_hint),
                ).fetchone()
            if img_dup:
                storage_p = safe_storage_copy(raw_bytes, config.uploads_dir, project_id, v.sha256_hash, v.safe_filename)
                with db.write() as conn:
                    conn.execute(
                        """
                        INSERT INTO source_documents (project_id, filename, logical_name, doc_type, mime_type, byte_size, sha256_hash, storage_path, effective_date, batch_code, day_label, is_duplicate, duplicate_of_id, extraction_status, content_text, metadata_json, ingested_at)
                        VALUES (?, ?, ?, 'image_document', ?, ?, ?, ?, ?, ?, ?, 1, ?, 'DUPLICATE_IGNORED', '', '{}', ?)
                        """,
                        (project_id, v.safe_filename, logical_name, v.mime_type, v.byte_size, v.sha256_hash, storage_p, eff_date, batch_hint, day_label, int(img_dup["id"]), utc_now_iso()),
                    )
                docs_duplicate += 1
                file_reports.append({
                    "filename": logical_name, "doc_type": "image_document", "effective_date": eff_date,
                    "status": "DUPLICATE_SKIPPED", "duplicate_of": img_dup["logical_name"], "sha256": v.sha256_hash[:12],
                    "warnings": [f"Duplicate image upload of '{img_dup['logical_name']}' for {eff_date}; OCR & events skipped."],
                })
                continue

            page = ocr_single_image(raw_bytes, page_number=1, config=config, model_manager=model_manager, source_ref=logical_name)
            img_inj = scan_prompt_injection(page.extracted_text)
            storage_p = safe_storage_copy(raw_bytes, config.uploads_dir, project_id, v.sha256_hash, v.safe_filename)
            with db.write() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO source_documents (project_id, filename, logical_name, doc_type, mime_type, byte_size, sha256_hash, storage_path, effective_date, batch_code, day_label, extraction_status, content_text, metadata_json, ingested_at)
                    VALUES (?, ?, ?, 'image_document', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (project_id, v.safe_filename, logical_name, v.mime_type, v.byte_size, v.sha256_hash, storage_p, eff_date, batch_hint, day_label, page.review_status, page.extracted_text, json.dumps({"injection_flags": img_inj}), utc_now_iso()),
                )
                doc_id = int(cur.lastrowid)
                cur_pg = conn.execute(
                    """
                    INSERT INTO extracted_document_pages (document_id, page_number, document_sha256, extraction_method, extracted_text, quality_indicators_json, model_id, ocr_duration_ms, warnings_json, review_status, extraction_version, source_ref, created_at)
                    VALUES (?, 1, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (doc_id, v.sha256_hash, page.extraction_method, page.extracted_text, json.dumps(page.quality_indicators), page.model_id, page.ocr_duration_ms, json.dumps(page.warnings), page.review_status, page.source_ref, utc_now_iso()),
                )
                img_page_id = int(cur_pg.lastrowid)
            if img_inj:
                is_nr, _ = open_review_item(
                    db, project_id=project_id, category="PROMPT_INJECTION", severity="CRITICAL",
                    title=f"Suspicious instruction-like text in image OCR {logical_name}",
                    description=f"Detected {len(img_inj)} potential prompt-injection pattern(s) in OCR output.",
                    source_document_id=doc_id, evidence_quote=img_inj[0]["snippet"],
                    idempotency_key=f"inj:{project_id}:{v.sha256_hash}",
                    options=[{"action": "DISMISS", "label": "Confirm text reviewed & neutralized"}],
                )
                reviews_opened += int(is_nr)
            enqueued_img = False
            if page.review_status in {"NEEDS_REVIEW", "FAILED"}:
                is_nr, _ = open_review_item(
                    db, project_id=project_id, category="OCR_REVIEW", severity="MEDIUM",
                    title=f"Image OCR review: {logical_name}",
                    description="; ".join(page.warnings) or "Verify OCR transcription before applying business updates.",
                    entity_type="document_page", entity_id=str(img_page_id),
                    source_document_id=doc_id, evidence_quote=page.extracted_text[:250],
                    idempotency_key=f"img_ocr:{project_id}:{v.sha256_hash}",
                    options=[{"action": "CORRECT_OCR_TEXT", "label": "Save verified text", "payload": {"page_id": img_page_id}}, {"action": "DISMISS", "label": "Acknowledge"}],
                )
                reviews_opened += int(is_nr)
            elif page.extracted_text.strip():
                # Verified OCR text (review_status == 'OK') flows into the validated semantic event extraction pipeline!
                unstructured_queue.append((doc_id, logical_name, "unstructured_text", page.extracted_text.strip(), eff_date, {}))
                enqueued_img = True
            docs_processed += 1
            file_reports.append({
                "filename": logical_name, "doc_type": "image_document", "effective_date": eff_date,
                "status": "PROCESSED" if enqueued_img else "NEEDS_OCR_REVIEW",
                "enqueued_for_extraction": enqueued_img, "sha256": v.sha256_hash[:12],
            })
            continue

        # Parse text / email / DOCX for date reconciliation & injection scanning
        temporal_context: Dict[str, Any] = {"filename_date": v.effective_date}
        if v.doc_type not in {"attendance_csv", "test_results_csv", "retest_results_csv"}:
            pt = parse_text_or_email(raw_bytes, ext=v.extension)
            text_content = pt.text
            temporal_context.update({
                "prompt_date": pt.prompt_date_iso,
                "header_date": pt.document_date_iso,
                "message_dates": pt.message_dates_iso,
                "is_multi_day_log": bool(pt.is_multi_day_log),
            })
            if pt.document_date_iso:
                if v.effective_date and v.effective_date != pt.document_date_iso:
                    date_warnings.append(f"Filename date ({v.effective_date}) differs from document date ({pt.document_date_iso}); using document date.")
                eff_date = pt.document_date_iso
            injection_flags = pt.injection_flags
        else:
            text_content = raw_bytes.decode("utf-8-sig", errors="replace")

        # CRITICAL SEMANTIC FILE-LEVEL IDEMPOTENCY CHECK:
        # Compare (project_id, sha256_hash, effective_date, batch_code).
        # Catches renamed same-day duplicate resends while preserving distinct session dates
        # even when upstream vendor registers omit a date column and produce identical byte hashes.
        with db.read() as conn:
            exact_dup = conn.execute(
                """
                SELECT id, logical_name, effective_date FROM source_documents
                WHERE project_id = ? AND sha256_hash = ? AND COALESCE(effective_date,'') = ? AND COALESCE(batch_code,'') = ? AND is_duplicate = 0
                LIMIT 1
                """,
                (project_id, v.sha256_hash, eff_date, batch_hint),
            ).fetchone()
            other_date_same_hash = conn.execute(
                """
                SELECT id, logical_name, effective_date FROM source_documents
                WHERE project_id = ? AND sha256_hash = ? AND COALESCE(effective_date,'') != ? AND is_duplicate = 0
                LIMIT 1
                """,
                (project_id, v.sha256_hash, eff_date),
            ).fetchone()

        if other_date_same_hash and not exact_dup:
            date_warnings.append(
                f"Identical byte hash as '{other_date_same_hash['logical_name']}' ({other_date_same_hash['effective_date']}), "
                f"but distinct effective session date ({eff_date}) — processed as new session (CSV omits date column)."
            )

        storage_p = safe_storage_copy(raw_bytes, config.uploads_dir, project_id, v.sha256_hash, v.safe_filename)
        with db.write() as conn:
            cur = conn.execute(
                """
                INSERT INTO source_documents (
                    project_id, filename, logical_name, doc_type, mime_type, byte_size,
                    sha256_hash, storage_path, effective_date, batch_code, day_label,
                    is_duplicate, duplicate_of_id, extraction_status, content_text, metadata_json, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id, v.safe_filename, logical_name, v.doc_type, v.mime_type, v.byte_size,
                    v.sha256_hash, storage_p, eff_date, batch_hint, day_label,
                    1 if exact_dup else 0, int(exact_dup["id"]) if exact_dup else None,
                    "DUPLICATE_IGNORED" if exact_dup else "PARSED",
                    text_content[:12000], json.dumps({"warnings": date_warnings, "injection_flags": injection_flags, "temporal_context": temporal_context}),
                    utc_now_iso(),
                ),
            )
            doc_id = int(cur.lastrowid)

        if exact_dup:
            docs_duplicate += 1
            file_reports.append({
                "filename": logical_name,
                "doc_type": v.doc_type,
                "effective_date": eff_date,
                "status": "DUPLICATE_SKIPPED",
                "duplicate_of": exact_dup["logical_name"],
                "sha256": v.sha256_hash[:12],
                "warnings": [f"Exact duplicate delivery of '{exact_dup['logical_name']}' for {eff_date}; zero business records altered."],
            })
            continue

        # Flag prompt injection attempts visibly without obeying them!
        if injection_flags:
            is_nr, _ = open_review_item(
                db, project_id=project_id, category="PROMPT_INJECTION", severity="CRITICAL",
                title=f"Suspicious instruction-like text detected in {logical_name}",
                description=f"Detected {len(injection_flags)} potential prompt-injection pattern(s): {', '.join(f['category'] for f in injection_flags)}. Treated strictly as untrusted data.",
                source_document_id=doc_id, evidence_quote=injection_flags[0]["snippet"],
                idempotency_key=f"inj:{project_id}:{v.sha256_hash}",
                options=[{"action": "DISMISS", "label": "Confirm text reviewed & neutralized"}],
            )
            reviews_opened += int(is_nr)

        # Deterministic CSV parsing (NEVER call LLM row-by-row for structured CSV!)
        if v.doc_type == "attendance_csv":
            t_csv = time.monotonic()
            _, hmap, row_iter = stream_csv_rows(raw_bytes, custom_mapping=col_map)
            rows_list = list(row_iter)
            first_batch = next((c.get("batch_code") for _, c, _ in rows_list if c.get("batch_code")), batch_hint)
            first_row_date = next((c.get("date") for _, c, _ in rows_list if c.get("date")), None)
            session_date = first_row_date or eff_date
            if first_row_date and v.effective_date and first_row_date != v.effective_date:
                date_warnings.append(f"Row date ({first_row_date}) differs from filename date ({v.effective_date}); reconciled to row date.")

            track, batch_id, vendor_scope = _resolve_track_for_csv(tracks, allocs, filename=logical_name, batch_code=first_batch)
            if not track:
                docs_quarantined += 1
                is_nr, _ = open_review_item(
                    db, project_id=project_id, category="UNSUPPORTED_DOCUMENT", severity="HIGH",
                    title=f"Unmapped attendance CSV: {logical_name}",
                    description="Could not map attendance CSV to any active training track.",
                    source_document_id=doc_id,
                    idempotency_key=f"unmapped_att:{doc_id}",
                    options=[{"action": "DISMISS", "label": "Acknowledge"}],
                )
                reviews_opened += int(is_nr)
                _update_source_doc_status_and_diagnostics(db, doc_id, "FAILED", {"inference_mode": "deterministic", "errors": ["Could not map attendance CSV to active track."]})
                file_reports.append({"filename": logical_name, "status": "QUARANTINED", "reason": "Could not map to active track."})
                continue

            track_id = int(track["id"])
            with db.write() as conn:
                conn.execute(
                    "INSERT OR IGNORE INTO training_sessions (project_id, training_track_id, vendor_batch_id, session_date, status) VALUES (?, ?, ?, ?, 'HELD')",
                    (project_id, track_id, batch_id, session_date),
                )

            # Group resolved rows inside this file to detect intra-file conflicts (e.g., two rows for the same trainee with P vs A)
            grouped: Dict[int, List[Tuple[int, str, str, str]]] = {}  # tid -> [(row_no, norm_status, raw_status, raw_name)]
            row_errors = 0
            for r_no, canon, raw_r in rows_list:
                r_date = canon.get("date") or session_date
                norm_st = normalize_attendance_code(
                    canon.get("attendance_status", ""),
                    present_markers=policy.get("present_markers"),
                    absent_markers=policy.get("absent_attendance_markers"),
                    custom_codes=status_map,
                )
                if not norm_st:
                    row_errors += 1
                    is_nr, _ = open_review_item(
                        db, project_id=project_id, category="CONFLICTING_RECORD", severity="MEDIUM",
                        title=f"Unknown attendance status in {logical_name} row {r_no}",
                        description=f"Raw status '{canon.get('attendance_status')}' not recognized by configured code mapping.",
                        source_document_id=doc_id, evidence_quote=json.dumps(raw_r),
                        idempotency_key=f"att_bad_st:{project_id}:{track_id}:{session_date}:{r_no}:{canon.get('attendance_status')}",
                    )
                    reviews_opened += int(is_nr)
                    continue

                im = resolve_trainee_identity(
                    roster=roster,
                    aliases=aliases,
                    trainee_code=canon.get("trainee_code"),
                    email=canon.get("email"),
                    phone=canon.get("phone"),
                    name=canon.get("full_name"),
                    vendor_scope=vendor_scope,
                )
                if im.status != "MATCHED" or im.trainee_id is None:
                    row_errors += 1
                    is_nr, _ = open_review_item(
                        db, project_id=project_id, category="AMBIGUOUS_IDENTITY", severity="HIGH",
                        title=f"Identity review: '{canon.get('trainee_code') or canon.get('full_name')}' ({logical_name} row {r_no})",
                        description=im.reason,
                        source_document_id=doc_id, evidence_quote=json.dumps(raw_r),
                        idempotency_key=f"id_att:{project_id}:{track_id}:{session_date}:{canon.get('trainee_code')}:{canon.get('full_name')}",
                        options=[
                            {"action": "APPROVE_ALIAS", "label": f"Match to {c['trainee_code']} {c['full_name']}", "payload": {"trainee_id": c["trainee_id"], "alias_text": canon.get("full_name"), "vendor_scope": vendor_scope}}
                            for c in im.candidates[:3]
                        ] + [{"action": "DISMISS", "label": "Ignore invalid row"}],
                    )
                    reviews_opened += int(is_nr)
                    continue
                grouped.setdefault(im.trainee_id, []).append((r_no, norm_st, canon.get("attendance_status", ""), canon.get("full_name") or canon.get("trainee_code") or ""))

            now = utc_now_iso()
            conflicts_found = 0
            applied_rows = 0
            is_correction_file = "corrected" in logical_name.casefold() or "revised" in logical_name.casefold()
            with db.write() as conn:
                for tid, obs_list in grouped.items():
                    distinct_statuses = {o[1] for o in obs_list}
                    if len(distinct_statuses) > 1:
                        # INTRA-FILE CONFLICT! Store both observations as CONFLICTED — never latest-row-wins!
                        conflicts_found += 1
                        for r_no, n_st, r_st, r_nm in obs_list:
                            idem = f"att_obs:{project_id}:{track_id}:{tid}:{session_date}:{n_st}:{r_no}"
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO attendance_records (
                                    project_id, trainee_id, training_track_id, vendor_batch_id, session_date,
                                    status, raw_status, source_document_id, source_row_number, record_state,
                                    idempotency_key, effective_at, ingested_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'CONFLICTED', ?, ?, ?)
                                """,
                                (project_id, tid, track_id, batch_id, session_date, n_st, f"{r_nm}={r_st}", doc_id, r_no, idem, session_date, now),
                            )
                        t_info = next((r for r in roster if int(r["id"]) == tid), {})
                        desc_obs = ", ".join(f"row {o[0]} '{o[3]}'={o[2]} ({o[1]})" for o in obs_list)
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO update_events (project_id, run_id, canonical_event_key, event_type, entity_type, entity_id, raw_entity_ref, effective_at, payload_json, certainty, event_state, confidence_estimate, review_required, source_document_id, ingested_at)
                            VALUES (?, ?, ?, 'ATTENDANCE_REPORTED', 'trainee', ?, ?, ?, ?, 'CONFLICTED', 'CONFLICTED', 0.5, 1, ?, ?)
                            """,
                            (project_id, run_id, f"ev_att_conf:{project_id}:{track_id}:{tid}:{session_date}", str(tid), t_info.get("full_name", str(tid)), session_date, json.dumps({"observations": desc_obs, "skill": track["skill"]}), doc_id, now),
                        )
                        events_created += 1
                    else:
                        # Exact duplicate identical rows inside same file collapse cleanly to one accepted record!
                        r_no, n_st, r_st, r_nm = obs_list[0]
                        prev = conn.execute(
                            "SELECT id, status, record_state FROM attendance_records WHERE project_id = ? AND trainee_id = ? AND training_track_id = ? AND session_date = ? AND record_state = 'ACCEPTED' LIMIT 1",
                            (project_id, tid, track_id, session_date),
                        ).fetchone()
                        if prev:
                            if prev["status"] == n_st:
                                continue  # Semantically equivalent duplicate — zero change!
                            if is_correction_file or prev["status"] == "MISSING_FROM_REGISTER":
                                conn.execute("UPDATE attendance_records SET record_state = 'SUPERSEDED' WHERE id = ?", (prev["id"],))
                            else:
                                # Cross-file conflict!
                                conflicts_found += 1
                                conn.execute("UPDATE attendance_records SET record_state = 'CONFLICTED' WHERE id = ?", (prev["id"],))
                                idem_c = f"att_xconf:{project_id}:{track_id}:{tid}:{session_date}:{n_st}"
                                conn.execute(
                                    """
                                    INSERT OR IGNORE INTO attendance_records (
                                        project_id, trainee_id, training_track_id, vendor_batch_id, session_date,
                                        status, raw_status, source_document_id, source_row_number, record_state,
                                        idempotency_key, effective_at, ingested_at
                                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'CONFLICTED', ?, ?, ?)
                                    """,
                                    (project_id, tid, track_id, batch_id, session_date, n_st, r_st, doc_id, r_no, idem_c, session_date, now),
                                )
                                continue
                        idem = f"att_acc:{project_id}:{track_id}:{tid}:{session_date}:{n_st}"
                        cur_ins = conn.execute(
                            """
                            INSERT OR IGNORE INTO attendance_records (
                                project_id, trainee_id, training_track_id, vendor_batch_id, session_date,
                                status, raw_status, source_document_id, source_row_number, record_state,
                                idempotency_key, effective_at, ingested_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACCEPTED', ?, ?, ?)
                            """,
                            (project_id, tid, track_id, batch_id, session_date, n_st, r_st, doc_id, r_no, idem, session_date, now),
                        )
                        if cur_ins.rowcount > 0:
                            applied_rows += 1
                            events_applied += 1

            # Open review items for conflicts outside write lock
            for tid, obs_list in grouped.items():
                if len({o[1] for o in obs_list}) > 1:
                    t_info = next((r for r in roster if int(r["id"]) == tid), {})
                    desc_obs = "; ".join(f"row {o[0]} '{o[3]}' = {o[2]} ({o[1]})" for o in obs_list)
                    is_nr, _ = open_review_item(
                        db, project_id=project_id, category="CONFLICTING_RECORD", severity="HIGH",
                        title=f"Conflicting {track['skill']} attendance for {t_info.get('trainee_code')} {t_info.get('full_name')} on {session_date}",
                        description=f"Vendor sheet '{logical_name}' has contradictory entries: {desc_obs}. Not auto-resolved by latest-row-wins.",
                        entity_type="trainee", entity_id=str(tid), source_document_id=doc_id, evidence_quote=desc_obs,
                        idempotency_key=f"rev_att_conf:{project_id}:{track_id}:{tid}:{session_date}",
                        options=[
                            {"action": "RESOLVE_ATTENDANCE_CONFLICT", "label": "Accept PRESENT", "payload": {"trainee_id": tid, "training_track_id": track_id, "session_date": session_date, "status": "PRESENT"}},
                            {"action": "RESOLVE_ATTENDANCE_CONFLICT", "label": "Accept ABSENT", "payload": {"trainee_id": tid, "training_track_id": track_id, "session_date": session_date, "status": "ABSENT"}},
                            {"action": "RESOLVE_ATTENDANCE_CONFLICT", "label": "Mark EXCUSED", "payload": {"trainee_id": tid, "training_track_id": track_id, "session_date": session_date, "status": "EXCUSED"}},
                        ],
                    )
                    reviews_opened += int(is_nr)

            # Detect MISSING trainees from register scoped strictly to THIS batch's assigned trainees (NEVER auto-mark ABSENT!)
            missing_tids: List[Dict[str, Any]] = []
            with db.read() as conn:
                non_dropped = {
                    int(r["trainee_id"])
                    for r in conn.execute("SELECT trainee_id FROM project_memberships WHERE project_id = ? AND overall_stage != 'DROPPED'", (project_id,)).fetchall()
                }
                batch_assigned: set[int] = set()
                if batch_id is not None:
                    track_alloc_count = int(conn.execute(
                        "SELECT COUNT(DISTINCT vendor_batch_id) AS c FROM trainee_track_states WHERE project_id = ? AND training_track_id = ? AND vendor_batch_id IS NOT NULL",
                        (project_id, track_id),
                    ).fetchone()["c"] or 0)
                    if track_alloc_count > 1:
                        batch_assigned = {
                            int(r["trainee_id"])
                            for r in conn.execute(
                                "SELECT trainee_id FROM trainee_track_states WHERE project_id = ? AND training_track_id = ? AND vendor_batch_id = ?",
                                (project_id, track_id, batch_id),
                            ).fetchall()
                        }
            expected_tids = (non_dropped & batch_assigned) if batch_assigned else non_dropped
            for r in roster:
                tid = int(r["id"])
                if tid in expected_tids and tid not in grouped:
                    with db.write() as conn:
                        already = conn.execute(
                            "SELECT id FROM attendance_records WHERE project_id = ? AND trainee_id = ? AND training_track_id = ? AND session_date = ? AND record_state IN ('ACCEPTED','CONFLICTED')",
                            (project_id, tid, track_id, session_date),
                        ).fetchone()
                        if not already:
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO attendance_records (
                                    project_id, trainee_id, training_track_id, vendor_batch_id, session_date,
                                    status, raw_status, source_document_id, record_state, idempotency_key, effective_at, ingested_at
                                ) VALUES (?, ?, ?, ?, ?, 'MISSING_FROM_REGISTER', 'OMITTED', ?, 'ACCEPTED', ?, ?, ?)
                                """,
                                (project_id, tid, track_id, batch_id, session_date, doc_id, f"att_miss:{project_id}:{track_id}:{tid}:{session_date}", session_date, now),
                            )
                            missing_tids.append(r)
            for mr in missing_tids:
                is_nr, _ = open_review_item(
                    db, project_id=project_id, category="VENDOR_ISSUE", severity="HIGH",
                    title=f"{mr['trainee_code']} {mr['full_name']} missing from {track['skill']} register ({session_date})",
                    description=(
                        f"Expected {len(non_dropped)} active trainees in '{logical_name}', received {len(grouped)}. "
                        "Recorded as MISSING_FROM_REGISTER (NOT ABSENT) pending vendor confirmation."
                    ),
                    entity_type="trainee", entity_id=str(mr["id"]), source_document_id=doc_id,
                    evidence_quote=f"Omitted from {logical_name} ({session_date})",
                    idempotency_key=f"rev_miss:{project_id}:{track_id}:{mr['id']}:{session_date}",
                    options=[
                        {"action": "EXCLUDE_VENDOR_OMISSION", "label": "Mark EXCUSED (vendor error)", "payload": {"trainee_id": mr["id"], "training_track_id": track_id, "session_date": session_date}},
                        {"action": "RESOLVE_ATTENDANCE_CONFLICT", "label": "Mark ABSENT", "payload": {"trainee_id": mr["id"], "training_track_id": track_id, "session_date": session_date, "status": "ABSENT"}},
                        {"action": "RESOLVE_ATTENDANCE_CONFLICT", "label": "Mark PRESENT", "payload": {"trainee_id": mr["id"], "training_track_id": track_id, "session_date": session_date, "status": "PRESENT"}},
                    ],
                )
                reviews_opened += int(is_nr)
                if generate_daily_drafts:
                    v_alloc = next(
                        (a for a in allocs if int(a["training_track_id"]) == track_id and (batch_id is None or int(a["vendor_batch_id"]) == batch_id)),
                        next((a for a in allocs if int(a["training_track_id"]) == track_id), {}),
                    )
                    dr = run_drafter_agent(
                        purpose="VENDOR_ESCALATION",
                        recipient_role="VENDOR",
                        recipient_name=str(v_alloc.get("vendor_name") or "Vendor Team"),
                        project_code=proj["project_code"],
                        project_title=proj["title"],
                        verified_facts={
                            "batch_code": v_alloc.get("batch_code", first_batch),
                            "issue": f"Trainee {mr['trainee_code']} {mr['full_name']} missing from {session_date} attendance register",
                            "details": f"{mr['full_name']} ({mr['trainee_code']}) is enrolled in {track['skill']} batch {v_alloc.get('batch_code', first_batch)} but was omitted from the {session_date} attendance sheet.",
                        },
                        unresolved_items=[f"Confirm enrolment & attendance status for {mr['full_name']} on {session_date}."],
                        fact_ids=[f"doc:{doc_id}", f"trainee:{mr['trainee_code']}"],
                        model_manager=model_manager,
                        policy_version=policy_ver,
                        allow_fallback=config.allow_deterministic_fallback,
                    )
                    if dr["ok"] and dr.get("draft"):
                        d_ok, _ = create_draft(
                            db, project_id=project_id, purpose="VENDOR_ESCALATION", recipient_role="VENDOR",
                            recipient_ref=str(v_alloc.get("vendor_code") or "VENDOR"),
                            recipient_name=str(v_alloc.get("vendor_name") or "Vendor"),
                            recipient_contact=str(v_alloc.get("contact_email") or ""),
                            subject=dr["draft"].subject, body=dr["draft"].body,
                            supporting_fact_ids=dr["draft"].supporting_fact_ids,
                            idempotency_key=f"draft_esc_miss:{project_id}:{track_id}:{mr['id']}:{session_date}",
                            inference_mode=dr["inference_mode"],
                        )
                        drafts_created += int(d_ok)

            record_agent_trace(
                db, run_id=run_id, project_id=project_id, job_id=job_id,
                processing_stage="deterministic_csv_attendance",
                agent_name="DeterministicCSVParser", model_id="rule-engine-v1",
                input_reference=f"doc:{doc_id}:{logical_name}",
                input_summary=f"{len(rows_list)} rows for {track['skill']} on {session_date}",
                output_payload={"applied_rows": applied_rows, "conflicts": conflicts_found, "missing": len(missing_tids), "row_errors": row_errors},
                processing_status="NEEDS_REVIEW" if (conflicts_found or missing_tids or row_errors) else "OK",
                human_review_required=bool(conflicts_found or missing_tids or row_errors),
                execution_duration_ms=int((time.monotonic() - t_csv) * 1000),
            )
            _update_source_doc_status_and_diagnostics(
                db,
                doc_id,
                "NEEDS_REVIEW" if (conflicts_found or missing_tids or row_errors) else "EXTRACTED_APPLIED",
                {
                    "inference_mode": "deterministic",
                    "event_count": applied_rows,
                    "events_applied": applied_rows,
                    "conflicts": conflicts_found,
                    "missing": len(missing_tids),
                    "row_errors": row_errors,
                    "warnings": date_warnings,
                },
            )
            docs_processed += 1
            file_reports.append({
                "filename": logical_name, "doc_type": "attendance_csv", "effective_date": session_date,
                "track": track["skill"], "rows": len(rows_list), "applied": applied_rows,
                "conflicts": conflicts_found, "missing_from_register": len(missing_tids),
                "warnings": date_warnings, "status": "PROCESSED", "sha256": v.sha256_hash[:12],
            })
            continue

        if v.doc_type in {"test_results_csv", "retest_results_csv"}:
            t_csv = time.monotonic()
            is_retest = v.doc_type == "retest_results_csv"
            _, hmap, row_iter = stream_csv_rows(raw_bytes, custom_mapping=col_map)
            rows_list = list(row_iter)
            first_test_lbl = next((c.get("test_label") for _, c, _ in rows_list if c.get("test_label")), "")
            track, batch_id, vendor_scope = _resolve_track_for_csv(tracks, allocs, filename=logical_name, test_label=first_test_lbl)
            if not track:
                docs_quarantined += 1
                _update_source_doc_status_and_diagnostics(db, doc_id, "FAILED", {"inference_mode": "deterministic", "errors": ["Could not map test CSV to active track."]})
                file_reports.append({"filename": logical_name, "status": "QUARANTINED", "reason": "Could not map test CSV to active track."})
                continue

            track_id = int(track["id"])
            pass_score = int(track.get("pass_score") or policy.get("pass_score", 60))
            max_score = int(policy.get("max_score", 100))
            max_retests = int(track.get("max_retests") or policy.get("max_retests", 1))
            rt_window = int(track.get("retest_window_days") or policy.get("retest_window_days", 7))
            applied_scores = 0
            quarantined_scores = 0
            seen_tids: set[int] = set()
            now = utc_now_iso()

            for r_no, canon, raw_r in rows_list:
                im = resolve_trainee_identity(
                    roster=roster, aliases=aliases,
                    trainee_code=canon.get("trainee_code"),
                    email=canon.get("email"), phone=canon.get("phone"),
                    name=canon.get("full_name"), vendor_scope=vendor_scope,
                )
                if im.status != "MATCHED" or im.trainee_id is None:
                    quarantined_scores += 1
                    is_nr, _ = open_review_item(
                        db, project_id=project_id, category="AMBIGUOUS_IDENTITY", severity="HIGH",
                        title=f"Unmatched test row in {logical_name} row {r_no}",
                        description=im.reason, source_document_id=doc_id, evidence_quote=json.dumps(raw_r),
                        idempotency_key=f"id_test:{doc_id}:{r_no}",
                    )
                    reviews_opened += int(is_nr)
                    continue

                tid = im.trainee_id
                seen_tids.add(tid)
                raw_score = canon.get("score", "")
                score_val, outcome, score_rule = evaluate_score(
                    raw_score, pass_score=pass_score, max_score=max_score,
                    absence_markers=policy.get("absence_markers"), policy_version=policy_ver,
                )
                if outcome == "INVALID":
                    quarantined_scores += 1
                    is_nr, _ = open_review_item(
                        db, project_id=project_id, category="CONFLICTING_RECORD", severity="HIGH",
                        title=f"Invalid test score '{raw_score}' for {im.trainee_code} {im.matched_name}",
                        description=score_rule.explanation, entity_type="trainee", entity_id=str(tid),
                        source_document_id=doc_id, evidence_quote=json.dumps(raw_r),
                        idempotency_key=f"bad_score:{project_id}:{track_id}:{tid}:{raw_score}",
                    )
                    reviews_opened += int(is_nr)
                    continue

                if is_retest:
                    with db.read() as conn:
                        priors = rows_to_dicts(conn.execute(
                            "SELECT * FROM assessment_attempts WHERE project_id = ? AND trainee_id = ? AND training_track_id = ? ORDER BY attempt_number ASC",
                            (project_id, tid, track_id),
                        ).fetchall())
                    # Check if attempt 2 already exists with same outcome (idempotent rerun)
                    if any(int(p["attempt_number"]) == 2 and p["exam_date"] == eff_date for p in priors):
                        continue
                    orig_date = priors[0]["exam_date"] if priors else eff_date
                    rt_rule = evaluate_retest_eligibility(
                        prior_attempts=len(priors), original_exam_date=orig_date, retest_date=eff_date,
                        max_retests=max_retests, retest_window_days=rt_window, policy_version=policy_ver,
                    )
                    if rt_rule.outcome == "FAILED":
                        quarantined_scores += 1
                        is_nr, _ = open_review_item(
                            db, project_id=project_id, category="POLICY_AMBIGUITY", severity="HIGH",
                            title=f"Retest policy violation for {im.trainee_code} {im.matched_name} ({track['skill']})",
                            description=rt_rule.explanation, entity_type="trainee", entity_id=str(tid),
                            source_document_id=doc_id, evidence_quote=json.dumps(raw_r),
                            idempotency_key=f"rt_viol:{project_id}:{track_id}:{tid}:{eff_date}",
                        )
                        reviews_opened += int(is_nr)
                        continue
                    stored_outcome = "PENDING_REVIEW" if outcome == "ABSENT" else outcome
                    idem = f"attempt:{project_id}:{track_id}:{tid}:RETEST:{eff_date}"
                    with db.write() as conn:
                        has_vb = any(r[1] == "vendor_batch_id" for r in conn.execute("PRAGMA table_info(assessment_attempts)").fetchall())
                        if has_vb:
                            tts_vb = conn.execute(
                                "SELECT vendor_batch_id FROM trainee_track_states WHERE project_id = ? AND trainee_id = ? AND training_track_id = ?",
                                (project_id, tid, track_id),
                            ).fetchone()
                            eff_vb = int(tts_vb["vendor_batch_id"]) if (tts_vb and tts_vb["vendor_batch_id"] is not None) else batch_id
                            cur_i = conn.execute(
                                """
                                INSERT OR IGNORE INTO assessment_attempts (
                                    project_id, trainee_id, training_track_id, vendor_batch_id, attempt_number, attempt_type,
                                    exam_date, score, raw_score, outcome, source_document_id, idempotency_key, ingested_at
                                ) VALUES (?, ?, ?, ?, 2, 'RETEST', ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (project_id, tid, track_id, eff_vb, eff_date, score_val, raw_score, stored_outcome, doc_id, idem, now),
                            )
                        else:
                            cur_i = conn.execute(
                                """
                                INSERT OR IGNORE INTO assessment_attempts (
                                    project_id, trainee_id, training_track_id, attempt_number, attempt_type,
                                    exam_date, score, raw_score, outcome, source_document_id, idempotency_key, ingested_at
                                ) VALUES (?, ?, ?, 2, 'RETEST', ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (project_id, tid, track_id, eff_date, score_val, raw_score, stored_outcome, doc_id, idem, now),
                            )
                        if cur_i.rowcount > 0:
                            applied_scores += 1
                            events_applied += 1
                    if outcome == "ABSENT":
                        # Policy ambiguity: missed retest (never auto-NOT_CLEARED without review!)
                        is_nr, _ = open_review_item(
                            db, project_id=project_id, category="POLICY_AMBIGUITY", severity="HIGH",
                            title=f"{im.trainee_code} {im.matched_name}: missed {track['skill']} retest ({raw_score})",
                            description=(
                                "Rule PR-07 prohibits a second retest, while handbook allows 1 free retest for failed or validly missed tests. "
                                "Check coordinator notes for valid medical excuse before deciding reschedule vs NOT_CLEARED."
                            ),
                            entity_type="trainee", entity_id=str(tid), source_document_id=doc_id, evidence_quote=json.dumps(raw_r),
                            idempotency_key=f"rev_rt_abs:{project_id}:{track_id}:{tid}",
                            options=[
                                {"action": "ALLOW_EXCUSED_RETEST_RESCHEDULE", "label": "Authorize excused retest reschedule", "payload": {"training_track_id": track_id}},
                                {"action": "MARK_NOT_CLEARED", "label": "Enforce strict PR-07 (mark NOT_CLEARED)", "payload": {"training_track_id": track_id}},
                            ],
                        )
                        reviews_opened += int(is_nr)
                else:
                    idem = f"attempt:{project_id}:{track_id}:{tid}:PRIMARY:{eff_date}"
                    with db.write() as conn:
                        has_vb = any(r[1] == "vendor_batch_id" for r in conn.execute("PRAGMA table_info(assessment_attempts)").fetchall())
                        if has_vb:
                            tts_vb = conn.execute(
                                "SELECT vendor_batch_id FROM trainee_track_states WHERE project_id = ? AND trainee_id = ? AND training_track_id = ?",
                                (project_id, tid, track_id),
                            ).fetchone()
                            eff_vb = int(tts_vb["vendor_batch_id"]) if (tts_vb and tts_vb["vendor_batch_id"] is not None) else batch_id
                            cur_i = conn.execute(
                                """
                                INSERT OR IGNORE INTO assessment_attempts (
                                    project_id, trainee_id, training_track_id, vendor_batch_id, attempt_number, attempt_type,
                                    exam_date, score, raw_score, outcome, source_document_id, idempotency_key, ingested_at
                                ) VALUES (?, ?, ?, ?, 1, 'PRIMARY', ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (project_id, tid, track_id, eff_vb, eff_date, score_val, raw_score, outcome, doc_id, idem, now),
                            )
                        else:
                            cur_i = conn.execute(
                                """
                                INSERT OR IGNORE INTO assessment_attempts (
                                    project_id, trainee_id, training_track_id, attempt_number, attempt_type,
                                    exam_date, score, raw_score, outcome, source_document_id, idempotency_key, ingested_at
                                ) VALUES (?, ?, ?, 1, 'PRIMARY', ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (project_id, tid, track_id, eff_date, score_val, raw_score, outcome, doc_id, idem, now),
                            )
                        if cur_i.rowcount > 0:
                            applied_scores += 1
                            events_applied += 1

            # Record Trace
            record_agent_trace(
                db, run_id=run_id, project_id=project_id, job_id=job_id,
                processing_stage="deterministic_csv_assessment",
                agent_name="DeterministicCSVParser", model_id="rule-engine-v1",
                input_reference=f"doc:{doc_id}:{logical_name}",
                input_summary=f"{len(rows_list)} {'retest' if is_retest else 'primary'} rows for {track['skill']} ({eff_date})",
                output_payload={"applied": applied_scores, "quarantined": quarantined_scores},
                processing_status="NEEDS_REVIEW" if quarantined_scores else "OK",
                human_review_required=bool(quarantined_scores),
                execution_duration_ms=int((time.monotonic() - t_csv) * 1000),
            )
            _update_source_doc_status_and_diagnostics(
                db,
                doc_id,
                "NEEDS_REVIEW" if quarantined_scores else "EXTRACTED_APPLIED",
                {
                    "inference_mode": "deterministic",
                    "event_count": applied_scores,
                    "events_applied": applied_scores,
                    "quarantined_rows": quarantined_scores,
                    "warnings": date_warnings,
                },
            )
            docs_processed += 1
            file_reports.append({
                "filename": logical_name, "doc_type": v.doc_type, "effective_date": eff_date,
                "track": track["skill"], "rows": len(rows_list), "applied": applied_scores,
                "quarantined": quarantined_scores, "status": "PROCESSED", "sha256": v.sha256_hash[:12],
            })
            continue

        # Queue unstructured document (email, WhatsApp, coordinator note) for Agent 2 (Update Extractor)
        unstructured_queue.append((doc_id, logical_name, v.doc_type, text_content, eff_date, temporal_context))
        docs_processed += 1

    # Invoke Agent 2 (Update Extractor) on each unstructured document (NEVER holding a DB write transaction open!)
    total_unstruct = max(1, len(unstructured_queue))
    for u_idx, (doc_id, logical_name, d_type, text_content, eff_date, temporal_ctx) in enumerate(unstructured_queue, start=1):
        pct_ext = 50 + int((u_idx - 1) * 30 / total_unstruct)
        _emit("extracting_events", pct_ext, f"Extracting operational updates ({u_idx}/{len(unstructured_queue)}): {logical_name}")
        try:
            ext_res = run_extractor_agent(
                text=text_content,
                doc_type=d_type,
                effective_date=eff_date,
                roster=roster,
                known_skills=all_skills,
                known_vendors=known_vendors,
                model_manager=model_manager,
                policy_version=policy_ver,
                allow_fallback=config.allow_deterministic_fallback,
            )
        except Exception as doc_exc:
            docs_quarantined += 1
            _update_source_doc_status_and_diagnostics(
                db,
                doc_id,
                "FAILED",
                {
                    "error_category": "EXTRACTION_EXCEPTION",
                    "errors": [str(doc_exc)[:300]],
                    "temporal_context": temporal_ctx,
                },
            )
            is_nr, _ = open_review_item(
                db,
                project_id=project_id,
                category="UNCERTAIN_EVENT",
                severity="HIGH",
                title=f"Document extraction failed: {logical_name}",
                description=f"Isolated extraction error on '{logical_name}': {str(doc_exc)[:300]}",
                source_document_id=doc_id,
                idempotency_key=f"doc_ext_err:{project_id}:{doc_id}",
                options=[{"action": "DISMISS", "label": "Acknowledge document error"}],
            )
            reviews_opened += int(is_nr)
            file_reports.append({
                "filename": logical_name,
                "doc_type": d_type,
                "effective_date": eff_date,
                "status": "FAILED",
                "error": str(doc_exc)[:240],
            })
            continue
        record_agent_trace(
            db, run_id=run_id, project_id=project_id, job_id=job_id,
            processing_stage="unstructured_event_extraction",
            agent_name=ext_res["agent_name"], agent_version=ext_res["agent_version"],
            model_id=str(ext_res["model_id"]), model_digest=str(ext_res.get("model_digest", "")),
            prompt_version=ext_res["prompt_version"], schema_version=ext_res["schema_version"],
            input_reference=f"doc:{doc_id}:{logical_name}",
            input_summary=f"{d_type} ({len(text_content)} chars, effective {eff_date})",
            output_payload=(ext_res["extractor_output"].to_dict() if ext_res.get("ok") and ext_res.get("extractor_output") else None),
            validation_results=ext_res.get("validation_results", []),
            confidence_indicators=ext_res.get("confidence_indicators", {}),
            retry_count=int(ext_res.get("retry_count", 0)),
            processing_status=ext_res["inference_mode"].upper(),
            human_review_required=bool(ext_res.get("human_review_required")),
            cache_hit=bool(ext_res.get("cache_hit")),
            is_live_llm=bool(ext_res.get("is_live_llm")),
            execution_duration_ms=int(ext_res.get("duration_ms", 0)),
            error_category=ext_res.get("error_category"),
            error_message=ext_res.get("error_message"),
            thinking_enabled=bool(ext_res.get("thinking_enabled", False)),
            context_length=ext_res.get("context_length"),
            max_output_tokens=ext_res.get("max_output_tokens"),
            params_used=ext_res.get("params_used"),
        )
        if not ext_res["ok"]:
            err_cat = str(ext_res.get("error_category") or "PENDING_INFERENCE")
            fail_status = "VALIDATION_FAILED" if "VALIDATION" in err_cat or "SCHEMA" in err_cat else err_cat
            _update_source_doc_status_and_diagnostics(
                db,
                doc_id,
                fail_status,
                {
                    "model_id": ext_res.get("model_id"),
                    "prompt_version": ext_res.get("prompt_version"),
                    "schema_version": ext_res.get("schema_version"),
                    "inference_mode": ext_res.get("inference_mode"),
                    "retry_count": int(ext_res.get("retry_count", 0)),
                    "error_category": err_cat,
                    "errors": [str(ext_res.get("error_message") or "Extraction failed.")],
                    "validation_results": ext_res.get("validation_results", []),
                    "temporal_context": temporal_ctx,
                },
            )
            is_nr, _ = open_review_item(
                db, project_id=project_id, category="PENDING_INFERENCE", severity="HIGH",
                title=f"Pending inference / manual review: {logical_name}",
                description=f"{ext_res.get('error_category')}: {ext_res.get('error_message')}",
                entity_type="source_document", entity_id=str(doc_id),
                source_document_id=doc_id, evidence_quote=text_content[:240],
                idempotency_key=f"pend_inf:{doc_id}",
                options=[
                    {"action": "REQUEST_MORE_INFO", "label": "Flag for manual follow-up"},
                    {"action": "DISMISS", "label": "Dismiss"},
                ],
            )
            reviews_opened += int(is_nr)
            file_reports.append({
                "filename": logical_name,
                "document_id": doc_id,
                "doc_type": d_type,
                "status": fail_status,
                "error_category": err_cat,
                "error": ext_res.get("error_message"),
            })
            continue

        apply_res = _apply_extracted_events_for_document(
            db,
            config=config,
            model_manager=model_manager,
            run_id=run_id,
            project_id=project_id,
            job_id=job_id,
            doc_id=doc_id,
            logical_name=logical_name,
            d_type=d_type,
            text_content=text_content,
            eff_date=eff_date,
            proj=proj,
            client=client,
            active_pv=active_pv,
            roster=roster,
            aliases=aliases,
            allocs=allocs,
            policy=policy,
            policy_ver=policy_ver,
            ext_res=ext_res,
            temporal_context=temporal_ctx,
            generate_daily_drafts=generate_daily_drafts,
            use_cache=True,
            model_override=None,
            allow_reprocess_existing=False,
        )
        events_created += apply_res["events_created"]
        events_applied += apply_res["events_applied"]
        reviews_opened += apply_res["reviews_opened"]
        drafts_created += apply_res["drafts_created"]
        if apply_res.get("plan_change_proposed"):
            plan_change_proposed = apply_res["plan_change_proposed"]

        file_reports.append({
            "filename": logical_name,
            "document_id": doc_id,
            "doc_type": d_type,
            "effective_date": eff_date,
            "events_extracted": len(ext_res["extractor_output"].events),
            "events_applied": apply_res["events_applied"],
            "consents_deferred": apply_res["consents_deferred"],
            "inference_mode": ext_res["inference_mode"],
            "model_id": ext_res["model_id"],
            "status": apply_res["extraction_status"],
            "diagnostics": apply_res["diagnostics"],
            "injection_flags": len(injection_flags),
        })

    # Step 12-13: Recalculate attendance, eligibility, and allowed lifecycle transitions
    _emit("recalculating_states", 83, f"Recalculating trainee attendance, eligibility, and lifecycle stages ({project_date})")
    recalc_res = recalculate_project_states(db, project_id, project_date, policy)

    # Step 14: Evaluate configurable risk & stuck detection rules
    _emit("evaluating_risks", 89, "Evaluating attendance, consent, and no-contact risk rules")
    risk_res = evaluate_project_risks(db, project_id, project_date, policy)

    # Create coordinator-confirmation review items for DR-01(b) dropout candidates
    for dc in risk_res["dropout_candidates"]:
        is_nr, _ = open_review_item(
            db, project_id=project_id, category="DROPOUT_CONFIRMATION", severity="CRITICAL",
            title=f"Confirm no-contact dropout candidate: {dc['trainee_code']} {dc['full_name']}",
            description=(
                f"{dc['working_days']} working day(s) without contact after {dc['nudges']} logged outbound nudge(s) "
                f"as of {project_date}. Meets handbook DR-01(b); requires coordinator confirmation (DR-02). No fee refund (PR-06)."
            ),
            entity_type="trainee", entity_id=str(dc["trainee_id"]),
            evidence_quote=f"{dc['working_days']} working days no contact, {dc['nudges']} sent nudges as of {project_date}",
            idempotency_key=f"drop_nocontact:{project_id}:{dc['trainee_id']}",
            options=[
                {"action": "CONFIRM_DROPOUT", "label": "Confirm DROPPED (no fee refund)", "payload": {"reason": f"No contact for {dc['working_days']} working days after {dc['nudges']} nudges"}},
                {"action": "DISMISS", "label": "Keep active & send another nudge"},
            ],
        )
        reviews_opened += int(is_nr)

    # Step 16: Generate grounded Daily Client Status draft (due by 18:00 IST on training days)
    if generate_daily_drafts:
        _emit("drafting_daily_update", 94, "Generating grounded daily client status draft")
        with db.read() as conn:
            sc_rows = conn.execute(
                "SELECT overall_stage, COUNT(*) AS c FROM project_memberships WHERE project_id = ? GROUP BY overall_stage",
                (project_id,),
            ).fetchall()
            stage_counts = {r["overall_stage"]: int(r["c"]) for r in sc_rows}
            open_revs = conn.execute("SELECT title FROM review_items WHERE project_id = ? AND status = 'OPEN' LIMIT 6", (project_id,)).fetchall()
        fin = get_financial_summary(db, project_id, int(policy.get("abc_approval_threshold_paise", 6000000)))
        cost_txt = "\n".join(
            f"- {p}: {fin['by_payer'][p]['net_actual_display']} incurred"
            + (f" (+ {format_inr(fin['by_payer'][p]['PROPOSED'])} proposed)" if fin["by_payer"][p]["PROPOSED"] else "")
            for p in ("CLIENT", "ABC", "TRAINEE")
            if fin["by_payer"][p]["net_actual_paise"] or fin["by_payer"][p]["PROPOSED"]
        )
        highlights = (
            f"- Processed {docs_processed} document(s) for {project_date} ({docs_duplicate} duplicate resend(s) skipped).\n"
            f"- {recalc_res['transitions_applied']} trainee lifecycle transition(s) applied.\n"
            f"- Open human review items: {len(open_revs)}."
        )
        dr_daily = run_drafter_agent(
            purpose="DAILY_CLIENT_STATUS",
            recipient_role="CLIENT",
            recipient_name=client.get("primary_contact_name") or client["name"],
            project_code=proj["project_code"],
            project_title=proj["title"],
            verified_facts={
                "project_date": project_date,
                "active_plan_version": active_pv["version_number"],
                "total_trainees": len(roster),
                "stage_counts": stage_counts,
                "highlights": highlights,
                "cost_summary_text": cost_txt,
            },
            unresolved_items=[r["title"] for r in open_revs],
            fact_ids=[f"run:{run_id}", f"plan:v{active_pv['version_number']}", f"ledger:{project_id}"],
            model_manager=model_manager,
            policy_version=policy_ver,
            allow_fallback=config.allow_deterministic_fallback,
        )
        if dr_daily["ok"] and dr_daily.get("draft"):
            d_ok, _ = create_draft(
                db, project_id=project_id, purpose="DAILY_CLIENT_STATUS", recipient_role="CLIENT",
                recipient_ref=f"client:{client['id']}", recipient_name=client.get("primary_contact_name") or client["name"],
                recipient_contact=client.get("primary_contact_email") or "",
                subject=dr_daily["draft"].subject, body=dr_daily["draft"].body,
                supporting_fact_ids=dr_daily["draft"].supporting_fact_ids,
                idempotency_key=f"draft_daily:{project_id}:{project_date}",
                inference_mode=dr_daily["inference_mode"],
            )
            drafts_created += int(d_ok)
            record_agent_trace(
                db, run_id=run_id, project_id=project_id, job_id=job_id,
                processing_stage="daily_status_drafting",
                agent_name=dr_daily["agent_name"], agent_version=dr_daily["agent_version"],
                model_id=str(dr_daily["model_id"]), prompt_version=dr_daily["prompt_version"],
                schema_version=dr_daily["schema_version"],
                input_reference=f"run:{run_id}:{project_date}",
                input_summary=f"Verified stage counts & ledger totals for {project_date}",
                output_payload={"subject": dr_daily["draft"].subject, "fact_ids": dr_daily["draft"].supporting_fact_ids},
                processing_status=dr_daily["inference_mode"].upper(),
                human_review_required=True,
                cache_hit=bool(dr_daily.get("cache_hit")),
                is_live_llm=bool(dr_daily.get("is_live_llm")),
                execution_duration_ms=int(dr_daily.get("duration_ms", 0)),
            )

    run_status = (
        "PARTIAL_SUCCESS" if docs_quarantined > 0 and docs_processed > 0
        else ("QUARANTINED" if docs_quarantined > 0 and docs_processed == 0
              else ("DUPLICATE_NOOP" if docs_duplicate == len(files) and len(files) > 0 else "COMPLETED"))
    )
    duration_ms = int((time.monotonic() - t_start) * 1000)
    summary_payload = {
        "day_label": day_label,
        "duration_ms": duration_ms,
        "transitions_applied": recalc_res["transitions_applied"],
        "file_reports": file_reports,
        "plan_change_proposed": plan_change_proposed["version_number"] if plan_change_proposed else None,
    }
    with db.write() as conn:
        conn.execute(
            """
            UPDATE run_logs
            SET status = ?, documents_processed = ?, documents_duplicate = ?, documents_quarantined = ?,
                events_created = ?, events_applied = ?, reviews_opened = ?, alerts_opened = ?,
                drafts_created = ?, summary_json = ?, completed_at = ?
            WHERE id = ?
            """,
            (
                run_status, docs_processed, docs_duplicate, docs_quarantined,
                events_created, events_applied, reviews_opened, risk_res["alerts_opened"],
                drafts_created, json.dumps(summary_payload, default=str), utc_now_iso(), run_id,
            ),
        )

    return {
        "ok": True,
        "run_id": run_id,
        "project_id": project_id,
        "project_date": project_date,
        "day_label": day_label,
        "status": run_status,
        "duration_ms": duration_ms,
        "documents_total": len(files),
        "documents_processed": docs_processed,
        "documents_duplicate": docs_duplicate,
        "documents_quarantined": docs_quarantined,
        "events_created": events_created,
        "events_applied": events_applied,
        "transitions_applied": recalc_res["transitions_applied"],
        "reviews_opened": reviews_opened,
        "alerts_opened": risk_res["alerts_opened"],
        "drafts_created": drafts_created,
        "file_reports": file_reports,
        "plan_change_proposed": plan_change_proposed,
    }


def reprocess_source_document(
    *,
    db: Database,
    config: RelayConfig,
    model_manager: OllamaModelManager,
    project_id: int,
    document_id: int,
    use_cache: bool = False,
    model_override: Optional[str] = None,
    generate_daily_drafts: bool = True,
) -> Dict[str, Any]:
    """Re-extract an existing unstructured source document and execute the full shared reconciliation pipeline
    without resetting the database or duplicating canonical records/charges.
    """
    policy = db.get_active_policy()
    policy_ver = str(policy.get("version_tag", "v1.0.0-abc-default"))
    with db.read() as conn:
        doc = conn.execute(
            "SELECT * FROM source_documents WHERE id = ? AND project_id = ?",
            (document_id, project_id),
        ).fetchone()
        if not doc:
            return {"ok": False, "error": f"Document #{document_id} not found for project #{project_id}."}
        doc_d = dict(doc)
        proj = dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        client = dict(conn.execute("SELECT * FROM clients WHERE id = ?", (proj["client_id"],)).fetchone())
        active_pv = (
            dict(conn.execute("SELECT * FROM plan_versions WHERE id = ?", (proj["active_plan_version_id"],)).fetchone())
            if proj.get("active_plan_version_id")
            else None
        )
        allocs = (
            rows_to_dicts(conn.execute(
                """
                SELECT va.*, tt.skill, v.vendor_code, v.vendor_name, v.contact_email, vb.batch_code, vb.start_date, vb.end_date, vb.test_day, vb.cert_exam_date
                FROM vendor_allocations va
                JOIN training_tracks tt ON tt.id = va.training_track_id
                JOIN vendors v ON v.id = va.vendor_id
                JOIN vendor_batches vb ON vb.id = va.vendor_batch_id
                WHERE va.plan_version_id = ? AND va.allocation_status = 'ACTIVE'
                """,
                (active_pv["id"],),
            ).fetchall())
            if active_pv
            else []
        )
        roster = rows_to_dicts(conn.execute("SELECT * FROM trainees WHERE project_id = ? ORDER BY trainee_code ASC", (project_id,)).fetchall())
        aliases = rows_to_dicts(conn.execute("SELECT * FROM trainee_aliases WHERE project_id = ?", (project_id,)).fetchall())
        known_vendors = rows_to_dicts(conn.execute("SELECT * FROM vendors WHERE project_scope IN ('GLOBAL', ?)", (proj["project_code"],)).fetchall())
        all_skills = sorted({
            str(r["skill"])
            for r in conn.execute(
                "SELECT skill FROM vendor_skills UNION SELECT skill FROM training_tracks WHERE project_id = ?",
                (project_id,),
            ).fetchall()
            if r["skill"]
        })

    text_content = str(doc_d.get("content_text") or "").strip()
    if not text_content:
        return {"ok": False, "error": "Document has no text content to re-extract."}

    raw_meta = json.loads(doc_d.get("metadata_json") or "{}")
    temporal_ctx = dict(raw_meta.get("temporal_context") or {})
    pt = parse_text_or_email(text_content.encode("utf-8"), ext=".txt")
    eff_date = str(pt.document_date_iso or doc_d.get("effective_date") or proj.get("simulated_date") or utc_now_iso()[:10])
    if pt.prompt_date_iso and "prompt_date" not in temporal_ctx:
        temporal_ctx["prompt_date"] = pt.prompt_date_iso
    if pt.message_dates_iso:
        temporal_ctx["message_dates"] = pt.message_dates_iso
        temporal_ctx["is_multi_day_log"] = bool(pt.is_multi_day_log)
    if pt.document_date_iso and str(doc_d.get("effective_date") or "") != pt.document_date_iso:
        with db.write() as conn:
            raw_meta["temporal_context"] = temporal_ctx
            conn.execute(
                "UPDATE source_documents SET effective_date = ?, metadata_json = ? WHERE id = ?",
                (eff_date, json.dumps(raw_meta, default=str), document_id),
            )

    d_type = str(doc_d.get("doc_type") or "unstructured_text")
    logical_name = str(doc_d.get("logical_name") or doc_d.get("filename") or f"doc_{document_id}")
    run_id = f"retry_{uuid.uuid4().hex[:10]}"

    ext_res = run_extractor_agent(
        text=text_content,
        doc_type=d_type,
        effective_date=eff_date,
        roster=roster,
        known_skills=all_skills,
        known_vendors=known_vendors,
        model_manager=model_manager,
        policy_version=policy_ver,
        allow_fallback=config.allow_deterministic_fallback,
        use_cache=use_cache,
        model_override=model_override,
    )
    record_agent_trace(
        db, run_id=run_id, project_id=project_id, job_id=None,
        processing_stage="document_reextraction",
        agent_name=ext_res["agent_name"], agent_version=ext_res["agent_version"],
        model_id=str(ext_res["model_id"]), model_digest=str(ext_res.get("model_digest", "")),
        prompt_version=ext_res["prompt_version"], schema_version=ext_res["schema_version"],
        input_reference=f"doc:{document_id}:{logical_name}",
        input_summary=f"Re-extract ({'cached' if use_cache else 'no-cache'}): {d_type} ({len(text_content)} chars)",
        output_payload=(ext_res["extractor_output"].to_dict() if ext_res.get("ok") and ext_res.get("extractor_output") else None),
        validation_results=ext_res.get("validation_results", []),
        confidence_indicators=ext_res.get("confidence_indicators", {}),
        retry_count=int(ext_res.get("retry_count", 0)),
        processing_status=ext_res["inference_mode"].upper(),
        human_review_required=bool(ext_res.get("human_review_required")),
        cache_hit=bool(ext_res.get("cache_hit")),
        is_live_llm=bool(ext_res.get("is_live_llm")),
        execution_duration_ms=int(ext_res.get("duration_ms", 0)),
        error_category=ext_res.get("error_category"),
        error_message=ext_res.get("error_message"),
        thinking_enabled=bool(ext_res.get("thinking_enabled", False)),
        context_length=ext_res.get("context_length"),
        max_output_tokens=ext_res.get("max_output_tokens"),
        params_used=ext_res.get("params_used"),
    )
    if not ext_res["ok"]:
        err_cat = str(ext_res.get("error_category") or "PENDING_INFERENCE")
        fail_status = "VALIDATION_FAILED" if "VALIDATION" in err_cat or "SCHEMA" in err_cat else err_cat
        _update_source_doc_status_and_diagnostics(
            db,
            document_id,
            fail_status,
            {
                "model_id": ext_res.get("model_id"),
                "prompt_version": ext_res.get("prompt_version"),
                "schema_version": ext_res.get("schema_version"),
                "inference_mode": ext_res.get("inference_mode"),
                "retry_count": int(ext_res.get("retry_count", 0)),
                "error_category": err_cat,
                "errors": [str(ext_res.get("error_message") or "Re-extraction failed.")],
                "temporal_context": temporal_ctx,
            },
        )
        return {"ok": False, "error": ext_res.get("error_message"), "error_category": err_cat, "extraction_status": fail_status}

    apply_res = _apply_extracted_events_for_document(
        db,
        config=config,
        model_manager=model_manager,
        run_id=run_id,
        project_id=project_id,
        job_id=None,
        doc_id=document_id,
        logical_name=logical_name,
        d_type=d_type,
        text_content=text_content,
        eff_date=eff_date,
        proj=proj,
        client=client,
        active_pv=active_pv,
        roster=roster,
        aliases=aliases,
        allocs=allocs,
        policy=policy,
        policy_ver=policy_ver,
        ext_res=ext_res,
        temporal_context=temporal_ctx,
        generate_daily_drafts=generate_daily_drafts,
        use_cache=use_cache,
        model_override=model_override,
        allow_reprocess_existing=True,
    )

    now = utc_now_iso()
    with db.write() as conn:
        conn.execute(
            "UPDATE review_items SET status = 'RESOLVED', resolution_json = ?, resolved_at = ? WHERE project_id = ? AND source_document_id = ? AND category = 'PENDING_INFERENCE' AND status = 'OPEN'",
            (json.dumps({"action": "RETRY_EXTRACTION", "run_id": run_id, "new_events": apply_res["events_created"]}), now, project_id, document_id),
        )

    recalculate_project_states(db, project_id, str(proj.get("simulated_date") or eff_date), policy)
    return {
        "ok": True,
        "run_id": run_id,
        "document_id": document_id,
        "filename": logical_name,
        "effective_date": eff_date,
        "model_id": ext_res["model_id"],
        "inference_mode": ext_res["inference_mode"],
        "cache_hit": bool(ext_res.get("cache_hit")),
        "extraction_status": apply_res["extraction_status"],
        "processing_diagnostics": apply_res["diagnostics"],
        "new_events": apply_res["events_created"],
        "duplicate_events_skipped": apply_res["duplicate_events_skipped"],
        "events_applied": apply_res["events_applied"],
        "consents_applied": apply_res["consents_applied"],
        "consents_deferred": apply_res["consents_deferred"],
        "vendor_updates_applied": apply_res["vendor_updates_applied"],
        "plan_change_proposed": apply_res["plan_change_proposed"],
        "refreshed_plan_versions": apply_res["refreshed_plan_versions"],
        "reviews_opened": apply_res["reviews_opened"],
        "drafts_created": apply_res["drafts_created"],
    }


def _reapply_stored_events_for_document(
    *,
    db: Database,
    config: RelayConfig,
    model_manager: OllamaModelManager,
    project_id: int,
    document_id: int,
    generate_daily_drafts: bool = True,
) -> Optional[Dict[str, Any]]:
    """Fallback reconciliation using already-persisted update_events when LLM inference is unavailable during recovery."""
    with db.read() as conn:
        doc = conn.execute("SELECT * FROM source_documents WHERE id = ? AND project_id = ?", (document_id, project_id)).fetchone()
        if not doc:
            return None
        doc_d = dict(doc)
        ev_rows = rows_to_dicts(conn.execute(
            """
            SELECT ue.*, ee.source_location, ee.supporting_quote
            FROM update_events ue
            LEFT JOIN event_evidence ee ON ee.event_id = ue.id
            WHERE ue.project_id = ? AND ue.source_document_id = ?
            ORDER BY ue.id ASC
            """,
            (project_id, document_id),
        ).fetchall())
        if not ev_rows:
            return None
        proj = dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        client = dict(conn.execute("SELECT * FROM clients WHERE id = ?", (proj["client_id"],)).fetchone())
        active_pv = (
            dict(conn.execute("SELECT * FROM plan_versions WHERE id = ?", (proj["active_plan_version_id"],)).fetchone())
            if proj.get("active_plan_version_id")
            else None
        )
        allocs = (
            rows_to_dicts(conn.execute(
                """
                SELECT va.*, tt.skill, v.vendor_code, v.vendor_name, v.contact_email, vb.batch_code, vb.start_date, vb.end_date, vb.test_day, vb.cert_exam_date
                FROM vendor_allocations va
                JOIN training_tracks tt ON tt.id = va.training_track_id
                JOIN vendors v ON v.id = va.vendor_id
                JOIN vendor_batches vb ON vb.id = va.vendor_batch_id
                WHERE va.plan_version_id = ? AND va.allocation_status = 'ACTIVE'
                """,
                (active_pv["id"],),
            ).fetchall())
            if active_pv
            else []
        )
        roster = rows_to_dicts(conn.execute("SELECT * FROM trainees WHERE project_id = ? ORDER BY trainee_code ASC", (project_id,)).fetchall())
        aliases = rows_to_dicts(conn.execute("SELECT * FROM trainee_aliases WHERE project_id = ?", (project_id,)).fetchall())

    policy = db.get_active_policy()
    policy_ver = str(policy.get("version_tag", "v1.0.0-abc-default"))
    events_out = [
        ExtractedEventItem(
            event_type=str(r["event_type"]),
            entity_type=str(r["entity_type"]),
            raw_entity_ref=str(r["raw_entity_ref"] or "UNKNOWN"),
            effective_date=str(r["effective_at"] or doc_d.get("effective_date") or ""),
            values=json.loads(r.get("payload_json") or "{}"),
            certainty=str(r["certainty"] or "CONFIRMED"),
            source_location=str(r.get("source_location") or "stored_event"),
            supporting_quote=str(r.get("supporting_quote") or ""),
            confidence_estimate=float(r.get("confidence_estimate") or 0.9),
            review_required=bool(r.get("review_required")),
        )
        for r in ev_rows
    ]
    from relay.schemas import ExtractorOutput
    ext_res = {
        "ok": True,
        "agent_name": "StoredEventReconciler",
        "agent_version": "1.0.0",
        "model_id": "stored-events",
        "prompt_version": "stored",
        "schema_version": "1.0",
        "inference_mode": "deterministic_recovery",
        "extractor_output": ExtractorOutput(events=events_out),
        "warnings": ["Reconciled from stored update_events because live inference was unavailable."],
    }
    raw_meta = json.loads(doc_d.get("metadata_json") or "{}")
    run_id = f"rec_{uuid.uuid4().hex[:10]}"
    apply_res = _apply_extracted_events_for_document(
        db,
        config=config,
        model_manager=model_manager,
        run_id=run_id,
        project_id=project_id,
        job_id=None,
        doc_id=document_id,
        logical_name=str(doc_d.get("logical_name") or doc_d.get("filename") or f"doc_{document_id}"),
        d_type=str(doc_d.get("doc_type") or "unstructured_text"),
        text_content=str(doc_d.get("content_text") or ""),
        eff_date=str(doc_d.get("effective_date") or proj.get("simulated_date") or ""),
        proj=proj,
        client=client,
        active_pv=active_pv,
        roster=roster,
        aliases=aliases,
        allocs=allocs,
        policy=policy,
        policy_ver=policy_ver,
        ext_res=ext_res,
        temporal_context=dict(raw_meta.get("temporal_context") or {}),
        generate_daily_drafts=generate_daily_drafts,
        allow_reprocess_existing=True,
    )
    return {
        "ok": True,
        "run_id": run_id,
        "document_id": document_id,
        "filename": doc_d.get("logical_name") or doc_d.get("filename"),
        "extraction_status": apply_res["extraction_status"],
        "processing_diagnostics": apply_res["diagnostics"],
        "events_applied": apply_res["events_applied"],
        "consents_applied": apply_res["consents_applied"],
        "consents_deferred": apply_res["consents_deferred"],
        "vendor_updates_applied": apply_res["vendor_updates_applied"],
        "plan_change_proposed": apply_res["plan_change_proposed"],
        "reconciled_from_stored_events": True,
    }


def recover_project_documents(
    *,
    db: Database,
    config: RelayConfig,
    model_manager: OllamaModelManager,
    project_id: int,
    use_cache: bool = False,
    model_override: Optional[str] = None,
    generate_daily_drafts: bool = True,
    progress_callback: Optional[Callable[[str, int, str], None]] = None,
) -> Dict[str, Any]:
    """Safely recover unapplied/failed/PARSED unstructured documents and deferred consents without wiping the DB
    or altering resolved Human Review decisions.
    """
    def _emit(stage: str, pct: int, detail: str) -> None:
        if progress_callback is not None:
            try:
                progress_callback(stage, pct, detail)
            except Exception:
                pass

    _emit("scanning_documents", 10, "Scanning ingested documents for unapplied changes or pending inference")
    with db.read() as conn:
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            return {"ok": False, "error": f"Project #{project_id} not found."}
        proj_d = dict(proj)
        candidates = rows_to_dicts(conn.execute(
            """
            SELECT sd.*
            FROM source_documents sd
            WHERE sd.project_id = ?
              AND sd.is_duplicate = 0
              AND sd.doc_type NOT IN (
                  'attendance_csv', 'test_results_csv', 'retest_results_csv',
                  'project_brief', 'client_brief', 'clarification_reply', 'client_clarification',
                  'roster_csv', 'vendor_csv', 'vendors_csv', 'vendor_batches_csv', 'generic_csv',
                  'policy_doc', 'reference_doc', 'pdf_document', 'image_document'
              )
              AND (
                  sd.extraction_status IN (
                      'PARSED', 'NO_ACTIONABLE_EVENTS', 'PENDING_INFERENCE',
                      'OUTPUT_TRUNCATED', 'FAILED', 'VALIDATION_FAILED', 'PLAN_REVISION_FAILED',
                      'OLLAMA_OFFLINE', 'MODEL_NOT_INSTALLED', 'MODEL_TIMEOUT', 'OUT_OF_MEMORY', 'BUDGET_EXHAUSTED'
                  )
                  OR EXISTS (
                      SELECT 1 FROM update_events ue
                      WHERE ue.source_document_id = sd.id
                        AND ue.event_type IN (
                            'CLIENT_REQUIREMENTS_CHANGED', 'VENDOR_AVAILABILITY_CHANGED',
                            'CONSENT_GIVEN', 'CONSENT_REFUSED', 'CONSENT_WITHDRAWN', 'CONSENT_UNCONFIRMED'
                        )
                        AND sd.extraction_status NOT IN ('PLAN_REVISION_GENERATED', 'EXTRACTED_APPLIED')
                  )
              )
            ORDER BY COALESCE(sd.effective_date, '') ASC,
                     CASE sd.doc_type WHEN 'client_email' THEN 0 WHEN 'vendor_email' THEN 1 ELSE 2 END ASC,
                     sd.id ASC
            """,
            (project_id,),
        ).fetchall())

    recovered_docs: List[Dict[str, Any]] = []
    failed_docs: List[Dict[str, Any]] = []
    proposed_plans: List[Dict[str, Any]] = []
    total = max(1, len(candidates))

    for idx, doc in enumerate(candidates, start=1):
        did = int(doc["id"])
        lname = str(doc.get("logical_name") or doc.get("filename") or f"doc_{did}")
        _emit("recovering_document", 15 + int((idx - 1) * 70 / total), f"Recovering {idx}/{len(candidates)}: {lname}")
        if not str(doc.get("content_text") or "").strip():
            stored_res = _reapply_stored_events_for_document(
                db=db, config=config, model_manager=model_manager, project_id=project_id, document_id=did, generate_daily_drafts=generate_daily_drafts
            )
            if stored_res:
                recovered_docs.append(stored_res)
                if stored_res.get("plan_change_proposed"):
                    proposed_plans.append(stored_res["plan_change_proposed"])
            continue

        res = reprocess_source_document(
            db=db,
            config=config,
            model_manager=model_manager,
            project_id=project_id,
            document_id=did,
            use_cache=use_cache,
            model_override=model_override,
            generate_daily_drafts=generate_daily_drafts,
        )
        if not res.get("ok"):
            stored_res = _reapply_stored_events_for_document(
                db=db, config=config, model_manager=model_manager, project_id=project_id, document_id=did, generate_daily_drafts=generate_daily_drafts
            )
            if stored_res and stored_res.get("ok"):
                recovered_docs.append(stored_res)
                if stored_res.get("plan_change_proposed"):
                    proposed_plans.append(stored_res["plan_change_proposed"])
            else:
                failed_docs.append({"document_id": did, "filename": lname, "error": res.get("error"), "error_category": res.get("error_category")})
        else:
            recovered_docs.append(res)
            if res.get("plan_change_proposed"):
                proposed_plans.append(res["plan_change_proposed"])

    # Also reconcile any pending_consents whose track now exists on active/proposed plans
    _emit("reconciling_consents", 90, "Reconciling deferred consents and recalculating project states")
    consents_reconciled = 0
    with db.read() as conn:
        has_pc = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='pending_consents'").fetchone() is not None
        open_skills = (
            [r["skill"] for r in conn.execute("SELECT DISTINCT tt.skill FROM training_tracks tt WHERE tt.project_id = ?", (project_id,)).fetchall()]
            if has_pc
            else []
        )
    for sk in open_skills:
        rc = reconcile_pending_consents_for_track(db, project_id=project_id, skill=str(sk))
        consents_reconciled += int(rc.get("reconciled", 0))

    policy = db.get_active_policy()
    recalc = recalculate_project_states(db, project_id, str(proj_d.get("simulated_date") or utc_now_iso()[:10]), policy)
    return {
        "ok": len(failed_docs) == 0,
        "project_id": project_id,
        "documents_scanned": len(candidates),
        "documents_recovered": len(recovered_docs),
        "documents_failed": len(failed_docs),
        "consents_reconciled": consents_reconciled,
        "transitions_applied": recalc.get("transitions_applied", 0),
        "proposed_plans": proposed_plans,
        "recovered": recovered_docs,
        "failed": failed_docs,
    }

