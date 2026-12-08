"""Human Review Queue service for ambiguous identities, conflicting attendance, rumours, and policy ambiguities."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from relay.approvals import compute_content_hash, record_approval
from relay.database import Database, rows_to_dicts, utc_now_iso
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
    """Resolve an open review item transactionally with full approval audit record and strict PR-07 enforcement."""
    with db.read() as conn:
        row = conn.execute("SELECT * FROM review_items WHERE id = ?", (review_id,)).fetchone()
    if not row:
        return False, f"Review item {review_id} not found.", {}
    item = dict(row)
    if item["status"] != "OPEN":
        return False, f"Review item {review_id} is already {item['status']}.", item

    project_id = int(item["project_id"])
    category = item["category"]
    action_u = str(action or "").strip().upper()

    # STRICT PR-07 CHECK: NEVER allow scheduling a 2nd graded retest if Attempt #2 already has a graded outcome!
    if action_u in {"ALLOW_EXCUSED_RETEST_RESCHEDULE", "CONFIRM_ELIGIBLE_RETEST", "ACCEPT_EXPLANATION"} and item.get("entity_id") and str(item["entity_id"]).isdigit():
        tid_chk = int(item["entity_id"])
        track_chk = int(payload.get("training_track_id") or 0)
        with db.read() as conn:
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

    now = utc_now_iso()
    target_type = "DROPOUT_CONFIRMATION" if category == "DROPOUT_CONFIRMATION" else "CONFLICT_RESOLUTION"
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
        decision="APPROVED" if action_u not in {"DISMISS", "REJECT_EXPLANATION"} else "REJECTED",
        comments=comments or f"Action={action_u}",
        evidence={"action": action_u, "payload": payload},
    )
    if not ok_app:
        return False, app_msg, {}

    effect_notes: List[str] = []
    with db.write() as conn:
        proj_sim = conn.execute("SELECT simulated_date FROM projects WHERE id = ?", (project_id,)).fetchone()
        eff_date = (proj_sim["simulated_date"] if proj_sim and proj_sim["simulated_date"] else now[:10])

        if action_u == "CONFIRM_DROPOUT" and item.get("entity_id"):
            tid = int(item["entity_id"])
            cur_m = conn.execute(
                "SELECT overall_stage FROM project_memberships WHERE project_id = ? AND trainee_id = ?",
                (project_id, tid),
            ).fetchone()
            prev_stage = cur_m["overall_stage"] if cur_m else "ENROLLED"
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
                (project_id, tid, prev_stage, f"Coordinator-confirmed dropout: {reason}", f"{reviewer_name} ({reviewer_role})", eff_date, now),
            )
            conn.execute(
                "UPDATE alerts SET status = 'RESOLVED', resolution_evidence = ?, resolved_at = ? WHERE project_id = ? AND trainee_id = ? AND status = 'OPEN'",
                (f"Dropout confirmed by {reviewer_name} (approval #{app_id}). No fee refund per PR-06.", now, project_id, tid),
            )
            effect_notes.append(f"Trainee #{tid} transitioned {prev_stage} -> DROPPED (fees retained per PR-06).")

        elif action_u == "RESOLVE_ATTENDANCE_CONFLICT":
            chosen_status = str(payload.get("status", "PRESENT")).upper()
            tid = int(payload.get("trainee_id") or item.get("entity_id") or 0)
            track_id = int(payload.get("training_track_id") or 0)
            session_date = str(payload.get("session_date") or "")
            if tid and track_id and session_date and chosen_status in {"PRESENT", "ABSENT", "EXCUSED"}:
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
            if tid and alias_text:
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
            effect_notes.append(f"Logged follow-up information request ({comments or 'pending supporting evidence'}).")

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

        new_status = "DISMISSED" if action_u == "DISMISS" else "RESOLVED"
        conn.execute(
            """
            UPDATE review_items
            SET status = ?, resolution_json = ?, resolved_by = ?, resolved_role = ?, resolved_at = ?
            WHERE id = ?
            """,
            (new_status, json.dumps({"action": action_u, "payload": payload, "comments": comments, "approval_id": app_id, "effects": effect_notes}), reviewer_name, reviewer_role, now, review_id),
        )

    return True, " ".join(effect_notes) or f"Review item #{review_id} marked {action_u}.", {"approval_id": app_id, "effects": effect_notes}

