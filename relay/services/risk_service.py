"""Configurable deterministic risk & stuck trainee detection with stable incident IDs and deduplication."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from relay.database import Database, rows_to_dicts, utc_now_iso
from relay.rules import count_working_days_between
from relay.services.review_service import verify_written_withdrawal_event


def upsert_alert(
    db: Database,
    *,
    project_id: int,
    incident_key: str,
    rule_id: str,
    severity: str,
    title: str,
    facts: Dict[str, Any],
    suggested_action: str,
    trainee_id: Optional[int] = None,
    training_track_id: Optional[int] = None,
) -> tuple[bool, int]:
    """Prevent duplicate open alerts for an unchanged incident; allow a fresh incident after prior resolution."""
    now = utc_now_iso()
    with db.write() as conn:
        existing = conn.execute(
            "SELECT id, status FROM alerts WHERE project_id = ? AND incident_key = ? AND status IN ('OPEN','ACKNOWLEDGED') LIMIT 1",
            (project_id, incident_key),
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE alerts SET facts_json = ?, severity = ?, title = ?, suggested_action = ?, last_evaluated_at = ? WHERE id = ?",
                (json.dumps(facts, default=str), severity, title[:220], suggested_action[:400], now, existing["id"]),
            )
            return False, int(existing["id"])
        cur = conn.execute(
            """
            INSERT INTO alerts (
                project_id, incident_key, trainee_id, training_track_id, rule_id,
                severity, title, facts_json, suggested_action, status, created_at, last_evaluated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)
            """,
            (
                project_id, incident_key, trainee_id, training_track_id, rule_id,
                severity, title[:220], json.dumps(facts, default=str), suggested_action[:400], now, now,
            ),
        )
        return True, int(cur.lastrowid)


def resolve_alert_if_open(db: Database, project_id: int, incident_key: str, evidence: str) -> None:
    now = utc_now_iso()
    with db.write() as conn:
        conn.execute(
            "UPDATE alerts SET status = 'RESOLVED', resolution_evidence = ?, resolved_at = ? WHERE project_id = ? AND incident_key = ? AND status IN ('OPEN','ACKNOWLEDGED')",
            (evidence, now, project_id, incident_key),
        )


def evaluate_project_risks(db: Database, project_id: int, project_date: str, policy: Dict[str, Any]) -> Dict[str, Any]:
    """Run all deterministic stuck & at-risk rules across trainees and tracks using simulated project_date."""
    warn_absences = int(policy.get("risk_absences_warning", 2))
    drop_wd = int(policy.get("dropout_no_contact_working_days", 3))
    drop_nudges = int(policy.get("dropout_min_nudges", 2))
    working_days = policy.get("working_days", [0, 1, 2, 3, 4])
    holidays = policy.get("holidays", [])
    min_att_pct = int(policy.get("min_attendance_pct", 80))

    opened = 0
    dropout_candidates: List[Dict[str, Any]] = []

    with db.read() as conn:
        trainees = conn.execute(
            """
            SELECT t.id, t.trainee_code, t.full_name, t.email, pm.overall_stage
            FROM trainees t
            JOIN project_memberships pm ON pm.trainee_id = t.id AND pm.project_id = t.project_id
            WHERE t.project_id = ?
            """,
            (project_id,),
        ).fetchall()
        track_states = conn.execute(
            """
            SELECT tts.*, tt.skill, tt.payer, tt.certification_required
            FROM trainee_track_states tts
            JOIN training_tracks tt ON tt.id = tts.training_track_id
            WHERE tts.project_id = ?
            """,
            (project_id,),
        ).fetchall()
        eval_date = str(project_date or "")[:10]
        contacts = conn.execute(
            """
            SELECT * FROM contact_events
            WHERE project_id = ?
              AND substr(COALESCE(effective_at, ''), 1, 10) != ''
              AND substr(effective_at, 1, 10) <= ?
            ORDER BY effective_at ASC
            """,
            (project_id, eval_date),
        ).fetchall()
        withdrawals = conn.execute(
            """
            SELECT * FROM update_events
            WHERE project_id = ? AND event_type = 'WITHDRAWAL_REQUESTED'
              AND entity_type = 'trainee'
              AND certainty = 'CONFIRMED'
              AND event_state IN ('VALIDATED', 'NEEDS_REVIEW', 'APPROVED', 'APPLIED')
              AND substr(COALESCE(effective_at, ''), 1, 10) != ''
              AND substr(effective_at, 1, 10) <= ?
            ORDER BY effective_at DESC, id DESC
            """,
            (project_id, eval_date),
        ).fetchall()
        pending_v2 = conn.execute(
            "SELECT * FROM plan_versions WHERE project_id = ? AND status IN ('BLOCKED','AWAITING_APPROVAL','DRAFT') AND version_number > 1 ORDER BY version_number DESC LIMIT 1",
            (project_id,),
        ).fetchone()

        contacts_by_trainee: Dict[int, List[Dict[str, Any]]] = {}
        for c in contacts:
            contacts_by_trainee.setdefault(int(c["trainee_id"]), []).append(dict(c))

        trainees_by_id: Dict[int, Dict[str, Any]] = {int(t["id"]): dict(t) for t in trainees}
        withdrawal_tids: set[int] = set()
        for w in withdrawals:
            eid = str(w["entity_id"] or "")
            if not eid.isdigit():
                continue
            wtid = int(eid)
            if wtid in withdrawal_tids or wtid not in trainees_by_id:
                continue
            ok_w, _, _ = verify_written_withdrawal_event(
                conn,
                project_id=project_id,
                trainee_row=trainees_by_id[wtid],
                event_row=dict(w),
                eval_date=eval_date,
                contacts_up_to_eval=contacts_by_trainee.get(wtid, []),
            )
            if ok_w:
                withdrawal_tids.add(wtid)

    ts_by_trainee: Dict[int, List[Dict[str, Any]]] = {}
    for ts in track_states:
        ts_by_trainee.setdefault(int(ts["trainee_id"]), []).append(dict(ts))

    for tr in trainees:
        tid = int(tr["id"])
        tcode = tr["trainee_code"]
        tname = tr["full_name"]
        stage = tr["overall_stage"]
        if stage == "DROPPED":
            continue

        tracks = ts_by_trainee.get(tid, [])
        for ts in tracks:
            sk = ts["skill"]
            track_id = int(ts["training_track_id"])
            abs_cnt = int(ts["sessions_absent"] or 0)
            miss_cnt = int(ts["sessions_missing"] or 0)
            conf_cnt = int(ts["sessions_conflicted"] or 0)
            elig = ts["eligibility_status"]
            ast = ts["assessment_state"]

            # Repeated confirmed absences
            ik_abs = f"absences:{tid}:{track_id}"
            if abs_cnt >= warn_absences:
                sev = "HIGH" if abs_cnt >= 3 else "MEDIUM"
                is_new, _ = upsert_alert(
                    db, project_id=project_id, incident_key=ik_abs, rule_id="RK-ATT-01",
                    severity=sev, trainee_id=tid, training_track_id=track_id,
                    title=f"{tcode} {tname}: {abs_cnt} confirmed absence(s) in {sk}",
                    facts={"trainee_code": tcode, "skill": sk, "absent": abs_cnt, "held": ts["sessions_held"], "present": ts["sessions_present"]},
                    suggested_action="Send attendance nudge (requires coordinator approval) and verify engagement.",
                )
                opened += int(is_new)

            # Attendance below 80% eligibility
            ik_elig = f"ineligible:{tid}:{track_id}"
            if elig == "INELIGIBLE":
                pct = (int(ts["attendance_pct_bp"]) / 100.0) if ts["attendance_pct_bp"] is not None else 0.0
                is_new, _ = upsert_alert(
                    db, project_id=project_id, incident_key=ik_elig, rule_id="TR-01",
                    severity="HIGH", trainee_id=tid, training_track_id=track_id,
                    title=f"{tcode} {tname}: {sk} attendance {pct:.1f}% below {min_att_pct}% eligibility",
                    facts={"trainee_code": tcode, "skill": sk, "attendance_pct": pct, "min_pct": min_att_pct},
                    suggested_action="Not eligible to sit test under TR-01 unless excused exceptions apply.",
                )
                opened += int(is_new)
            elif elig == "ELIGIBLE":
                resolve_alert_if_open(db, project_id, ik_elig, f"Attendance reached eligibility threshold as of {project_date}.")

            # Missing vendor register rows
            ik_miss = f"vendor_omit:{tid}:{track_id}"
            if miss_cnt > 0:
                is_new, _ = upsert_alert(
                    db, project_id=project_id, incident_key=ik_miss, rule_id="RK-VND-01",
                    severity="MEDIUM", trainee_id=tid, training_track_id=track_id,
                    title=f"{tcode} {tname}: missing from {sk} vendor register ({miss_cnt} session)",
                    facts={"trainee_code": tcode, "skill": sk, "sessions_missing": miss_cnt},
                    suggested_action="Confirm enrolment with vendor and review attendance denominator policy.",
                )
                opened += int(is_new)
            else:
                resolve_alert_if_open(db, project_id, ik_miss, "Missing session resolved.")

            # Conflicting attendance rows
            ik_conf = f"att_conflict:{tid}:{track_id}"
            if conf_cnt > 0:
                is_new, _ = upsert_alert(
                    db, project_id=project_id, incident_key=ik_conf, rule_id="RK-CON-01",
                    severity="HIGH", trainee_id=tid, training_track_id=track_id,
                    title=f"{tcode} {tname}: conflicting attendance rows in {sk}",
                    facts={"trainee_code": tcode, "skill": sk, "sessions_conflicted": conf_cnt},
                    suggested_action="Resolve conflict in Human Review Queue against original vendor sheets.",
                )
                opened += int(is_new)
            else:
                resolve_alert_if_open(db, project_id, ik_conf, "Attendance conflict resolved by coordinator.")

            # Failed primary assessment -> retest needed
            ik_fail = f"test_fail:{tid}:{track_id}"
            if ast == "FAILED_AWAITING_RETEST":
                is_new, _ = upsert_alert(
                    db, project_id=project_id, incident_key=ik_fail, rule_id="TR-02",
                    severity="MEDIUM", trainee_id=tid, training_track_id=track_id,
                    title=f"{tcode} {tname}: failed {sk} test — eligible for 1 free retest within 7 days",
                    facts={"trainee_code": tcode, "skill": sk, "assessment_state": ast},
                    suggested_action="Schedule free retest #1 (must pass before certification exam).",
                )
                opened += int(is_new)
            elif ast in {"RETEST_PASSED", "PASSED"}:
                resolve_alert_if_open(db, project_id, ik_fail, f"Cleared {sk} assessment ({ast}).")

            # Missed retest -> policy ambiguity
            ik_rt_abs = f"retest_absent:{tid}:{track_id}"
            if ast == "RETEST_ABSENT_REVIEW":
                is_new, _ = upsert_alert(
                    db, project_id=project_id, incident_key=ik_rt_abs, rule_id="PR-07",
                    severity="HIGH", trainee_id=tid, training_track_id=track_id,
                    title=f"{tcode} {tname}: missed {sk} retest — policy review required",
                    facts={"trainee_code": tcode, "skill": sk, "assessment_state": ast},
                    suggested_action="Verify medical slip in Human Review Queue; decide reschedule vs NOT_CLEARED.",
                )
                opened += int(is_new)

            # Pending future certification
            if ts["certification_required"] and ts["certification_state"] in {"ELIGIBLE", "SCHEDULED"}:
                ik_cert = f"cert_pending:{tid}:{track_id}"
                is_new, _ = upsert_alert(
                    db, project_id=project_id, incident_key=ik_cert, rule_id="TR-04",
                    severity="INFO", trainee_id=tid, training_track_id=track_id,
                    title=f"{tcode} {tname}: awaiting {sk} certification exam",
                    facts={"trainee_code": tcode, "skill": sk, "certification_state": ts["certification_state"]},
                    suggested_action="Record exam attendance & result after certification exam date.",
                )
                opened += int(is_new)

        # Dropout rule (b): NO CONTACT for >= 3 working days after >= 2 actual sent nudges on/before project_date (drafts never count!)
        t_contacts = contacts_by_trainee.get(tid, [])
        inbound_replies = [c for c in t_contacts if c["direction"] == "INBOUND" and c["delivery_status"] == "REPLIED"]
        last_reply_date = max((str(c["effective_at"] or "")[:10] for c in inbound_replies), default="")
        outbound_nudges = [
            c for c in t_contacts
            if c["direction"] == "OUTBOUND"
            and c["delivery_status"] in {"SENT", "DELIVERED", "NO_REPLY"}
            and (not last_reply_date or str(c["effective_at"] or "")[:10] > last_reply_date)
        ]

        if len(outbound_nudges) >= drop_nudges:
            first_nudge_date = min(str(c["effective_at"] or "")[:10] for c in outbound_nudges)
            wd_silent = count_working_days_between(
                first_nudge_date, project_date, working_days=working_days, holidays=holidays, inclusive_start=True
            )
            if wd_silent >= drop_wd:
                    ik_drop = f"dropout_candidate_nocontact:{tid}"
                    is_new, _ = upsert_alert(
                        db, project_id=project_id, incident_key=ik_drop, rule_id="DR-01B",
                        severity="CRITICAL", trainee_id=tid,
                        title=f"{tcode} {tname}: dropout candidate ({wd_silent} working days no contact, {len(outbound_nudges)} nudges)",
                        facts={
                            "trainee_code": tcode,
                            "working_days_no_contact": wd_silent,
                            "outbound_nudges": len(outbound_nudges),
                            "first_nudge_date": first_nudge_date,
                            "as_of_date": project_date,
                        },
                        suggested_action="Coordinator confirmation required (DR-02) before marking DROPPED.",
                    )
                    opened += int(is_new)
                    dropout_candidates.append({
                        "trainee_id": tid,
                        "trainee_code": tcode,
                        "full_name": tname,
                        "basis": "NO_CONTACT_3WD_2NUDGES",
                        "working_days": wd_silent,
                        "nudges": len(outbound_nudges),
                    })

        # Dropout rule (a): Written withdrawal awaiting coordinator confirmation
        if tid in withdrawal_tids:
            ik_wd = f"dropout_candidate_written:{tid}"
            is_new, _ = upsert_alert(
                db, project_id=project_id, incident_key=ik_wd, rule_id="DR-01A",
                severity="CRITICAL", trainee_id=tid,
                title=f"{tcode} {tname}: written withdrawal received — awaiting coordinator confirmation",
                facts={"trainee_code": tcode, "basis": "written_withdrawal", "no_refund_policy": "PR-06"},
                suggested_action="Confirm dropout in Human Review Queue (DR-02). Enrolment fees are non-refundable.",
            )
            opened += int(is_new)

    if pending_v2:
        ik_pv2 = f"plan_change_pending:{pending_v2['id']}"
        is_new, _ = upsert_alert(
            db, project_id=project_id, incident_key=ik_pv2, rule_id="PV-01",
            severity="HIGH",
            title=f"Plan v{pending_v2['version_number']} pending resolution ({pending_v2['status']})",
            facts={"plan_version": pending_v2["version_number"], "status": pending_v2["status"]},
            suggested_action="Review vendor options, payer/consent blockers, and approve or revise in Plan Changes.",
        )
        opened += int(is_new)

    return {"alerts_opened": opened, "dropout_candidates": dropout_candidates}


def list_alerts(db: Database, project_id: int, status: Optional[str] = None) -> List[Dict[str, Any]]:
    with db.read() as conn:
        if status and status != "ALL":
            rows = conn.execute(
                """
                SELECT a.*, t.trainee_code, t.full_name AS trainee_name, tt.skill
                FROM alerts a
                LEFT JOIN trainees t ON t.id = a.trainee_id
                LEFT JOIN training_tracks tt ON tt.id = a.training_track_id
                WHERE a.project_id = ? AND a.status = ?
                ORDER BY CASE a.severity WHEN 'CRITICAL' THEN 1 WHEN 'HIGH' THEN 2 WHEN 'MEDIUM' THEN 3 WHEN 'LOW' THEN 4 ELSE 5 END, a.id DESC
                """,
                (project_id, status.upper()),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT a.*, t.trainee_code, t.full_name AS trainee_name, tt.skill
                FROM alerts a
                LEFT JOIN trainees t ON t.id = a.trainee_id
                LEFT JOIN training_tracks tt ON tt.id = a.training_track_id
                WHERE a.project_id = ?
                ORDER BY CASE a.status WHEN 'OPEN' THEN 0 WHEN 'ACKNOWLEDGED' THEN 1 ELSE 2 END,
                         CASE a.severity WHEN 'CRITICAL' THEN 1 WHEN 'HIGH' THEN 2 WHEN 'MEDIUM' THEN 3 WHEN 'LOW' THEN 4 ELSE 5 END,
                         a.id DESC
                """,
                (project_id,),
            ).fetchall()
    items = []
    for d in rows_to_dicts(rows):
        d["facts"] = json.loads(d.pop("facts_json") or "{}")
        items.append(d)
    return items
