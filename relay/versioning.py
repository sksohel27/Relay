"""Immutable Plan Versioning & Mid-Project Change Impact Service.

Never edits an approved live plan in place.
Creates proposed plan v(N+1), preserves stable training_track IDs, attendance, assessments,
certifications, prior approvals, and financial ledger entries without duplicate charges.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from relay.approvals import compute_content_hash, record_approval
from relay.database import Database, rows_to_dicts, utc_now_iso
from relay.ledger import append_ledger_entry, charge_enrolment_fees_for_track
from relay.rules import evaluate_plan_rules
from relay.services.review_service import open_review_item
from relay.states import compute_derived_overall_stage
from relay.tools.cost_calculator import calculate_plan_forecast, format_inr
from relay.tools.vendor_optimizer import evaluate_single_batch_eligibility, optimize_vendor_allocations
from relay.tracing import record_rule_evaluations


def _load_catalog_batches(db: Database, project_scope: str = "GLOBAL") -> List[Dict[str, Any]]:
    with db.read() as conn:
        rows = conn.execute(
            """
            SELECT vb.id AS vendor_batch_id, vb.vendor_id, vb.skill, vb.batch_code,
                   vb.start_date, vb.end_date, vb.sessions_schedule, vb.test_day,
                   vb.cert_exam_date, vb.retest_day, vb.seats_total, vb.seats_left, vb.notes,
                   v.vendor_code, v.vendor_name, v.city, v.mode, v.contact_email,
                   vs.fee_per_trainee_paise, vs.certification_offered, vs.certification_fee_paise
            FROM vendor_batches vb
            JOIN vendors v ON v.id = vb.vendor_id
            JOIN vendor_skills vs ON vs.vendor_id = vb.vendor_id AND LOWER(vs.skill) = LOWER(vb.skill)
            WHERE v.project_scope IN ('GLOBAL', ?)
            ORDER BY v.vendor_code, vb.batch_code
            """,
            (project_scope,),
        ).fetchall()
    return rows_to_dicts(rows)


def _load_confirmed_reservations(db: Database, exclude_plan_version_id: Optional[int] = None) -> Dict[int, int]:
    with db.read() as conn:
        if exclude_plan_version_id is not None:
            rows = conn.execute(
                "SELECT vendor_batch_id, SUM(seats_reserved) AS s FROM capacity_reservations WHERE status = 'CONFIRMED' AND plan_version_id != ? GROUP BY vendor_batch_id",
                (exclude_plan_version_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT vendor_batch_id, SUM(seats_reserved) AS s FROM capacity_reservations WHERE status = 'CONFIRMED' GROUP BY vendor_batch_id"
            ).fetchall()
    return {int(r["vendor_batch_id"]): int(r["s"] or 0) for r in rows}


def get_consent_summary(db: Database, project_id: int, skill: str) -> Dict[str, Any]:
    with db.read() as conn:
        track = conn.execute(
            "SELECT id FROM training_tracks WHERE project_id = ? AND LOWER(skill) = LOWER(?)",
            (project_id, skill),
        ).fetchone()
        active_trainees = conn.execute(
            """
            SELECT t.id, t.trainee_code, t.full_name, pm.overall_stage
            FROM trainees t
            JOIN project_memberships pm ON pm.trainee_id = t.id AND pm.project_id = t.project_id
            WHERE t.project_id = ? AND pm.overall_stage != 'DROPPED'
            ORDER BY t.trainee_code
            """,
            (project_id,),
        ).fetchall()
        latest_by_tid: Dict[int, Dict[str, Any]] = {}
        consent_history: List[Dict[str, Any]] = []
        if track:
            crows = conn.execute(
                """
                SELECT cr.*, t.trainee_code, t.full_name, sd.logical_name AS source_filename
                FROM consent_records cr
                JOIN trainees t ON t.id = cr.trainee_id
                LEFT JOIN source_documents sd ON sd.id = cr.source_document_id
                WHERE cr.project_id = ? AND cr.training_track_id = ?
                ORDER BY cr.id ASC
                """,
                (project_id, track["id"]),
            ).fetchall()
            for cr in crows:
                crd = dict(cr)
                latest_by_tid[int(crd["trainee_id"])] = crd
                consent_history.append({
                    "id": crd["id"],
                    "trainee_id": crd["trainee_id"],
                    "trainee_code": crd["trainee_code"],
                    "full_name": crd["full_name"],
                    "plan_version_id": crd.get("plan_version_id"),
                    "status": crd["status"],
                    "channel": crd.get("channel"),
                    "quote": crd.get("quote"),
                    "source_filename": crd.get("source_filename"),
                    "effective_at": crd.get("effective_at"),
                })

    counts = {
        "CONSENT_GIVEN": 0,
        "CONSENT_REFUSED": 0,
        "CONSENT_WITHDRAWN": 0,
        "UNCONFIRMED_QUESTION": 0,
        "UNDECIDED": 0,
        "CONDITIONAL": 0,
        "PENDING": 0,
    }
    details: List[Dict[str, Any]] = []
    for tr in active_trainees:
        tid = int(tr["id"])
        rec = latest_by_tid.get(tid)
        st = rec["status"] if rec else "PENDING"
        counts[st] = counts.get(st, 0) + 1
        details.append({
            "trainee_id": tid,
            "trainee_code": tr["trainee_code"],
            "full_name": tr["full_name"],
            "overall_stage": tr["overall_stage"],
            "status": st,
            "channel": rec["channel"] if rec else None,
            "quote": rec["quote"] if rec else None,
            "source_filename": rec.get("source_filename") if rec else None,
            "effective_at": rec["effective_at"] if rec else None,
        })
    return {
        "skill": skill,
        "active_trainees": len(active_trainees),
        "counts": counts,
        "details": details,
        "history_count": len(consent_history),
        "history": consent_history,
    }


def propose_add_track_version(
    db: Database,
    *,
    project_id: int,
    new_skill: str,
    proposed_payer: str,
    certification_required: bool = False,
    change_reason: str = "",
    effective_date: Optional[str] = None,
    source_document_id: Optional[int] = None,
    earliest_start: Optional[str] = None,
    run_id: Optional[str] = None,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Create (or return idempotently / refresh) a proposed new immutable plan version adding a required track."""
    policy = db.get_active_policy()
    with db.read() as conn:
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            return False, "Project not found.", None
        proj_d = dict(proj)
        if not proj_d.get("active_plan_version_id"):
            return False, "No active approved plan exists yet; approve Plan v1 first.", None
        active_pv = dict(conn.execute("SELECT * FROM plan_versions WHERE id = ?", (proj_d["active_plan_version_id"],)).fetchone())
        existing_pending = conn.execute(
            """
            SELECT * FROM plan_versions
            WHERE project_id = ? AND version_number > ? AND status IN ('DRAFT','BLOCKED','AWAITING_APPROVAL')
            ORDER BY version_number DESC LIMIT 1
            """,
            (project_id, active_pv["version_number"]),
        ).fetchone()
        pvt_cols = {r[1] for r in conn.execute("PRAGMA table_info(plan_version_tracks)").fetchall()}
        has_pvt_m5 = "certification_status" in pvt_cols and "certification_scope" in pvt_cols and "requirement_scope" in pvt_cols
        existing_tracks = rows_to_dicts(conn.execute(
            """
            SELECT tt.*, pvt.payer AS version_payer, pvt.certification_required AS version_cert,
                   COALESCE(pvt.certification_status, 'KNOWN') AS version_cert_status,
                   COALESCE(pvt.certification_scope, CASE WHEN pvt.certification_required = 1 THEN 'ALL_TRAINEES' ELSE 'NONE' END) AS version_cert_scope,
                   COALESCE(pvt.requirement_scope, 'REQUIRED') AS version_req_scope
            FROM plan_version_tracks pvt
            JOIN training_tracks tt ON tt.id = pvt.training_track_id
            WHERE pvt.plan_version_id = ?
            """ if has_pvt_m5 else """
            SELECT tt.*, pvt.payer AS version_payer, pvt.certification_required AS version_cert,
                   'KNOWN' AS version_cert_status,
                   CASE WHEN pvt.certification_required = 1 THEN 'ALL_TRAINEES' ELSE 'NONE' END AS version_cert_scope,
                   'REQUIRED' AS version_req_scope
            FROM plan_version_tracks pvt
            JOIN training_tracks tt ON tt.id = pvt.training_track_id
            WHERE pvt.plan_version_id = ?
            """,
            (active_pv["id"],),
        ).fetchall())
        existing_allocs = rows_to_dicts(conn.execute(
            """
            SELECT va.*, tt.skill, v.vendor_code, v.vendor_name, v.city, v.mode,
                   vb.batch_code, vb.start_date, vb.end_date, vb.sessions_schedule, vb.test_day, vb.cert_exam_date,
                   vs.fee_per_trainee_paise, vs.certification_offered, vs.certification_fee_paise
            FROM vendor_allocations va
            JOIN training_tracks tt ON tt.id = va.training_track_id
            JOIN vendors v ON v.id = va.vendor_id
            JOIN vendor_batches vb ON vb.id = va.vendor_batch_id
            JOIN vendor_skills vs ON vs.vendor_id = va.vendor_id AND LOWER(vs.skill) = LOWER(tt.skill)
            WHERE va.plan_version_id = ? AND va.allocation_status IN ('ACTIVE','RESERVED','PROPOSED')
            """,
            (active_pv["id"],),
        ).fetchall())
        active_trainee_rows = rows_to_dicts(conn.execute(
            """
            SELECT t.id, t.trainee_code, t.full_name, pm.overall_stage
            FROM trainees t
            JOIN project_memberships pm ON pm.trainee_id = t.id AND pm.project_id = t.project_id
            WHERE t.project_id = ? AND pm.overall_stage != 'DROPPED'
            ORDER BY t.trainee_code
            """,
            (project_id,),
        ).fetchall())
        abc_incurred_row = conn.execute(
            "SELECT COALESCE(SUM(amount_paise), 0) AS s FROM financial_ledger_entries WHERE project_id = ? AND payer = 'ABC' AND charge_status IN ('COMMITTED','INCURRED','ADJUSTED')",
            (project_id,),
        ).fetchone()
        abc_incurred = int(abc_incurred_row["s"] or 0)

    # Active non-dropped count (fallback to v1 headcount if roster not imported)
    active_hc = len(active_trainee_rows) or int(active_pv.get("headcount") or 0)
    payer_u = proposed_payer.strip().upper()
    if payer_u not in {"ABC", "CLIENT", "TRAINEE"}:
        payer_u = "UNKNOWN"

    # Prevent duplicate identical change requests if the pending version already proposes same skill & payer
    if existing_pending:
        pend_sum = json.loads(existing_pending["summary_json"] or "{}")
        if (
            str(pend_sum.get("added_skill", "")).casefold() == new_skill.casefold()
            and str(pend_sum.get("proposed_payer", "")).upper() == payer_u
            and int(pend_sum.get("active_headcount", -1)) == active_hc
        ):
            # Re-evaluate consent & rules cleanly without creating v3 duplicate!
            return _refresh_proposed_version(db, project_id, int(existing_pending["id"]), payer_u, run_id=run_id)

    now = utc_now_iso()
    stable_key = f"track_{new_skill.strip().lower().replace(' ', '_')}"
    with db.write() as conn:
        tr_row = conn.execute(
            "SELECT * FROM training_tracks WHERE project_id = ? AND stable_track_key = ?",
            (project_id, stable_key),
        ).fetchone()
        if tr_row:
            # IMPORTANT (PV-01): Never mutate training_tracks.payer or certification_required
            # when proposing an UNAPPROVED plan version! The proposed payer is stored strictly
            # on plan_version_tracks and synced to training_tracks ONLY upon approval & activation.
            new_track_id = int(tr_row["id"])
        else:
            tt_cols = {r[1] for r in conn.execute("PRAGMA table_info(training_tracks)").fetchall()}
            if "certification_status" in tt_cols and "certification_scope" in tt_cols and "requirement_scope" in tt_cols:
                cur = conn.execute(
                    """
                    INSERT INTO training_tracks (project_id, stable_track_key, skill, is_required, payer, certification_required, certification_status, certification_scope, requirement_scope, created_at)
                    VALUES (?, ?, ?, 0, ?, ?, 'KNOWN', ?, 'REQUIRED', ?)
                    """,
                    (project_id, stable_key, new_skill.strip().title(), payer_u, 1 if certification_required else 0, "ALL_TRAINEES" if certification_required else "NONE", now),
                )
            else:
                cur = conn.execute(
                    """
                    INSERT INTO training_tracks (project_id, stable_track_key, skill, is_required, payer, certification_required, created_at)
                    VALUES (?, ?, ?, 0, ?, ?, ?)
                    """,
                    (project_id, stable_key, new_skill.strip().title(), payer_u, 1 if certification_required else 0, now),
                )
            new_track_id = int(cur.lastrowid)

        max_v = int(conn.execute("SELECT COALESCE(MAX(version_number), 0) AS m FROM plan_versions WHERE project_id = ?", (project_id,)).fetchone()["m"])
        next_v = max_v + 1

    # Evaluate vendor options strictly for the new track (while checking overlap with existing active batches!)
    catalog = _load_catalog_batches(db, project_scope=proj_d["project_code"])
    reserved = _load_confirmed_reservations(db)
    start_floor = earliest_start or effective_date or proj_d["simulated_date"]

    new_track_spec = {
        "skill": new_skill.strip().title(),
        "is_required": True,
        "payer": payer_u,
        "certification_required": certification_required,
        "certification_status": "KNOWN",
        "earliest_start": start_floor,
    }
    alloc_res = optimize_vendor_allocations(
        tracks=[new_track_spec],
        catalog_batches=catalog,
        headcount=active_hc,
        project_location=proj_d.get("location"),
        required_start=start_floor,
        interview_date=active_pv.get("interview_date"),
        training_mode_preference=proj_d.get("training_mode_preference"),
        reserved_by_batch=reserved,
        trainee_fee_cap_paise=int(policy.get("trainee_fee_cap_paise", 300000)),
        fixed_existing_batches=existing_allocs,
    )

    consent_info = get_consent_summary(db, project_id, new_skill)
    combined_tracks = [
        {
            "skill": t["skill"],
            "is_required": True,
            "payer": t["version_payer"],
            "certification_required": bool(t["version_cert"]),
            "certification_status": "KNOWN",
            "already_committed": True,
        }
        for t in existing_tracks
        if str(t["skill"]).casefold() != new_skill.casefold()
    ] + [new_track_spec]

    rule_results = evaluate_plan_rules(
        policy=policy,
        headcount=active_hc,
        headcount_status="KNOWN",
        start_date=active_pv.get("start_date"),
        interview_date=active_pv.get("interview_date"),
        tracks=combined_tracks,
        allocations=existing_allocs + alloc_res["selected_allocations"],
        existing_abc_committed_paise=abc_incurred,
        consent_summary_by_track={new_skill.casefold(): consent_info["counts"]},
    )

    incremental_forecast = calculate_plan_forecast(
        alloc_res["selected_allocations"],
        {new_skill.casefold(): new_track_spec},
        existing_abc_paise=abc_incurred,
        abc_threshold_paise=int(policy.get("abc_approval_threshold_paise", 6000000)),
    )
    inc_cost_paise = incremental_forecast["grand_total_paise"]
    abc_if_abc_pays = abc_incurred + (inc_cost_paise if inc_cost_paise else active_hc * 300000)

    # Build payer comparison alternatives using exact summed split-allocation cost (never multiplying batch[0] fee blindly!)
    selected_total_fee = (
        sum(int(a["fee_per_trainee_paise"]) * int(a["allocated_seats"]) for a in alloc_res["selected_allocations"])
        if alloc_res["selected_allocations"]
        else active_hc * 300000
    )
    max_selected_unit_fee = (
        max(int(a["fee_per_trainee_paise"]) for a in alloc_res["selected_allocations"])
        if alloc_res["selected_allocations"]
        else 300000
    )
    abc_threshold = int(policy.get("abc_approval_threshold_paise", 6000000))
    payer_scenarios = {
        "TRAINEE": {
            "incremental_paise": selected_total_fee,
            "feasible_now": (
                alloc_res["feasibility_status"] == "FEASIBLE"
                and consent_info["counts"]["CONSENT_GIVEN"] == active_hc
                and consent_info["counts"]["CONSENT_REFUSED"] == 0
                and max_selected_unit_fee <= int(policy.get("trainee_fee_cap_paise", 300000))
            ),
            "note": (
                f"{consent_info['counts']['CONSENT_GIVEN']}/{active_hc} written consents; "
                f"{consent_info['counts']['CONSENT_REFUSED']} refused; "
                f"{consent_info['counts']['UNCONFIRMED_QUESTION'] + consent_info['counts']['UNDECIDED'] + consent_info['counts'].get('CONDITIONAL', 0)} unconfirmed; "
                f"{consent_info['counts']['PENDING']} no reply."
            ),
        },
        "ABC": {
            "incremental_paise": selected_total_fee,
            "projected_total_abc_paise": abc_incurred + selected_total_fee,
            "requires_account_lead": (abc_incurred + selected_total_fee) > abc_threshold,
            "feasible_now": alloc_res["feasibility_status"] == "FEASIBLE",
            "note": (
                f"Total ABC spend becomes {format_inr(abc_incurred + selected_total_fee)} "
                + (f"(EXCEEDS {format_inr(abc_threshold)} — additional Account Lead financial authorization required per PR-05)."
                   if (abc_incurred + selected_total_fee) > abc_threshold
                   else f"(within {format_inr(abc_threshold)} limit).")
            ),
        },
        "CLIENT": {
            "incremental_paise": selected_total_fee,
            "feasible_now": alloc_res["feasibility_status"] == "FEASIBLE",
            "note": f"Client pays {format_inr(selected_total_fee)} across {len(alloc_res['selected_allocations']) or 1} batch(es). Requires written client billing confirmation.",
        },
    }

    # Check trainee-specific impact (including warning if any already post-interview)
    impacted_trainees = [
        {
            "trainee_code": t["trainee_code"],
            "full_name": t["full_name"],
            "current_stage": t["overall_stage"],
            "prior_progress_preserved": True,
            "consent_status": next((c["status"] for c in consent_info["details"] if c["trainee_id"] == t["id"]), "PENDING"),
            "stage_warning": "Already post-interview — review required!" if t["overall_stage"] in {"INTERVIEWED", "SHORTLISTED", "OFFERED", "ONBOARDED", "READY_FOR_INTERVIEW"} else None,
        }
        for t in active_trainee_rows
    ]

    hard_blockers = [
        r for r in rule_results
        if r.outcome in {"FAILED", "UNKNOWN"} and r.rule_id != "PR-05"
    ]
    needs_account_lead = any(r.rule_id == "PR-05" and r.outcome == "FAILED" for r in rule_results)
    if hard_blockers or alloc_res["feasibility_status"] != "FEASIBLE":
        pv_status = "BLOCKED"
    else:
        pv_status = "AWAITING_APPROVAL"

    summary = {
        "base_version": active_pv["version_number"],
        "added_skill": new_skill.strip().title(),
        "proposed_payer": payer_u,
        "certification_required": certification_required,
        "active_headcount": active_hc,
        "incremental_cost_paise": inc_cost_paise,
        "incremental_cost_display": format_inr(inc_cost_paise),
        "existing_abc_incurred_paise": abc_incurred,
        "abc_if_abc_pays_paise": abc_if_abc_pays,
        "requires_account_lead_approval": needs_account_lead,
        "payer_scenarios": payer_scenarios,
        "allocation": alloc_res,
        "consent_summary": consent_info["counts"],
        "hard_blocker_count": len(hard_blockers),
        "hard_blockers": [r.explanation for r in hard_blockers],
        "impacted_trainee_count": len(impacted_trainees),
        "impacted_trainees_sample": impacted_trainees,
        "schedule_note": (
            f"Interview date remains {active_pv.get('interview_date')}. "
            + (
                f"Selected batch {alloc_res['selected_allocations'][0]['batch_code']} ends {alloc_res['selected_allocations'][0]['end_date']} ({alloc_res['selected_allocations'][0]['sessions_schedule']})."
                if alloc_res["selected_allocations"]
                else "No feasible batch before interview deadline under current payer/constraints."
            )
        ),
    }
    chash = compute_content_hash({
        "version": next_v,
        "added_skill": summary["added_skill"],
        "payer": payer_u,
        "active_hc": active_hc,
        "batches": [a["batch_code"] for a in alloc_res["selected_allocations"]],
        "inc_cost_paise": inc_cost_paise,
    })

    with db.write() as conn:
        cur = conn.execute(
            """
            INSERT INTO plan_versions (
                project_id, version_number, status, policy_version_id, content_hash,
                headcount, headcount_status, start_date, interview_date, offer_date, joining_date,
                feasibility_status, summary_json, change_reason, source_document_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'KNOWN', ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id, next_v, pv_status, policy["policy_version_id"], chash,
                active_hc, active_pv.get("start_date"), active_pv.get("interview_date"),
                active_pv.get("offer_date"), active_pv.get("joining_date"),
                alloc_res["feasibility_status"], json.dumps(summary, default=str),
                change_reason or f"Add {new_skill} training ({payer_u}-paid)", source_document_id, now,
            ),
        )
        new_pv_id = int(cur.lastrowid)

        # Link unchanged existing tracks using their STABLE training_track_id (zero duplicates!)
        pvt_cols_w = {r[1] for r in conn.execute("PRAGMA table_info(plan_version_tracks)").fetchall()}
        has_pvt_m5_w = "certification_status" in pvt_cols_w and "certification_scope" in pvt_cols_w and "requirement_scope" in pvt_cols_w
        for et in existing_tracks:
            if has_pvt_m5_w:
                conn.execute(
                    "INSERT OR IGNORE INTO plan_version_tracks (plan_version_id, training_track_id, payer, certification_required, certification_status, certification_scope, requirement_scope, status) VALUES (?, ?, ?, ?, ?, ?, ?, 'CARRIED_FORWARD')",
                    (new_pv_id, et["id"], et["version_payer"], et["version_cert"], et.get("version_cert_status") or "KNOWN", et.get("version_cert_scope") or ("ALL_TRAINEES" if et["version_cert"] else "NONE"), et.get("version_req_scope") or "REQUIRED"),
                )
            else:
                conn.execute(
                    "INSERT OR IGNORE INTO plan_version_tracks (plan_version_id, training_track_id, payer, certification_required, status) VALUES (?, ?, ?, ?, 'CARRIED_FORWARD')",
                    (new_pv_id, et["id"], et["version_payer"], et["version_cert"]),
                )
        if has_pvt_m5_w:
            conn.execute(
                "INSERT OR REPLACE INTO plan_version_tracks (plan_version_id, training_track_id, payer, certification_required, certification_status, certification_scope, requirement_scope, status) VALUES (?, ?, ?, ?, 'KNOWN', ?, 'REQUIRED', 'ADDED')",
                (new_pv_id, new_track_id, payer_u, 1 if certification_required else 0, "ALL_TRAINEES" if certification_required else "NONE"),
            )
        else:
            conn.execute(
                "INSERT OR REPLACE INTO plan_version_tracks (plan_version_id, training_track_id, payer, certification_required, status) VALUES (?, ?, ?, ?, 'ADDED')",
                (new_pv_id, new_track_id, payer_u, 1 if certification_required else 0),
            )

        # Carry forward existing allocations without recharging them
        for ea in existing_allocs:
            conn.execute(
                """
                INSERT INTO vendor_allocations (plan_version_id, training_track_id, vendor_id, vendor_batch_id, allocated_seats, allocation_status, score_metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, 'ACTIVE', ?, ?)
                """,
                (new_pv_id, ea["training_track_id"], ea["vendor_id"], ea["vendor_batch_id"], ea["allocated_seats"], json.dumps({"carried_forward": True}), now),
            )
        for sa in alloc_res["selected_allocations"]:
            conn.execute(
                """
                INSERT INTO vendor_allocations (plan_version_id, training_track_id, vendor_id, vendor_batch_id, allocated_seats, allocation_status, score_metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, 'PROPOSED', ?, ?)
                """,
                (new_pv_id, new_track_id, sa["vendor_id"], sa["vendor_batch_id"], sa["allocated_seats"], json.dumps({"soft_warnings": sa.get("soft_warnings", [])}), now),
            )
        for rj in alloc_res["rejected_options"]:
            if rj.get("vendor_id") and rj.get("vendor_batch_id"):
                conn.execute(
                    """
                    INSERT INTO vendor_allocations (plan_version_id, training_track_id, vendor_id, vendor_batch_id, allocated_seats, allocation_status, rejection_reason, created_at)
                    VALUES (?, ?, ?, ?, 0, 'REJECTED', ?, ?)
                    """,
                    (new_pv_id, new_track_id, rj["vendor_id"], rj["vendor_batch_id"], "; ".join(rj.get("rejection_reasons", [])), now),
                )

    record_rule_evaluations(db, run_id=run_id, project_id=project_id, plan_version_id=new_pv_id, results=rule_results)

    # Record PROPOSED financial ledger line (NOT incurred until activated & enrolled!)
    if inc_cost_paise > 0:
        append_ledger_entry(
            db,
            project_id=project_id,
            training_track_id=new_track_id,
            plan_version_id=new_pv_id,
            payer=payer_u if payer_u in {"ABC", "CLIENT", "TRAINEE"} else "PROVISIONAL",
            amount_paise=inc_cost_paise,
            charge_type="TRAINING_FEE",
            charge_status="PROPOSED",
            effective_at=effective_date or proj_d["simulated_date"],
            notes=f"Proposed incremental {new_skill} cost ({active_hc} active trainees) for Plan v{next_v} — NOT incurred until activated.",
            idempotency_key=f"proposed:{project_id}:pv{next_v}:{stable_key}",
        )

    return True, f"Created proposed Plan v{next_v} ({pv_status}); Plan v{active_pv['version_number']} remains active.", {
        "plan_version_id": new_pv_id,
        "version_number": next_v,
        "status": pv_status,
        "content_hash": chash,
        "summary": summary,
    }


def _refresh_proposed_version(db: Database, project_id: int, plan_version_id: int, payer_u: str, run_id: Optional[str] = None) -> Tuple[bool, str, Dict[str, Any]]:
    policy = db.get_active_policy()
    with db.read() as conn:
        proj_d = dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        pv = dict(conn.execute("SELECT * FROM plan_versions WHERE id = ?", (plan_version_id,)).fetchone())
        old_sum = json.loads(pv["summary_json"] or "{}")
        active_trainee_rows = rows_to_dicts(conn.execute(
            "SELECT t.id, t.trainee_code, t.full_name, pm.overall_stage FROM trainees t JOIN project_memberships pm ON pm.trainee_id = t.id AND pm.project_id = t.project_id WHERE t.project_id = ? AND pm.overall_stage != 'DROPPED' ORDER BY t.trainee_code",
            (project_id,),
        ).fetchall())
        abc_incurred = int(conn.execute(
            "SELECT COALESCE(SUM(amount_paise), 0) AS s FROM financial_ledger_entries WHERE project_id = ? AND payer = 'ABC' AND charge_status IN ('COMMITTED','INCURRED','ADJUSTED')",
            (project_id,),
        ).fetchone()["s"] or 0)
        pv_tracks = rows_to_dicts(conn.execute(
            "SELECT tt.*, pvt.payer AS version_payer, pvt.certification_required AS version_cert, pvt.status AS link_status FROM plan_version_tracks pvt JOIN training_tracks tt ON tt.id = pvt.training_track_id WHERE pvt.plan_version_id = ?",
            (plan_version_id,),
        ).fetchall())
        all_pv_allocs = rows_to_dicts(conn.execute(
            """
            SELECT va.*, tt.skill, v.vendor_code, v.vendor_name, v.city, v.mode,
                   vb.batch_code, vb.start_date, vb.end_date, vb.sessions_schedule, vb.test_day, vb.cert_exam_date,
                   vs.fee_per_trainee_paise, vs.certification_offered, vs.certification_fee_paise
            FROM vendor_allocations va
            JOIN training_tracks tt ON tt.id = va.training_track_id
            JOIN vendors v ON v.id = va.vendor_id
            JOIN vendor_batches vb ON vb.id = va.vendor_batch_id
            JOIN vendor_skills vs ON vs.vendor_id = va.vendor_id AND LOWER(vs.skill) = LOWER(tt.skill)
            WHERE va.plan_version_id = ? AND va.allocation_status IN ('ACTIVE','RESERVED','PROPOSED')
            """,
            (plan_version_id,),
        ).fetchall())

    active_hc = len(active_trainee_rows) or int(pv.get("headcount") or 0)
    catalog = _load_catalog_batches(db, project_scope=proj_d["project_code"])
    reserved = _load_confirmed_reservations(db)
    start_floor = str(pv.get("start_date") or proj_d["simulated_date"])
    if old_sum.get("added_skill"):
        start_floor = proj_d["simulated_date"]

    # Identify mutable tracks (ADDED or MODIFIED) vs carried-forward committed tracks
    mutable_tracks = [t for t in pv_tracks if t["link_status"] in {"ADDED", "MODIFIED"}]
    if not mutable_tracks:
        hint_sk = str(old_sum.get("added_skill") or old_sum.get("modified_skill") or "").strip()
        if hint_sk:
            mutable_tracks = [t for t in pv_tracks if str(t["skill"]).casefold() == hint_sk.casefold()]

    mutable_tids = {int(t["id"]) for t in mutable_tracks}
    carried_tracks = [t for t in pv_tracks if int(t["id"]) not in mutable_tids]
    carried_allocs = [a for a in all_pv_allocs if int(a["training_track_id"]) not in mutable_tids]

    payer_norm = (payer_u or "").strip().upper()
    if payer_norm not in {"ABC", "CLIENT", "TRAINEE"}:
        payer_norm = "UNKNOWN"

    pref_vendor = old_sum.get("preferred_vendor")
    delivery_mode = str(old_sum.get("delivery_mode") or proj_d.get("training_mode_preference") or "unknown").lower()
    eff_mode = delivery_mode if delivery_mode != "unknown" else proj_d.get("training_mode_preference")

    mutable_specs = []
    for mt in mutable_tracks:
        eff_p = payer_norm if (len(mutable_tracks) == 1 or mt["link_status"] == "ADDED") and payer_norm != "UNKNOWN" else (
            payer_norm if mt["link_status"] == "ADDED" else str(mt["version_payer"]).upper()
        )
        mutable_specs.append({
            "track_id": int(mt["id"]),
            "skill": mt["skill"],
            "is_required": True,
            "payer": eff_p,
            "certification_required": bool(mt["version_cert"]),
            "certification_status": "KNOWN",
            "earliest_start": start_floor,
            "preferred_vendor": pref_vendor,
        })

    if mutable_specs:
        alloc_res = optimize_vendor_allocations(
            tracks=mutable_specs,
            catalog_batches=catalog,
            headcount=active_hc or None,
            project_location=proj_d.get("location"),
            required_start=start_floor,
            interview_date=pv.get("interview_date"),
            training_mode_preference=eff_mode,
            reserved_by_batch=reserved,
            trainee_fee_cap_paise=int(policy.get("trainee_fee_cap_paise", 300000)),
            fixed_existing_batches=carried_allocs,
        )
    else:
        alloc_res = {
            "feasibility_status": "FEASIBLE" if pv_tracks else "INFEASIBLE",
            "selected_allocations": [],
            "rejected_options": [],
        }

    primary_skill = str(
        old_sum.get("added_skill")
        or old_sum.get("modified_skill")
        or (mutable_specs[0]["skill"] if mutable_specs else (pv_tracks[0]["skill"] if pv_tracks else ""))
    ).strip()

    consent_map: Dict[str, Dict[str, int]] = {}
    for t in carried_tracks:
        if str(t["version_payer"]).upper() == "TRAINEE":
            consent_map[str(t["skill"]).casefold()] = get_consent_summary(db, project_id, t["skill"])["counts"]
    for ms in mutable_specs:
        consent_map[str(ms["skill"]).casefold()] = get_consent_summary(db, project_id, ms["skill"])["counts"]

    primary_consent = (
        consent_map.get(primary_skill.casefold())
        if primary_skill
        else {"CONSENT_GIVEN": 0, "CONSENT_REFUSED": 0, "CONSENT_WITHDRAWN": 0, "UNCONFIRMED_QUESTION": 0, "UNDECIDED": 0, "CONDITIONAL": 0, "PENDING": active_hc}
    )

    combined_tracks = [
        {"skill": t["skill"], "is_required": True, "payer": t["version_payer"], "certification_required": bool(t["version_cert"]), "certification_status": "KNOWN", "already_committed": True}
        for t in carried_tracks
    ] + mutable_specs

    rule_results = evaluate_plan_rules(
        policy=policy,
        headcount=active_hc or None,
        headcount_status="KNOWN" if active_hc else "MISSING",
        start_date=pv.get("start_date"),
        interview_date=pv.get("interview_date"),
        tracks=combined_tracks,
        allocations=carried_allocs + alloc_res["selected_allocations"],
        existing_abc_committed_paise=abc_incurred,
        consent_summary_by_track=consent_map,
    )
    hard_blockers = [r for r in rule_results if r.outcome in {"FAILED", "UNKNOWN"} and r.rule_id != "PR-05"]
    needs_account_lead = any(r.rule_id == "PR-05" and r.outcome == "FAILED" for r in rule_results)
    new_status = "BLOCKED" if (hard_blockers or alloc_res["feasibility_status"] != "FEASIBLE") else "AWAITING_APPROVAL"
    inc_cost = sum(int(a["fee_per_trainee_paise"]) * int(a["allocated_seats"]) for a in alloc_res["selected_allocations"])
    abc_threshold = int(policy.get("abc_approval_threshold_paise", 6000000))
    total_fee_est = inc_cost if alloc_res["selected_allocations"] else active_hc * 300000
    max_unit_fee = max((int(a["fee_per_trainee_paise"]) for a in alloc_res["selected_allocations"]), default=300000)

    unconf_total = (
        primary_consent.get("UNCONFIRMED_QUESTION", 0)
        + primary_consent.get("UNDECIDED", 0)
        + primary_consent.get("CONDITIONAL", 0)
    )
    old_sum.update({
        "proposed_payer": payer_norm if payer_norm != "UNKNOWN" else str(old_sum.get("proposed_payer") or "UNKNOWN"),
        "active_headcount": active_hc,
        "incremental_cost_paise": inc_cost,
        "incremental_cost_display": format_inr(inc_cost),
        "existing_abc_incurred_paise": abc_incurred,
        "requires_account_lead_approval": needs_account_lead,
        "allocation": alloc_res,
        "consent_summary": primary_consent,
        "hard_blocker_count": len(hard_blockers),
        "hard_blockers": [r.explanation for r in hard_blockers],
        "payer_scenarios": {
            "TRAINEE": {
                "incremental_paise": total_fee_est,
                "feasible_now": (
                    alloc_res["feasibility_status"] == "FEASIBLE"
                    and primary_consent.get("CONSENT_GIVEN", 0) == active_hc
                    and primary_consent.get("CONSENT_REFUSED", 0) == 0
                    and primary_consent.get("CONSENT_WITHDRAWN", 0) == 0
                    and max_unit_fee <= int(policy.get("trainee_fee_cap_paise", 300000))
                ),
                "note": f"{primary_consent.get('CONSENT_GIVEN', 0)}/{active_hc} written consents; {primary_consent.get('CONSENT_REFUSED', 0)} refused; {unconf_total} unconfirmed; {primary_consent.get('PENDING', 0)} pending.",
            },
            "ABC": {
                "incremental_paise": total_fee_est,
                "projected_total_abc_paise": abc_incurred + total_fee_est,
                "requires_account_lead": (abc_incurred + total_fee_est) > abc_threshold,
                "feasible_now": alloc_res["feasibility_status"] == "FEASIBLE",
                "note": f"Total ABC spend becomes {format_inr(abc_incurred + total_fee_est)} (threshold {format_inr(abc_threshold)}).",
            },
            "CLIENT": {
                "incremental_paise": total_fee_est,
                "feasible_now": alloc_res["feasibility_status"] == "FEASIBLE",
                "note": f"Client pays {format_inr(total_fee_est)} across {len(alloc_res['selected_allocations']) or 1} batch(es).",
            },
        },
    })
    chash = compute_content_hash({
        "version": pv["version_number"],
        "primary_skill": primary_skill,
        "payer": old_sum["proposed_payer"],
        "active_hc": active_hc,
        "batches": sorted(str(a["batch_code"]) for a in (carried_allocs + alloc_res["selected_allocations"])),
        "inc_cost_paise": inc_cost,
    })

    with db.write() as conn:
        conn.execute(
            "UPDATE plan_versions SET status = ?, content_hash = ?, headcount = ?, feasibility_status = ?, summary_json = ? WHERE id = ?",
            (new_status, chash, active_hc, alloc_res["feasibility_status"], json.dumps(old_sum, default=str), plan_version_id),
        )
        tid_by_sk = {str(ms["skill"]).casefold(): ms["track_id"] for ms in mutable_specs}
        for ms in mutable_specs:
            conn.execute(
                "UPDATE plan_version_tracks SET payer = ? WHERE plan_version_id = ? AND training_track_id = ?",
                (ms["payer"], plan_version_id, ms["track_id"]),
            )
            conn.execute(
                "UPDATE vendor_allocations SET allocation_status = 'RELEASED' WHERE plan_version_id = ? AND training_track_id = ? AND allocation_status = 'PROPOSED'",
                (plan_version_id, ms["track_id"]),
            )
        now = utc_now_iso()
        for sa in alloc_res["selected_allocations"]:
            s_tid = tid_by_sk.get(str(sa["skill"]).casefold())
            if s_tid:
                conn.execute(
                    "INSERT INTO vendor_allocations (plan_version_id, training_track_id, vendor_id, vendor_batch_id, allocated_seats, allocation_status, created_at) VALUES (?, ?, ?, ?, ?, 'PROPOSED', ?)",
                    (plan_version_id, s_tid, sa["vendor_id"], sa["vendor_batch_id"], sa["allocated_seats"], now),
                )
        if mutable_specs:
            for ms in mutable_specs:
                ms_cost = sum(int(a["fee_per_trainee_paise"]) * int(a["allocated_seats"]) for a in alloc_res["selected_allocations"] if str(a["skill"]).casefold() == str(ms["skill"]).casefold())
                conn.execute(
                    "UPDATE financial_ledger_entries SET payer = ?, amount_paise = ? WHERE project_id = ? AND plan_version_id = ? AND training_track_id = ? AND charge_status = 'PROPOSED'",
                    (ms["payer"] if ms["payer"] in {"ABC", "CLIENT", "TRAINEE"} else "PROVISIONAL", ms_cost, project_id, plan_version_id, ms["track_id"]),
                )
    record_rule_evaluations(db, run_id=run_id, project_id=project_id, plan_version_id=plan_version_id, results=rule_results)
    return True, f"Refreshed proposed Plan v{pv['version_number']} ({new_status}).", {
        "plan_version_id": plan_version_id,
        "version_number": pv["version_number"],
        "status": new_status,
        "content_hash": chash,
        "summary": old_sum,
    }


def update_proposed_version_payer(db: Database, project_id: int, plan_version_id: int, new_payer: str) -> Tuple[bool, str, Dict[str, Any]]:
    with db.read() as conn:
        pv = conn.execute("SELECT status FROM plan_versions WHERE id = ? AND project_id = ?", (plan_version_id, project_id)).fetchone()
    if not pv:
        return False, "Plan version not found.", {}
    if pv["status"] in {"ACTIVE", "SUPERSEDED", "APPROVED"}:
        return False, "Immutable approved/active plan versions cannot be modified in place (PV-01).", {}
    return _refresh_proposed_version(db, project_id, plan_version_id, new_payer.strip().upper())


def approve_and_activate_plan_version(
    db: Database,
    *,
    project_id: int,
    plan_version_id: int,
    reviewer_name: str,
    reviewer_role: str,
    expected_content_hash: str = "",
    comments: str = "",
    confirm_enrolment_on_activation: bool = False,
    authorize_abc_threshold: Optional[bool] = None,
    require_content_hash: bool = True,
    _fail_after_reservation_for_test: bool = False,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Atomically validate rules, enforce Account Lead + PR-05 sign-offs, reserve seats,
    distribute trainees across split multi-batch allocations respecting seat limits,
    preserve existing track batch assignments on plan versioning, and record exact per-batch
    commitments or incurred fees.

    Policy distinction:
    - Handbook (`how_we_run_projects.md`): Account Lead checks payer rules before every initial/revised plan goes live.
    - `payer_rules.md` #5 (PR-05): When cumulative ABC spend exceeds ₹60,000, an explicit additional
      `FINANCIAL_COMMITMENT` approval record is written by `ACCOUNT_LEAD`/`ADMIN`.
    - `confirm_enrolment_on_activation=False` (safe default): separates plan approval & seat reservation
      (`PENDING` enrolment, `COMMITTED` ledger entries) from confirmed vendor enrolment & `INCURRED` charges.
      Enrolment is then confirmed per trainee with authorization and supporting evidence.
      Set `True` only when authorized kick-off explicitly confirms enrolment immediately at activation.
    """
    with db.read() as conn:
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        pv = conn.execute("SELECT * FROM plan_versions WHERE id = ? AND project_id = ?", (plan_version_id, project_id)).fetchone()
        if not proj or not pv:
            return False, "Project or plan version not found.", {}
        proj_d, pv_d = dict(proj), dict(pv)
        if pv_d["status"] == "ACTIVE":
            return False, f"Plan v{pv_d['version_number']} is already ACTIVE.", pv_d
        if pv_d["status"] == "SUPERSEDED":
            return False, f"Plan v{pv_d['version_number']} is SUPERSEDED and cannot be reactivated.", {}
        max_v = int(
            conn.execute(
                "SELECT COALESCE(MAX(version_number), 0) AS m FROM plan_versions WHERE project_id = ?",
                (project_id,),
            ).fetchone()["m"]
        )
        if max_v > int(pv_d["version_number"]):
            return False, (
                f"Plan v{pv_d['version_number']} is outdated because newer Plan v{max_v} exists. "
                f"Review and activate Plan v{max_v} instead."
            ), {"latest_version_number": max_v, "requested_version_number": int(pv_d["version_number"])}
        rules = rows_to_dicts(conn.execute(
            "SELECT * FROM rule_evaluations WHERE project_id = ? AND plan_version_id = ?",
            (project_id, plan_version_id),
        ).fetchall())
        allocs = rows_to_dicts(conn.execute(
            """
            SELECT va.*, tt.skill, tt.stable_track_key, pvt.payer AS track_payer,
                   pvt.certification_required AS track_cert, pvt.status AS link_status,
                   vb.batch_code, vb.seats_left, vs.fee_per_trainee_paise, vs.certification_fee_paise
            FROM vendor_allocations va
            JOIN training_tracks tt ON tt.id = va.training_track_id
            JOIN plan_version_tracks pvt ON pvt.plan_version_id = va.plan_version_id AND pvt.training_track_id = va.training_track_id
            JOIN vendor_batches vb ON vb.id = va.vendor_batch_id
            JOIN vendor_skills vs ON vs.vendor_id = va.vendor_id AND LOWER(vs.skill) = LOWER(tt.skill)
            WHERE va.plan_version_id = ? AND va.allocation_status IN ('PROPOSED','RESERVED','ACTIVE')
            ORDER BY va.training_track_id ASC, va.id ASC
            """,
            (plan_version_id,),
        ).fetchall())

        pvt_cols = {r[1] for r in conn.execute("PRAGMA table_info(plan_version_tracks)").fetchall()}
        has_pvt_m5 = "certification_status" in pvt_cols and "requirement_scope" in pvt_cols
        pv_tracks_check = rows_to_dicts(conn.execute(
            f"""
            SELECT tt.skill, pvt.payer, pvt.certification_required, pvt.status AS link_status
                   {", pvt.certification_status, pvt.requirement_scope" if has_pvt_m5 else ""}
            FROM plan_version_tracks pvt JOIN training_tracks tt ON tt.id = pvt.training_track_id
            WHERE pvt.plan_version_id = ?
            """,
            (plan_version_id,),
        ).fetchall())

    # Block activation on unresolved clarification, unconfirmed tracks/cert/payer/headcount, or failed hard rules (except PR-05)
    uncertainty_blockers: List[str] = []
    if str(pv_d.get("headcount_status") or "").upper() in {"UNKNOWN", "UNCONFIRMED"} or not pv_d.get("headcount"):
        uncertainty_blockers.append(f"Headcount is not confirmed ({pv_d.get('headcount_status') or 'UNKNOWN'}).")
    for ptc in pv_tracks_check:
        if str(ptc.get("payer") or "UNKNOWN").upper() not in {"ABC", "CLIENT", "TRAINEE"}:
            uncertainty_blockers.append(f"Track '{ptc['skill']}' has unconfirmed payer ({ptc.get('payer')}).")
        if has_pvt_m5:
            if str(ptc.get("certification_status") or "").upper() in {"UNCONFIRMED", "UNKNOWN"} and not bool(ptc.get("certification_required")):
                uncertainty_blockers.append(f"Track '{ptc['skill']}' certification requirement is pending clarification.")
            if str(ptc.get("requirement_scope") or "").upper() == "PROPOSED":
                uncertainty_blockers.append(f"Track '{ptc['skill']}' is still PROPOSED (not confirmed mandatory).")

    hard_blockers = [r for r in rules if r["outcome"] in {"FAILED", "UNKNOWN"} and r["rule_id"] != "PR-05"]
    if pv_d["status"] in {"NEEDS_CLARIFICATION", "BLOCKED"} or hard_blockers or uncertainty_blockers:
        reasons = "; ".join(uncertainty_blockers[:3] + [r["explanation"] for r in hard_blockers[:3]]) or f"Plan status is {pv_d['status']}."
        return False, f"Plan v{pv_d['version_number']} cannot be activated — unresolved rule blockers: {reasons}", {"blockers": hard_blockers, "uncertainty_blockers": uncertainty_blockers}

    requires_pr05_budget_auth = any(r["rule_id"] == "PR-05" and r["outcome"] == "FAILED" for r in rules)
    if requires_pr05_budget_auth and authorize_abc_threshold is False:
        return False, (
            "Plan exceeds ABC ₹60,000 spend threshold (PR-05): explicit Account Lead financial commitment "
            "authorization (authorize_abc_threshold=true) is required before activation."
        ), {"requires_account_lead": True, "requires_financial_authorization": True}

    target_type = "INITIAL_PLAN" if int(pv_d["version_number"]) == 1 else "REVISED_PLAN"
    now = utc_now_iso()
    eff_date = pv_d.get("start_date") or proj_d["simulated_date"]
    charge_date = proj_d["simulated_date"] if int(pv_d["version_number"]) > 1 else eff_date

    # Check if migration 002 columns exist (graceful safety for older DB instances)
    with db.read() as rc:
        tts_cols = {r[1] for r in rc.execute("PRAGMA table_info(trainee_track_states)").fetchall()}
        cert_cols = {r[1] for r in rc.execute("PRAGMA table_info(certification_records)").fetchall()}
    has_alloc_cols = "vendor_allocation_id" in tts_cols and "assigned_fee_paise" in tts_cols
    has_cert_batch_col = "vendor_batch_id" in cert_cols

    # SINGLE ATOMIC TRANSACTION: approval(s) + seat check & reservation + plan activation +
    # per-allocation trainee assignment + exact per-batch financial ledger entries.
    try:
        with db.write() as conn:
            ok, app_id, msg = record_approval(
                db,
                project_id=project_id,
                target_type=target_type,
                target_id=str(plan_version_id),
                target_version=str(pv_d["version_number"]),
                expected_content_hash=expected_content_hash,
                actual_content_hash=pv_d["content_hash"],
                reviewer_name=reviewer_name,
                reviewer_role=reviewer_role,
                decision="APPROVED",
                comments=comments,
                evidence={
                    "handbook_payer_rule_signoff": True,
                    "requires_pr05_financial_auth": requires_pr05_budget_auth,
                    "confirm_enrolment_on_activation": confirm_enrolment_on_activation,
                    "version_number": pv_d["version_number"],
                },
                require_account_lead=True,
                require_content_hash=require_content_hash,
                conn=conn,
            )
            if not ok:
                return False, msg, {
                    "requires_account_lead": True,
                    "requires_financial_authorization": requires_pr05_budget_auth,
                }

            fin_auth_id: Optional[int] = None
            if requires_pr05_budget_auth:
                ok_f, fin_auth_id, msg_f = record_approval(
                    db,
                    project_id=project_id,
                    target_type="FINANCIAL_COMMITMENT",
                    target_id=str(plan_version_id),
                    target_version=str(pv_d["version_number"]),
                    expected_content_hash=expected_content_hash,
                    actual_content_hash=pv_d["content_hash"],
                    reviewer_name=reviewer_name,
                    reviewer_role=reviewer_role,
                    decision="APPROVED",
                    comments=comments or "PR-05 ABC project spend threshold (> ₹60,000) authorized.",
                    evidence={"rule_id": "PR-05", "plan_approval_id": app_id},
                    require_account_lead=True,
                    require_content_hash=require_content_hash,
                    conn=conn,
                )
                if not ok_f:
                    raise RuntimeError(msg_f)

            # 1. Capacity reservation with strict overbooking check
            for a in allocs:
                if a["allocation_status"] == "ACTIVE":
                    continue  # Carried forward from previous active version — already reserved!
                bid = int(a["vendor_batch_id"])
                fresh_left = int(conn.execute("SELECT seats_left FROM vendor_batches WHERE id = ?", (bid,)).fetchone()["seats_left"])
                other_res = int(conn.execute(
                    "SELECT COALESCE(SUM(seats_reserved), 0) AS s FROM capacity_reservations WHERE vendor_batch_id = ? AND status = 'CONFIRMED' AND plan_version_id != ?",
                    (bid, plan_version_id),
                ).fetchone()["s"] or 0)
                need = int(a["allocated_seats"])
                if fresh_left - other_res < need:
                    raise ValueError(
                        f"Overbooking prevented on batch {a['batch_code']}: need {need} seats, only {fresh_left - other_res} left."
                    )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO capacity_reservations (project_id, plan_version_id, vendor_batch_id, seats_reserved, status, idempotency_key, created_at)
                    VALUES (?, ?, ?, ?, 'CONFIRMED', ?, ?)
                    """,
                    (project_id, plan_version_id, bid, need, f"res:{project_id}:pv{plan_version_id}:b{bid}", now),
                )
                conn.execute("UPDATE vendor_allocations SET allocation_status = 'ACTIVE' WHERE id = ?", (a["id"],))

            if _fail_after_reservation_for_test:
                raise RuntimeError("Simulated mid-activation interruption for atomicity rollback test.")

            # 2. Supersede previous active & older proposed versions (immutable history preserved)
            if proj_d.get("active_plan_version_id") and int(proj_d["active_plan_version_id"]) != plan_version_id:
                conn.execute(
                    "UPDATE plan_versions SET status = 'SUPERSEDED' WHERE id = ?",
                    (proj_d["active_plan_version_id"],),
                )
            conn.execute(
                """
                UPDATE plan_versions
                SET status = 'SUPERSEDED'
                WHERE project_id = ? AND id != ? AND version_number < ?
                  AND status IN ('ACTIVE', 'DRAFT', 'NEEDS_CLARIFICATION', 'BLOCKED', 'AWAITING_APPROVAL')
                """,
                (project_id, plan_version_id, int(pv_d["version_number"])),
            )

            conn.execute(
                "UPDATE plan_versions SET status = 'ACTIVE', approved_at = ?, activated_at = ? WHERE id = ?",
                (now, now, plan_version_id),
            )
            conn.execute(
                "UPDATE projects SET status = 'ACTIVE', active_plan_version_id = ?, updated_at = ? WHERE id = ?",
                (plan_version_id, now, project_id),
            )

            # 3. Deterministic multi-batch trainee assignment respecting exact allocation seat caps
            active_trainees = conn.execute(
                """
                SELECT t.id, t.trainee_code, pm.overall_stage FROM trainees t
                JOIN project_memberships pm ON pm.trainee_id = t.id AND pm.project_id = t.project_id
                WHERE t.project_id = ? AND pm.overall_stage != 'DROPPED'
                ORDER BY t.trainee_code ASC, t.id ASC
                """,
                (project_id,),
            ).fetchall()
            active_tids = [int(r["id"]) for r in active_trainees]

            # Group allocations by training_track_id
            allocs_by_track: Dict[int, List[Dict[str, Any]]] = {}
            for a in allocs:
                allocs_by_track.setdefault(int(a["training_track_id"]), []).append(a)

            enrol_status_init = "CONFIRMED" if confirm_enrolment_on_activation else "PENDING"
            ledger_status_init = "INCURRED" if confirm_enrolment_on_activation else "COMMITTED"
            charged_count = 0
            assignments_summary: Dict[str, Dict[str, int]] = {}

            for tid_track, track_allocs in allocs_by_track.items():
                first_a = track_allocs[0]
                cert_init = "NOT_ELIGIBLE" if first_a["track_cert"] else "NOT_REQUIRED"
                conn.execute(
                    "UPDATE training_tracks SET is_required = 1, payer = ?, certification_required = ? WHERE id = ?",
                    (first_a["track_payer"], first_a["track_cert"], tid_track),
                )

                # Load existing trainee-to-batch assignments so unchanged tracks PRESERVE their batches!
                existing_rows = conn.execute(
                    "SELECT trainee_id, vendor_batch_id FROM trainee_track_states WHERE project_id = ? AND training_track_id = ?",
                    (project_id, tid_track),
                ).fetchall()
                existing_batch_by_tid: Dict[int, int] = {
                    int(r["trainee_id"]): int(r["vendor_batch_id"])
                    for r in existing_rows
                    if r["vendor_batch_id"] is not None
                }

                # Track remaining capacity per allocation slot after accounting for preserved assignments
                remaining_cap: Dict[int, int] = {int(a["id"]): int(a["allocated_seats"]) for a in track_allocs}
                alloc_by_batch_id: Dict[int, Dict[str, Any]] = {int(a["vendor_batch_id"]): a for a in track_allocs}
                assigned_tids_by_alloc: Dict[int, List[int]] = {int(a["id"]): [] for a in track_allocs}

                unassigned_tids: List[int] = []
                for tid in active_tids:
                    prev_bid = existing_batch_by_tid.get(tid)
                    if prev_bid is not None and prev_bid in alloc_by_batch_id:
                        matched_a = alloc_by_batch_id[prev_bid]
                        aid = int(matched_a["id"])
                        remaining_cap[aid] = max(0, remaining_cap[aid] - 1)
                        assigned_tids_by_alloc[aid].append(tid)
                    elif prev_bid is not None:
                        # Preserved historical batch from earlier plan version; do not overwrite silently
                        continue
                    else:
                        unassigned_tids.append(tid)

                total_rem = sum(remaining_cap.values())
                if len(unassigned_tids) > total_rem:
                    raise ValueError(
                        f"Insufficient allocated seats on track '{first_a['skill']}': "
                        f"{len(unassigned_tids)} unassigned trainee(s), only {total_rem} seat(s) left across allocations."
                    )

                # Fill allocations deterministically respecting each batch's allocated_seats limit
                cursor = 0
                for a in track_allocs:
                    aid = int(a["id"])
                    cap = remaining_cap[aid]
                    if cap <= 0 or cursor >= len(unassigned_tids):
                        continue
                    chunk = unassigned_tids[cursor : cursor + cap]
                    cursor += len(chunk)
                    fee_p = int(a["fee_per_trainee_paise"])
                    cert_fee_p = int(a["certification_fee_paise"] or 0)
                    bid = int(a["vendor_batch_id"])
                    enrol_eff_init = eff_date if confirm_enrolment_on_activation else None
                    for tid in chunk:
                        if has_alloc_cols:
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO trainee_track_states (
                                    project_id, trainee_id, training_track_id, vendor_batch_id,
                                    vendor_allocation_id, assigned_fee_paise, assigned_cert_fee_paise,
                                    track_state, enrolment_status, enrolled_effective_date,
                                    certification_state, updated_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'ENROLLED', ?, ?, ?, ?)
                                """,
                                (project_id, tid, tid_track, bid, aid, fee_p, cert_fee_p, enrol_status_init, enrol_eff_init, cert_init, now),
                            )
                        else:
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO trainee_track_states (
                                    project_id, trainee_id, training_track_id, vendor_batch_id,
                                    track_state, enrolment_status, enrolled_effective_date,
                                    certification_state, updated_at
                                ) VALUES (?, ?, ?, ?, 'ENROLLED', ?, ?, ?, ?)
                                """,
                                (project_id, tid, tid_track, bid, enrol_status_init, enrol_eff_init, cert_init, now),
                            )
                        if a["track_cert"]:
                            if has_cert_batch_col:
                                conn.execute(
                                    """
                                    INSERT OR IGNORE INTO certification_records (project_id, trainee_id, training_track_id, vendor_batch_id, status, sat_exam, fee_charged, updated_at)
                                    VALUES (?, ?, ?, ?, 'NOT_ELIGIBLE', 0, 0, ?)
                                    """,
                                    (project_id, tid, tid_track, bid, now),
                                )
                            else:
                                conn.execute(
                                    """
                                    INSERT OR IGNORE INTO certification_records (project_id, trainee_id, training_track_id, status, sat_exam, fee_charged, updated_at)
                                    VALUES (?, ?, ?, 'NOT_ELIGIBLE', 0, 0, ?)
                                    """,
                                    (project_id, tid, tid_track, now),
                                )
                    assigned_tids_by_alloc[aid].extend(chunk)

                # Charge EACH trainee using THEIR OWN assigned allocation's fee & vendor_allocation_id,
                # skipping trainees who already have an active COMMITTED/INCURRED/ADJUSTED training fee
                # on this track (prevents duplicate or mixed charges across plan revisions).
                already_charged_tids = {
                    int(r["trainee_id"])
                    for r in conn.execute(
                        """
                        SELECT DISTINCT trainee_id FROM financial_ledger_entries
                        WHERE project_id = ? AND training_track_id = ?
                          AND charge_type = 'TRAINING_FEE'
                          AND charge_status IN ('COMMITTED','INCURRED','ADJUSTED')
                        """,
                        (project_id, tid_track),
                    ).fetchall()
                }
                sk_name = str(first_a["skill"])
                assignments_summary[sk_name] = {}
                for a in track_allocs:
                    aid = int(a["id"])
                    batch_tids = assigned_tids_by_alloc[aid]
                    assignments_summary[sk_name][str(a["batch_code"])] = len(batch_tids)
                    charge_tids = [t for t in batch_tids if t not in already_charged_tids]
                    if not charge_tids:
                        continue
                    charged_count += charge_enrolment_fees_for_track(
                        db,
                        project_id=project_id,
                        plan_version_id=plan_version_id,
                        training_track_id=tid_track,
                        stable_track_key=a["stable_track_key"],
                        vendor_allocation_id=aid,
                        payer=a["track_payer"],
                        fee_per_trainee_paise=int(a["fee_per_trainee_paise"]),
                        trainee_ids=charge_tids,
                        effective_at=charge_date,
                        approval_id=fin_auth_id or app_id,
                        skill_label=sk_name,
                        charge_status=ledger_status_init,
                        batch_code=str(a["batch_code"]),
                        conn=conn,
                    )

            # Resolve any open pending-plan-change alert
            conn.execute(
                "UPDATE alerts SET status = 'RESOLVED', resolution_evidence = ?, resolved_at = ? WHERE project_id = ? AND incident_key = ?",
                (f"Plan v{pv_d['version_number']} approved by {reviewer_name} ({reviewer_role}).", now, project_id, f"plan_change_pending:{plan_version_id}"),
            )
    except ValueError as exc:
        return False, str(exc), {"rolled_back": True}
    except RuntimeError as exc:
        return False, str(exc), {"rolled_back": True}

    mode_label = "enrolment INCURRED" if confirm_enrolment_on_activation else "reserved COMMITTED (pending enrolment confirmation)"
    return True, (
        f"Plan v{pv_d['version_number']} approved and activated by {reviewer_name} ({reviewer_role}). "
        f"{charged_count} {mode_label} ledger entry(s) recorded."
    ), {
        "plan_version_id": plan_version_id,
        "version_number": pv_d["version_number"],
        "approval_id": app_id,
        "financial_authorization_id": fin_auth_id,
        "enrolment_mode": enrol_status_init,
        "ledger_entries_created": charged_count,
        "batch_assignments": assignments_summary,
    }


def compare_plan_versions(db: Database, project_id: int) -> Dict[str, Any]:
    with db.read() as conn:
        versions = rows_to_dicts(conn.execute(
            "SELECT * FROM plan_versions WHERE project_id = ? ORDER BY version_number ASC",
            (project_id,),
        ).fetchall())
        pvt_cols = {r[1] for r in conn.execute("PRAGMA table_info(plan_version_tracks)").fetchall()}
        has_pvt_m5 = "certification_status" in pvt_cols and "certification_scope" in pvt_cols and "requirement_scope" in pvt_cols
        enriched = []
        for v in versions:
            v["summary"] = json.loads(v.pop("summary_json") or "{}")
            raw_readiness = v.pop("readiness_json", None)
            v["readiness"] = (json.loads(raw_readiness) if raw_readiness else None) or v["summary"].get("readiness") or {}
            v["headcount_qualification"] = (
                v.get("headcount_qualification")
                or v["summary"].get("headcount_qualification")
                or ("EXACT" if str(v.get("headcount_status") or "").upper() in {"KNOWN", "HUMAN_VERIFIED"} and v.get("headcount") else ("APPROXIMATE" if str(v.get("headcount_status") or "").upper() == "UNCONFIRMED" and v.get("headcount") else "UNKNOWN"))
            )
            planner_tracks_by_sk = {
                str(pt.get("skill") or "").casefold(): pt
                for pt in (v["summary"].get("planner_output", {}).get("tracks") or [])
                if isinstance(pt, dict) and pt.get("skill")
            }
            v["tracks"] = rows_to_dicts(conn.execute(
                f"""
                SELECT tt.id, tt.stable_track_key, tt.skill, pvt.payer, pvt.certification_required, pvt.status AS link_status
                       {", pvt.certification_status, pvt.certification_scope, pvt.requirement_scope" if has_pvt_m5 else ""}
                FROM plan_version_tracks pvt JOIN training_tracks tt ON tt.id = pvt.training_track_id
                WHERE pvt.plan_version_id = ?
                """,
                (v["id"],),
            ).fetchall())
            for trk in v["tracks"]:
                pt_meta = planner_tracks_by_sk.get(str(trk["skill"]).casefold()) or {}
                c_stat = str(
                    trk.get("certification_status")
                    or pt_meta.get("certification_status")
                    or ("KNOWN" if trk.get("certification_required") else ("UNKNOWN" if v["status"] == "NEEDS_CLARIFICATION" else "KNOWN"))
                ).upper()
                c_scope = str(
                    trk.get("certification_scope")
                    or pt_meta.get("certification_scope")
                    or ("ALL_TRAINEES" if trk.get("certification_required") else ("UNKNOWN" if c_stat in {"UNCONFIRMED", "UNKNOWN"} else "NONE"))
                ).upper()
                r_scope = str(
                    trk.get("requirement_scope")
                    or pt_meta.get("requirement_scope")
                    or ("PROPOSED" if pt_meta.get("required") is None and pt_meta else "REQUIRED")
                ).upper()
                trk["certification_status"] = c_stat
                trk["certification_scope"] = c_scope
                trk["requirement_scope"] = r_scope
                if c_stat in {"UNCONFIRMED", "UNKNOWN"} and not bool(trk.get("certification_required")):
                    trk["certification_required"] = None
                else:
                    trk["certification_required"] = bool(trk.get("certification_required"))
            v["allocations"] = rows_to_dicts(conn.execute(
                """
                SELECT va.*, tt.skill, vnd.vendor_code, vnd.vendor_name, vnd.mode, vnd.city,
                       vb.batch_code, vb.start_date, vb.end_date, vb.sessions_schedule, vb.cert_exam_date, vb.seats_left,
                       vs.fee_per_trainee_paise, vs.certification_fee_paise
                FROM vendor_allocations va
                JOIN training_tracks tt ON tt.id = va.training_track_id
                JOIN vendors vnd ON vnd.id = va.vendor_id
                JOIN vendor_batches vb ON vb.id = va.vendor_batch_id
                JOIN vendor_skills vs ON vs.vendor_id = va.vendor_id AND LOWER(vs.skill) = LOWER(tt.skill)
                WHERE va.plan_version_id = ?
                ORDER BY CASE va.allocation_status WHEN 'ACTIVE' THEN 1 WHEN 'PROPOSED' THEN 2 ELSE 3 END, tt.skill, vnd.vendor_code
                """,
                (v["id"],),
            ).fetchall())
            v["rules"] = rows_to_dicts(conn.execute(
                "SELECT * FROM rule_evaluations WHERE project_id = ? AND plan_version_id = ? ORDER BY id ASC",
                (project_id, v["id"]),
            ).fetchall())
            for r in v["rules"]:
                r["evaluated_facts"] = json.loads(r.pop("evaluated_facts_json") or "{}")

            # Enrich each track with its active/proposed allocations (supports multi-batch splits cleanly)
            allocs_by_tid: Dict[int, List[Dict[str, Any]]] = {}
            for a in v["allocations"]:
                if a.get("allocation_status") in {"ACTIVE", "PROPOSED", "RESERVED"}:
                    allocs_by_tid.setdefault(int(a["training_track_id"]), []).append(a)
            for trk in v["tracks"]:
                t_allocs = allocs_by_tid.get(int(trk["id"]), [])
                trk["allocations"] = t_allocs
                trk["seats_allocated"] = sum(int(x.get("allocated_seats") or 0) for x in t_allocs)
                if t_allocs:
                    first_a = t_allocs[0]
                    if len(t_allocs) == 1:
                        trk["vendor_name"] = first_a.get("vendor_name")
                        trk["vendor_code"] = first_a.get("vendor_code")
                        trk["batch_code"] = first_a.get("batch_code")
                        trk["start_date"] = first_a.get("start_date")
                        trk["end_date"] = first_a.get("end_date")
                        trk["sessions_schedule"] = first_a.get("sessions_schedule")
                        trk["fee_per_trainee_paise"] = int(first_a.get("fee_per_trainee_paise") or 0)
                        trk["certification_fee_paise"] = int(first_a.get("certification_fee_paise") or 0)
                        trk["allocation_status"] = first_a.get("allocation_status")
                    else:
                        trk["vendor_name"] = " + ".join(str(x.get("vendor_name") or "") for x in t_allocs)
                        trk["vendor_code"] = " + ".join(str(x.get("vendor_code") or "") for x in t_allocs)
                        trk["batch_code"] = " + ".join(f"{x.get('batch_code')} ({x.get('allocated_seats')})" for x in t_allocs)
                        trk["start_date"] = min((str(x.get("start_date") or "") for x in t_allocs if x.get("start_date")), default=None)
                        trk["end_date"] = max((str(x.get("end_date") or "") for x in t_allocs if x.get("end_date")), default=None)
                        trk["sessions_schedule"] = " | ".join(f"{x.get('batch_code')}: {x.get('sessions_schedule') or ''}" for x in t_allocs)
                        total_seats = max(1, trk["seats_allocated"])
                        total_train_p = sum(int(x.get("fee_per_trainee_paise") or 0) * int(x.get("allocated_seats") or 0) for x in t_allocs)
                        trk["fee_per_trainee_paise"] = total_train_p // total_seats
                        trk["total_training_fee_paise"] = total_train_p
                        trk["certification_fee_paise"] = int(first_a.get("certification_fee_paise") or 0)
                        trk["allocation_status"] = "SPLIT_" + str(first_a.get("allocation_status") or "PROPOSED")
                    trk["total_training_fee_paise"] = sum(
                        int(x.get("fee_per_trainee_paise") or 0) * int(x.get("allocated_seats") or 0)
                        for x in t_allocs
                    )
                else:
                    trk["vendor_name"] = None
                    trk["vendor_code"] = None
                    trk["batch_code"] = None
                    trk["fee_per_trainee_paise"] = 0
                    trk["total_training_fee_paise"] = 0
                    trk["certification_fee_paise"] = 0
                    trk["allocation_status"] = "UNALLOCATED"
            enriched.append(v)

    active = next((v for v in enriched if v["status"] == "ACTIVE"), None)
    proposed = next((v for v in reversed(enriched) if v["status"] in {"DRAFT", "BLOCKED", "AWAITING_APPROVAL", "NEEDS_CLARIFICATION"}), None)
    diff: Dict[str, Any] = {"has_proposed_change": proposed is not None and active is not None}
    if active and proposed:
        a_skills = {t["skill"] for t in active["tracks"]}
        p_skills = {t["skill"] for t in proposed["tracks"]}
        diff["added_tracks"] = sorted(p_skills - a_skills)
        diff["removed_tracks"] = sorted(a_skills - p_skills)
        diff["unchanged_tracks"] = sorted(a_skills.intersection(p_skills))
        diff["active_version"] = active["version_number"]
        diff["proposed_version"] = proposed["version_number"]
        if diff["added_tracks"]:
            diff["consent"] = get_consent_summary(db, project_id, diff["added_tracks"][0])
        payer_changes = []
        a_map = {t["skill"]: t["payer"] for t in active["tracks"]}
        for pt in proposed["tracks"]:
            if pt["skill"] in a_map and a_map[pt["skill"]] != pt["payer"]:
                payer_changes.append({"skill": pt["skill"], "from_payer": a_map[pt["skill"]], "to_payer": pt["payer"]})
        diff["payer_changes"] = payer_changes
    return {"versions": enriched, "active": active, "proposed": proposed, "diff": diff}


def select_alternative_vendor_batch(
    db: Database,
    *,
    project_id: int,
    plan_version_id: int,
    skill: str,
    vendor_batch_id: int,
    reviewer_name: str = "",
    reviewer_role: str = "COORDINATOR",
    reason: str = "",
) -> Tuple[bool, str, Dict[str, Any]]:
    """Switch a track's allocation on an UNAPPROVED plan version to an alternative feasible catalog batch.

    Revalidates seats, business rules, forecast, and updates content_hash (invalidating stale approvals).
    """
    policy = db.get_active_policy()
    with db.read() as conn:
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        pv = conn.execute("SELECT * FROM plan_versions WHERE id = ? AND project_id = ?", (plan_version_id, project_id)).fetchone()
        if not proj or not pv:
            return False, "Project or plan version not found.", {}
        proj_d, pv_d = dict(proj), dict(pv)
        if pv_d["status"] in {"ACTIVE", "SUPERSEDED", "APPROVED"}:
            return False, "Immutable approved/active plan versions cannot be modified in place (PV-01). Create a new proposed revision instead.", {}
        pv_tracks = rows_to_dicts(conn.execute(
            """
            SELECT tt.*, pvt.payer AS version_payer, pvt.certification_required AS version_cert, pvt.status AS link_status
            FROM plan_version_tracks pvt JOIN training_tracks tt ON tt.id = pvt.training_track_id
            WHERE pvt.plan_version_id = ?
            """,
            (plan_version_id,),
        ).fetchall())
        target_trk = next((t for t in pv_tracks if str(t["skill"]).casefold() == skill.strip().casefold()), None)
        if not target_trk:
            return False, f"Track '{skill}' not found in Plan v{pv_d['version_number']}.", {}
        if target_trk["link_status"] == "CARRIED_FORWARD":
            return False, f"Carried-forward active track '{skill}' cannot have its live batch swapped mid-flight here.", {}

        other_allocs = rows_to_dicts(conn.execute(
            """
            SELECT va.*, tt.skill, v.vendor_code, v.vendor_name, v.city, v.mode,
                   vb.batch_code, vb.start_date, vb.end_date, vb.sessions_schedule, vb.test_day, vb.cert_exam_date,
                   vs.fee_per_trainee_paise, vs.certification_offered, vs.certification_fee_paise
            FROM vendor_allocations va
            JOIN training_tracks tt ON tt.id = va.training_track_id
            JOIN vendors v ON v.id = va.vendor_id
            JOIN vendor_batches vb ON vb.id = va.vendor_batch_id
            JOIN vendor_skills vs ON vs.vendor_id = va.vendor_id AND LOWER(vs.skill) = LOWER(tt.skill)
            WHERE va.plan_version_id = ? AND va.training_track_id != ? AND va.allocation_status IN ('ACTIVE','PROPOSED','RESERVED')
            """,
            (plan_version_id, target_trk["id"]),
        ).fetchall())
        abc_incurred = int(conn.execute(
            "SELECT COALESCE(SUM(amount_paise), 0) AS s FROM financial_ledger_entries WHERE project_id = ? AND payer = 'ABC' AND charge_status IN ('COMMITTED','INCURRED','ADJUSTED')",
            (project_id,),
        ).fetchone()["s"] or 0)

    catalog = _load_catalog_batches(db, project_scope=proj_d["project_code"])
    reserved = _load_confirmed_reservations(db, exclude_plan_version_id=plan_version_id)
    chosen = next((b for b in catalog if int(b["vendor_batch_id"]) == int(vendor_batch_id)), None)
    if not chosen:
        return False, f"Vendor batch #{vendor_batch_id} not found in catalog.", {"rejected": True, "eligibility_status": "INELIGIBLE"}

    hc = int(pv_d.get("headcount") or 0)
    target_cert_req: Optional[bool] = True if bool(target_trk["version_cert"]) else False
    # Check migration 005 certification_status if present
    with db.read() as rc_chk:
        pvt_cols = {r[1] for r in rc_chk.execute("PRAGMA table_info(plan_version_tracks)").fetchall()}
        if "certification_status" in pvt_cols:
            c_row = rc_chk.execute(
                "SELECT certification_status FROM plan_version_tracks WHERE plan_version_id = ? AND training_track_id = ?",
                (plan_version_id, target_trk["id"]),
            ).fetchone()
            if c_row and str(c_row["certification_status"] or "").upper() in {"UNCONFIRMED", "UNKNOWN"} and not bool(target_trk["version_cert"]):
                target_cert_req = None

    elig = evaluate_single_batch_eligibility(
        batch=chosen,
        skill=skill,
        payer=str(target_trk["version_payer"]),
        certification_required=target_cert_req,
        headcount=hc if hc > 0 else None,
        project_location=proj_d.get("location"),
        required_start=pv_d.get("start_date"),
        interview_date=pv_d.get("interview_date"),
        reserved_seats=reserved.get(int(vendor_batch_id), 0),
        other_allocations=other_allocs,
        training_mode_preference=proj_d.get("training_mode_preference"),
        trainee_fee_cap_paise=int(policy.get("trainee_fee_cap_paise", 300000)),
    )
    if not elig["eligible_for_single_switch"]:
        reason_str = "; ".join(elig["reasons"]) or f"Batch {chosen['batch_code']} is ineligible."
        return False, f"Cannot select {chosen['vendor_name']} ({chosen['batch_code']}): {reason_str}", {
            "rejected": True,
            "eligibility_status": elig["eligibility_status"],
            "reasons": elig["reasons"],
            "batch_code": chosen["batch_code"],
        }

    new_alloc = {
        **chosen,
        "training_track_id": int(target_trk["id"]),
        "allocated_seats": max(hc, 1) if hc > 0 else 0,
        "allocation_status": "PROPOSED",
        "manual_selection": True,
        "selected_by": reviewer_name or "coordinator",
    }
    all_allocs = other_allocs + [new_alloc]
    combined_tracks = [
        {
            "skill": t["skill"],
            "is_required": True,
            "payer": t["version_payer"],
            "certification_required": (target_cert_req if int(t["id"]) == int(target_trk["id"]) else bool(t["version_cert"])),
            "certification_status": (
                "UNCONFIRMED" if (int(t["id"]) == int(target_trk["id"]) and target_cert_req is None) else "KNOWN"
            ),
            "already_committed": t["link_status"] == "CARRIED_FORWARD",
        }
        for t in pv_tracks
    ]
    consent_map: Dict[str, Dict[str, int]] = {}
    for t in pv_tracks:
        if str(t["version_payer"]).upper() == "TRAINEE":
            consent_map[str(t["skill"]).casefold()] = get_consent_summary(db, project_id, t["skill"])["counts"]

    rule_results = evaluate_plan_rules(
        policy=policy,
        headcount=hc or None,
        headcount_status=str(pv_d.get("headcount_status") or ("KNOWN" if hc else "MISSING")),
        start_date=pv_d.get("start_date"),
        interview_date=pv_d.get("interview_date"),
        tracks=combined_tracks,
        allocations=all_allocs,
        existing_abc_committed_paise=abc_incurred if any(t["link_status"] == "CARRIED_FORWARD" for t in pv_tracks) else 0,
        consent_summary_by_track=consent_map,
    )
    forecast = calculate_plan_forecast(
        all_allocs,
        {str(t["skill"]).casefold(): t for t in combined_tracks},
        existing_abc_paise=0,
        abc_threshold_paise=int(policy.get("abc_approval_threshold_paise", 6000000)),
    )
    hard_blockers = [r for r in rule_results if r.outcome == "FAILED" and r.rule_id != "PR-05"]
    any_unknown = any(r.outcome == "UNKNOWN" for r in rule_results)
    needs_al = any(r.rule_id == "PR-05" and r.outcome == "FAILED" for r in rule_results)
    new_status = "NEEDS_CLARIFICATION" if any_unknown else ("BLOCKED" if hard_blockers else "AWAITING_APPROVAL")
    new_feas = "INFEASIBLE" if hard_blockers else ("INSUFFICIENT_INFORMATION" if any_unknown else "FEASIBLE")

    summary = json.loads(pv_d.get("summary_json") or "{}")
    summary["forecast"] = forecast
    summary["requires_account_lead_approval"] = needs_al
    summary["manual_vendor_selection"] = {
        "skill": skill,
        "batch_code": chosen["batch_code"],
        "vendor_name": chosen["vendor_name"],
        "selected_by": reviewer_name or "coordinator",
        "reviewer_role": reviewer_role,
        "reason": reason,
        "selected_at": utc_now_iso(),
    }
    chash = compute_content_hash({
        "project_id": project_id,
        "version": pv_d["version_number"],
        "hc": hc,
        "tracks": [(t["skill"], t["version_payer"], bool(t["version_cert"])) for t in pv_tracks],
        "batches": sorted(str(a["batch_code"]) for a in all_allocs),
        "forecast": forecast["grand_total_paise"],
    })
    now = utc_now_iso()
    with db.write() as conn:
        conn.execute(
            "UPDATE vendor_allocations SET allocation_status = 'RELEASED' WHERE plan_version_id = ? AND training_track_id = ? AND allocation_status IN ('PROPOSED','RESERVED')",
            (plan_version_id, target_trk["id"]),
        )
        conn.execute(
            """
            INSERT INTO vendor_allocations (plan_version_id, training_track_id, vendor_id, vendor_batch_id, allocated_seats, allocation_status, score_metadata_json, created_at)
            VALUES (?, ?, ?, ?, ?, 'PROPOSED', ?, ?)
            """,
            (plan_version_id, target_trk["id"], chosen["vendor_id"], chosen["vendor_batch_id"], hc, json.dumps({"manual_selection": True, "reason": reason, "selected_by": reviewer_name, "soft_warnings": elig["soft_warnings"]}), now),
        )
        conn.execute(
            "UPDATE plan_versions SET status = ?, content_hash = ?, feasibility_status = ?, summary_json = ? WHERE id = ?",
            (new_status, chash, new_feas, json.dumps(summary, default=str), plan_version_id),
        )
        # Update FORECAST / PROPOSED ledger rows strictly for this unapproved plan version
        new_train_cost = int(chosen["fee_per_trainee_paise"]) * hc
        conn.execute(
            "UPDATE financial_ledger_entries SET amount_paise = ?, notes = ? WHERE project_id = ? AND plan_version_id = ? AND training_track_id = ? AND charge_type = 'TRAINING_FEE' AND charge_status IN ('FORECAST','PROPOSED')",
            (new_train_cost, f"Updated batch {chosen['batch_code']} ({hc} × {format_inr(int(chosen['fee_per_trainee_paise']))}) — manual selection.", project_id, plan_version_id, target_trk["id"]),
        )
        if target_cert_req is True:
            new_cert_cost = int(chosen.get("certification_fee_paise") or 0) * hc
            conn.execute(
                "UPDATE financial_ledger_entries SET amount_paise = ? WHERE project_id = ? AND plan_version_id = ? AND training_track_id = ? AND charge_type = 'CERTIFICATION_FEE' AND charge_status IN ('FORECAST','PROPOSED')",
                (new_cert_cost, project_id, plan_version_id, target_trk["id"]),
            )
    record_rule_evaluations(db, run_id=None, project_id=project_id, plan_version_id=plan_version_id, results=rule_results)
    return True, f"Selected {chosen['vendor_name']} ({chosen['batch_code']}) for {skill} on Plan v{pv_d['version_number']} ({new_status}).", {
        "plan_version_id": plan_version_id,
        "status": new_status,
        "content_hash": chash,
        "batch_code": chosen["batch_code"],
        "vendor_name": chosen["vendor_name"],
        "forecast": forecast,
        "rules": [r.to_dict() for r in rule_results],
    }


def _track_proposed_unit_fee_paise(db: Database, project_id: int, skill: str, plan_version_id: Optional[int] = None) -> Optional[int]:
    """Return the lowest/assigned fee_per_trainee_paise on a proposed or active plan version for skill."""
    with db.read() as conn:
        if plan_version_id is not None:
            row = conn.execute(
                """
                SELECT vs.fee_per_trainee_paise
                FROM vendor_allocations va
                JOIN training_tracks tt ON tt.id = va.training_track_id
                JOIN vendor_skills vs ON vs.vendor_id = va.vendor_id AND LOWER(vs.skill) = LOWER(tt.skill)
                WHERE va.plan_version_id = ? AND LOWER(tt.skill) = LOWER(?) AND va.allocation_status IN ('PROPOSED','RESERVED','ACTIVE')
                ORDER BY vs.fee_per_trainee_paise DESC LIMIT 1
                """,
                (plan_version_id, skill),
            ).fetchone()
            if row and row["fee_per_trainee_paise"] is not None:
                return int(row["fee_per_trainee_paise"])
        row2 = conn.execute(
            """
            SELECT vs.fee_per_trainee_paise
            FROM vendor_allocations va
            JOIN plan_versions pv ON pv.id = va.plan_version_id
            JOIN training_tracks tt ON tt.id = va.training_track_id
            JOIN vendor_skills vs ON vs.vendor_id = va.vendor_id AND LOWER(vs.skill) = LOWER(tt.skill)
            WHERE pv.project_id = ? AND LOWER(tt.skill) = LOWER(?) AND va.allocation_status IN ('PROPOSED','RESERVED','ACTIVE')
            ORDER BY pv.version_number DESC, vs.fee_per_trainee_paise DESC LIMIT 1
            """,
            (project_id, skill),
        ).fetchone()
        return int(row2["fee_per_trainee_paise"]) if (row2 and row2["fee_per_trainee_paise"] is not None) else None


def store_or_apply_trainee_consent(
    db: Database,
    *,
    project_id: int,
    trainee_id: int,
    trainee_label: str,
    skill: str,
    consent_status: str,
    channel: str,
    quote: str,
    effective_at: str,
    source_document_id: int,
    quoted_fee_paise: Optional[int] = None,
) -> Dict[str, Any]:
    """Apply trainee consent to a known plan track OR defer into pending_consents if plan track doesn't exist yet.

    Guards against material fee divergence (e.g., trainee consented to <= ₹2,000 while allocated batch costs ₹3,000)
    and never creates unlinked dummy tracks or duplicates.
    """
    policy = db.get_active_policy()
    fee_cap_paise = int(policy.get("trainee_fee_cap_paise", 300000))
    now = utc_now_iso()
    raw_sk = (skill or "").strip()
    resolved_sk = raw_sk

    with db.read() as conn:
        if not resolved_sk or resolved_sk.upper() in {"UNKNOWN", "NONE", "N/A"}:
            pend_tr = conn.execute(
                """
                SELECT tt.skill, pvt.plan_version_id, tt.id AS track_id
                FROM plan_version_tracks pvt
                JOIN training_tracks tt ON tt.id = pvt.training_track_id
                JOIN plan_versions pv ON pv.id = pvt.plan_version_id
                WHERE pv.project_id = ? AND (pvt.status = 'ADDED' OR pvt.payer = 'TRAINEE')
                ORDER BY pv.version_number DESC, pvt.id DESC LIMIT 1
                """,
                (project_id,),
            ).fetchone()
            if pend_tr:
                resolved_sk = str(pend_tr["skill"])

        tr_row = None
        if resolved_sk and resolved_sk.upper() not in {"UNKNOWN", "NONE", "N/A"}:
            stable_k = f"track_{resolved_sk.lower().replace(' ', '_')}"
            tr_row = conn.execute(
                """
                SELECT tt.id, tt.skill, pvt.plan_version_id, pvt.payer AS version_payer
                FROM training_tracks tt
                JOIN plan_version_tracks pvt ON pvt.training_track_id = tt.id
                JOIN plan_versions pv ON pv.id = pvt.plan_version_id
                WHERE tt.project_id = ? AND (tt.stable_track_key = ? OR LOWER(tt.skill) = LOWER(?))
                  AND pv.status NOT IN ('SUPERSEDED', 'REJECTED')
                ORDER BY pv.version_number DESC LIMIT 1
                """,
                (project_id, stable_k, resolved_sk),
            ).fetchone()

        pend_pv = conn.execute(
            "SELECT id FROM plan_versions WHERE project_id = ? AND status NOT IN ('SUPERSEDED', 'REJECTED') ORDER BY version_number DESC LIMIT 1",
            (project_id,),
        ).fetchone()

    norm_sk = (resolved_sk or "UNKNOWN").strip().lower()
    if not tr_row:
        # Track/plan revision does not exist yet! Defer cleanly into pending_consents (if table exists)
        has_pc = False
        with db.read() as conn:
            has_pc = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='pending_consents'").fetchone() is not None
        if has_pc:
            idem_pc = f"pcons:{project_id}:{trainee_id}:{norm_sk}:{consent_status}:{effective_at[:10]}:{source_document_id}"
            with db.write() as conn:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO pending_consents (
                        project_id, trainee_id, skill, normalized_skill, status, channel, quote,
                        quoted_fee_paise, source_document_id, effective_at, reconciliation_state,
                        diagnostic_note, idempotency_key, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING_PLAN', ?, ?, ?)
                    """,
                    (
                        project_id, trainee_id, resolved_sk or "UNKNOWN", norm_sk, consent_status,
                        channel or "whatsapp", quote[:250], quoted_fee_paise, source_document_id,
                        effective_at, "Consent received before matching proposed plan track existed; queued for automatic reconciliation.",
                        idem_pc, now,
                    ),
                )
            return {"applied": cur.rowcount > 0, "deferred": True, "review_opened": False, "skill": resolved_sk or "UNKNOWN"}

        # Fallback only if migration 008 table absent
        with db.write() as conn:
            stable_k = f"track_{(resolved_sk or 'Additional Track').lower().replace(' ', '_')}"
            tr_fallback = conn.execute("SELECT id FROM training_tracks WHERE project_id = ? AND stable_track_key = ?", (project_id, stable_k)).fetchone()
            if tr_fallback:
                c_track_id = int(tr_fallback["id"])
            else:
                cur_t = conn.execute(
                    "INSERT INTO training_tracks (project_id, stable_track_key, skill, is_required, payer, certification_required, created_at) VALUES (?, ?, ?, 0, 'TRAINEE', 0, ?)",
                    (project_id, stable_k, (resolved_sk or "Additional Track").title(), now),
                )
                c_track_id = int(cur_t.lastrowid)
    else:
        c_track_id = int(tr_row["id"])
        resolved_sk = str(tr_row["skill"])

    pv_id = int(tr_row["plan_version_id"]) if tr_row and tr_row["plan_version_id"] else (int(pend_pv["id"]) if pend_pv else None)
    actual_fee = _track_proposed_unit_fee_paise(db, project_id, resolved_sk, pv_id)

    # Check material fee divergence for affirmative consent when fee quote is known
    if consent_status == "CONSENT_GIVEN" and quoted_fee_paise is not None and actual_fee is not None:
        if actual_fee > fee_cap_paise or actual_fee > (quoted_fee_paise + 10000):
            # Material fee increase beyond quoted trainee consent -> NEVER silently accept! Route to Human Review!
            is_nr, _ = open_review_item(
                db,
                project_id=project_id,
                category="POLICY_AMBIGUITY",
                severity="HIGH",
                title=f"Consent fee mismatch for {resolved_sk}: {trainee_label}",
                description=(
                    f"Trainee consented against quoted fee {format_inr(quoted_fee_paise)}, whereas current allocated batch fee is "
                    f"{format_inr(actual_fee)} (cap {format_inr(fee_cap_paise)}). Re-confirm written consent at updated fee."
                ),
                entity_type="trainee",
                entity_id=str(trainee_id),
                source_document_id=source_document_id,
                evidence_quote=quote[:250],
                idempotency_key=f"rev_cons_fee:{project_id}:{c_track_id}:{trainee_id}:{actual_fee}",
                options=[{"action": "REQUEST_MORE_INFO", "label": "Re-confirm written consent at updated fee"}],
            )
            return {"applied": False, "deferred": False, "fee_conflict": True, "review_opened": bool(is_nr), "track_id": c_track_id, "skill": resolved_sk}

    idem_con = f"consent:{project_id}:{c_track_id}:{trainee_id}:{consent_status}:{effective_at[:10]}"
    with db.write() as conn:
        cur_cn = conn.execute(
            """
            INSERT OR IGNORE INTO consent_records (
                project_id, trainee_id, training_track_id, plan_version_id, status,
                channel, quote, source_document_id, effective_at, ingested_at, idempotency_key
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id, trainee_id, c_track_id, pv_id, consent_status,
                channel or "whatsapp", quote[:250], source_document_id, effective_at, now, idem_con,
            ),
        )
    rev_opened = False
    if consent_status in {"UNCONFIRMED_QUESTION", "UNDECIDED", "CONDITIONAL"}:
        is_nr, _ = open_review_item(
            db, project_id=project_id, category="UNCERTAIN_EVENT", severity="MEDIUM",
            title=f"Unconfirmed {resolved_sk} fee consent: {trainee_label} ({consent_status})",
            description=f"Reply is NOT valid written consent under PR-02B: \"{quote}\". Follow up required.",
            entity_type="trainee", entity_id=str(trainee_id),
            source_document_id=source_document_id, evidence_quote=quote,
            idempotency_key=f"rev_cons:{project_id}:{c_track_id}:{trainee_id}:{consent_status}",
            options=[
                {"action": "REQUEST_MORE_INFO", "label": "Request written confirmation"},
                {"action": "DISMISS", "label": "Acknowledge — follow-up pending"},
            ],
        )
        rev_opened = bool(is_nr)
    return {
        "applied": cur_cn.rowcount > 0,
        "deferred": False,
        "review_opened": rev_opened,
        "track_id": c_track_id,
        "skill": resolved_sk,
    }


def reconcile_pending_consents_for_track(
    db: Database,
    *,
    project_id: int,
    skill: str,
    plan_version_id: Optional[int] = None,
    training_track_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Reconcile any deferred pre-plan consents in pending_consents matching `skill` cleanly."""
    with db.read() as conn:
        has_pc = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='pending_consents'").fetchone() is not None
        if not has_pc:
            return {"reconciled": 0, "conflicts": 0}
        tr_id = training_track_id
        if tr_id is None:
            tr = conn.execute(
                "SELECT id FROM training_tracks WHERE project_id = ? AND LOWER(skill) = LOWER(?) LIMIT 1",
                (project_id, skill),
            ).fetchone()
            if not tr:
                return {"reconciled": 0, "conflicts": 0}
            tr_id = int(tr["id"])
        rows = rows_to_dicts(conn.execute(
            """
            SELECT pc.*, t.trainee_code, t.full_name
            FROM pending_consents pc
            JOIN trainees t ON t.id = pc.trainee_id
            WHERE pc.project_id = ? AND pc.reconciliation_state = 'PENDING_PLAN'
              AND (pc.normalized_skill = ? OR pc.normalized_skill = 'unknown')
            ORDER BY pc.id ASC
            """,
            (project_id, skill.strip().lower()),
        ).fetchall())

    if not rows:
        return {"reconciled": 0, "conflicts": 0}

    policy = db.get_active_policy()
    fee_cap_paise = int(policy.get("trainee_fee_cap_paise", 300000))
    actual_fee = _track_proposed_unit_fee_paise(db, project_id, skill, plan_version_id)
    now = utc_now_iso()
    reconciled_cnt = 0
    conflict_cnt = 0

    for pc in rows:
        q_fee = pc.get("quoted_fee_paise")
        if pc["status"] == "CONSENT_GIVEN" and q_fee is not None and actual_fee is not None and (actual_fee > fee_cap_paise or actual_fee > int(q_fee) + 10000):
            with db.write() as conn:
                conn.execute(
                    "UPDATE pending_consents SET reconciliation_state = 'CONFLICT_REVIEW', diagnostic_note = ?, reconciled_track_id = ?, reconciled_plan_version_id = ?, reconciled_at = ? WHERE id = ?",
                    (f"Fee divergence: quoted {format_inr(int(q_fee))} vs batch {format_inr(actual_fee)}.", tr_id, plan_version_id, now, pc["id"]),
                )
            open_review_item(
                db, project_id=project_id, category="POLICY_AMBIGUITY", severity="HIGH",
                title=f"Deferred consent fee mismatch ({skill}): {pc['trainee_code']} {pc['full_name']}",
                description=f"Prior consent cited {format_inr(int(q_fee))}, incompatible with current batch fee {format_inr(actual_fee)}.",
                entity_type="trainee", entity_id=str(pc["trainee_id"]),
                source_document_id=pc.get("source_document_id"), evidence_quote=str(pc.get("quote") or ""),
                idempotency_key=f"rev_pcons_fee:{project_id}:{tr_id}:{pc['trainee_id']}:{actual_fee}",
            )
            conflict_cnt += 1
            continue

        idem_con = f"consent:{project_id}:{tr_id}:{pc['trainee_id']}:{pc['status']}:{str(pc['effective_at'])[:10]}"
        with db.write() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO consent_records (
                    project_id, trainee_id, training_track_id, plan_version_id, status,
                    channel, quote, source_document_id, effective_at, ingested_at, idempotency_key
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (project_id, pc["trainee_id"], tr_id, plan_version_id, pc["status"], pc["channel"], pc.get("quote") or "", pc.get("source_document_id"), pc["effective_at"], now, idem_con),
            )
            c_rec = conn.execute("SELECT id FROM consent_records WHERE idempotency_key = ?", (idem_con,)).fetchone()
            conn.execute(
                """
                UPDATE pending_consents
                SET reconciliation_state = 'RECONCILED', reconciled_track_id = ?, reconciled_plan_version_id = ?,
                    reconciled_consent_id = ?, reconciled_at = ?
                WHERE id = ?
                """,
                (tr_id, plan_version_id, int(c_rec["id"]) if c_rec else None, now, pc["id"]),
            )
            reconciled_cnt += int(cur.rowcount > 0)
        if pc["status"] in {"UNCONFIRMED_QUESTION", "UNDECIDED", "CONDITIONAL"}:
            open_review_item(
                db, project_id=project_id, category="UNCERTAIN_EVENT", severity="MEDIUM",
                title=f"Unconfirmed {skill} fee consent: {pc['trainee_code']} {pc['full_name']} ({pc['status']})",
                description=f"Deferred consent reply is NOT valid written consent under PR-02B: \"{pc.get('quote') or ''}\". Follow up required.",
                entity_type="trainee", entity_id=str(pc["trainee_id"]),
                source_document_id=pc.get("source_document_id"), evidence_quote=str(pc.get("quote") or ""),
                idempotency_key=f"rev_cons:{project_id}:{tr_id}:{pc['trainee_id']}:{pc['status']}",
                options=[{"action": "REQUEST_MORE_INFO", "label": "Request written confirmation"}],
            )
    return {"reconciled": reconciled_cnt, "conflicts": conflict_cnt}


def reconcile_vendor_availability_event(
    db: Database,
    *,
    project_id: int,
    raw_entity_ref: str,
    values: Dict[str, Any],
    certainty: str,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministically apply confirmed vendor availability/fee/certification updates to catalog & re-evaluate open proposed plans."""
    if certainty != "CONFIRMED":
        return {"applied": False, "reason": f"Ignored non-confirmed vendor update ({certainty})."}

    v_name = str(values.get("vendor_name") or raw_entity_ref or "").strip()
    s_email = str(values.get("sender_email") or "").strip()
    sk_hint = str(values.get("skill") or "").strip()
    batch_codes = [str(b).strip() for b in (values.get("batch_codes") or []) if str(b).strip()]
    seats_list = [int(s) for s in (values.get("seats_mentioned") or []) if isinstance(s, (int, float)) and int(s) >= 0]
    fee_inr = values.get("fee_inr")
    cert_offered = values.get("certification_offered")

    with db.read() as conn:
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            return {"applied": False, "reason": "Project not found."}
        proj_d = dict(proj)
        vendors = rows_to_dicts(conn.execute("SELECT * FROM vendors WHERE project_scope IN ('GLOBAL', ?)", (proj_d["project_code"],)).fetchall())
        matched_v = next(
            (
                v for v in vendors
                if (s_email and str(v.get("contact_email") or "").casefold() == s_email.casefold())
                or str(v.get("vendor_code") or "").casefold() == raw_entity_ref.strip().casefold()
                or (v_name and v["vendor_name"].split()[0].casefold() in v_name.casefold())
            ),
            None,
        )
        if not matched_v and batch_codes:
            b_row = conn.execute(
                "SELECT vendor_id FROM vendor_batches WHERE UPPER(batch_code) = ? LIMIT 1",
                (batch_codes[0].upper(),),
            ).fetchone()
            if b_row:
                matched_v = next((v for v in vendors if int(v["id"]) == int(b_row["vendor_id"])), None)

    if not matched_v:
        return {"applied": False, "reason": f"No matching catalog vendor found for '{v_name or raw_entity_ref}'."}

    vid = int(matched_v["id"])
    updated_batches = 0
    updated_skills = 0

    with db.write() as conn:
        v_skills = rows_to_dicts(conn.execute("SELECT * FROM vendor_skills WHERE vendor_id = ?", (vid,)).fetchall())
        v_batches = rows_to_dicts(conn.execute("SELECT * FROM vendor_batches WHERE vendor_id = ?", (vid,)).fetchall())

        target_skill_row = None
        if sk_hint and sk_hint.upper() not in {"UNKNOWN", "NONE"}:
            target_skill_row = next((vs for vs in v_skills if str(vs["skill"]).casefold() == sk_hint.casefold()), None)
        elif len(v_skills) == 1:
            target_skill_row = v_skills[0]
        elif batch_codes:
            mb = next((vb for vb in v_batches if str(vb["batch_code"]).upper() in {b.upper() for b in batch_codes}), None)
            if mb:
                target_skill_row = next((vs for vs in v_skills if str(vs["skill"]).casefold() == str(mb["skill"]).casefold()), None)

        if target_skill_row:
            if isinstance(fee_inr, (int, float)) and int(fee_inr) > 0:
                new_fee_p = int(fee_inr) * 100
                if int(target_skill_row["fee_per_trainee_paise"]) != new_fee_p:
                    conn.execute("UPDATE vendor_skills SET fee_per_trainee_paise = ? WHERE id = ?", (new_fee_p, target_skill_row["id"]))
                    updated_skills += 1
            if cert_offered is False or cert_offered is True:
                co_val = 1 if cert_offered else 0
                if int(target_skill_row["certification_offered"]) != co_val:
                    conn.execute("UPDATE vendor_skills SET certification_offered = ? WHERE id = ?", (co_val, target_skill_row["id"]))
                    updated_skills += 1

        # Only update seats_left when a single unambiguous batch & seat count correspond cleanly
        if len(batch_codes) == 1 and len(seats_list) == 1:
            mb = next((vb for vb in v_batches if str(vb["batch_code"]).upper() == batch_codes[0].upper()), None)
            if mb and int(mb["seats_left"]) != seats_list[0]:
                conn.execute("UPDATE vendor_batches SET seats_left = ? WHERE id = ?", (seats_list[0], mb["id"]))
                updated_batches += 1

        pend_versions = rows_to_dicts(conn.execute(
            """
            SELECT * FROM plan_versions
            WHERE project_id = ? AND status IN ('DRAFT','BLOCKED','AWAITING_APPROVAL','NEEDS_CLARIFICATION')
              AND id != COALESCE(?, -1)
            ORDER BY version_number DESC
            """,
            (project_id, proj_d.get("active_plan_version_id")),
        ).fetchall())

    refreshed_versions: List[int] = []
    for pv in pend_versions:
        ps = json.loads(pv.get("summary_json") or "{}")
        ok_r, _, _ = _refresh_proposed_version(db, project_id, int(pv["id"]), str(ps.get("proposed_payer") or "UNKNOWN"), run_id=run_id)
        if ok_r:
            refreshed_versions.append(int(pv["version_number"]))

    return {
        "applied": True,
        "vendor_code": matched_v["vendor_code"],
        "updated_skills": updated_skills,
        "updated_batches": updated_batches,
        "refreshed_plan_versions": refreshed_versions,
    }


def reconcile_client_requirement_change(
    db: Database,
    *,
    project_id: int,
    operation: str,
    values: Dict[str, Any],
    certainty: str,
    supporting_quote: str,
    effective_date: Optional[str] = None,
    source_document_id: Optional[int] = None,
    run_id: Optional[str] = None,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Generalized mid-project client requirement change reconciliation.

    - Rejects/ignores hypotheticals, rumours, unconfirmed enquiries without altering plans.
    - Supports ADD_TRACK, REMOVE_TRACK, MODIFY_PAYER, MODIFY_MANDATORY, MODIFY_CERTIFICATION,
      MODIFY_MODE, MODIFY_DATES, MODIFY_HEADCOUNT, MODIFY_VENDOR_PREFERENCE, ADD_CONSTRAINT, CORRECTION.
    - Preserves active/approved plan versions (PV-01), attendance, assessments, and committed ledger entries.
    - Reconciles any deferred pre-plan consents for newly added/updated tracks.
    """
    cert_u = (certainty or "UNCONFIRMED").strip().upper()
    if cert_u != "CONFIRMED":
        return True, f"Client requirement change has certainty={cert_u}; routed for Human Review without modifying plans.", {
            "action_taken": "IGNORED_NON_CONFIRMED",
            "certainty": cert_u,
            "review_required": True,
        }

    op_u = str(operation or values.get("operation") or values.get("action") or "").strip().upper()
    raw_skill = str(values.get("skill") or "").strip()
    if raw_skill.upper() in {"UNKNOWN", "NONE", "N/A"}:
        raw_skill = ""
    prop_payer = str(values.get("proposed_payer") or values.get("payer") or "UNKNOWN").strip().upper()
    if prop_payer not in {"ABC", "CLIENT", "TRAINEE"}:
        prop_payer = "UNKNOWN"
    cert_req_val = values.get("certification_required")
    is_req_val = values.get("is_required")

    # Infer canonical operation if model omitted `operation`
    if not op_u or op_u == "CORRECTION":
        if is_req_val is False and raw_skill:
            op_u = "REMOVE_TRACK"
        elif is_req_val is True and raw_skill:
            op_u = "ADD_TRACK"
        elif values.get("interview_date") or values.get("start_date"):
            op_u = "MODIFY_DATES"
        elif values.get("headcount") is not None:
            op_u = "MODIFY_HEADCOUNT"
        elif values.get("delivery_mode"):
            op_u = "MODIFY_MODE"
        elif cert_req_val is not None and raw_skill:
            op_u = "MODIFY_CERTIFICATION"
        elif prop_payer != "UNKNOWN" and raw_skill:
            op_u = "MODIFY_PAYER"
        elif raw_skill:
            op_u = "ADD_TRACK"

    if op_u == "MODIFY_MANDATORY":
        op_u = "REMOVE_TRACK" if is_req_val is False else "ADD_TRACK"

    policy = db.get_active_policy()
    with db.read() as conn:
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            return False, "Project not found.", {"error": "PROJECT_NOT_FOUND"}
        proj_d = dict(proj)
        base_pv_id = proj_d.get("active_plan_version_id")
        if base_pv_id:
            base_pv = dict(conn.execute("SELECT * FROM plan_versions WHERE id = ?", (base_pv_id,)).fetchone())
        else:
            row_l = conn.execute("SELECT * FROM plan_versions WHERE project_id = ? ORDER BY version_number DESC LIMIT 1", (project_id,)).fetchone()
            if not row_l:
                return False, "No base plan version exists yet for this project.", {"error": "NO_BASE_PLAN"}
            base_pv = dict(row_l)

        existing_pending = conn.execute(
            """
            SELECT * FROM plan_versions
            WHERE project_id = ? AND version_number > ? AND status IN ('DRAFT','BLOCKED','AWAITING_APPROVAL','NEEDS_CLARIFICATION')
            ORDER BY version_number DESC LIMIT 1
            """,
            (project_id, base_pv["version_number"]),
        ).fetchone()
        base_tracks = rows_to_dicts(conn.execute(
            """
            SELECT tt.*, pvt.payer AS version_payer, pvt.certification_required AS version_cert, pvt.status AS link_status
            FROM plan_version_tracks pvt
            JOIN training_tracks tt ON tt.id = pvt.training_track_id
            WHERE pvt.plan_version_id = ?
            """,
            (base_pv["id"],),
        ).fetchall())
        existing_allocs = rows_to_dicts(conn.execute(
            """
            SELECT va.*, tt.skill, v.vendor_code, v.vendor_name, v.city, v.mode,
                   vb.batch_code, vb.start_date, vb.end_date, vb.sessions_schedule, vb.test_day, vb.cert_exam_date,
                   vs.fee_per_trainee_paise, vs.certification_offered, vs.certification_fee_paise
            FROM vendor_allocations va
            JOIN training_tracks tt ON tt.id = va.training_track_id
            JOIN vendors v ON v.id = va.vendor_id
            JOIN vendor_batches vb ON vb.id = va.vendor_batch_id
            JOIN vendor_skills vs ON vs.vendor_id = va.vendor_id AND LOWER(vs.skill) = LOWER(tt.skill)
            WHERE va.plan_version_id = ? AND va.allocation_status IN ('ACTIVE','RESERVED','PROPOSED')
            """,
            (base_pv["id"],),
        ).fetchall())
        if existing_pending and raw_skill and not any(str(t["skill"]).casefold() == raw_skill.casefold() for t in base_tracks):
            pend_tracks = rows_to_dicts(conn.execute(
                """
                SELECT tt.*, pvt.payer AS version_payer, pvt.certification_required AS version_cert, pvt.status AS link_status
                FROM plan_version_tracks pvt
                JOIN training_tracks tt ON tt.id = pvt.training_track_id
                WHERE pvt.plan_version_id = ?
                """,
                (existing_pending["id"],),
            ).fetchall())
            if any(str(t["skill"]).casefold() == raw_skill.casefold() for t in pend_tracks):
                base_tracks = pend_tracks
                existing_allocs = rows_to_dicts(conn.execute(
                    """
                    SELECT va.*, tt.skill, v.vendor_code, v.vendor_name, v.city, v.mode,
                           vb.batch_code, vb.start_date, vb.end_date, vb.sessions_schedule, vb.test_day, vb.cert_exam_date,
                           vs.fee_per_trainee_paise, vs.certification_offered, vs.certification_fee_paise
                    FROM vendor_allocations va
                    JOIN training_tracks tt ON tt.id = va.training_track_id
                    JOIN vendors v ON v.id = va.vendor_id
                    JOIN vendor_batches vb ON vb.id = va.vendor_batch_id
                    JOIN vendor_skills vs ON vs.vendor_id = va.vendor_id AND LOWER(vs.skill) = LOWER(tt.skill)
                    WHERE va.plan_version_id = ? AND va.allocation_status IN ('ACTIVE','RESERVED','PROPOSED')
                    """,
                    (existing_pending["id"],),
                ).fetchall())
        active_trainee_rows = rows_to_dicts(conn.execute(
            "SELECT t.id, t.trainee_code, t.full_name, pm.overall_stage FROM trainees t JOIN project_memberships pm ON pm.trainee_id = t.id AND pm.project_id = t.project_id WHERE t.project_id = ? AND pm.overall_stage != 'DROPPED' ORDER BY t.trainee_code",
            (project_id,),
        ).fetchall())
        abc_incurred = int(conn.execute(
            "SELECT COALESCE(SUM(amount_paise), 0) AS s FROM financial_ledger_entries WHERE project_id = ? AND payer = 'ABC' AND charge_status IN ('COMMITTED','INCURRED','ADJUSTED')",
            (project_id,),
        ).fetchone()["s"] or 0)

    # Fast-path ADD_TRACK when active approved plan exists -> preserves exact Plan v2 payload contract
    if op_u == "ADD_TRACK":
        if not raw_skill:
            return False, "Client ADD_TRACK request did not specify a valid skill.", {"error": "MISSING_SKILL", "review_required": True}
        already_in_base = any(str(t["skill"]).casefold() == raw_skill.casefold() for t in base_tracks)
        if not already_in_base and proj_d.get("active_plan_version_id"):
            ok_v, msg_v, pv_info = propose_add_track_version(
                db,
                project_id=project_id,
                new_skill=raw_skill,
                proposed_payer=prop_payer,
                certification_required=bool(cert_req_val) if cert_req_val is not None else False,
                change_reason=f"Client requirement update ({effective_date or proj_d['simulated_date']}): {supporting_quote[:180]}",
                effective_date=effective_date,
                source_document_id=source_document_id,
                earliest_start=str(values.get("start_date") or "") or None,
                run_id=run_id,
            )
            if ok_v and pv_info:
                rec_c = reconcile_pending_consents_for_track(db, project_id=project_id, skill=raw_skill, plan_version_id=int(pv_info["plan_version_id"]))
                if rec_c.get("reconciled"):
                    _, _, refreshed = _refresh_proposed_version(db, project_id, int(pv_info["plan_version_id"]), prop_payer, run_id=run_id)
                    pv_info = refreshed
                pv_info["action_taken"] = "ADD_TRACK"
                pv_info["consents_reconciled"] = rec_c
                return True, msg_v, pv_info
            return False, msg_v, {"error": "PROPOSE_ADD_FAILED", "review_required": True}

    # Generalized immutable revision builder (covers REMOVE_TRACK, MODIFY_PAYER, MODIFY_CERTIFICATION,
    # MODIFY_MODE, MODIFY_DATES, MODIFY_HEADCOUNT, MODIFY_VENDOR_PREFERENCE, ADD_CONSTRAINT, CORRECTION,
    # and ADD_TRACK on unapproved v1 plans).
    active_hc = int(values["headcount"]) if (op_u == "MODIFY_HEADCOUNT" and isinstance(values.get("headcount"), (int, float)) and int(values["headcount"]) > 0) else (len(active_trainee_rows) or int(base_pv.get("headcount") or 0))
    new_start = str(values.get("start_date") or base_pv.get("start_date") or proj_d["simulated_date"])
    new_iv = str(values.get("interview_date") or base_pv.get("interview_date") or "")
    new_mode = str(values.get("delivery_mode") or proj_d.get("training_mode_preference") or "unknown").lower()
    pref_vendor = values.get("preferred_vendor")

    target_tracks: List[Dict[str, Any]] = []
    removed_skills: List[str] = []
    reallocate_skills: set[str] = set()
    for t in base_tracks:
        t_sk = str(t["skill"])
        matches_skill = bool(raw_skill and t_sk.casefold() == raw_skill.casefold()) or (not raw_skill and len(base_tracks) == 1)
        if op_u == "REMOVE_TRACK" and matches_skill:
            removed_skills.append(t_sk)
            continue
        t_payer = str(t["version_payer"]).upper()
        t_cert = bool(t["version_cert"])
        link_st = "CARRIED_FORWARD"
        if matches_skill:
            if op_u in {"MODIFY_PAYER", "ADD_TRACK", "CORRECTION"} and prop_payer != "UNKNOWN":
                t_payer = prop_payer
                link_st = "MODIFIED"
            if op_u in {"MODIFY_CERTIFICATION", "CORRECTION"} and cert_req_val is not None:
                t_cert = bool(cert_req_val)
                link_st = "MODIFIED"
                reallocate_skills.add(t_sk.casefold())
            if op_u == "MODIFY_MODE":
                link_st = "MODIFIED"
                reallocate_skills.add(t_sk.casefold())
        if op_u in {"MODIFY_HEADCOUNT", "MODIFY_DATES", "MODIFY_VENDOR_PREFERENCE"}:
            reallocate_skills.add(t_sk.casefold())
        target_tracks.append({
            "track_id": int(t["id"]),
            "skill": t_sk,
            "payer": t_payer,
            "certification_required": t_cert,
            "link_status": link_st,
        })

    now = utc_now_iso()
    if op_u == "ADD_TRACK" and raw_skill and not any(t["skill"].casefold() == raw_skill.casefold() for t in target_tracks):
        stable_k = f"track_{raw_skill.lower().replace(' ', '_')}"
        with db.write() as conn:
            tr_row = conn.execute("SELECT id FROM training_tracks WHERE project_id = ? AND stable_track_key = ?", (project_id, stable_k)).fetchone()
            if tr_row:
                new_tid = int(tr_row["id"])
            else:
                cur_t = conn.execute(
                    "INSERT INTO training_tracks (project_id, stable_track_key, skill, is_required, payer, certification_required, created_at) VALUES (?, ?, ?, 0, ?, ?, ?)",
                    (project_id, stable_k, raw_skill.title(), prop_payer, 1 if cert_req_val else 0, now),
                )
                new_tid = int(cur_t.lastrowid)
        target_tracks.append({
            "track_id": new_tid,
            "skill": raw_skill.title(),
            "payer": prop_payer,
            "certification_required": bool(cert_req_val) if cert_req_val is not None else False,
            "link_status": "ADDED",
        })
        reallocate_skills.add(raw_skill.casefold())

    carried_allocs = [
        a for a in existing_allocs
        if str(a["skill"]).casefold() not in {rs.casefold() for rs in removed_skills}
        and str(a["skill"]).casefold() not in reallocate_skills
    ]
    realloc_specs = [
        {
            "skill": t["skill"],
            "is_required": True,
            "payer": t["payer"],
            "certification_required": t["certification_required"],
            "certification_status": "KNOWN",
            "earliest_start": new_start,
            "preferred_vendor": pref_vendor,
        }
        for t in target_tracks
        if t["skill"].casefold() in reallocate_skills
    ]

    catalog = _load_catalog_batches(db, project_scope=proj_d["project_code"])
    reserved = _load_confirmed_reservations(db)
    alloc_res = optimize_vendor_allocations(
        tracks=realloc_specs,
        catalog_batches=catalog,
        headcount=active_hc or None,
        project_location=proj_d.get("location"),
        required_start=new_start,
        interview_date=new_iv or None,
        training_mode_preference=new_mode if new_mode != "unknown" else proj_d.get("training_mode_preference"),
        reserved_by_batch=reserved,
        trainee_fee_cap_paise=int(policy.get("trainee_fee_cap_paise", 300000)),
        fixed_existing_batches=carried_allocs,
    ) if realloc_specs else {"feasibility_status": "FEASIBLE" if target_tracks else "INFEASIBLE", "selected_allocations": [], "rejected_options": []}

    combined_specs = [
        {
            "skill": t["skill"],
            "is_required": True,
            "payer": t["payer"],
            "certification_required": t["certification_required"],
            "certification_status": "KNOWN",
            "already_committed": t["link_status"] == "CARRIED_FORWARD",
        }
        for t in target_tracks
    ]
    consent_map: Dict[str, Dict[str, int]] = {
        t["skill"].casefold(): get_consent_summary(db, project_id, t["skill"])["counts"]
        for t in target_tracks if t["payer"] == "TRAINEE"
    }
    rule_results = evaluate_plan_rules(
        policy=policy,
        headcount=active_hc or None,
        headcount_status="KNOWN" if active_hc else "MISSING",
        start_date=new_start or None,
        interview_date=new_iv or None,
        tracks=combined_specs,
        allocations=carried_allocs + alloc_res["selected_allocations"],
        existing_abc_committed_paise=abc_incurred,
        consent_summary_by_track=consent_map,
    )
    hard_blockers = [r for r in rule_results if r.outcome in {"FAILED", "UNKNOWN"} and r.rule_id != "PR-05"]
    needs_al = any(r.rule_id == "PR-05" and r.outcome == "FAILED" for r in rule_results)
    pv_status = "BLOCKED" if (hard_blockers or alloc_res["feasibility_status"] != "FEASIBLE") else "AWAITING_APPROVAL"
    inc_cost = sum(int(a["fee_per_trainee_paise"]) * int(a["allocated_seats"]) for a in alloc_res["selected_allocations"])
    primary_sk = raw_skill or (target_tracks[0]["skill"] if target_tracks else "")

    summary = {
        "base_version": base_pv["version_number"],
        "operation": op_u,
        "added_skill": raw_skill.title() if (op_u == "ADD_TRACK" and raw_skill) else None,
        "modified_skill": primary_sk or None,
        "removed_skills": removed_skills,
        "proposed_payer": prop_payer if prop_payer != "UNKNOWN" else (target_tracks[-1]["payer"] if target_tracks else "UNKNOWN"),
        "delivery_mode": new_mode,
        "preferred_vendor": pref_vendor,
        "active_headcount": active_hc,
        "incremental_cost_paise": inc_cost,
        "incremental_cost_display": format_inr(inc_cost),
        "existing_abc_incurred_paise": abc_incurred,
        "requires_account_lead_approval": needs_al,
        "allocation": alloc_res,
        "hard_blocker_count": len(hard_blockers),
        "hard_blockers": [r.explanation for r in hard_blockers],
    }

    with db.read() as conn:
        max_v = int(conn.execute("SELECT COALESCE(MAX(version_number), 0) AS m FROM plan_versions WHERE project_id = ?", (project_id,)).fetchone()["m"])
    next_v = max_v + 1
    chash = compute_content_hash({
        "version": next_v,
        "op": op_u,
        "tracks": [(t["skill"], t["payer"], t["certification_required"]) for t in target_tracks],
        "removed": removed_skills,
        "hc": active_hc,
        "start_date": new_start,
        "interview_date": new_iv,
        "mode": new_mode,
        "batches": sorted(str(a["batch_code"]) for a in (carried_allocs + alloc_res["selected_allocations"])),
    })

    # Idempotency check against existing pending version if same content_hash (ignoring version number)
    if existing_pending:
        old_s = json.loads(existing_pending["summary_json"] or "{}")
        if (
            old_s.get("operation") == op_u
            and old_s.get("removed_skills") == removed_skills
            and old_s.get("modified_skill") == summary["modified_skill"]
            and int(existing_pending.get("headcount") or 0) == int(active_hc or 0)
            and str(existing_pending.get("interview_date") or "") == new_iv
            and str(existing_pending.get("start_date") or "") == new_start
        ):
            return _refresh_proposed_version(db, project_id, int(existing_pending["id"]), summary["proposed_payer"], run_id=run_id)

    with db.write() as conn:
        cur = conn.execute(
            """
            INSERT INTO plan_versions (
                project_id, version_number, status, policy_version_id, content_hash,
                headcount, headcount_status, start_date, interview_date, offer_date, joining_date,
                feasibility_status, summary_json, change_reason, source_document_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'KNOWN', ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id, next_v, pv_status, policy["policy_version_id"], chash,
                active_hc or None, new_start or None, new_iv or None,
                base_pv.get("offer_date"), base_pv.get("joining_date"),
                alloc_res["feasibility_status"], json.dumps(summary, default=str),
                f"Client {op_u} ({effective_date or proj_d['simulated_date']}): {supporting_quote[:180]}",
                source_document_id, now,
            ),
        )
        new_pv_id = int(cur.lastrowid)
        pvt_cols_w = {r[1] for r in conn.execute("PRAGMA table_info(plan_version_tracks)").fetchall()}
        has_pvt_m5_w = "certification_status" in pvt_cols_w and "certification_scope" in pvt_cols_w and "requirement_scope" in pvt_cols_w
        for t in target_tracks:
            if has_pvt_m5_w:
                conn.execute(
                    "INSERT OR REPLACE INTO plan_version_tracks (plan_version_id, training_track_id, payer, certification_required, certification_status, certification_scope, requirement_scope, status) VALUES (?, ?, ?, ?, 'KNOWN', ?, 'REQUIRED', ?)",
                    (new_pv_id, t["track_id"], t["payer"], 1 if t["certification_required"] else 0, "ALL_TRAINEES" if t["certification_required"] else "NONE", t["link_status"]),
                )
            else:
                conn.execute(
                    "INSERT OR REPLACE INTO plan_version_tracks (plan_version_id, training_track_id, payer, certification_required, status) VALUES (?, ?, ?, ?, ?)",
                    (new_pv_id, t["track_id"], t["payer"], 1 if t["certification_required"] else 0, t["link_status"]),
                )
        for ea in carried_allocs:
            conn.execute(
                "INSERT INTO vendor_allocations (plan_version_id, training_track_id, vendor_id, vendor_batch_id, allocated_seats, allocation_status, score_metadata_json, created_at) VALUES (?, ?, ?, ?, ?, 'ACTIVE', ?, ?)",
                (new_pv_id, ea["training_track_id"], ea["vendor_id"], ea["vendor_batch_id"], ea["allocated_seats"], json.dumps({"carried_forward": True}), now),
            )
        t_id_by_sk = {t["skill"].casefold(): t["track_id"] for t in target_tracks}
        for sa in alloc_res["selected_allocations"]:
            tid_s = t_id_by_sk.get(str(sa["skill"]).casefold())
            if tid_s:
                conn.execute(
                    "INSERT INTO vendor_allocations (plan_version_id, training_track_id, vendor_id, vendor_batch_id, allocated_seats, allocation_status, score_metadata_json, created_at) VALUES (?, ?, ?, ?, ?, 'PROPOSED', ?, ?)",
                    (new_pv_id, tid_s, sa["vendor_id"], sa["vendor_batch_id"], sa["allocated_seats"], json.dumps({"soft_warnings": sa.get("soft_warnings", [])}), now),
                )

    record_rule_evaluations(db, run_id=run_id, project_id=project_id, plan_version_id=new_pv_id, results=rule_results)
    if inc_cost > 0 and target_tracks:
        p_tid = next((t["track_id"] for t in target_tracks if t["skill"].casefold() == primary_sk.casefold()), target_tracks[-1]["track_id"])
        p_pay = next((t["payer"] for t in target_tracks if t["track_id"] == p_tid), "PROVISIONAL")
        append_ledger_entry(
            db,
            project_id=project_id,
            training_track_id=p_tid,
            plan_version_id=new_pv_id,
            payer=p_pay if p_pay in {"ABC", "CLIENT", "TRAINEE"} else "PROVISIONAL",
            amount_paise=inc_cost,
            charge_type="TRAINING_FEE",
            charge_status="PROPOSED",
            effective_at=effective_date or proj_d["simulated_date"],
            notes=f"Proposed {op_u} revision cost for Plan v{next_v} — NOT incurred until activated.",
            idempotency_key=f"proposed:{project_id}:pv{next_v}:{op_u}:{p_tid}",
        )

    rec_c = reconcile_pending_consents_for_track(db, project_id=project_id, skill=primary_sk, plan_version_id=new_pv_id) if primary_sk else {"reconciled": 0, "conflicts": 0}
    return True, f"Created proposed Plan v{next_v} ({pv_status}) for client {op_u}.", {
        "plan_version_id": new_pv_id,
        "version_number": next_v,
        "status": pv_status,
        "content_hash": chash,
        "summary": summary,
        "action_taken": op_u,
        "consents_reconciled": rec_c,
    }


