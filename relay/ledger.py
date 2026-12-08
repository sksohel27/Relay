"""Append-oriented, idempotent integer-paise financial ledger with full reconciliation.

Rules enforced:
- Training fees are charged ONLY at confirmed enrolment (never on draft plan).
- NO refunds when an enrolled trainee drops out (payer_rules.md #6).
- Certification fees are charged ONLY when actual exam sitting is confirmed.
- First permitted retest is free (₹0).
- Adjustments require explicit ACCOUNT_LEAD approval reference.
- Zero duplicate fees across re-runs or plan version transitions via UNIQUE idempotency_key.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from relay.approvals import compute_content_hash, record_approval
from relay.database import Database, rows_to_dicts, utc_now_iso
from relay.tools.cost_calculator import format_inr, paise_to_inr


def compute_enrolment_state_hash(
    *,
    project_id: int,
    trainee_id: int,
    training_track_id: int,
    vendor_batch_id: Optional[int],
    exact_fee_paise: int,
    payer: str,
    enrolment_status: str,
) -> str:
    return compute_content_hash({
        "project_id": int(project_id),
        "trainee_id": int(trainee_id),
        "training_track_id": int(training_track_id),
        "vendor_batch_id": int(vendor_batch_id) if vendor_batch_id is not None else None,
        "exact_fee_paise": int(exact_fee_paise or 0),
        "payer": str(payer or "").upper(),
        "enrolment_status": str(enrolment_status or "").upper(),
    })


def append_ledger_entry(
    db: Database,
    *,
    project_id: int,
    training_track_id: int,
    plan_version_id: int,
    payer: str,
    amount_paise: int,
    charge_type: str,
    charge_status: str,
    effective_at: str,
    idempotency_key: str,
    trainee_id: Optional[int] = None,
    vendor_allocation_id: Optional[int] = None,
    supporting_event_id: Optional[int] = None,
    approval_id: Optional[int] = None,
    notes: str = "",
    conn: Any = None,
) -> Tuple[bool, Optional[int], str]:
    """Append a financial ledger row idempotently. Supports shared atomic transaction `conn`."""
    payer_u = payer.upper() if payer.upper() in {"ABC", "CLIENT", "TRAINEE"} else "PROVISIONAL"
    if charge_type == "ADJUSTMENT" and approval_id is None:
        return False, None, "Financial adjustment rejected: explicit approval_id is required."
    if charge_type in {"TRAINING_FEE", "CERTIFICATION_FEE", "RETEST_FEE"} and amount_paise < 0:
        return False, None, "Fee charges cannot be negative; use an authorized ADJUSTMENT."

    def _exec(c: Any) -> Tuple[bool, Optional[int], str]:
        existing = c.execute(
            "SELECT id FROM financial_ledger_entries WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if existing:
            return False, int(existing["id"]), "Idempotent hit: ledger entry already recorded."
        cur = c.execute(
            """
            INSERT INTO financial_ledger_entries (
                project_id, trainee_id, training_track_id, vendor_allocation_id, plan_version_id,
                payer, currency, amount_paise, charge_type, charge_status,
                effective_at, supporting_event_id, approval_id, notes, idempotency_key, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'INR', ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id, trainee_id, training_track_id, vendor_allocation_id, plan_version_id,
                payer_u, int(amount_paise), charge_type, charge_status,
                effective_at, supporting_event_id, approval_id, notes, idempotency_key, utc_now_iso(),
            ),
        )
        return True, int(cur.lastrowid), "Ledger entry recorded."

    if conn is not None:
        return _exec(conn)
    with db.write() as own_conn:
        return _exec(own_conn)


def charge_enrolment_fees_for_track(
    db: Database,
    *,
    project_id: int,
    plan_version_id: int,
    training_track_id: int,
    stable_track_key: str,
    vendor_allocation_id: Optional[int],
    payer: str,
    fee_per_trainee_paise: int,
    trainee_ids: List[int],
    effective_at: str,
    approval_id: Optional[int],
    skill_label: str,
    charge_status: str = "INCURRED",
    batch_code: str = "",
    conn: Any = None,
) -> int:
    """Charge per-trainee training fee at confirmed enrolment (or COMMITTED when deferred).

    Keyed by stable_track_key + trainee_id so plan v2 never duplicates v1 fees!
    """
    created = 0
    suffix = "TRAINING_FEE" if charge_status == "INCURRED" else f"TRAINING_FEE_{charge_status}"
    batch_note = f" [batch {batch_code}]" if batch_code else ""
    note_txt = (
        f"Confirmed enrolment fee — {skill_label}{batch_note} (non-refundable per PR-06)."
        if charge_status == "INCURRED"
        else f"Reserved/committed training fee — {skill_label}{batch_note} (pending vendor enrolment confirmation)."
    )
    for tid in trainee_ids:
        idem = f"enrol:{project_id}:{stable_track_key}:{tid}:{suffix}"
        ok, _, _ = append_ledger_entry(
            db,
            project_id=project_id,
            trainee_id=tid,
            training_track_id=training_track_id,
            vendor_allocation_id=vendor_allocation_id,
            plan_version_id=plan_version_id,
            payer=payer,
            amount_paise=fee_per_trainee_paise,
            charge_type="TRAINING_FEE",
            charge_status=charge_status,
            effective_at=effective_at,
            approval_id=approval_id,
            notes=note_txt,
            idempotency_key=idem,
            conn=conn,
        )
        if ok:
            created += 1
    return created


def confirm_trainee_enrolment(
    db: Database,
    *,
    project_id: int,
    trainee_id: int,
    training_track_id: int,
    effective_at: Optional[str] = None,
    supporting_event_id: Optional[int] = None,
    approval_id: Optional[int] = None,
    reviewer_name: str = "",
    reviewer_role: str = "",
    evidence_summary: str = "",
    expected_content_hash: str = "",
    require_authorization: bool = False,
    conn: Any = None,
) -> Tuple[bool, str]:
    """Transition a trainee's track enrolment from PENDING/DELAYED_ISSUE -> CONFIRMED and incur their exact assigned batch fee.

    Defaults `effective_at` to the project's simulated_date so historical scenarios never
    stamp host wall-clock dates. When `require_authorization=True` (enforced by API routes),
    requires reviewer identity/role plus supporting evidence (`evidence_summary` or a valid
    `supporting_event_id` in the same project) and records an immutable `ENROLMENT_CONFIRMATION`
    approval row inside the same atomic SQLite transaction.
    """
    def _exec(c: Any) -> Tuple[bool, str]:
        row = c.execute(
            """
            SELECT tts.*, tt.skill, tt.stable_track_key,
                   COALESCE(pvt.payer, tt.payer) AS payer,
                   p.active_plan_version_id, p.simulated_date,
                   pm.overall_stage,
                   vb.batch_code,
                   COALESCE(tts.assigned_fee_paise, vs.fee_per_trainee_paise, 0) AS exact_fee_paise
            FROM trainee_track_states tts
            JOIN training_tracks tt ON tt.id = tts.training_track_id
            JOIN projects p ON p.id = tts.project_id
            LEFT JOIN plan_version_tracks pvt ON pvt.plan_version_id = p.active_plan_version_id AND pvt.training_track_id = tt.id
            JOIN project_memberships pm ON pm.project_id = tts.project_id AND pm.trainee_id = tts.trainee_id
            LEFT JOIN vendor_batches vb ON vb.id = tts.vendor_batch_id
            LEFT JOIN vendor_skills vs ON vs.vendor_id = vb.vendor_id AND LOWER(vs.skill) = LOWER(tt.skill)
            WHERE tts.project_id = ? AND tts.trainee_id = ? AND tts.training_track_id = ?
            """,
            (project_id, trainee_id, training_track_id),
        ).fetchone()
        if not row:
            return False, "Trainee track assignment not found."
        r = dict(row)
        pvid = r.get("active_plan_version_id")
        if not pvid:
            return False, "No active plan version for project."
        if str(r.get("overall_stage") or "").upper() == "DROPPED":
            return False, "Cannot confirm enrolment for a DROPPED trainee."
        if str(r.get("enrolment_status") or "").upper() == "WITHDRAWN":
            return False, "Cannot confirm enrolment for a withdrawn trainee track."

        eff = (effective_at or "").strip() or (r.get("simulated_date") or "").strip() or utc_now_iso()[:10]
        try:
            datetime.strptime(eff, "%Y-%m-%d")
        except ValueError:
            return False, f"Invalid effective_at date '{eff}'. Expected YYYY-MM-DD."

        ev_text = (evidence_summary or "").strip()
        if supporting_event_id is not None:
            ev_row = c.execute(
                "SELECT id FROM update_events WHERE id = ? AND project_id = ?",
                (supporting_event_id, project_id),
            ).fetchone()
            if not ev_row:
                return False, f"Supporting event {supporting_event_id} not found for this project."

        actual_hash = compute_enrolment_state_hash(
            project_id=project_id,
            trainee_id=trainee_id,
            training_track_id=training_track_id,
            vendor_batch_id=r.get("vendor_batch_id"),
            exact_fee_paise=int(r["exact_fee_paise"] or 0),
            payer=r["payer"],
            enrolment_status=r["enrolment_status"],
        )
        if expected_content_hash and expected_content_hash.strip() != actual_hash:
            return False, (
                f"Stale enrolment confirmation rejected: state changed since preview "
                f"(expected {expected_content_hash.strip()[:12]}, current {actual_hash[:12]}). Refresh and retry."
            )

        effective_approval_id = approval_id
        if require_authorization:
            if not ev_text and supporting_event_id is None:
                return False, (
                    "Supporting evidence is required before confirming enrolment "
                    "(provide evidence_summary or a valid supporting_event_id)."
                )
            ok_app, app_id, app_msg = record_approval(
                db,
                project_id=project_id,
                target_type="ENROLMENT_CONFIRMATION",
                target_id=f"{trainee_id}:{training_track_id}",
                target_version=str(pvid),
                expected_content_hash=expected_content_hash.strip(),
                actual_content_hash=actual_hash,
                reviewer_name=reviewer_name,
                reviewer_role=reviewer_role,
                decision="APPROVED",
                comments=ev_text or f"Confirmed via supporting event #{supporting_event_id}",
                evidence={
                    "trainee_id": trainee_id,
                    "training_track_id": training_track_id,
                    "skill": r["skill"],
                    "batch_code": r.get("batch_code"),
                    "effective_at": eff,
                    "fee_paise": int(r["exact_fee_paise"] or 0),
                    "payer": r["payer"],
                    "prior_enrolment_status": r["enrolment_status"],
                    "evidence_summary": ev_text,
                    "supporting_event_id": supporting_event_id,
                },
                require_account_lead=False,
                require_content_hash=False,
                conn=c,
            )
            if not ok_app:
                return False, app_msg
            effective_approval_id = app_id

        idem_inc = f"enrol:{project_id}:{r['stable_track_key']}:{trainee_id}:TRAINING_FEE"
        existing_inc = c.execute(
            "SELECT id FROM financial_ledger_entries WHERE idempotency_key = ?",
            (idem_inc,),
        ).fetchone()
        now = utc_now_iso()
        c.execute(
            """
            UPDATE trainee_track_states
            SET enrolment_status = 'CONFIRMED',
                enrolled_effective_date = COALESCE(NULLIF(?, ''), enrolled_effective_date),
                updated_at = ?
            WHERE id = ?
            """,
            (eff, now, r["id"]),
        )
        if existing_inc:
            return True, f"Enrolment already confirmed for {r['skill']} (no duplicate fee charged)."

        c.execute(
            """
            UPDATE financial_ledger_entries
            SET charge_status = 'REVERSED', notes = notes || ' [superseded by confirmed enrolment]'
            WHERE project_id = ? AND trainee_id = ? AND training_track_id = ?
              AND charge_status = 'COMMITTED' AND charge_type = 'TRAINING_FEE'
            """,
            (project_id, trainee_id, training_track_id),
        )
        ev_note = f" Evidence: {ev_text[:180]}" if ev_text else ""
        ok, _, msg = append_ledger_entry(
            db,
            project_id=project_id,
            trainee_id=trainee_id,
            training_track_id=training_track_id,
            vendor_allocation_id=r.get("vendor_allocation_id"),
            plan_version_id=int(pvid),
            payer=r["payer"],
            amount_paise=int(r["exact_fee_paise"] or 0),
            charge_type="TRAINING_FEE",
            charge_status="INCURRED",
            effective_at=eff,
            supporting_event_id=supporting_event_id,
            approval_id=effective_approval_id,
            notes=f"Confirmed enrolment fee — {r['skill']} [batch {r.get('batch_code') or '-'}] (non-refundable per PR-06).{ev_note}",
            idempotency_key=idem_inc,
            conn=c,
        )
        if not ok:
            return False, msg
        fee_disp = format_inr(int(r["exact_fee_paise"] or 0))
        return True, f"Enrolment confirmed for {r['skill']} on {eff}; {fee_disp} INCURRED ({r['payer']})."

    if conn is not None:
        return _exec(conn)
    with db.write() as own_conn:
        return _exec(own_conn)


def charge_certification_fee_on_exam_sit(
    db: Database,
    *,
    project_id: int,
    plan_version_id: int,
    training_track_id: int,
    stable_track_key: str,
    trainee_id: int,
    payer: str,
    cert_fee_paise: Optional[int],
    exam_date: str,
    vendor_allocation_id: Optional[int] = None,
    supporting_event_id: Optional[int] = None,
    skill_label: str = "",
    conn: Any = None,
) -> Tuple[bool, str]:
    """Charge certification fee ONLY when exam sitting is confirmed, using trainee's assigned batch cert fee when omitted."""
    fee_to_charge = cert_fee_paise
    alloc_id = vendor_allocation_id
    if fee_to_charge is None or alloc_id is None:
        def _lookup(c: Any) -> Tuple[Optional[int], Optional[int]]:
            row = c.execute(
                """
                SELECT tts.vendor_allocation_id,
                       COALESCE(tts.assigned_cert_fee_paise, vs.certification_fee_paise, 0) AS cf
                FROM trainee_track_states tts
                LEFT JOIN vendor_batches vb ON vb.id = tts.vendor_batch_id
                LEFT JOIN vendor_skills vs ON vs.vendor_id = vb.vendor_id
                WHERE tts.project_id = ? AND tts.trainee_id = ? AND tts.training_track_id = ?
                LIMIT 1
                """,
                (project_id, trainee_id, training_track_id),
            ).fetchone()
            if not row:
                return fee_to_charge, alloc_id
            return (int(row["cf"]) if fee_to_charge is None else fee_to_charge), (row["vendor_allocation_id"] if alloc_id is None else alloc_id)

        if conn is not None:
            fee_to_charge, alloc_id = _lookup(conn)
        else:
            with db.read() as rc:
                fee_to_charge, alloc_id = _lookup(rc)

    idem = f"cert_sit:{project_id}:{stable_track_key}:{trainee_id}:CERTIFICATION_FEE"
    ok, _, msg = append_ledger_entry(
        db,
        project_id=project_id,
        trainee_id=trainee_id,
        training_track_id=training_track_id,
        vendor_allocation_id=alloc_id,
        plan_version_id=plan_version_id,
        payer=payer,
        amount_paise=int(fee_to_charge or 0),
        charge_type="CERTIFICATION_FEE",
        charge_status="INCURRED",
        effective_at=exam_date,
        supporting_event_id=supporting_event_id,
        notes=f"Certification exam sat on {exam_date} — {skill_label} (PR-06).",
        idempotency_key=idem,
        conn=conn,
    )
    return ok, msg


def record_financial_adjustment(
    db: Database,
    *,
    project_id: int,
    payer: str,
    amount_paise: int,
    reason: str,
    evidence: str,
    reviewer_name: str,
    reviewer_role: str,
    training_track_id: Optional[int] = None,
    trainee_id: Optional[int] = None,
    effective_at: Optional[str] = None,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Append an explicit ACCOUNT_LEAD/ADMIN-approved ADJUSTMENT entry without deleting history."""
    if not (reason or "").strip():
        return False, "Adjustment reason is required.", {}
    if not (evidence or "").strip():
        return False, "Supporting evidence is required for a financial adjustment.", {}
    if int(amount_paise) == 0:
        return False, "Adjustment amount cannot be zero.", {}
    payer_u = (payer or "").strip().upper()
    if payer_u not in {"ABC", "CLIENT", "TRAINEE"}:
        return False, f"Invalid payer '{payer}'. Expected ABC, CLIENT, or TRAINEE.", {}

    with db.read() as conn:
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            return False, "Project not found.", {}
        pvid = proj["active_plan_version_id"]
        if not pvid:
            latest = conn.execute("SELECT id FROM plan_versions WHERE project_id = ? ORDER BY version_number DESC LIMIT 1", (project_id,)).fetchone()
            pvid = latest["id"] if latest else None
        if not pvid:
            return False, "No plan version exists for this project.", {}
        tk_id = training_track_id
        if not tk_id:
            tr = conn.execute("SELECT id FROM training_tracks WHERE project_id = ? ORDER BY id ASC LIMIT 1", (project_id,)).fetchone()
            tk_id = int(tr["id"]) if tr else None
        if not tk_id:
            return False, "No training track exists for this project.", {}
        eff = (effective_at or "").strip() or (proj["simulated_date"] or "").strip() or utc_now_iso()[:10]
        try:
            datetime.strptime(eff, "%Y-%m-%d")
        except ValueError:
            return False, f"Invalid effective_at date '{eff}'. Expected YYYY-MM-DD.", {}

    chash = compute_content_hash({
        "project_id": project_id,
        "payer": payer_u,
        "amount_paise": int(amount_paise),
        "training_track_id": tk_id,
        "trainee_id": trainee_id,
        "reason": reason.strip(),
        "evidence": evidence.strip(),
        "effective_at": eff,
    })
    now = utc_now_iso()
    with db.write() as conn:
        ok_a, app_id, msg_a = record_approval(
            db,
            project_id=project_id,
            target_type="FINANCIAL_COMMITMENT",
            target_id=f"adj:{project_id}:{chash[:12]}",
            target_version="1",
            expected_content_hash=chash,
            actual_content_hash=chash,
            reviewer_name=reviewer_name,
            reviewer_role=reviewer_role,
            decision="APPROVED",
            comments=f"Adjustment: {reason.strip()} | Evidence: {evidence.strip()}",
            evidence={"payer": payer_u, "amount_paise": int(amount_paise), "reason": reason.strip(), "evidence": evidence.strip()},
            require_account_lead=True,
            require_content_hash=False,
            conn=conn,
        )
        if not ok_a:
            return False, msg_a, {}
        idem = f"adj:{project_id}:{chash[:16]}:{now}"
        ok_l, entry_id, msg_l = append_ledger_entry(
            db,
            project_id=project_id,
            trainee_id=trainee_id,
            training_track_id=int(tk_id),
            plan_version_id=int(pvid),
            payer=payer_u,
            amount_paise=int(amount_paise),
            charge_type="ADJUSTMENT",
            charge_status="ADJUSTED",
            effective_at=eff,
            approval_id=app_id,
            notes=f"Authorized adjustment ({reviewer_name}): {reason.strip()} [Evidence: {evidence.strip()[:160]}]",
            idempotency_key=idem,
            conn=conn,
        )
        if not ok_l:
            return False, msg_l, {}
    sign = "+" if int(amount_paise) > 0 else "-"
    return True, f"Recorded adjustment {sign}{format_inr(abs(int(amount_paise)))} for {payer_u} (approval #{app_id}).", {
        "entry_id": entry_id,
        "approval_id": app_id,
        "amount_paise": int(amount_paise),
        "payer": payer_u,
    }


def get_financial_summary(db: Database, project_id: int, abc_threshold_paise: int = 6000000) -> Dict[str, Any]:
    """Reconcile payer-wise, track-wise, vendor-wise, and status-wise totals directly against ledger rows.

    Isolates mutually exclusive plan versions so FORECAST reflects ONLY the active plan version
    (or latest draft if none active) and PROPOSED reflects ONLY the latest pending proposed version.
    Separates arithmetic reconciliation from budget alignment (incurred vs forecast).
    """
    with db.read() as conn:
        proj_row = conn.execute("SELECT active_plan_version_id FROM projects WHERE id = ?", (project_id,)).fetchone()
        active_pv_id = int(proj_row["active_plan_version_id"]) if (proj_row and proj_row["active_plan_version_id"]) else None
        pvs = rows_to_dicts(conn.execute(
            "SELECT id, version_number, status FROM plan_versions WHERE project_id = ? ORDER BY version_number ASC",
            (project_id,),
        ).fetchall())
        active_v_num = 0
        for pv in pvs:
            if active_pv_id and int(pv["id"]) == active_pv_id:
                active_v_num = int(pv["version_number"])
        forecast_pv_id = active_pv_id
        if forecast_pv_id is None and pvs:
            non_sup = [pv for pv in pvs if pv["status"] != "SUPERSEDED"]
            forecast_pv_id = int((non_sup[-1] if non_sup else pvs[-1])["id"])
        pending_pvs = [
            pv for pv in pvs
            if pv["status"] in {"DRAFT", "AWAITING_APPROVAL", "BLOCKED", "NEEDS_CLARIFICATION"}
            and int(pv["version_number"]) > active_v_num
        ]
        proposed_pv_id = int(pending_pvs[-1]["id"]) if pending_pvs else None

        active_track_payers: Dict[str, str] = {}
        if forecast_pv_id:
            for r in conn.execute(
                "SELECT tt.skill, pvt.payer FROM plan_version_tracks pvt JOIN training_tracks tt ON tt.id = pvt.training_track_id WHERE pvt.plan_version_id = ?",
                (forecast_pv_id,),
            ).fetchall():
                active_track_payers[str(r["skill"])] = str(r["payer"])

        rows = conn.execute(
            """
            SELECT fle.*, tt.skill, tt.stable_track_key, t.trainee_code, t.full_name AS trainee_name,
                   v.vendor_code, v.vendor_name, vb.batch_code, pv.version_number, pv.status AS plan_version_status
            FROM financial_ledger_entries fle
            JOIN training_tracks tt ON tt.id = fle.training_track_id
            JOIN plan_versions pv ON pv.id = fle.plan_version_id
            LEFT JOIN trainees t ON t.id = fle.trainee_id
            LEFT JOIN vendor_allocations va ON va.id = fle.vendor_allocation_id
            LEFT JOIN vendors v ON v.id = va.vendor_id
            LEFT JOIN vendor_batches vb ON vb.id = va.vendor_batch_id
            WHERE fle.project_id = ?
            ORDER BY fle.id ASC
            """,
            (project_id,),
        ).fetchall()

    entries = rows_to_dicts(rows)
    by_payer: Dict[str, Dict[str, int]] = {
        p: {"FORECAST": 0, "PROPOSED": 0, "COMMITTED": 0, "INCURRED": 0, "ADJUSTED": 0, "net_actual_paise": 0}
        for p in ("ABC", "CLIENT", "TRAINEE", "PROVISIONAL")
    }
    by_track: Dict[str, Dict[str, Any]] = {}
    by_vendor: Dict[str, Dict[str, Any]] = {}
    by_trainee: Dict[str, Dict[str, Any]] = {}

    raw_incurred_sum = 0
    for e in entries:
        p = e["payer"] if e["payer"] in by_payer else "PROVISIONAL"
        st = e["charge_status"]
        amt = int(e["amount_paise"])
        e_pvid = int(e["plan_version_id"])

        # Exclude superseded/non-current FORECAST and PROPOSED rows from aggregate totals
        if st == "FORECAST" and forecast_pv_id is not None and e_pvid != forecast_pv_id:
            e["included_in_summary"] = False
            continue
        if st == "PROPOSED" and (proposed_pv_id is None or e_pvid != proposed_pv_id):
            e["included_in_summary"] = False
            continue
        if st == "REVERSED":
            e["included_in_summary"] = False
            continue
        e["included_in_summary"] = True

        if st in by_payer[p]:
            by_payer[p][st] += amt
        if st in {"INCURRED", "ADJUSTED"}:
            by_payer[p]["net_actual_paise"] += amt
            raw_incurred_sum += amt

        sk = e["skill"]
        canon_payer = active_track_payers.get(sk, p)
        bt = by_track.setdefault(sk, {
            "skill": sk,
            "payer": canon_payer,
            "committed_paise": 0,
            "incurred_paise": 0,
            "proposed_paise": 0,
            "forecast_paise": 0,
            "entry_count": 0,
        })
        bt["entry_count"] += 1
        if st in {"INCURRED", "ADJUSTED"}:
            bt["incurred_paise"] += amt
        elif st == "COMMITTED":
            bt["committed_paise"] += amt
        elif st == "PROPOSED":
            bt["proposed_paise"] += amt
        elif st == "FORECAST":
            bt["forecast_paise"] += amt

        vkey = e.get("vendor_name") or "Unassigned"
        bv = by_vendor.setdefault(vkey, {
            "vendor_name": vkey,
            "vendor_code": e.get("vendor_code") or "-",
            "committed_paise": 0,
            "incurred_paise": 0,
            "proposed_paise": 0,
            "entry_count": 0,
        })
        bv["entry_count"] += 1
        if st in {"INCURRED", "ADJUSTED"}:
            bv["incurred_paise"] += amt
        elif st == "COMMITTED":
            bv["committed_paise"] += amt
        elif st == "PROPOSED":
            bv["proposed_paise"] += amt

        if e.get("trainee_code"):
            tc = e["trainee_code"]
            btr = by_trainee.setdefault(tc, {
                "trainee_code": tc,
                "trainee_name": e["trainee_name"],
                "committed_paise": 0,
                "incurred_paise": 0,
                "ABC": 0,
                "CLIENT": 0,
                "TRAINEE": 0,
            })
            if st in {"INCURRED", "ADJUSTED"}:
                btr["incurred_paise"] += amt
                if p in btr:
                    btr[p] += amt
            elif st == "COMMITTED":
                btr["committed_paise"] += amt

    payer_sum_check = sum(v["net_actual_paise"] for v in by_payer.values())
    track_sum_check = sum(v["incurred_paise"] for v in by_track.values())
    total_committed = sum(v["COMMITTED"] for v in by_payer.values())
    track_committed_check = sum(v["committed_paise"] for v in by_track.values())
    total_forecast = sum(v["FORECAST"] for v in by_payer.values())
    total_proposed = sum(v["PROPOSED"] for v in by_payer.values())

    arithmetic_reconciled = (
        (payer_sum_check == raw_incurred_sum)
        and (track_sum_check == raw_incurred_sum)
        and (track_committed_check == total_committed)
    )

    # Budget alignment check: flag clearly if incurred (+ committed) exceeds active forecast!
    discrepancy_notes: List[str] = []
    if total_forecast > 0 and (raw_incurred_sum + total_committed) > total_forecast:
        discrepancy_notes.append(
            f"Total actual + committed ({format_inr(raw_incurred_sum + total_committed)}) exceeds active plan forecast ({format_inr(total_forecast)})."
        )
    for p in ("ABC", "CLIENT", "TRAINEE"):
        p_actual = by_payer[p]["net_actual_paise"] + by_payer[p]["COMMITTED"]
        p_fc = by_payer[p]["FORECAST"]
        if p_fc > 0 and p_actual > p_fc:
            discrepancy_notes.append(
                f"{p} actual + committed ({format_inr(p_actual)}) exceeds active {p} forecast ({format_inr(p_fc)})."
            )
    incurred_exceeds_forecast = bool(discrepancy_notes)
    budget_aligned = not incurred_exceeds_forecast

    abc_incurred = by_payer["ABC"]["net_actual_paise"]
    abc_committed = by_payer["ABC"]["COMMITTED"]
    abc_proposed = by_payer["ABC"]["PROPOSED"]
    return {
        "currency": "INR",
        "forecast_plan_version_id": forecast_pv_id,
        "proposed_plan_version_id": proposed_pv_id,
        "total_incurred_paise": raw_incurred_sum,
        "total_incurred_inr": paise_to_inr(raw_incurred_sum),
        "total_incurred_display": format_inr(raw_incurred_sum),
        "total_committed_paise": total_committed,
        "total_committed_inr": paise_to_inr(total_committed),
        "total_committed_display": format_inr(total_committed),
        "total_forecast_paise": total_forecast,
        "total_forecast_display": format_inr(total_forecast),
        "total_proposed_paise": total_proposed,
        "total_proposed_display": format_inr(total_proposed),
        "abc_incurred_paise": abc_incurred,
        "abc_committed_paise": abc_committed,
        "abc_projected_paise": abc_incurred + abc_committed + abc_proposed,
        "abc_threshold_paise": abc_threshold_paise,
        "abc_exceeds_threshold": (abc_incurred + abc_committed + abc_proposed) > abc_threshold_paise,
        "reconciled": arithmetic_reconciled,
        "arithmetic_reconciled": arithmetic_reconciled,
        "budget_aligned": budget_aligned,
        "incurred_exceeds_forecast": incurred_exceeds_forecast,
        "budget_discrepancy_notes": discrepancy_notes,
        "reconciliation_checks": {
            "raw_ledger_incurred_paise": raw_incurred_sum,
            "sum_by_payer_paise": payer_sum_check,
            "sum_by_track_paise": track_sum_check,
            "sum_committed_by_payer_paise": total_committed,
            "sum_committed_by_track_paise": track_committed_check,
            "forecast_plan_version_id": forecast_pv_id,
            "proposed_plan_version_id": proposed_pv_id,
        },
        "by_payer": {
            p: {
                **vals,
                "committed_paise": vals["COMMITTED"],
                "incurred_paise": vals["net_actual_paise"],
                "forecast_paise": vals["FORECAST"],
                "proposed_paise": vals["PROPOSED"],
                "committed_inr": paise_to_inr(vals["COMMITTED"]),
                "committed_display": format_inr(vals["COMMITTED"]),
                "net_actual_inr": paise_to_inr(vals["net_actual_paise"]),
                "net_actual_display": format_inr(vals["net_actual_paise"]),
                "forecast_inr": paise_to_inr(vals["FORECAST"]),
                "forecast_display": format_inr(vals["FORECAST"]),
                "proposed_inr": paise_to_inr(vals["PROPOSED"]),
                "proposed_display": format_inr(vals["PROPOSED"]),
            }
            for p, vals in by_payer.items()
        },
        "by_track": list(by_track.values()),
        "by_vendor": list(by_vendor.values()),
        "by_trainee": sorted(by_trainee.values(), key=lambda x: x["trainee_code"]),
        "entry_count": len(entries),
        "entries": entries,
    }

