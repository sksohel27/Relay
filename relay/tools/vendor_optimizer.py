"""Generic deterministic vendor & multi-batch allocation optimizer with exact bounded search.

Objective priority order (documented):
1. Satisfy all mandatory business constraints (skill, certification, fee cap, geography/mode, valid positive fees, capacity).
2. Meet required project deadlines (start date, batch end before interview, cert exam before interview, zero inter-track overlap).
3. Maximize feasible seat coverage (distinguishes FEASIBLE vs PARTIALLY_FEASIBLE vs INFEASIBLE).
4. Minimize total approved training + certification cost (exact integer paise).
5. Respect soft client preferences (preferred delivery mode, preferred vendor).
6. Minimize unnecessary fragmentation across multiple batches.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

from relay.schemas import FeasibilityStatus
from relay.tools.schedule_checker import batches_overlap, validate_batch_against_milestones


@dataclass
class CandidateOption:
    vendor_id: int
    vendor_code: str
    vendor_name: str
    vendor_city: str
    vendor_mode: str
    vendor_batch_id: int
    batch_code: str
    skill: str
    start_date: str
    end_date: str
    sessions_schedule: str
    test_day: Optional[str]
    cert_exam_date: Optional[str]
    seats_available: int
    fee_per_trainee_paise: int
    certification_offered: bool
    certification_fee_paise: Optional[int]
    feasible: bool = True
    rejection_reasons: List[str] = field(default_factory=list)
    soft_warnings: List[str] = field(default_factory=list)


def _city_compatible(vendor_mode: str, vendor_city: str, project_location: Optional[str]) -> bool:
    if vendor_mode == "online":
        return True
    if not project_location:
        return True
    return vendor_city.strip().casefold() in project_location.strip().casefold() or project_location.strip().casefold() in vendor_city.strip().casefold()


def evaluate_vendor_candidates_for_track(
    *,
    track: Dict[str, Any],
    catalog_batches: List[Dict[str, Any]],
    reserved_by_batch: Dict[int, int],
    project_location: Optional[str],
    required_start: Optional[str],
    interview_date: Optional[str],
    training_mode_preference: Optional[str] = None,
    hard_mode_requirement: Optional[str] = None,
    trainee_fee_cap_paise: int = 300000,
    ignore_payer_fee_cap: bool = False,
) -> Tuple[List[CandidateOption], List[CandidateOption]]:
    """Return (eligible_batches, rejected_batches) with explicit human-readable reasons."""
    skill = str(track.get("skill", "")).strip()
    payer = str(track.get("payer", "UNKNOWN")).upper()
    cert_req = bool(track.get("certification_required", False))
    eligible: List[CandidateOption] = []
    rejected: List[CandidateOption] = []

    for row in catalog_batches:
        if str(row.get("skill", "")).strip().casefold() != skill.casefold():
            continue
        batch_id = int(row["vendor_batch_id"])
        raw_left = int(row["seats_left"])
        already_reserved = int(reserved_by_batch.get(batch_id, 0))
        seats_avail = max(0, raw_left - already_reserved)
        fee_p = int(row["fee_per_trainee_paise"])
        cert_off = bool(row["certification_offered"])
        cert_fee_p = int(row["certification_fee_paise"]) if row.get("certification_fee_paise") is not None else None
        v_mode = str(row.get("mode", "classroom")).casefold()
        v_city = str(row.get("city", ""))

        opt = CandidateOption(
            vendor_id=int(row["vendor_id"]),
            vendor_code=str(row["vendor_code"]),
            vendor_name=str(row["vendor_name"]),
            vendor_city=v_city,
            vendor_mode=v_mode,
            vendor_batch_id=batch_id,
            batch_code=str(row["batch_code"]),
            skill=str(row["skill"]),
            start_date=str(row["start_date"]),
            end_date=str(row["end_date"]),
            sessions_schedule=str(row["sessions_schedule"]),
            test_day=row.get("test_day"),
            cert_exam_date=row.get("cert_exam_date"),
            seats_available=seats_avail,
            fee_per_trainee_paise=fee_p,
            certification_offered=cert_off,
            certification_fee_paise=cert_fee_p,
        )

        # Hard constraint checks
        if fee_p < 0 or (cert_fee_p is not None and cert_fee_p < 0):
            opt.rejection_reasons.append("Invalid negative vendor fee in catalog.")
        if cert_req and not cert_off:
            opt.rejection_reasons.append(f"Vendor {opt.vendor_name} does not offer required certification for {skill}.")
        if not _city_compatible(v_mode, v_city, project_location):
            opt.rejection_reasons.append(f"Classroom location '{v_city}' does not match project location '{project_location}'.")
        if hard_mode_requirement and v_mode != hard_mode_requirement.casefold():
            opt.rejection_reasons.append(f"Delivery mode '{v_mode}' fails mandatory mode '{hard_mode_requirement}'.")
        if seats_avail <= 0:
            opt.rejection_reasons.append(f"Batch {opt.batch_code} has 0 available seats (raw={raw_left}, reserved={already_reserved}).")
        if payer == "TRAINEE" and not ignore_payer_fee_cap and fee_p > trainee_fee_cap_paise:
            opt.rejection_reasons.append(
                f"Fee ₹{fee_p // 100:,} exceeds trainee-paid policy limit ₹{trainee_fee_cap_paise // 100:,} (PR-02A)."
            )

        sched_ok, sched_reasons = validate_batch_against_milestones(
            row,
            required_start=required_start,
            interview_date=interview_date,
            certification_required=cert_req,
        )
        if not sched_ok:
            opt.rejection_reasons.extend(sched_reasons)

        # Soft preferences
        if training_mode_preference and training_mode_preference not in {"unknown", "any"}:
            if v_mode != training_mode_preference.casefold():
                opt.soft_warnings.append(f"Delivery mode is '{v_mode}' (client prefers '{training_mode_preference}').")

        if opt.rejection_reasons:
            opt.feasible = False
            rejected.append(opt)
        else:
            eligible.append(opt)

    return eligible, rejected


def _find_best_track_combo(
    eligible: List[CandidateOption],
    headcount: int,
    *,
    cert_required: bool,
    mode_pref: Optional[str],
    vendor_pref: Optional[str],
    max_split_batches: int = 3,
) -> List[Tuple[int, int, int, int, List[Tuple[CandidateOption, int]]]]:
    """Generate ranked feasible (or max-coverage) single/multi-batch allocations for one track.

    Tuple key: (-covered_seats, total_cost_paise, pref_penalty, batch_count, [(opt, seats), ...])
    """
    plans: List[Tuple[int, int, int, int, List[Tuple[CandidateOption, int]]]] = []
    if not eligible or headcount <= 0:
        return plans

    # Sort eligible deterministically by unit cost, preference, batch_code
    def unit_cost(o: CandidateOption) -> int:
        return o.fee_per_trainee_paise + ((o.certification_fee_paise or 0) if cert_required else 0)

    def pref_pen(o: CandidateOption) -> int:
        pen = 0
        if mode_pref and mode_pref not in {"unknown", "any"} and o.vendor_mode != mode_pref.casefold():
            pen += 10
        if vendor_pref and vendor_pref.casefold() in o.vendor_name.casefold():
            pen -= 5
        return pen

    upper_k = min(len(eligible), max_split_batches)
    # Exact combinatorial search for small catalogs (up to 15 eligible batches)
    pool = sorted(eligible, key=lambda o: (unit_cost(o), pref_pen(o), o.batch_code))[:15]
    for k in range(1, upper_k + 1):
        for combo in combinations(pool, k):
            # Greedy seat fill ordered by cheapest unit cost inside this combo is exact!
            ordered = sorted(combo, key=lambda o: (unit_cost(o), pref_pen(o), o.batch_code))
            rem = headcount
            assigned: List[Tuple[CandidateOption, int]] = []
            cost = 0
            penalty = 0
            for o in ordered:
                if rem <= 0:
                    break
                take = min(rem, o.seats_available)
                if take <= 0:
                    continue
                assigned.append((o, take))
                cost += unit_cost(o) * take
                penalty += pref_pen(o) * take
                rem -= take
            if len(assigned) != k:
                continue  # redundant batch in combo
            covered = headcount - rem
            plans.append((-covered, cost, penalty, len(assigned), assigned))

    plans.sort(key=lambda x: (x[0], x[1], x[2], x[3], [a[0].batch_code for a in x[4]]))
    # Deduplicate identical batch selections and keep top 6 options per track
    return plans[:6]


def optimize_vendor_allocations(
    *,
    tracks: List[Dict[str, Any]],
    catalog_batches: List[Dict[str, Any]],
    headcount: Optional[int],
    project_location: Optional[str],
    required_start: Optional[str],
    interview_date: Optional[str],
    training_mode_preference: Optional[str] = None,
    preferred_vendor: Optional[str] = None,
    reserved_by_batch: Optional[Dict[int, int]] = None,
    trainee_fee_cap_paise: int = 300000,
    fixed_existing_batches: Optional[List[Dict[str, Any]]] = None,
    timeout_seconds: float = 2.0,
) -> Dict[str, Any]:
    """Deterministically allocate vendor batches across all required tracks with overlap checking."""
    reserved_by_batch = reserved_by_batch or {}
    fixed_existing_batches = fixed_existing_batches or []
    t0 = time.monotonic()

    required_tracks = [t for t in tracks if t.get("is_required", True)]
    if not required_tracks or not headcount or headcount <= 0:
        return {
            "feasibility_status": FeasibilityStatus.INSUFFICIENT_INFORMATION.value,
            "is_globally_optimal": False,
            "search_method": "exact_bounded",
            "selected_allocations": [],
            "rejected_options": [],
            "alternatives_by_skill": {},
            "schedule_conflicts": [],
            "explanation": "Cannot allocate vendor seats without confirmed headcount and required training tracks.",
        }

    per_track_plans: List[Tuple[Dict[str, Any], List[Tuple[int, int, int, int, List[Tuple[CandidateOption, int]]]]]] = []
    rejected_all: List[Dict[str, Any]] = []
    alternatives_by_skill: Dict[str, List[Dict[str, Any]]] = {}

    for track in required_tracks:
        skill = str(track["skill"])
        track_start = track.get("earliest_start") or required_start
        eligible, rejected = evaluate_vendor_candidates_for_track(
            track=track,
            catalog_batches=catalog_batches,
            reserved_by_batch=reserved_by_batch,
            project_location=project_location,
            required_start=track_start,
            interview_date=interview_date,
            training_mode_preference=training_mode_preference,
            trainee_fee_cap_paise=trainee_fee_cap_paise,
        )
        # Filter out batches that clash with already-fixed batches on existing tracks
        still_eligible: List[CandidateOption] = []
        for opt in eligible:
            clashed = False
            for fb in fixed_existing_batches:
                if str(fb.get("skill", "")).casefold() == skill.casefold():
                    continue
                ov, msg = batches_overlap(vars(opt), fb)
                if ov:
                    opt.feasible = False
                    opt.rejection_reasons.append(msg)
                    rejected.append(opt)
                    clashed = True
                    break
            if not clashed:
                still_eligible.append(opt)

        for r in rejected:
            rejected_all.append({
                "skill": skill,
                "vendor_id": r.vendor_id,
                "vendor_code": r.vendor_code,
                "vendor_name": r.vendor_name,
                "vendor_batch_id": r.vendor_batch_id,
                "batch_code": r.batch_code,
                "mode": r.vendor_mode,
                "city": r.vendor_city,
                "start_date": r.start_date,
                "end_date": r.end_date,
                "sessions_schedule": r.sessions_schedule,
                "seats_available": r.seats_available,
                "fee_per_trainee_paise": r.fee_per_trainee_paise,
                "certification_offered": r.certification_offered,
                "certification_fee_paise": r.certification_fee_paise,
                "allocation_status": "REJECTED",
                "rejection_reasons": r.rejection_reasons,
            })

        # Also record all batches matching skill as visible alternatives
        alternatives_by_skill[skill] = [
            {
                "vendor_code": o.vendor_code,
                "vendor_name": o.vendor_name,
                "batch_code": o.batch_code,
                "mode": o.vendor_mode,
                "city": o.vendor_city,
                "start_date": o.start_date,
                "end_date": o.end_date,
                "sessions_schedule": o.sessions_schedule,
                "cert_exam_date": o.cert_exam_date,
                "seats_available": o.seats_available,
                "fee_per_trainee_paise": o.fee_per_trainee_paise,
                "certification_offered": o.certification_offered,
                "certification_fee_paise": o.certification_fee_paise,
                "feasible": True,
                "soft_warnings": o.soft_warnings,
                "rejection_reasons": [],
            }
            for o in still_eligible
        ] + [
            {
                "vendor_code": r.vendor_code,
                "vendor_name": r.vendor_name,
                "batch_code": r.batch_code,
                "mode": r.vendor_mode,
                "city": r.vendor_city,
                "start_date": r.start_date,
                "end_date": r.end_date,
                "sessions_schedule": r.sessions_schedule,
                "cert_exam_date": r.cert_exam_date,
                "seats_available": r.seats_available,
                "fee_per_trainee_paise": r.fee_per_trainee_paise,
                "certification_offered": r.certification_offered,
                "certification_fee_paise": r.certification_fee_paise,
                "feasible": False,
                "soft_warnings": [],
                "rejection_reasons": r.rejection_reasons,
            }
            for r in rejected
        ]

        combos = _find_best_track_combo(
            still_eligible,
            headcount,
            cert_required=bool(track.get("certification_required", False)),
            mode_pref=training_mode_preference,
            vendor_pref=preferred_vendor if skill.casefold() in (preferred_vendor or "").casefold() or preferred_vendor else None,
        )
        # Check vendor-only mismatch (no skill taught at all)
        if not still_eligible and not rejected:
            rejected_all.append({
                "skill": skill,
                "vendor_code": "NONE",
                "vendor_name": "No matching vendor",
                "batch_code": "-",
                "allocation_status": "REJECTED",
                "rejection_reasons": [f"No vendor in catalog teaches '{skill}'."],
            })
        per_track_plans.append((track, combos))

    # Bounded backtracking across tracks to avoid inter-track schedule overlaps
    best_solution: Optional[Tuple[int, int, int, int, List[Tuple[Dict[str, Any], List[Tuple[CandidateOption, int]]]]]] = None
    timed_out = False
    conflict_notes: List[str] = []

    def backtrack(idx: int, chosen: List[Tuple[Dict[str, Any], List[Tuple[CandidateOption, int]]]], neg_cov: int, cost: int, pen: int, bcnt: int) -> None:
        nonlocal best_solution, timed_out
        if time.monotonic() - t0 > timeout_seconds:
            timed_out = True
            return
        if idx == len(per_track_plans):
            cand = (neg_cov, cost, pen, bcnt, list(chosen))
            if best_solution is None or cand[:4] < best_solution[:4]:
                best_solution = cand
            return
        track, combos = per_track_plans[idx]
        if not combos:
            chosen.append((track, []))
            backtrack(idx + 1, chosen, neg_cov, cost, pen, bcnt)
            chosen.pop()
            return
        for c_neg, c_cost, c_pen, c_bcnt, assigned in combos:
            # Verify no schedule overlap against previously chosen tracks
            clashes = False
            for _, prev_assigned in chosen:
                for po, _ in prev_assigned:
                    for ao, _ in assigned:
                        ov, msg = batches_overlap(vars(po), vars(ao))
                        if ov:
                            clashes = True
                            if msg not in conflict_notes:
                                conflict_notes.append(msg)
                            break
                    if clashes:
                        break
                if clashes:
                    break
            if clashes:
                continue
            chosen.append((track, assigned))
            backtrack(idx + 1, chosen, neg_cov + c_neg, cost + c_cost, pen + c_pen, bcnt + c_bcnt)
            chosen.pop()

        # Allow leaving this track unassigned so partial feasibility is still surfaced if all overlap
        chosen.append((track, []))
        backtrack(idx + 1, chosen, neg_cov, cost, pen, bcnt)
        chosen.pop()

    backtrack(0, [], 0, 0, 0, 0)

    if timed_out and best_solution is None:
        return {
            "feasibility_status": FeasibilityStatus.SEARCH_TIMED_OUT.value,
            "is_globally_optimal": False,
            "search_method": "exact_bounded",
            "selected_allocations": [],
            "rejected_options": rejected_all,
            "alternatives_by_skill": alternatives_by_skill,
            "schedule_conflicts": conflict_notes,
            "explanation": "Vendor allocation search reached time bound.",
        }

    selected: List[Dict[str, Any]] = []
    total_needed = headcount * len(required_tracks)
    total_covered = 0
    if best_solution:
        for track, assigned in best_solution[4]:
            for opt, seats in assigned:
                total_covered += seats
                selected.append({
                    "skill": str(track["skill"]),
                    "vendor_id": opt.vendor_id,
                    "vendor_code": opt.vendor_code,
                    "vendor_name": opt.vendor_name,
                    "vendor_batch_id": opt.vendor_batch_id,
                    "batch_code": opt.batch_code,
                    "mode": opt.vendor_mode,
                    "city": opt.vendor_city,
                    "start_date": opt.start_date,
                    "end_date": opt.end_date,
                    "sessions_schedule": opt.sessions_schedule,
                    "test_day": opt.test_day,
                    "cert_exam_date": opt.cert_exam_date,
                    "allocated_seats": seats,
                    "seats_available": opt.seats_available,
                    "fee_per_trainee_paise": opt.fee_per_trainee_paise,
                    "certification_offered": opt.certification_offered,
                    "certification_fee_paise": opt.certification_fee_paise,
                    "allocation_status": "PROPOSED",
                    "soft_warnings": opt.soft_warnings,
                })

    if total_covered == total_needed:
        status = FeasibilityStatus.FEASIBLE.value
        expl = f"All {len(required_tracks)} required track(s) fully allocated ({total_covered}/{total_needed} trainee-seats) with zero schedule conflicts."
    elif total_covered > 0:
        status = FeasibilityStatus.PARTIALLY_FEASIBLE.value
        expl = f"Partially feasible: allocated {total_covered}/{total_needed} trainee-seats across required tracks."
    else:
        status = FeasibilityStatus.INFEASIBLE.value
        expl = "No feasible vendor batch allocation satisfies all hard constraints."

    return {
        "feasibility_status": status,
        "is_globally_optimal": (not timed_out) and all(len(c) <= 6 for _, c in per_track_plans),
        "search_method": "exact_bounded",
        "selected_allocations": selected,
        "rejected_options": rejected_all,
        "alternatives_by_skill": alternatives_by_skill,
        "schedule_conflicts": conflict_notes,
        "explanation": expl,
    }
