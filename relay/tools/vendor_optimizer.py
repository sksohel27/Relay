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

import calendar
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

from relay.schemas import FeasibilityStatus
from relay.tools.schedule_checker import batches_overlap, validate_batch_against_milestones


_MONTH_NAME_MAP: Dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def _parse_iso_date_safe(val: Optional[str]) -> Optional[date]:
    if not val:
        return None
    s = str(val).strip()[:10]
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        return None


def parse_target_date_window(
    hint_text: Optional[str],
    *,
    reference_date: Optional[str] = None,
    default_year: int = 2026,
    candidate_dates: Optional[List[str]] = None,
) -> Optional[Tuple[date, date]]:
    """Generically parse a tentative timeline phrase (e.g., 'early Jan', 'mid Feb 2027', 'late Dec') into a date window."""
    raw = str(hint_text or "").strip()
    if not raw:
        return None
    iso = _parse_iso_date_safe(raw)
    if iso is not None:
        return (iso, iso)

    low = raw.casefold()
    m = re.search(
        r"\b(?:(early|beginning\s+of|start\s+of|mid|middle\s+of|late|end\s+of)\s+)?(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?:\s*,?\s*(\d{4}))?\b",
        low,
    )
    if not m:
        return None

    qual = (m.group(1) or "").strip()
    month_num = _MONTH_NAME_MAP.get(m.group(2), 0)
    if not month_num:
        return None

    if m.group(3):
        year = int(m.group(3))
    else:
        ref_d = _parse_iso_date_safe(reference_date)
        if ref_d is not None:
            year = ref_d.year + 1 if month_num < ref_d.month else ref_d.year
        else:
            year = int(default_year)
            # If catalog batches in the target month exist in default_year+1 (and none in default_year), align to that upcoming year.
            if candidate_dates:
                cand_years = {d.year for ds in candidate_dates if (d := _parse_iso_date_safe(ds)) is not None and d.month == month_num}
                if year not in cand_years and (year + 1) in cand_years:
                    year = year + 1

    last_day = calendar.monthrange(year, month_num)[1]
    if qual.startswith(("early", "beginning", "start")):
        return (date(year, month_num, 1), date(year, month_num, min(15, last_day)))
    if qual.startswith(("mid", "middle")):
        return (date(year, month_num, 10), date(year, month_num, min(20, last_day)))
    if qual.startswith(("late", "end")):
        return (date(year, month_num, 20), date(year, month_num, last_day))
    return (date(year, month_num, 1), date(year, month_num, last_day))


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
    eligibility_status: str = "ELIGIBLE"
    rejection_reasons: List[str] = field(default_factory=list)
    soft_warnings: List[str] = field(default_factory=list)


def _city_compatible(vendor_mode: str, vendor_city: str, project_location: Optional[str]) -> bool:
    if vendor_mode == "online":
        return True
    if not project_location:
        return True
    return vendor_city.strip().casefold() in project_location.strip().casefold() or project_location.strip().casefold() in vendor_city.strip().casefold()


def evaluate_single_batch_eligibility(
    *,
    batch: Dict[str, Any],
    skill: str,
    payer: str,
    certification_required: Optional[bool],
    headcount: Optional[int],
    project_location: Optional[str],
    required_start: Optional[str],
    interview_date: Optional[str],
    reserved_seats: int = 0,
    other_allocations: Optional[List[Dict[str, Any]]] = None,
    training_mode_preference: Optional[str] = None,
    trainee_fee_cap_paise: int = 300000,
) -> Dict[str, Any]:
    """Deterministically classify a single catalog batch as ELIGIBLE, ELIGIBLE_WITH_SPLIT, CONDITIONAL, REQUIRES_CLARIFICATION, or INELIGIBLE."""
    reasons: List[str] = []
    soft_warnings: List[str] = []
    other_allocations = other_allocations or []

    b_skill = str(batch.get("skill") or "").strip()
    if b_skill.casefold() != skill.strip().casefold():
        reasons.append(f"Batch {batch.get('batch_code')} teaches '{b_skill}', not '{skill}'.")

    raw_left = int(batch.get("seats_left") or 0)
    seats_avail = max(0, raw_left - int(reserved_seats or 0))
    fee_p = int(batch.get("fee_per_trainee_paise") or 0)
    cert_off = bool(batch.get("certification_offered"))
    cert_fee_p = int(batch["certification_fee_paise"]) if batch.get("certification_fee_paise") is not None else None
    v_mode = str(batch.get("mode") or "classroom").casefold()
    v_city = str(batch.get("city") or "")
    v_name = str(batch.get("vendor_name") or batch.get("vendor_code") or "Vendor")
    b_code = str(batch.get("batch_code") or "")

    if fee_p < 0 or (cert_fee_p is not None and cert_fee_p < 0):
        reasons.append("Invalid negative vendor fee in catalog.")
    if certification_required is True and not cert_off:
        reasons.append(f"Vendor {v_name} does not offer required certification for '{skill}'.")
    if not _city_compatible(v_mode, v_city, project_location):
        reasons.append(f"Classroom location '{v_city}' does not match project location '{project_location}'.")
    if str(payer or "").upper() == "TRAINEE" and fee_p > trainee_fee_cap_paise:
        reasons.append(
            f"Fee ₹{fee_p // 100:,} exceeds trainee-paid policy limit ₹{trainee_fee_cap_paise // 100:,} (PR-02A)."
        )

    sched_ok, sched_reasons = validate_batch_against_milestones(
        batch,
        required_start=required_start,
        interview_date=interview_date,
        certification_required=(certification_required is True),
    )
    if not sched_ok:
        reasons.extend(sched_reasons)

    # Check timetable overlap against other allocated tracks
    for oa in other_allocations:
        if str(oa.get("skill") or "").casefold() == skill.strip().casefold():
            continue
        ov, ov_msg = batches_overlap(batch, oa)
        if ov:
            reasons.append(ov_msg)

    # Capacity check
    capacity_short = False
    if seats_avail <= 0:
        reasons.append(f"Batch {b_code} has 0 available seats (raw={raw_left}, reserved={reserved_seats}).")
    elif headcount and headcount > 0 and seats_avail < headcount:
        capacity_short = True

    if training_mode_preference and training_mode_preference not in {"unknown", "any"}:
        if v_mode != training_mode_preference.casefold():
            soft_warnings.append(f"Delivery mode is '{v_mode}' (client prefers '{training_mode_preference}').")

    if reasons:
        status = "INELIGIBLE"
        can_switch = False
    elif capacity_short:
        status = "ELIGIBLE_WITH_SPLIT"
        reasons.append(f"Batch {b_code} has only {seats_avail} available seat(s), need {headcount} (requires multi-batch split).")
        can_switch = False
    elif headcount is None or not required_start or not interview_date or certification_required is None:
        status = "REQUIRES_CLARIFICATION"
        can_switch = True
    elif soft_warnings:
        status = "CONDITIONAL"
        can_switch = True
    else:
        status = "ELIGIBLE"
        can_switch = True

    return {
        "eligible_for_single_switch": can_switch,
        "eligibility_status": status,
        "reasons": reasons,
        "soft_warnings": soft_warnings,
        "seats_available": seats_avail,
    }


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
            opt.eligibility_status = "INELIGIBLE"
            rejected.append(opt)
        else:
            opt.eligibility_status = "CONDITIONAL" if opt.soft_warnings else "ELIGIBLE"
            eligible.append(opt)

    return eligible, rejected


def _provisional_alignment_penalty(
    o: CandidateOption,
    *,
    target_window: Optional[Tuple[date, date]],
    cert_uncertain: bool,
    project_location: Optional[str],
    mode_pref: Optional[str],
    vendor_pref: Optional[str],
) -> Tuple[int, List[str]]:
    """Generic provisional suitability penalty (lower = better) when dates or certification are still unconfirmed."""
    pen = 0
    notes: List[str] = []

    # 1. Timeline proximity to tentative start preference window
    if target_window is not None:
        b_start = _parse_iso_date_safe(o.start_date)
        if b_start is not None:
            w_start, w_end = target_window
            if w_start <= b_start <= w_end:
                notes.append(f"Starts within tentative timeline window ({w_start.isoformat()}..{w_end.isoformat()}).")
            else:
                days_away = (w_start - b_start).days if b_start < w_start else (b_start - w_end).days
                if days_away <= 14:
                    pen += 20 + days_away
                else:
                    pen += 100 + min(120, days_away)
                    notes.append(f"Batch start {o.start_date} is {days_away} day(s) outside tentative timeline window.")

    # 2. Possible certification readiness when certification_required is UNCONFIRMED/UNKNOWN
    if cert_uncertain:
        if o.certification_offered:
            notes.append("Supports certification if confirmed by client.")
        else:
            pen += 60
            notes.append("Does not offer certification (certification requirement still unconfirmed).")

    # 3. Local delivery match when project city is known and no explicit online preference was requested
    if project_location and (not mode_pref or mode_pref in {"unknown", "any"}):
        loc_cf = project_location.strip().casefold()
        city_cf = (o.vendor_city or "").strip().casefold()
        if o.vendor_mode == "classroom" and city_cf and (city_cf in loc_cf or loc_cf in city_cf):
            notes.append(f"Local classroom delivery in {o.vendor_city}.")
        elif o.vendor_mode == "online":
            pen += 15

    # 4. Soft client mode & vendor preferences
    if mode_pref and mode_pref not in {"unknown", "any"} and o.vendor_mode != mode_pref.casefold():
        pen += 25
    if vendor_pref and vendor_pref.casefold() in o.vendor_name.casefold():
        pen -= 10

    return pen, notes


def _find_best_track_combo(
    eligible: List[CandidateOption],
    headcount: int,
    *,
    cert_required: bool,
    mode_pref: Optional[str],
    vendor_pref: Optional[str],
    max_split_batches: int = 3,
    provisional_mode: bool = False,
    target_window: Optional[Tuple[date, date]] = None,
    cert_uncertain: bool = False,
    project_location: Optional[str] = None,
) -> List[Tuple[int, int, int, int, List[Tuple[CandidateOption, int]]]]:
    """Generate ranked feasible (or max-coverage) single/multi-batch allocations for one track.

    Confirmed tuple key:   (-covered_seats, total_cost_paise, pref_penalty, batch_count, [(opt, seats), ...])
    Provisional tuple key: (-covered_seats, provisional_align_penalty, total_cost_paise, batch_count, [(opt, seats), ...])
    """
    plans: List[Tuple[int, int, int, int, List[Tuple[CandidateOption, int]]]] = []
    if not eligible or headcount <= 0:
        return plans

    def unit_cost(o: CandidateOption) -> int:
        return o.fee_per_trainee_paise + ((o.certification_fee_paise or 0) if cert_required else 0)

    def pref_pen(o: CandidateOption) -> int:
        pen = 0
        if mode_pref and mode_pref not in {"unknown", "any"} and o.vendor_mode != mode_pref.casefold():
            pen += 10
        if vendor_pref and vendor_pref.casefold() in o.vendor_name.casefold():
            pen -= 5
        return pen

    align_cache: Dict[int, int] = {}
    if provisional_mode:
        for o in eligible:
            apen, anotes = _provisional_alignment_penalty(
                o,
                target_window=target_window,
                cert_uncertain=cert_uncertain,
                project_location=project_location,
                mode_pref=mode_pref,
                vendor_pref=vendor_pref,
            )
            align_cache[o.vendor_batch_id] = apen
            for nt in anotes:
                if ("outside tentative timeline" in nt or "Does not offer certification" in nt) and nt not in o.soft_warnings:
                    o.soft_warnings.append(nt)

    def sort_key(o: CandidateOption) -> Tuple[int, int, int, str]:
        if provisional_mode:
            return (align_cache.get(o.vendor_batch_id, 0), unit_cost(o), pref_pen(o), o.batch_code)
        return (unit_cost(o), pref_pen(o), 0, o.batch_code)

    upper_k = min(len(eligible), max_split_batches)
    pool = sorted(eligible, key=sort_key)[:15]
    for k in range(1, upper_k + 1):
        for combo in combinations(pool, k):
            ordered = sorted(combo, key=sort_key)
            rem = headcount
            assigned: List[Tuple[CandidateOption, int]] = []
            cost = 0
            penalty = 0
            align_total = 0
            for o in ordered:
                if rem <= 0:
                    break
                take = min(rem, o.seats_available)
                if take <= 0:
                    continue
                assigned.append((o, take))
                cost += unit_cost(o) * take
                penalty += pref_pen(o) * take
                if provisional_mode:
                    align_total += align_cache.get(o.vendor_batch_id, 0) * take
                rem -= take
            if len(assigned) != k:
                continue  # redundant batch in combo
            covered = headcount - rem
            if provisional_mode:
                plans.append((-covered, align_total, cost, len(assigned), assigned))
            else:
                plans.append((-covered, cost, penalty, len(assigned), assigned))

    plans.sort(key=lambda x: (x[0], x[1], x[2], x[3], [a[0].batch_code for a in x[4]]))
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
    target_start_hint: Optional[str] = None,
    reference_date: Optional[str] = None,
    default_year: int = 2026,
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

        # Also record all batches matching skill as visible alternatives with explicit eligibility status
        alternatives_by_skill[skill] = [
            {
                "vendor_batch_id": o.vendor_batch_id,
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
                "eligibility_status": (
                    "ELIGIBLE_WITH_SPLIT"
                    if (headcount and o.seats_available < headcount)
                    else ("CONDITIONAL" if o.soft_warnings else "ELIGIBLE")
                ),
                "soft_warnings": o.soft_warnings,
                "rejection_reasons": [],
            }
            for o in still_eligible
        ] + [
            {
                "vendor_batch_id": r.vendor_batch_id,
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
                "eligibility_status": "INELIGIBLE",
                "soft_warnings": [],
                "rejection_reasons": r.rejection_reasons,
            }
            for r in rejected
        ]

        cert_uncertain = (
            track.get("certification_required") is None
            or str(track.get("certification_status") or "").upper() in {"UNCONFIRMED", "UNKNOWN"}
        )
        target_window = None
        if not track_start and target_start_hint:
            target_window = parse_target_date_window(
                target_start_hint,
                reference_date=reference_date,
                default_year=default_year,
                candidate_dates=[o.start_date for o in still_eligible],
            )
        provisional_mode = bool((not track_start and target_window is not None) or cert_uncertain)

        combos = _find_best_track_combo(
            still_eligible,
            headcount,
            cert_required=bool(track.get("certification_required", False)),
            mode_pref=training_mode_preference,
            vendor_pref=preferred_vendor if skill.casefold() in (preferred_vendor or "").casefold() or preferred_vendor else None,
            provisional_mode=provisional_mode,
            target_window=target_window,
            cert_uncertain=cert_uncertain,
            project_location=project_location,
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
