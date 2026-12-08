"""Versioned deterministic business rule engine implementing ABC Corp payer rules and handbook."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, List, Optional

from relay.schemas import RuleOutcome, RuleResult


def _parse_iso(d: Optional[str]) -> Optional[date]:
    if not d:
        return None
    try:
        return date.fromisoformat(d[:10])
    except ValueError:
        return None


def evaluate_plan_rules(
    *,
    policy: Dict[str, Any],
    headcount: Optional[int],
    headcount_status: str,
    start_date: Optional[str],
    interview_date: Optional[str],
    tracks: List[Dict[str, Any]],
    allocations: List[Dict[str, Any]],
    existing_abc_committed_paise: int = 0,
    consent_summary_by_track: Optional[Dict[str, Dict[str, int]]] = None,
    contract_overrides: Optional[Dict[str, str]] = None,
) -> List[RuleResult]:
    """Evaluate all authoritative business rules against a proposed or active plan version.

    An UNKNOWN rule result NEVER silently becomes PASSED.
    """
    pv = str(policy.get("version_tag", "v1.0.0-abc-default"))
    cap_paise = int(policy.get("trainee_fee_cap_paise", 300000))
    abc_threshold = int(policy.get("abc_approval_threshold_paise", 6000000))
    biz_default = str(policy.get("business_default_payer", "ABC")).upper()
    consent_summary_by_track = consent_summary_by_track or {}
    contract_overrides = contract_overrides or {}

    results: List[RuleResult] = []

    # Mandatory plan fields completeness
    if headcount is None or headcount <= 0 or headcount_status in {"UNKNOWN", "UNCONFIRMED"}:
        results.append(RuleResult(
            rule_id="PL-01",
            policy_version=pv,
            outcome=RuleOutcome.UNKNOWN.value,
            severity="CRITICAL",
            explanation=f"Confirmed exact headcount is missing (current: {headcount}, status: {headcount_status}).",
            evaluated_facts={"headcount": headcount, "headcount_status": headcount_status},
            source_reference="Scenario B §1 / Client Clarification Policy",
            required_next_action="Ask client to confirm exact trainee headcount before reserving vendor seats.",
        ))
    else:
        results.append(RuleResult(
            rule_id="PL-01",
            policy_version=pv,
            outcome=RuleOutcome.PASSED.value,
            severity="INFO",
            explanation=f"Confirmed headcount is {headcount} trainees.",
            evaluated_facts={"headcount": headcount},
            source_reference="Scenario B §1",
        ))

    if not start_date or not interview_date:
        results.append(RuleResult(
            rule_id="PL-02",
            policy_version=pv,
            outcome=RuleOutcome.UNKNOWN.value,
            severity="HIGH",
            explanation=f"Project dates incomplete (start_date={start_date}, interview_date={interview_date}).",
            evaluated_facts={"start_date": start_date, "interview_date": interview_date},
            source_reference="Scenario B §1",
            required_next_action="Confirm exact training start date and interview date with client.",
        ))
    else:
        sd, id_ = _parse_iso(start_date), _parse_iso(interview_date)
        if sd and id_ and id_ < sd:
            results.append(RuleResult(
                rule_id="PL-02",
                policy_version=pv,
                outcome=RuleOutcome.FAILED.value,
                severity="CRITICAL",
                explanation=f"Interview date ({interview_date}) precedes training start date ({start_date}).",
                evaluated_facts={"start_date": start_date, "interview_date": interview_date},
                source_reference="Scenario B §1",
                required_next_action="Clarify contradictory milestone dates with client.",
            ))
        else:
            results.append(RuleResult(
                rule_id="PL-02",
                policy_version=pv,
                outcome=RuleOutcome.PASSED.value,
                severity="INFO",
                explanation=f"Milestone window valid: start {start_date}, interview {interview_date}.",
                evaluated_facts={"start_date": start_date, "interview_date": interview_date},
                source_reference="Scenario B §1",
            ))

    required_tracks = [t for t in tracks if t.get("is_required", True)]
    proposed_tracks = [t for t in tracks if not t.get("is_required", True) and t.get("required") is None]
    if not required_tracks:
        results.append(RuleResult(
            rule_id="PL-03",
            policy_version=pv,
            outcome=RuleOutcome.UNKNOWN.value,
            severity="CRITICAL",
            explanation=(
                "Training tracks are only proposed/desired and not yet confirmed mandatory: "
                + ", ".join(str(t.get("skill")) for t in proposed_tracks)
                if proposed_tracks
                else "No confirmed required training tracks found."
            ),
            evaluated_facts={"track_count": len(required_tracks), "proposed_tracks": [t.get("skill") for t in proposed_tracks]},
            source_reference="Scenario B §1",
            required_next_action="Confirm which training skills are mandatory with client.",
        ))

    abc_total_paise = existing_abc_committed_paise
    alloc_by_skill: Dict[str, List[Dict[str, Any]]] = {}
    for a in allocations:
        if a.get("allocation_status") in {"PROPOSED", "RESERVED", "ACTIVE"}:
            alloc_by_skill.setdefault(str(a.get("skill", "")).lower(), []).append(a)

    for track in (required_tracks + proposed_tracks):
        skill = str(track.get("skill", ""))
        skill_key = skill.lower()
        payer = str(track.get("payer", "UNKNOWN")).upper()
        payers_list = track.get("payers")
        cert_req = track.get("certification_required")
        cert_status = str(track.get("certification_status", "KNOWN" if cert_req is not None else "UNKNOWN"))
        is_existing_committed = bool(track.get("already_committed", False))

        # PR-01: Exactly one payer per training track
        if isinstance(payers_list, list) and len(payers_list) > 1:
            results.append(RuleResult(
                rule_id="PR-01",
                policy_version=pv,
                outcome=RuleOutcome.FAILED.value,
                severity="CRITICAL",
                explanation=f"{skill}: multiple payers specified ({', '.join(payers_list)}); policy requires exactly one payer per training.",
                evaluated_facts={"skill": skill, "payers": payers_list},
                source_reference="payer_rules.md #1",
                required_next_action=f"Confirm a single payer for {skill} training.",
            ))
        elif payer not in {"ABC", "CLIENT", "TRAINEE"}:
            results.append(RuleResult(
                rule_id="PR-01",
                policy_version=pv,
                outcome=RuleOutcome.UNKNOWN.value,
                severity="CRITICAL",
                explanation=f"{skill}: payer is unspecified ({payer}). Every training must have exactly one payer.",
                evaluated_facts={"skill": skill, "payer": payer},
                source_reference="payer_rules.md #1",
                required_next_action=f"Ask client to confirm who pays for {skill} training.",
            ))
        else:
            results.append(RuleResult(
                rule_id="PR-01",
                policy_version=pv,
                outcome=RuleOutcome.PASSED.value,
                severity="INFO",
                explanation=f"{skill}: single payer assigned ({payer}).",
                evaluated_facts={"skill": skill, "payer": payer},
                source_reference="payer_rules.md #1",
            ))

        # PR-03: ABC pays for Business unless contract specifies otherwise
        if skill_key == "business":
            if payer == biz_default:
                results.append(RuleResult(
                    rule_id="PR-03",
                    policy_version=pv,
                    outcome=RuleOutcome.PASSED.value,
                    severity="INFO",
                    explanation=f"Business training payer follows default policy ({biz_default}).",
                    evaluated_facts={"skill": skill, "payer": payer},
                    source_reference="payer_rules.md #3",
                ))
            elif contract_overrides.get("business"):
                results.append(RuleResult(
                    rule_id="PR-03",
                    policy_version=pv,
                    outcome=RuleOutcome.PASSED.value,
                    severity="INFO",
                    explanation=f"Business training payer overridden to {payer} per contract reference.",
                    evaluated_facts={"skill": skill, "payer": payer, "override": contract_overrides["business"]},
                    source_reference="payer_rules.md #3",
                ))
            elif payer == "UNKNOWN":
                results.append(RuleResult(
                    rule_id="PR-03",
                    policy_version=pv,
                    outcome=RuleOutcome.UNKNOWN.value,
                    severity="MEDIUM",
                    explanation=f"Business payer not stated in brief; default is {biz_default} unless contract specifies otherwise.",
                    evaluated_facts={"skill": skill, "default_payer": biz_default},
                    source_reference="payer_rules.md #3",
                    required_next_action="Confirm whether ABC pays for Business skills as standard.",
                ))
            else:
                results.append(RuleResult(
                    rule_id="PR-03",
                    policy_version=pv,
                    outcome=RuleOutcome.UNKNOWN.value,
                    severity="HIGH",
                    explanation=f"Business payer set to {payer} without documented contract override (default is {biz_default}).",
                    evaluated_facts={"skill": skill, "payer": payer, "default_payer": biz_default},
                    source_reference="payer_rules.md #3",
                    required_next_action="Verify client contract or get Account Lead confirmation.",
                ))

        # Certification scope clarity & PR-04
        if cert_req is None or cert_status in {"UNKNOWN", "UNCONFIRMED"}:
            results.append(RuleResult(
                rule_id="PR-04",
                policy_version=pv,
                outcome=RuleOutcome.UNKNOWN.value,
                severity="HIGH",
                explanation=f"{skill}: certification requirement is unclear ({cert_status}).",
                evaluated_facts={"skill": skill, "certification_required": cert_req, "status": cert_status},
                source_reference="payer_rules.md #4 / Scenario B §1",
                required_next_action=f"Clarify whether certification is mandatory for {skill} and for how many trainees.",
            ))
        elif cert_req:
            cert_payer = str(track.get("cert_payer") or payer).upper()
            if cert_payer != payer and payer in {"ABC", "CLIENT", "TRAINEE"}:
                results.append(RuleResult(
                    rule_id="PR-04",
                    policy_version=pv,
                    outcome=RuleOutcome.FAILED.value,
                    severity="CRITICAL",
                    explanation=f"{skill}: certification payer ({cert_payer}) must match training payer ({payer}).",
                    evaluated_facts={"skill": skill, "payer": payer, "cert_payer": cert_payer},
                    source_reference="payer_rules.md #4",
                    required_next_action=f"Align {skill} certification payer to {payer}.",
                ))
            else:
                results.append(RuleResult(
                    rule_id="PR-04",
                    policy_version=pv,
                    outcome=RuleOutcome.PASSED.value if payer != "UNKNOWN" else RuleOutcome.UNKNOWN.value,
                    severity="INFO" if payer != "UNKNOWN" else "HIGH",
                    explanation=f"{skill}: certification fee assigned to {payer} (matches training payer).",
                    evaluated_facts={"skill": skill, "cert_payer": payer},
                    source_reference="payer_rules.md #4",
                ))
        else:
            results.append(RuleResult(
                rule_id="PR-04",
                policy_version=pv,
                outcome=RuleOutcome.NOT_APPLICABLE.value,
                severity="INFO",
                explanation=f"{skill}: certification not required.",
                evaluated_facts={"skill": skill, "certification_required": False},
                source_reference="payer_rules.md #4",
            ))

        # Vendor allocation checks & fee rules
        track_allocs = alloc_by_skill.get(skill_key, [])
        if not track_allocs:
            if headcount and headcount > 0:
                results.append(RuleResult(
                    rule_id="VA-01",
                    policy_version=pv,
                    outcome=RuleOutcome.FAILED.value,
                    severity="CRITICAL",
                    explanation=f"{skill}: no feasible vendor batch allocation satisfies skill, certification, capacity, fee, and deadline constraints.",
                    evaluated_facts={"skill": skill, "headcount": headcount, "payer": payer},
                    source_reference="Scenario B §2",
                    required_next_action=f"Review rejected vendor options for {skill} or adjust payer/deadline.",
                ))
            continue

        allocated_sum = sum(int(a.get("allocated_seats", 0)) for a in track_allocs)
        if headcount and allocated_sum < headcount:
            results.append(RuleResult(
                rule_id="VA-02",
                policy_version=pv,
                outcome=RuleOutcome.FAILED.value,
                severity="CRITICAL",
                explanation=f"{skill}: allocated only {allocated_sum} of {headcount} required seats.",
                evaluated_facts={"skill": skill, "allocated": allocated_sum, "required": headcount},
                source_reference="Scenario B §2",
                required_next_action="Add another compatible batch or reduce scope with client approval.",
            ))
        else:
            results.append(RuleResult(
                rule_id="VA-02",
                policy_version=pv,
                outcome=RuleOutcome.PASSED.value,
                severity="INFO",
                explanation=f"{skill}: {allocated_sum} seats allocated across {len(track_allocs)} batch(es).",
                evaluated_facts={"skill": skill, "allocated": allocated_sum, "batches": [a.get("batch_code") for a in track_allocs]},
                source_reference="Scenario B §2",
            ))

        for a in track_allocs:
            fee_paise = int(a.get("fee_per_trainee_paise", 0))
            seats = int(a.get("allocated_seats", 0))
            if fee_paise < 0:
                results.append(RuleResult(
                    rule_id="VA-03",
                    policy_version=pv,
                    outcome=RuleOutcome.FAILED.value,
                    severity="CRITICAL",
                    explanation=f"{skill} ({a.get('vendor_code')}): invalid negative fee ({fee_paise} paise).",
                    evaluated_facts={"vendor_code": a.get("vendor_code"), "fee_paise": fee_paise},
                    source_reference="Data integrity rule",
                    required_next_action="Correct vendor fee in reference catalog.",
                ))

            # PR-02A: Trainee-paid cap
            if payer == "TRAINEE":
                if fee_paise > cap_paise:
                    results.append(RuleResult(
                        rule_id="PR-02A",
                        policy_version=pv,
                        outcome=RuleOutcome.FAILED.value,
                        severity="CRITICAL",
                        explanation=f"{skill} ({a.get('vendor_name', a.get('vendor_code'))}): fee ₹{fee_paise // 100:,} exceeds trainee-paid cap of ₹{cap_paise // 100:,}.",
                        evaluated_facts={"skill": skill, "fee_paise": fee_paise, "cap_paise": cap_paise},
                        source_reference="payer_rules.md #2",
                        required_next_action="Switch to an eligible vendor ≤ ₹3,000 or change payer to CLIENT or ABC.",
                    ))
                else:
                    results.append(RuleResult(
                        rule_id="PR-02A",
                        policy_version=pv,
                        outcome=RuleOutcome.PASSED.value,
                        severity="INFO",
                        explanation=f"{skill} ({a.get('vendor_name', a.get('vendor_code'))}): fee ₹{fee_paise // 100:,} is within trainee-paid cap of ₹{cap_paise // 100:,}.",
                        evaluated_facts={"skill": skill, "fee_paise": fee_paise, "cap_paise": cap_paise},
                        source_reference="payer_rules.md #2",
                    ))

            if payer == "ABC" and not is_existing_committed:
                abc_total_paise += fee_paise * seats
                if cert_req and a.get("certification_fee_paise"):
                    abc_total_paise += int(a["certification_fee_paise"]) * seats

        # PR-02B: Written consent before trainee-paid enrolment
        if payer == "TRAINEE":
            cs = consent_summary_by_track.get(skill_key, {})
            given = int(cs.get("CONSENT_GIVEN", 0))
            refused = int(cs.get("CONSENT_REFUSED", 0))
            withdrawn = int(cs.get("CONSENT_WITHDRAWN", 0))
            needed = int(headcount or 0)
            if refused > 0 or withdrawn > 0:
                results.append(RuleResult(
                    rule_id="PR-02B",
                    policy_version=pv,
                    outcome=RuleOutcome.FAILED.value,
                    severity="CRITICAL",
                    explanation=(
                        f"{skill}: trainee-paid enrolment blocked — {given}/{needed} written consents received, "
                        f"{refused} refused, {withdrawn} withdrawn. Policy PR-01 requires one payer per track."
                    ),
                    evaluated_facts={"skill": skill, "required": needed, **cs},
                    source_reference="payer_rules.md #1 & #2",
                    required_next_action="Either obtain client/ABC funding for Logic, or request client approval to revise scope.",
                ))
            elif needed > 0 and given < needed:
                results.append(RuleResult(
                    rule_id="PR-02B",
                    policy_version=pv,
                    outcome=RuleOutcome.FAILED.value,
                    severity="HIGH",
                    explanation=f"{skill}: missing written consent — only {given}/{needed} trainees have confirmed in writing.",
                    evaluated_facts={"skill": skill, "required": needed, **cs},
                    source_reference="payer_rules.md #2",
                    required_next_action="Collect written consent via email/WhatsApp from all remaining trainees before enrolling.",
                ))
            else:
                results.append(RuleResult(
                    rule_id="PR-02B",
                    policy_version=pv,
                    outcome=RuleOutcome.PASSED.value,
                    severity="INFO",
                    explanation=f"{skill}: all {given}/{needed} trainees provided written consent.",
                    evaluated_facts={"skill": skill, "given": given, "required": needed},
                    source_reference="payer_rules.md #2",
                ))

    # PR-05: ABC aggregate training spend > ₹60,000 requires Account Lead approval
    if abc_total_paise > abc_threshold:
        results.append(RuleResult(
            rule_id="PR-05",
            policy_version=pv,
            outcome=RuleOutcome.FAILED.value,
            severity="HIGH",
            explanation=(
                f"Aggregate ABC project training spend is ₹{abc_total_paise // 100:,}, exceeding the "
                f"₹{abc_threshold // 100:,} threshold. Account Lead approval is mandatory before go-live."
            ),
            evaluated_facts={"abc_total_paise": abc_total_paise, "threshold_paise": abc_threshold, "requires_account_lead": True},
            source_reference="payer_rules.md #5",
            required_next_action="Obtain explicit approval from an authorized ACCOUNT_LEAD reviewer.",
        ))
    else:
        results.append(RuleResult(
            rule_id="PR-05",
            policy_version=pv,
            outcome=RuleOutcome.PASSED.value,
            severity="INFO",
            explanation=(
                f"Aggregate ABC project training spend is ₹{abc_total_paise // 100:,} "
                f"(at or below ₹{abc_threshold // 100:,} threshold)."
            ),
            evaluated_facts={"abc_total_paise": abc_total_paise, "threshold_paise": abc_threshold, "requires_account_lead": False},
            source_reference="payer_rules.md #5",
        ))

    return results


def evaluate_attendance_eligibility(
    *,
    sessions_held: int,
    sessions_enrolled: int,
    sessions_present: int,
    sessions_missing: int,
    sessions_conflicted: int,
    min_attendance_pct: int = 80,
    policy_version: str = "v1.0.0-abc-default",
) -> tuple[Optional[int], Optional[int], str, RuleResult]:
    """Return (pct_held_bp, pct_enrolled_bp, eligibility_status, RuleResult).

    Uses exact integer basis points (8000 == 80.00%) so 4/5 = 8000 >= 8000 with zero float error!
    """
    threshold_bp = min_attendance_pct * 100
    if sessions_held <= 0:
        res = RuleResult(
            rule_id="TR-01",
            policy_version=policy_version,
            outcome=RuleOutcome.UNKNOWN.value,
            severity="INFO",
            explanation="No training sessions held yet; eligibility is unknown.",
            evaluated_facts={"sessions_held": sessions_held},
            source_reference="how_we_run_projects.md",
        )
        return None, None, "UNKNOWN", res

    pct_held_bp = (sessions_present * 10000) // sessions_held
    denom_enrolled = max(sessions_enrolled, 0)
    pct_enrolled_bp = (sessions_present * 10000) // denom_enrolled if denom_enrolled > 0 else None

    if sessions_conflicted > 0:
        # Check whether the conflict could change eligibility
        best_case_bp = ((sessions_present + sessions_conflicted) * 10000) // sessions_held
        if pct_held_bp < threshold_bp <= best_case_bp:
            res = RuleResult(
                rule_id="TR-01",
                policy_version=policy_version,
                outcome=RuleOutcome.UNKNOWN.value,
                severity="HIGH",
                explanation=(
                    f"Attendance eligibility blocked by {sessions_conflicted} conflicted session record(s) "
                    f"(confirmed {sessions_present}/{sessions_held} = {pct_held_bp / 100:.1f}%, "
                    f"possible {sessions_present + sessions_conflicted}/{sessions_held} = {best_case_bp / 100:.1f}%)."
                ),
                evaluated_facts={
                    "sessions_present": sessions_present,
                    "sessions_held": sessions_held,
                    "sessions_conflicted": sessions_conflicted,
                },
                source_reference="how_we_run_projects.md",
                required_next_action="Resolve conflicting attendance entry in Human Review Queue.",
            )
            return pct_held_bp, pct_enrolled_bp, "BLOCKED", res

    if sessions_missing > 0 and pct_held_bp < threshold_bp:
        best_missing_bp = ((sessions_present + sessions_missing) * 10000) // sessions_held
        if best_missing_bp >= threshold_bp:
            res = RuleResult(
                rule_id="TR-01",
                policy_version=policy_version,
                outcome=RuleOutcome.UNKNOWN.value,
                severity="HIGH",
                explanation=(
                    f"Attendance eligibility unclear due to {sessions_missing} missing register row(s) "
                    f"({sessions_present}/{sessions_held} = {pct_held_bp / 100:.1f}%)."
                ),
                evaluated_facts={
                    "sessions_present": sessions_present,
                    "sessions_held": sessions_held,
                    "sessions_missing": sessions_missing,
                },
                source_reference="how_we_run_projects.md",
                required_next_action="Verify vendor register omission before barring trainee from test.",
            )
            return pct_held_bp, pct_enrolled_bp, "UNKNOWN", res

    if pct_held_bp >= threshold_bp:
        res = RuleResult(
            rule_id="TR-01",
            policy_version=policy_version,
            outcome=RuleOutcome.PASSED.value,
            severity="INFO",
            explanation=f"Eligible: {sessions_present}/{sessions_held} sessions attended ({pct_held_bp / 100:.1f}% ≥ {min_attendance_pct}%).",
            evaluated_facts={"sessions_present": sessions_present, "sessions_held": sessions_held, "pct_bp": pct_held_bp},
            source_reference="how_we_run_projects.md",
        )
        return pct_held_bp, pct_enrolled_bp, "ELIGIBLE", res

    res = RuleResult(
        rule_id="TR-01",
        policy_version=policy_version,
        outcome=RuleOutcome.FAILED.value,
        severity="HIGH",
        explanation=f"Ineligible: {sessions_present}/{sessions_held} sessions attended ({pct_held_bp / 100:.1f}% < {min_attendance_pct}%).",
        evaluated_facts={"sessions_present": sessions_present, "sessions_held": sessions_held, "pct_bp": pct_held_bp},
        source_reference="how_we_run_projects.md",
        required_next_action="Review attendance shortfall with coordinator before test sitting.",
    )
    return pct_held_bp, pct_enrolled_bp, "INELIGIBLE", res


def evaluate_score(
    raw_value: Any,
    *,
    pass_score: int = 60,
    max_score: int = 100,
    absence_markers: Optional[List[str]] = None,
    policy_version: str = "v1.0.0-abc-default",
) -> tuple[Optional[int], str, RuleResult]:
    """Deterministically evaluate a raw assessment score string/number."""
    markers = {m.upper() for m in (absence_markers or ["AB", "ABSENT", "ABS", "NA", "DNS"])}
    text = ("" if raw_value is None else str(raw_value)).strip()
    if not text:
        return None, "UNREPORTED", RuleResult(
            rule_id="TR-02", policy_version=policy_version, outcome=RuleOutcome.UNKNOWN.value,
            severity="MEDIUM", explanation="Blank assessment score.", evaluated_facts={"raw": raw_value},
        )
    if text.upper() in markers:
        return None, "ABSENT", RuleResult(
            rule_id="TR-02", policy_version=policy_version, outcome=RuleOutcome.FAILED.value,
            severity="MEDIUM", explanation=f"Trainee marked absent ({text}).",
            evaluated_facts={"raw": text, "marker": True}, source_reference="how_we_run_projects.md",
        )
    try:
        num = float(text)
        score = int(round(num)) if num.is_integer() else None
        if score is None:
            score = int(num)
    except ValueError:
        return None, "INVALID", RuleResult(
            rule_id="TR-02", policy_version=policy_version, outcome=RuleOutcome.FAILED.value,
            severity="HIGH", explanation=f"Unrecognized score value '{text}'.",
            evaluated_facts={"raw": text}, required_next_action="Verify score with vendor.",
        )

    if score < 0 or score > max_score:
        return None, "INVALID", RuleResult(
            rule_id="TR-02", policy_version=policy_version, outcome=RuleOutcome.FAILED.value,
            severity="HIGH", explanation=f"Score {score} outside valid range 0..{max_score}.",
            evaluated_facts={"raw": text, "parsed": score, "max_score": max_score},
            required_next_action="Quarantine row and verify score sheet with vendor.",
        )

    if score >= pass_score:
        return score, "PASS", RuleResult(
            rule_id="TR-02", policy_version=policy_version, outcome=RuleOutcome.PASSED.value,
            severity="INFO", explanation=f"Passed assessment with {score}/{max_score} (pass mark {pass_score}).",
            evaluated_facts={"score": score, "pass_score": pass_score}, source_reference="how_we_run_projects.md",
        )
    return score, "FAIL", RuleResult(
        rule_id="TR-02", policy_version=policy_version, outcome=RuleOutcome.FAILED.value,
        severity="MEDIUM", explanation=f"Failed assessment with {score}/{max_score} (below pass mark {pass_score}).",
        evaluated_facts={"score": score, "pass_score": pass_score}, source_reference="how_we_run_projects.md",
        required_next_action="Schedule one free retest within 7 days if eligible.",
    )


def evaluate_retest_eligibility(
    *,
    prior_attempts: int,
    original_exam_date: str,
    retest_date: str,
    max_retests: int = 1,
    retest_window_days: int = 7,
    has_excused_reason: bool = False,
    policy_version: str = "v1.0.0-abc-default",
) -> RuleResult:
    """Enforce PR-07 (max 1 free retest) and TR-03 (within 7 days)."""
    # prior_attempts includes primary attempt (attempt 1); 2nd attempt means 1 prior attempt
    if prior_attempts > max_retests:
        return RuleResult(
            rule_id="PR-07",
            policy_version=policy_version,
            outcome=RuleOutcome.FAILED.value,
            severity="HIGH",
            explanation=f"Second retest denied: policy allows at most {max_retests} free retest (prior attempts: {prior_attempts}).",
            evaluated_facts={"prior_attempts": prior_attempts, "max_retests": max_retests, "has_excused_reason": has_excused_reason},
            source_reference="payer_rules.md #7",
            required_next_action="Escalate to coordinator review if medical/valid excuse applies." if has_excused_reason else "Mark trainee NOT_CLEARED after confirming records.",
        )
    orig = _parse_iso(original_exam_date)
    rt = _parse_iso(retest_date)
    if not orig or not rt:
        return RuleResult(
            rule_id="TR-03",
            policy_version=policy_version,
            outcome=RuleOutcome.UNKNOWN.value,
            severity="MEDIUM",
            explanation="Missing exam or retest date; cannot verify 7-day retest window.",
            evaluated_facts={"original_exam_date": original_exam_date, "retest_date": retest_date},
            source_reference="how_we_run_projects.md",
        )
    delta_days = (rt - orig).days
    if delta_days < 0 or delta_days > retest_window_days:
        return RuleResult(
            rule_id="TR-03",
            policy_version=policy_version,
            outcome=RuleOutcome.FAILED.value,
            severity="HIGH",
            explanation=f"Retest date {retest_date} is {delta_days} days from original test {original_exam_date} (allowed window: 0..{retest_window_days} days).",
            evaluated_facts={"delta_days": delta_days, "window_days": retest_window_days},
            source_reference="how_we_run_projects.md",
            required_next_action="Requires authorized exception or schedule adjustment.",
        )
    return RuleResult(
        rule_id="TR-03",
        policy_version=policy_version,
        outcome=RuleOutcome.PASSED.value,
        severity="INFO",
        explanation=f"Eligible for free retest #1 ({delta_days} days after {original_exam_date}, deadline {(orig + timedelta(days=retest_window_days)).isoformat()}).",
        evaluated_facts={"delta_days": delta_days, "fee_paise": 0},
        source_reference="payer_rules.md #7 & how_we_run_projects.md",
    )


def count_working_days_between(
    start_iso: str,
    end_iso: str,
    *,
    working_days: Optional[List[int]] = None,
    holidays: Optional[List[str]] = None,
    inclusive_start: bool = True,
) -> int:
    """Count configured working days (default Mon-Fri) between two ISO dates."""
    s = _parse_iso(start_iso)
    e = _parse_iso(end_iso)
    if not s or not e or e < s:
        return 0
    wd_set = set(working_days if working_days is not None else [0, 1, 2, 3, 4])
    hol_set = set(holidays or [])
    cur = s if inclusive_start else (s + timedelta(days=1))
    count = 0
    while cur <= e:
        if cur.weekday() in wd_set and cur.isoformat() not in hol_set:
            count += 1
        cur += timedelta(days=1)
    return count
