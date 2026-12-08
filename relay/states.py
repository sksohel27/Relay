"""Eight explicit deterministic state machines with allowed transition tables and guard checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple


# 1. Overall Trainee Project Lifecycle
OVERALL_STAGE_TRANSITIONS: Dict[str, Set[str]] = {
    "ENROLLED": {"IN_TRAINING", "DROPPED"},
    "IN_TRAINING": {"TRAINING_COMPLETE", "NOT_CLEARED", "DROPPED"},
    "TRAINING_COMPLETE": {"CERTIFICATION", "READY_FOR_INTERVIEW", "DROPPED"},
    "CERTIFICATION": {"READY_FOR_INTERVIEW", "NOT_CLEARED", "DROPPED"},
    "READY_FOR_INTERVIEW": {"INTERVIEWED", "DROPPED"},
    "INTERVIEWED": {"SHORTLISTED", "NOT_CLEARED", "DROPPED"},
    "SHORTLISTED": {"OFFERED", "NOT_CLEARED", "DROPPED"},
    "OFFERED": {"ONBOARDED", "DROPPED"},
    "ONBOARDED": set(),
    "DROPPED": set(),
    "NOT_CLEARED": set(),
}

# 2. Individual Training-Track Progress
TRACK_STATE_TRANSITIONS: Dict[str, Set[str]] = {
    "NOT_ENROLLED": {"PENDING_CONSENT", "ENROLLED", "ENROLMENT_ISSUE", "DROPPED"},
    "PENDING_CONSENT": {"ENROLLED", "DROPPED"},
    "ENROLMENT_ISSUE": {"ENROLLED", "IN_TRAINING", "DROPPED"},
    "ENROLLED": {"IN_TRAINING", "ENROLMENT_ISSUE", "DROPPED"},
    "IN_TRAINING": {"TEST_PENDING", "COMPLETED", "RETEST_PENDING", "CERTIFICATION_PENDING", "FAILED_NOT_CLEARED", "DROPPED"},
    "TEST_PENDING": {"COMPLETED", "RETEST_PENDING", "CERTIFICATION_PENDING", "FAILED_NOT_CLEARED", "DROPPED"},
    "RETEST_PENDING": {"COMPLETED", "CERTIFICATION_PENDING", "FAILED_NOT_CLEARED", "DROPPED"},
    "COMPLETED": {"CERTIFICATION_PENDING", "CERTIFIED", "DROPPED"},
    "CERTIFICATION_PENDING": {"CERTIFIED", "FAILED_NOT_CLEARED", "DROPPED"},
    "CERTIFIED": {"DROPPED"},
    "FAILED_NOT_CLEARED": {"DROPPED"},
    "DROPPED": set(),
}

# 3. Assessment & Retest Progress
ASSESSMENT_STATE_TRANSITIONS: Dict[str, Set[str]] = {
    "NOT_STARTED": {"PASSED", "FAILED_AWAITING_RETEST", "ABSENT_AWAITING_REVIEW"},
    "FAILED_AWAITING_RETEST": {"RETEST_PASSED", "RETEST_FAILED", "RETEST_ABSENT_REVIEW", "NOT_CLEARED"},
    "ABSENT_AWAITING_REVIEW": {"RETEST_PASSED", "RETEST_FAILED", "RETEST_ABSENT_REVIEW", "FAILED_AWAITING_RETEST", "NOT_CLEARED"},
    "RETEST_ABSENT_REVIEW": {"RETEST_PASSED", "RETEST_FAILED", "NOT_CLEARED"},
    "PASSED": set(),
    "RETEST_PASSED": set(),
    "RETEST_FAILED": {"NOT_CLEARED"},
    "NOT_CLEARED": set(),
}

# 4. Certification Progress
CERTIFICATION_STATE_TRANSITIONS: Dict[str, Set[str]] = {
    "NOT_REQUIRED": set(),
    "NOT_ELIGIBLE": {"ELIGIBLE"},
    "ELIGIBLE": {"SCHEDULED", "SAT_PENDING_RESULT", "PASSED", "FAILED", "ABSENT"},
    "SCHEDULED": {"SAT_PENDING_RESULT", "PASSED", "FAILED", "ABSENT"},
    "SAT_PENDING_RESULT": {"PASSED", "FAILED"},
    "PASSED": set(),
    "FAILED": set(),
    "ABSENT": {"SCHEDULED", "FAILED"},
}

# 5. Attendance Evidence State
ATTENDANCE_RECORD_TRANSITIONS: Dict[str, Set[str]] = {
    "OBSERVATION": {"ACCEPTED", "CONFLICTED", "SUPERSEDED"},
    "CONFLICTED": {"ACCEPTED", "SUPERSEDED"},
    "ACCEPTED": {"SUPERSEDED"},
    "SUPERSEDED": set(),
}

# 6. Risk Alert State
ALERT_STATE_TRANSITIONS: Dict[str, Set[str]] = {
    "OPEN": {"ACKNOWLEDGED", "RESOLVED", "DISMISSED"},
    "ACKNOWLEDGED": {"RESOLVED", "DISMISSED", "OPEN"},
    "RESOLVED": set(),
    "DISMISSED": set(),
}

# 7. Consent State
CONSENT_STATE_TRANSITIONS: Dict[str, Set[str]] = {
    "PENDING": {"CONSENT_GIVEN", "CONSENT_REFUSED", "UNCONFIRMED_QUESTION", "UNDECIDED", "CONDITIONAL"},
    "UNCONFIRMED_QUESTION": {"CONSENT_GIVEN", "CONSENT_REFUSED", "UNDECIDED", "CONDITIONAL"},
    "UNDECIDED": {"CONSENT_GIVEN", "CONSENT_REFUSED", "UNCONFIRMED_QUESTION", "CONDITIONAL"},
    "CONDITIONAL": {"CONSENT_GIVEN", "CONSENT_REFUSED", "CONSENT_WITHDRAWN"},
    "CONSENT_GIVEN": {"CONSENT_WITHDRAWN"},
    "CONSENT_REFUSED": {"CONSENT_GIVEN"},
    "CONSENT_WITHDRAWN": {"CONSENT_GIVEN"},
}

# 8. Human Review State
REVIEW_STATE_TRANSITIONS: Dict[str, Set[str]] = {
    "OPEN": {"RESOLVED", "DISMISSED"},
    "RESOLVED": set(),
    "DISMISSED": set(),
}

STAGE_ORDER = [
    "ENROLLED",
    "IN_TRAINING",
    "TRAINING_COMPLETE",
    "CERTIFICATION",
    "READY_FOR_INTERVIEW",
    "INTERVIEWED",
    "SHORTLISTED",
    "OFFERED",
    "ONBOARDED",
]


@dataclass
class TransitionCheck:
    allowed: bool
    from_state: str
    to_state: str
    reason: str
    review_required: bool = False


def can_transition(table: Dict[str, Set[str]], current: str, target: str) -> bool:
    if current == target:
        return True
    return target in table.get(current, set())


def validate_overall_transition(
    current: str,
    target: str,
    *,
    all_required_tracks_passed: bool = False,
    any_required_cert_pending: bool = False,
    all_required_certs_passed: bool = True,
    any_track_not_cleared: bool = False,
    coordinator_dropout_confirmed: bool = False,
    authorized_exception: bool = False,
) -> TransitionCheck:
    if current == target:
        return TransitionCheck(True, current, target, "No state change.")

    if target == "DROPPED":
        if not coordinator_dropout_confirmed:
            return TransitionCheck(
                False,
                current,
                target,
                "Dropout requires explicit coordinator confirmation (DR-02); hearsay or unconfirmed events cannot auto-drop.",
                review_required=True,
            )
        if current in {"ONBOARDED", "DROPPED"} and not authorized_exception:
            return TransitionCheck(False, current, target, f"Cannot transition from terminal stage {current} to DROPPED.")
        return TransitionCheck(True, current, target, "Coordinator-confirmed dropout.")

    if not can_transition(OVERALL_STAGE_TRANSITIONS, current, target):
        if authorized_exception:
            return TransitionCheck(True, current, target, "Authorized exceptional stage correction.", review_required=True)
        return TransitionCheck(
            False,
            current,
            target,
            f"Disallowed lifecycle transition: {current} -> {target}. Allowed from {current}: {sorted(OVERALL_STAGE_TRANSITIONS.get(current, set()))}.",
        )

    if target == "TRAINING_COMPLETE" and not all_required_tracks_passed:
        return TransitionCheck(False, current, target, "All required training tracks must pass assessment before TRAINING_COMPLETE.")

    if target == "CERTIFICATION":
        if not all_required_tracks_passed:
            return TransitionCheck(False, current, target, "Training tracks must pass before entering CERTIFICATION stage.")
        if not any_required_cert_pending:
            return TransitionCheck(False, current, target, "No required certification is pending.")

    if target == "READY_FOR_INTERVIEW":
        if not all_required_tracks_passed:
            return TransitionCheck(False, current, target, "Blocked (TR-05): not all required training tracks are completed.")
        if not all_required_certs_passed:
            return TransitionCheck(False, current, target, "Blocked (TR-05): required certification exam(s) not yet passed.")

    if target == "NOT_CLEARED" and current in {"IN_TRAINING", "CERTIFICATION"} and not any_track_not_cleared and not authorized_exception:
        return TransitionCheck(False, current, target, "NOT_CLEARED requires confirmed post-retest failure or failed certification.")

    return TransitionCheck(True, current, target, f"Valid transition {current} -> {target}.")


def validate_certification_attempt(assessment_state: str, cert_required: bool) -> TransitionCheck:
    if not cert_required:
        return TransitionCheck(False, "NOT_REQUIRED", "PASSED", "Certification is not required for this track.")
    if assessment_state not in {"PASSED", "RETEST_PASSED"}:
        return TransitionCheck(
            False,
            "NOT_ELIGIBLE",
            "ELIGIBLE",
            f"Blocked (TR-04): trainee must pass training assessment before sitting certification (current: {assessment_state}).",
        )
    return TransitionCheck(True, "NOT_ELIGIBLE", "ELIGIBLE", "Assessment passed; eligible for certification.")


def validate_trainee_paid_enrolment(payer: str, consent_status: str, fee_paise: int, cap_paise: int = 300000) -> Tuple[bool, str]:
    if payer != "TRAINEE":
        return True, "Not trainee-paid."
    if fee_paise > cap_paise:
        return False, f"Blocked (PR-02A): fee ₹{fee_paise // 100:,} exceeds trainee-paid limit ₹{cap_paise // 100:,}."
    if consent_status != "CONSENT_GIVEN":
        return False, f"Blocked (PR-02B): written consent required before trainee-paid enrolment (current: {consent_status})."
    return True, "Valid fee cap and written consent."


def compute_derived_overall_stage(
    current_stage: str,
    track_rows: List[Dict[str, object]],
) -> Tuple[str, str, bool]:
    """Compute the highest valid lifecycle stage reachable from active track states.

    Returns (target_stage, reason, needs_review_for_regression).
    Never auto-drops, never skips prerequisites, never silently regresses post-interview stages.
    """
    if current_stage in {"DROPPED", "NOT_CLEARED"}:
        return current_stage, "Terminal stage preserved.", False

    if not track_rows:
        return current_stage, "No required tracks.", False

    # Post-interview stages are NOT blindly regressed if a new track is added — flag review instead!
    post_interview = {"INTERVIEWED", "SHORTLISTED", "OFFERED", "ONBOARDED"}
    any_not_cleared = any(r.get("assessment_state") == "NOT_CLEARED" or r.get("track_state") == "FAILED_NOT_CLEARED" for r in track_rows)
    all_tests_passed = all(r.get("assessment_state") in {"PASSED", "RETEST_PASSED"} for r in track_rows)
    required_certs = [r for r in track_rows if bool(r.get("certification_required"))]
    all_certs_passed = all(r.get("certification_state") == "PASSED" for r in required_certs)
    any_cert_failed = any(r.get("certification_state") == "FAILED" for r in required_certs)
    any_in_training = any(
        (int(r.get("sessions_present") or 0) + int(r.get("sessions_absent") or 0) > 0)
        or r.get("track_state") in {"IN_TRAINING", "TEST_PENDING", "RETEST_PENDING", "COMPLETED", "CERTIFICATION_PENDING", "CERTIFIED"}
        for r in track_rows
    )

    if current_stage in post_interview:
        if not (all_tests_passed and all_certs_passed):
            return current_stage, "Trainee already past interview stage while new/incomplete track exists; review required.", True
        return current_stage, "Post-interview stage maintained.", False

    if any_not_cleared or any_cert_failed:
        return "NOT_CLEARED", "Confirmed failure after retest or certification.", False

    if all_tests_passed:
        if required_certs and not all_certs_passed:
            return "CERTIFICATION", "All required training assessments passed; awaiting required certification exam.", False
        return "READY_FOR_INTERVIEW", "All required training tracks and certifications passed.", False

    if current_stage == "READY_FOR_INTERVIEW":
        # A newly added required track made an earlier READY_FOR_INTERVIEW trainee incomplete -> flag review!
        return current_stage, "Previously READY_FOR_INTERVIEW, now has incomplete required track; review required.", True

    if any_in_training:
        return "IN_TRAINING", "Active attendance or assessment progress recorded.", False

    return "ENROLLED", "Enrolled in project; awaiting first session evidence.", False


def step_sequence_to_stage(current: str, target: str) -> List[str]:
    """Return valid intermediate step-by-step lifecycle stages from current to target."""
    if current == target:
        return []
    if target in {"DROPPED", "NOT_CLEARED"}:
        return [target]
    if current in STAGE_ORDER and target in STAGE_ORDER:
        ci = STAGE_ORDER.index(current)
        ti = STAGE_ORDER.index(target)
        if ti > ci:
            steps = STAGE_ORDER[ci + 1 : ti + 1]
            # If jumping TRAINING_COMPLETE -> READY_FOR_INTERVIEW without CERTIFICATION
            if target == "READY_FOR_INTERVIEW" and "CERTIFICATION" in steps:
                steps = [s for s in steps if s != "CERTIFICATION"]
            return steps
    return []
