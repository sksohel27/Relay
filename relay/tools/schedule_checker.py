"""Deterministic timetable parser, overlap checker, and milestone deadline validator."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple


_DAY_MAP = {
    "mon": 0, "monday": 0,
    "tue": 1, "tues": 1, "tuesday": 1,
    "wed": 2, "wednesday": 2,
    "thu": 3, "thur": 3, "thurs": 3, "thursday": 3,
    "fri": 4, "friday": 4,
    "sat": 5, "saturday": 5,
    "sun": 6, "sunday": 6,
}


@dataclass
class ParsedSchedule:
    days: Set[int]
    start_minute: int
    end_minute: int
    mode_hint: Optional[str] = None
    raw: str = ""


def parse_schedule_string(schedule: str) -> Optional[ParsedSchedule]:
    """Parse timetable strings such as 'Mon-Fri 10:00-13:00' or 'Mon-Wed 14:00-17:00 online'."""
    if not schedule:
        return None
    low = schedule.casefold()
    days: Set[int] = set()

    range_match = re.search(r"\b(mon|tue|tues|wed|thu|thurs|fri|sat|sun)\s*[-–to]+\s*(mon|tue|tues|wed|thu|thurs|fri|sat|sun)\b", low)
    if range_match:
        d1 = _DAY_MAP[range_match.group(1)]
        d2 = _DAY_MAP[range_match.group(2)]
        cur = d1
        while True:
            days.add(cur)
            if cur == d2:
                break
            cur = (cur + 1) % 7
    else:
        for tok, idx in _DAY_MAP.items():
            if re.search(rf"\b{tok}\b", low):
                days.add(idx)

    time_match = re.search(r"\b(\d{1,2}):(\d{2})\s*[-–]\s*(\d{1,2}):(\d{2})\b", low)
    if not time_match:
        return None
    s_min = int(time_match.group(1)) * 60 + int(time_match.group(2))
    e_min = int(time_match.group(3)) * 60 + int(time_match.group(4))
    mode_hint = "online" if "online" in low else ("classroom" if "classroom" in low else None)
    return ParsedSchedule(days=days or {0, 1, 2, 3, 4}, start_minute=s_min, end_minute=e_min, mode_hint=mode_hint, raw=schedule)


def parse_iso_date(val: Optional[str]) -> Optional[date]:
    if not val:
        return None
    try:
        return date.fromisoformat(str(val).strip()[:10])
    except ValueError:
        return None


def extract_dates_from_notes(notes: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Extract certification exam date and retest date from free-text batch notes."""
    if not notes:
        return None, None
    cert_date: Optional[str] = None
    retest_date: Optional[str] = None
    low = notes.casefold()
    cert_m = re.search(r"cert(?:ification)?[^0-9]*(\d{4}-\d{2}-\d{2})", low)
    if cert_m:
        cert_date = cert_m.group(1)
    retest_m = re.search(r"retest[^0-9]*(\d{4}-\d{2}-\d{2})", low)
    if retest_m:
        retest_date = retest_m.group(1)
    return cert_date, retest_date


def batches_overlap(batch_a: Dict[str, Any], batch_b: Dict[str, Any]) -> Tuple[bool, str]:
    """Return (overlaps, explanation) comparing date ranges and daily session windows."""
    sa, ea = parse_iso_date(batch_a.get("start_date")), parse_iso_date(batch_a.get("end_date"))
    sb, eb = parse_iso_date(batch_b.get("start_date")), parse_iso_date(batch_b.get("end_date"))
    if not (sa and ea and sb and eb):
        return False, "Dates incomplete; overlap check skipped."
    if ea < sb or eb < sa:
        return False, "Non-overlapping date ranges."

    pa = parse_schedule_string(str(batch_a.get("sessions_schedule") or ""))
    pb = parse_schedule_string(str(batch_b.get("sessions_schedule") or ""))
    if not pa or not pb:
        return True, f"Date ranges overlap ({sa}..{ea} vs {sb}..{eb}) and session hours could not be parsed safely."

    common_days = pa.days.intersection(pb.days)
    if not common_days:
        return False, "Same week but different weekdays."

    if pa.start_minute < pb.end_minute and pb.start_minute < pa.end_minute:
        return True, (
            f"Schedule conflict between {batch_a.get('batch_code')} ({pa.raw}) and "
            f"{batch_b.get('batch_code')} ({pb.raw}) on overlapping dates."
        )
    return False, "Same dates but non-overlapping time slots."


def validate_batch_against_milestones(
    batch: Dict[str, Any],
    *,
    required_start: Optional[str] = None,
    interview_date: Optional[str] = None,
    certification_required: bool = False,
) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    bs = parse_iso_date(batch.get("start_date"))
    be = parse_iso_date(batch.get("end_date"))
    iv = parse_iso_date(interview_date)
    rs = parse_iso_date(required_start)
    cert_d = parse_iso_date(batch.get("cert_exam_date"))

    if not bs or not be:
        reasons.append("Batch missing valid start or end date.")
        return False, reasons
    if be < bs:
        reasons.append(f"Batch end date ({be}) precedes start date ({bs}).")
    if rs and bs < rs:
        reasons.append(f"Batch starts ({bs}) before project training start ({rs}).")
    if iv and be >= iv:
        reasons.append(f"Batch ends on/after interview date ({be} >= {iv}).")
    if certification_required and cert_d and iv and cert_d >= iv:
        reasons.append(f"Certification exam ({cert_d}) is on/after interview date ({iv}).")
    return len(reasons) == 0, reasons


_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def resolve_relative_enrolment_date(
    quote: str,
    *,
    source_date: Optional[str],
    batch_start_date: Optional[str],
    batch_end_date: Optional[str] = None,
    sessions_schedule: Optional[str] = None,
    working_days: Optional[List[int]] = None,
    holidays: Optional[List[str]] = None,
    timezone_name: str = "Asia/Kolkata",
) -> Tuple[Optional[str], str, str]:
    """Generically resolve an explicit or relative date mentioned in a delayed-enrolment update.

    Returns `(resolved_iso_or_none, status, reason)` where status is one of:
    - 'RESOLVED_EXPLICIT' : Explicit calendar date present in quote.
    - 'RESOLVED_RELATIVE' : Unambiguous relative day ('yesterday'/'today'/'tomorrow') or weekday inside batch window.
    - 'AMBIGUOUS'         : Multiple candidate dates match the referenced weekday — caller MUST open human review.
    - 'UNRESOLVED'        : Referenced date/weekday cannot be placed reliably on the vendor/project calendar — open review.
    - 'DEFAULT_SOURCE'    : No date/weekday phrase appeared in quote; caller may use source_date.
    """
    text = (quote or "").strip()
    low = text.casefold()
    holiday_set = {str(h)[:10] for h in (holidays or [])}

    # Parse source timestamp/date respecting timezone when ISO datetime is supplied
    src_d: Optional[date] = None
    if source_date:
        s_raw = str(source_date).strip()
        if "T" in s_raw:
            try:
                dt = datetime.fromisoformat(s_raw.replace("Z", "+00:00"))
                try:
                    from zoneinfo import ZoneInfo
                    if dt.tzinfo is not None:
                        dt = dt.astimezone(ZoneInfo(timezone_name))
                except Exception:
                    pass
                src_d = dt.date()
            except ValueError:
                src_d = parse_iso_date(s_raw)
        else:
            src_d = parse_iso_date(s_raw)

    bs = parse_iso_date(batch_start_date)
    be = parse_iso_date(batch_end_date)

    # 1. Explicit ISO date (YYYY-MM-DD)
    iso_m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    if iso_m:
        parsed = parse_iso_date(iso_m.group(1))
        if parsed:
            return parsed.isoformat(), "RESOLVED_EXPLICIT", f"Explicit ISO date {parsed.isoformat()} found in update."

    # 2. Explicit textual date ('17 Nov 2026', 'Nov 17, 2026', '17 Nov')
    dm1 = re.search(r"\b(\d{1,2})\s+(jan|january|feb|february|mar|march|apr|april|may|jun|june|jul|july|aug|august|sep|sept|september|oct|october|nov|november|dec|december)(?:\s*,?\s*(\d{4}))?\b", low)
    if dm1:
        yr = int(dm1.group(3)) if dm1.group(3) else (src_d.year if src_d else (bs.year if bs else None))
        if yr:
            try:
                parsed = date(yr, _MONTH_MAP[dm1.group(2)], int(dm1.group(1)))
                return parsed.isoformat(), "RESOLVED_EXPLICIT", f"Explicit date {parsed.isoformat()} parsed from text."
            except ValueError:
                return None, "UNRESOLVED", f"Invalid calendar date '{dm1.group(0)}' in update."

    # 3. Relative tokens ('yesterday', 'today', 'tomorrow')
    if src_d:
        if re.search(r"\byesterday\b", low):
            cand = src_d - timedelta(days=1)
            return cand.isoformat(), "RESOLVED_RELATIVE", f"Resolved 'yesterday' relative to source date {src_d.isoformat()}."
        if re.search(r"\btoday\b", low):
            return src_d.isoformat(), "RESOLVED_RELATIVE", f"Resolved 'today' to source date {src_d.isoformat()}."
        if re.search(r"\btomorrow\b", low):
            cand = src_d + timedelta(days=1)
            return cand.isoformat(), "RESOLVED_RELATIVE", f"Resolved 'tomorrow' relative to source date {src_d.isoformat()}."

    # 4. Referenced weekday names ('monday'..'sunday') resolved against vendor batch schedule & project calendar
    found_days: List[int] = []
    for tok, idx in (
        ("monday", 0), ("mon", 0),
        ("tuesday", 1), ("tues", 1), ("tue", 1),
        ("wednesday", 2), ("wed", 2),
        ("thursday", 3), ("thurs", 3), ("thur", 3), ("thu", 3),
        ("friday", 4), ("fri", 4),
        ("saturday", 5), ("sat", 5),
        ("sunday", 6), ("sun", 6),
    ):
        if re.search(rf"\b{tok}\b", low) and idx not in found_days:
            found_days.append(idx)

    if not found_days:
        if src_d:
            return src_d.isoformat(), "DEFAULT_SOURCE", f"No date expression in update; defaulted to source date {src_d.isoformat()}."
        return None, "UNRESOLVED", "Neither update text nor source timestamp provides a valid effective date."

    if len(found_days) > 1:
        return None, "AMBIGUOUS", f"Multiple weekdays referenced in delayed-enrolment note ({found_days}); requires human confirmation."

    target_wd = found_days[0]
    parsed_sched = parse_schedule_string(sessions_schedule or "")
    sched_days = parsed_sched.days if parsed_sched else (set(working_days) if working_days is not None else {0, 1, 2, 3, 4})

    # Determine search window bounded by batch start, batch end, and source date
    win_start = bs or (src_d - timedelta(days=14) if src_d else None)
    win_end = src_d if (src_d and (not be or src_d <= be)) else (be or src_d)
    if win_start and win_end and win_end < win_start:
        # Handle notice written before batch started (forward-looking weekday inside batch)
        win_end = be or (win_start + timedelta(days=6))

    if not win_start or not win_end:
        return None, "UNRESOLVED", "Batch window or source date missing; cannot resolve weekday reliably."

    candidates: List[date] = []
    cur = win_start
    while cur <= win_end:
        if cur.weekday() == target_wd and cur.isoformat() not in holiday_set:
            if cur.weekday() in sched_days:
                candidates.append(cur)
        cur += timedelta(days=1)

    if len(candidates) == 1:
        return (
            candidates[0].isoformat(),
            "RESOLVED_RELATIVE",
            f"Resolved weekday within batch window {win_start.isoformat()}..{win_end.isoformat()} ({timezone_name}) to {candidates[0].isoformat()}.",
        )
    if len(candidates) > 1:
        c_list = ", ".join(c.isoformat() for c in candidates)
        return (
            None,
            "AMBIGUOUS",
            f"Multiple scheduled dates match referenced weekday inside {win_start.isoformat()}..{win_end.isoformat()}: {c_list}. Human confirmation required.",
        )

    # Check if forward-looking inside remaining batch (e.g., "will join from Friday" sent on Wednesday)
    if be and src_d and src_d < be:
        fwd: List[date] = []
        cur = src_d + timedelta(days=1)
        while cur <= be:
            if cur.weekday() == target_wd and cur.isoformat() not in holiday_set and cur.weekday() in sched_days:
                fwd.append(cur)
            cur += timedelta(days=1)
        if len(fwd) == 1:
            return (
                fwd[0].isoformat(),
                "RESOLVED_RELATIVE",
                f"Resolved upcoming weekday within remaining batch window to {fwd[0].isoformat()}.",
            )

    return (
        None,
        "UNRESOLVED",
        f"Referenced weekday does not occur as a scheduled session inside {win_start.isoformat()}..{win_end.isoformat()} (holidays excluded).",
    )

