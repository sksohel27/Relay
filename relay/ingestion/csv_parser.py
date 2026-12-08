"""Streaming CSV ingestion with configurable header-alias and status-code mappings."""

from __future__ import annotations

import csv
import io
from typing import Any, Dict, Iterator, List, Optional, Tuple


DEFAULT_HEADER_ALIASES: Dict[str, List[str]] = {
    "trainee_code": ["trainee_id", "abc_trainee_id", "candidate_id", "emp_id", "id_code", "student_id"],
    "full_name": ["full_name", "trainee_name", "name", "candidate_name", "student_name"],
    "phone": ["phone", "mobile", "phone_number", "contact_phone"],
    "email": ["email", "email_address", "mail"],
    "city": ["city", "location", "hub"],
    "sourced_from": ["sourced_from", "source", "channel"],
    "batch_code": ["batch", "batch_code", "cohort", "batch_id"],
    "date": ["date", "session_date", "attendance_date", "exam_date", "test_date"],
    "attendance_status": ["status", "present", "attendance", "att_status", "attended"],
    "test_label": ["test", "assessment", "exam", "test_name", "subject"],
    "score": ["score_out_of_100", "marks", "score", "marks_obtained", "result"],
    "vendor_code": ["vendor_id", "vendor_code", "provider_id"],
    "vendor_name": ["vendor_name", "name", "provider_name"],
    "mode": ["mode", "delivery_mode", "training_mode"],
    "skill": ["skill", "track", "course", "topic"],
    "fee_inr": ["fee_per_trainee_inr", "fee_per_trainee", "fee_inr", "fee", "cost_per_trainee", "unit_fee"],
    "cert_offered": ["certification_offered", "cert_offered", "has_certification"],
    "cert_fee_inr": ["certification_fee_inr", "certification_fee", "cert_fee_inr", "cert_fee"],
    "seats_per_batch": ["seats_per_batch", "capacity", "max_seats"],
    "contact_email": ["contact_email", "email", "vendor_email"],
    "start_date": ["start", "start_date", "from_date"],
    "end_date": ["end", "end_date", "to_date"],
    "sessions": ["sessions", "schedule", "timetable", "timing"],
    "test_day": ["test_day", "exam_day", "assessment_date"],
    "seats_left": ["seats_left", "available_seats", "open_seats"],
    "notes": ["notes", "remarks", "comments"],
}


def _norm_header(h: str) -> str:
    return (h or "").strip().lstrip("\ufeff").casefold().replace(" ", "_").replace("-", "_")


def map_headers(
    raw_headers: List[str],
    custom_mapping: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Return dict mapping canonical_key -> original_header_name."""
    norm_to_raw = {_norm_header(h): h for h in raw_headers if h is not None and h.strip()}
    resolved: Dict[str, str] = {}
    if custom_mapping:
        for canonical, supplied in custom_mapping.items():
            ns = _norm_header(supplied)
            if ns in norm_to_raw:
                resolved[canonical] = norm_to_raw[ns]
    for canonical, aliases in DEFAULT_HEADER_ALIASES.items():
        if canonical in resolved:
            continue
        for alias in aliases:
            if alias in norm_to_raw:
                resolved[canonical] = norm_to_raw[alias]
                break
    return resolved


def stream_csv_rows(
    raw_bytes: bytes,
    custom_mapping: Optional[Dict[str, str]] = None,
) -> Tuple[List[str], Dict[str, str], Iterator[Tuple[int, Dict[str, str], Dict[str, str]]]]:
    """Decode UTF-8/BOM/latin-1 safely with newline='' and yield (row_num, canonical_row, raw_row)."""
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1", errors="replace")

    stream = io.StringIO(text, newline="")
    reader = csv.DictReader(stream)
    raw_headers = [h for h in (reader.fieldnames or []) if h is not None]
    header_map = map_headers(raw_headers, custom_mapping)

    def _gen() -> Iterator[Tuple[int, Dict[str, str], Dict[str, str]]]:
        for idx, raw_row in enumerate(reader, start=2):
            if not raw_row or all(not (v or "").strip() for v in raw_row.values()):
                continue
            canon: Dict[str, str] = {}
            for c_key, orig_col in header_map.items():
                canon[c_key] = (raw_row.get(orig_col) or "").strip()
            clean_raw = {k: (v or "").strip() for k, v in raw_row.items() if k is not None}
            yield idx, canon, clean_raw

    return raw_headers, header_map, _gen()


def normalize_attendance_code(
    raw_code: str,
    *,
    present_markers: Optional[List[str]] = None,
    absent_markers: Optional[List[str]] = None,
    custom_codes: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """Normalize raw attendance status string to PRESENT, ABSENT, EXCUSED, or None (unknown)."""
    token = (raw_code or "").strip().upper()
    if not token:
        return None
    if custom_codes and token in {k.upper(): v for k, v in custom_codes.items()}:
        return {k.upper(): v.upper() for k, v in custom_codes.items()}[token]
    p_set = {m.upper() for m in (present_markers or ["P", "Y", "YES", "PRESENT", "1"])}
    a_set = {m.upper() for m in (absent_markers or ["A", "N", "NO", "ABSENT", "0", "AB"])}
    if token in p_set:
        return "PRESENT"
    if token in a_set:
        return "ABSENT"
    if token in {"E", "EXCUSED", "LEAVE", "L"}:
        return "EXCUSED"
    return None
