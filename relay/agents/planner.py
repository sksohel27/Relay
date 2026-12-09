"""Agent 1: Project Planner.

Extracts structured requirements from client briefs and clarification replies,
calls allowlisted deterministic tools (vendor lookup, capacity optimization, payer rule checks,
schedule checks, forecast calculation), records every tool call in the trace, and produces
a validated plan proposal plus targeted clarification questions.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

from relay.agents.llm import calibrate_confidence, invoke_and_validate, load_prompt_template, verify_quote_in_source
from relay.ingestion.email_parser import parse_text_or_email
from relay.rules import evaluate_plan_rules
from relay.schemas import (
    ClarificationQuestion,
    EvidenceRecord,
    ExtractedField,
    PLANNER_ALL_SCALAR_KEYS,
    PLANNER_COMPACT_COMBINED_JSON_SCHEMA,
    PLANNER_FIELD_REPAIR_JSON_SCHEMA,
    PLANNER_JSON_SCHEMA,
    PLANNER_PROFILE_JSON_SCHEMA,
    PLANNER_PROFILE_KEYS,
    PLANNER_TIMELINE_JSON_SCHEMA,
    PLANNER_TIMELINE_KEYS,
    PLANNER_TRACKS_JSON_SCHEMA,
    PlannerOutput,
    TrackRequirement,
    build_planner_fields_schema,
    build_track_attribute_repair_schema,
    validate_planner_combined_payload,
    validate_planner_fields_payload,
    validate_planner_payload,
    validate_planner_tracks_payload,
    validate_track_attribute_repair_payload,
)
from relay.services.model_manager import OllamaModelManager, estimate_gbnf_overhead_tokens, estimate_tokens
from relay.tools.cost_calculator import calculate_plan_forecast
from relay.tools.vendor_optimizer import optimize_vendor_allocations


AGENT_NAME = "ProjectPlannerAgent"
AGENT_VERSION = "1.0.0"
PROMPT_VERSION = "planner.v1.4.0"
SCHEMA_VERSION = "planner.v2"


_MONTH_RE = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_RFC822_ENVELOPE_LINE_RE = re.compile(r"^\s*(?:From|To|Cc|Bcc|Date|Subject|Reply-To|Message-ID|In-Reply-To|Sent)\s*:", re.I)


def _strip_rfc822_envelope_lines(text: str) -> str:
    return "\n".join(ln for ln in (text or "").splitlines() if not _RFC822_ENVELOPE_LINE_RE.match(ln))


def _split_clauses_preserving_dates(text: str) -> List[str]:
    """Split a line/sentence on ; / . / , without splitting commas inside 'Month DD, YYYY' or 'DD Month, YYYY'."""
    if not text:
        return []
    sentinel = "\x00DATECOMMA\x00"
    protected = re.sub(
        rf"\b({_MONTH_RE}\s+\d{{1,2}}(?:st|nd|rd|th)?)\s*,\s*(\d{{4}})\b",
        rf"\1{sentinel}\2",
        text,
        flags=re.I,
    )
    protected = re.sub(
        rf"\b(\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH_RE})\s*,\s*(\d{{4}})\b",
        rf"\1{sentinel}\2",
        protected,
        flags=re.I,
    )
    parts = [p.replace(sentinel, ", ").strip() for p in re.split(r"[.;,]+", protected)]
    return [p for p in parts if p]


def _parse_human_date(text: str, default_year: int = 2026) -> Optional[str]:
    if not text:
        return None
    iso = re.search(r"\b(\d{4})[-/](\d{2})[-/](\d{2})\b", text)
    if iso:
        try:
            return datetime(int(iso.group(1)), int(iso.group(2)), int(iso.group(3))).date().isoformat()
        except ValueError:
            pass
    # Day-first with optional ordinal ("4 January 2027", "4th Jan 2027", "4 Jan, 2027")
    m = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_RE})(?:,?\s+(\d{{4}}))?\b", text, re.I)
    if m:
        day, mon_raw, yr = m.group(1), m.group(2), m.group(3) or str(default_year)
        mon = mon_raw[:3]
        try:
            return datetime.strptime(f"{int(day)} {mon} {yr}", "%d %b %Y").date().isoformat()
        except ValueError:
            pass
    # Month-first with optional ordinal ("January 4, 2027", "Jan 4th 2027")
    m2 = re.search(rf"\b({_MONTH_RE})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?\b", text, re.I)
    if m2:
        mon, day, yr = m2.group(1)[:3], m2.group(2), m2.group(3) or str(default_year)
        try:
            return datetime.strptime(f"{int(day)} {mon} {yr}", "%d %b %Y").date().isoformat()
        except ValueError:
            pass
    # Numeric DD/MM/YYYY or DD-MM-YYYY (with unambiguous MM/DD/YYYY fallback when second number > 12)
    m3 = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", text)
    if m3:
        d_i, m_i, y_i = int(m3.group(1)), int(m3.group(2)), int(m3.group(3))
        if 1 <= m_i <= 12 and 1 <= d_i <= 31:
            try:
                return datetime(y_i, m_i, d_i).date().isoformat()
            except ValueError:
                pass
        elif 1 <= d_i <= 12 and 13 <= m_i <= 31:
            try:
                return datetime(y_i, d_i, m_i).date().isoformat()
            except ValueError:
                pass
    return None


def _month_last_day(year: int, month: int) -> int:
    if month == 12:
        return 31
    return (datetime(year, month + 1, 1) - timedelta(days=1)).day


def _month_name_to_int(mon_raw: str) -> Optional[int]:
    if not mon_raw:
        return None
    try:
        return datetime.strptime(mon_raw.strip()[:3].title(), "%b").month
    except ValueError:
        return None


def _window_for_month_part(part: str, month_num: int, year: int) -> Tuple[str, str]:
    last_d = _month_last_day(year, month_num)
    p = (part or "").strip().casefold()
    if p in {"early", "beginning of", "start of"}:
        s_d, e_d = 1, 10
    elif p == "mid":
        s_d, e_d = 11, 20
    elif p in {"late", "end of"}:
        s_d, e_d = 21, last_d
    else:
        s_d, e_d = 1, last_d
    return (
        datetime(year, month_num, s_d).date().isoformat(),
        datetime(year, month_num, e_d).date().isoformat(),
    )


def extract_temporal_metadata(
    value: Any,
    *,
    quote: str = "",
    default_year: int = 2026,
    doc_date_iso: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Preserve vague temporal expressions as bounded intervals without inventing fake ISO dates."""
    val_str = str(value or "").strip() if value not in (None, "", "unknown") else ""
    q_str = str(quote or "").strip()
    raw = val_str or q_str
    if not raw:
        return None

    def _has_vague_phrase(txt: str) -> bool:
        return bool(
            re.search(
                rf"\b(early|mid|late|end\s+of|beginning\s+of|start\s+of|tentative(?:ly)?|sometime|maybe|tbd|Q[1-4]|first\s+week|second\s+week|third\s+week|fourth\s+week|last\s+week|next\s+week|next\s+month|within\s+\d+\s+weeks?|in\s+\d+\s+weeks?)\b"
                rf"|\b(?:around|approx(?:imately)?)\s+(?:the\s+)?(?:(?:early|mid|late)\s+)?(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}(?:st|nd|rd|th)\b|(?:\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?)?{_MONTH_RE}|Q[1-4]\b|next\s+(?:week|month)\b|(?:end|start|beginning)\s+of\b)",
                txt or "",
                re.I,
            )
        )

    # Exact explicit date check (when neither value nor enclosing quote is vague)
    if val_str and not _has_vague_phrase(val_str):
        iso_v = _parse_human_date(val_str, default_year=default_year)
        if iso_v and not _has_vague_phrase(q_str):
            return {
                "raw_text": raw[:120],
                "precision": "exact",
                "normalized_date": iso_v,
                "interval_start": iso_v,
                "interval_end": iso_v,
                "uncertainty_status": "CONFIRMED",
                "year_explicit": bool(re.search(r"\b20\d{2}\b", raw)),
                "anchor_source": "explicit_date",
            }

    scan = f"{val_str} {q_str}".strip()

    # Cross-month vague range (e.g., "late Jan - early Feb", "late January to early February 2027")
    cross_m = re.search(
        rf"\b(early|mid|late)?\s*({_MONTH_RE})(?:\s+(20\d{{2}}))?\s*(?:-|to|–|or)\s*(early|mid|late)?\s*({_MONTH_RE})(?:\s+(20\d{{2}}))?\b",
        scan,
        re.I,
    )
    if cross_m:
        p1, m1_s, y1_s, p2, m2_s, y2_s = cross_m.groups()
        m1 = _month_name_to_int(m1_s)
        m2 = _month_name_to_int(m2_s)
        if m1 and m2:
            y2 = int(y2_s or y1_s or default_year)
            y1 = int(y1_s or (y2 - 1 if m1 > m2 else y2))
            s1, _ = _window_for_month_part(p1 or "", m1, y1)
            _, e2 = _window_for_month_part(p2 or "", m2, y2)
            return {
                "raw_text": cross_m.group(0).strip(),
                "precision": "multi_month_window",
                "normalized_date": None,
                "interval_start": s1,
                "interval_end": e2,
                "uncertainty_status": "UNCONFIRMED",
                "year_explicit": bool(y1_s or y2_s),
                "anchor_source": "multi_month_range",
            }

    # Quarter expressions ("Q2", "Q2 2027", "first quarter 2027")
    q_m = re.search(r"\b(?:Q([1-4])|(first|second|third|fourth)\s+quarter)(?:\s+(?:of\s+)?(20\d{2}))?\b", scan, re.I)
    if q_m:
        q_idx = int(q_m.group(1)) if q_m.group(1) else {"first": 1, "second": 2, "third": 3, "fourth": 4}[q_m.group(2).casefold()]
        yr = int(q_m.group(3) or default_year)
        sm = (q_idx - 1) * 3 + 1
        em = sm + 2
        return {
            "raw_text": q_m.group(0).strip(),
            "precision": "quarter",
            "normalized_date": None,
            "interval_start": datetime(yr, sm, 1).date().isoformat(),
            "interval_end": datetime(yr, em, _month_last_day(yr, em)).date().isoformat(),
            "uncertainty_status": "UNCONFIRMED",
            "year_explicit": bool(q_m.group(3)),
            "anchor_source": "quarter",
        }

    # Week-of-month ("first week of January", "last week of Feb 2027")
    wk_m = re.search(rf"\b(first|second|third|fourth|last)\s+week\s+of\s+({_MONTH_RE})(?:\s+(20\d{{2}}))?\b", scan, re.I)
    if wk_m:
        ord_w, mon_s, yr_s = wk_m.groups()
        mon = _month_name_to_int(mon_s)
        if mon:
            yr = int(yr_s or default_year)
            last_d = _month_last_day(yr, mon)
            ranges = {"first": (1, 7), "second": (8, 14), "third": (15, 21), "fourth": (22, min(28, last_d)), "last": (max(1, last_d - 6), last_d)}
            sd, ed = ranges[ord_w.casefold()]
            return {
                "raw_text": wk_m.group(0).strip(),
                "precision": "week_of_month",
                "normalized_date": None,
                "interval_start": datetime(yr, mon, sd).date().isoformat(),
                "interval_end": datetime(yr, mon, ed).date().isoformat(),
                "uncertainty_status": "UNCONFIRMED",
                "year_explicit": bool(yr_s),
                "anchor_source": "week_of_month",
            }

    # Month part ("early January", "mid Feb 2027", "end of March")
    part_m = re.search(rf"\b(early|mid|late|end\s+of|beginning\s+of|start\s+of)\s+({_MONTH_RE})(?:,?\s+(20\d{{2}}))?\b", scan, re.I)
    if part_m:
        part_s, mon_s, yr_s = part_m.groups()
        mon = _month_name_to_int(mon_s)
        if mon:
            yr = int(yr_s or default_year)
            s_iso, e_iso = _window_for_month_part(part_s, mon, yr)
            return {
                "raw_text": part_m.group(0).strip(),
                "precision": "part_of_month",
                "normalized_date": None,
                "interval_start": s_iso,
                "interval_end": e_iso,
                "uncertainty_status": "UNCONFIRMED",
                "year_explicit": bool(yr_s),
                "anchor_source": "month_part",
            }

    # Relative timeframes ("next week", "next month", "within 2 weeks")
    rel_m = re.search(r"\b(next\s+week|next\s+month|(?:within|in)\s+(\d{1,2})\s+weeks?)\b", scan, re.I)
    if rel_m:
        anchor_d = None
        if doc_date_iso:
            try:
                anchor_d = datetime.fromisoformat(doc_date_iso[:10]).date()
            except ValueError:
                anchor_d = None
        s_iso = e_iso = None
        if anchor_d is not None:
            txt_l = rel_m.group(0).casefold()
            if "next week" in txt_l:
                days_ahead = (7 - anchor_d.weekday()) % 7 or 7
                sd = anchor_d + timedelta(days=days_ahead)
                ed = sd + timedelta(days=6)
                s_iso, e_iso = sd.isoformat(), ed.isoformat()
            elif "next month" in txt_l:
                nm = anchor_d.month + 1 if anchor_d.month < 12 else 1
                ny = anchor_d.year if anchor_d.month < 12 else anchor_d.year + 1
                s_iso = datetime(ny, nm, 1).date().isoformat()
                e_iso = datetime(ny, nm, _month_last_day(ny, nm)).date().isoformat()
            elif rel_m.group(2):
                wks = int(rel_m.group(2))
                s_iso = anchor_d.isoformat()
                e_iso = (anchor_d + timedelta(days=7 * wks)).isoformat()
        return {
            "raw_text": rel_m.group(0).strip(),
            "precision": "relative",
            "normalized_date": None,
            "interval_start": s_iso,
            "interval_end": e_iso,
            "uncertainty_status": "UNCONFIRMED",
            "year_explicit": False,
            "anchor_source": "document_date" if s_iso else "relative_unanchored",
        }

    # Bare month without day ("in February", "January 2027")
    mon_only = re.search(rf"\b({_MONTH_RE})(?:,?\s+(20\d{{2}}))?\b", val_str, re.I)
    if mon_only and not _parse_human_date(val_str, default_year=default_year):
        mon = _month_name_to_int(mon_only.group(1))
        if mon:
            yr = int(mon_only.group(2) or default_year)
            return {
                "raw_text": val_str[:120],
                "precision": "month",
                "normalized_date": None,
                "interval_start": datetime(yr, mon, 1).date().isoformat(),
                "interval_end": datetime(yr, mon, _month_last_day(yr, mon)).date().isoformat(),
                "uncertainty_status": "UNCONFIRMED",
                "year_explicit": bool(mon_only.group(2)),
                "anchor_source": "month_only",
            }
    return None


def _interval_contains_date(tmeta: Optional[Dict[str, Any]], cand_iso: Optional[str]) -> Optional[bool]:
    """Check whether exact ISO date `cand_iso` refines/falls inside an unconfirmed temporal interval."""
    if not isinstance(tmeta, dict) or not cand_iso or not re.match(r"^\d{4}-\d{2}-\d{2}$", str(cand_iso)):
        return None
    i_s = tmeta.get("interval_start")
    i_e = tmeta.get("interval_end")
    if not (isinstance(i_s, str) and isinstance(i_e, str) and len(i_s) == 10 and len(i_e) == 10):
        return None
    if i_s <= cand_iso <= i_e:
        return True
    # If the prior vague window lacked an explicit year ("early January" extracted under default_year=2026)
    # and the clarified exact date is in early Jan of the following year (e.g., 2027-01-05), compare projected year!
    if not tmeta.get("year_explicit", True):
        try:
            d_cand = datetime.fromisoformat(cand_iso).date()
            d_s = datetime.fromisoformat(i_s).date()
            d_e = datetime.fromisoformat(i_e).date()
            if abs(d_cand.year - d_s.year) <= 1 and d_s.year == d_e.year:
                proj_s = datetime(d_cand.year, d_s.month, min(d_s.day, _month_last_day(d_cand.year, d_s.month))).date()
                proj_e = datetime(d_cand.year, d_e.month, min(d_e.day, _month_last_day(d_cand.year, d_e.month))).date()
                return proj_s <= d_cand <= proj_e
        except ValueError:
            pass
    return False


def extract_shift_policy_answer(text: str) -> Optional[str]:
    """Extract verbatim shift timing/policy confirmation when a reply answers an operational shift query."""
    if not text:
        return None
    clean_body = _strip_rfc822_envelope_lines(text)
    matched: List[str] = []
    for ln in [x.strip() for x in clean_body.splitlines() if x.strip()]:
        if "?" in ln:
            continue
        low = ln.casefold()
        if re.search(r"\b(?:night|rotational|day|graveyard)?\s*shifts?\b", low) and re.search(
            r"\b(?:\d{1,2}(?::\d{2})?\s*(?:am|pm)|hrs?|hours?|mandatory|compulsory|optional|not\s+required|no\s+night\s+shift|allowance|policy|confirmed|applicable)\b",
            low,
        ):
            matched.append(ln)
    return " ".join(matched)[:300] if matched else None


def _generic_deterministic_brief_parse(
    brief_text: str,
    *,
    known_skills: List[str],
    known_vendors: List[str],
    known_cities: List[str],
    doc_id: Optional[int] = None,
    default_year: int = 2026,
) -> PlannerOutput:
    """Generic rule-based parser used ONLY as a declared fallback when local Ollama is offline.

    Never hard-codes client names, trainee names, vendor names, or dataset-specific answers;
    reads available skills, vendors, and cities strictly from the live database catalog.
    """
    parsed_email = parse_text_or_email(brief_text.encode("utf-8"), ext=".txt", default_year=default_year)
    effective_body = parsed_email.body_text or parsed_email.authoritative_text or brief_text
    lines = [ln.strip() for ln in effective_body.splitlines() if ln.strip()]
    body_lines = [ln for ln in lines if not _RFC822_ENVELOPE_LINE_RE.match(ln)]
    body_text = "\n".join(body_lines)
    low_body = body_text.casefold()

    # Client name from signature, explicit "Client:" line, or sender email domain (generic!)
    client_name_val = None
    client_quote = ""
    client_status = "UNKNOWN"
    explicit_client_m = re.search(r"^\s*[-*•]?\s*Client(?:\s+Name)?\s*:\s*([A-Z][A-Za-z0-9 &.-]{1,50}?)(?:\s*,|\s*$)", body_text, re.M)
    sig_m = re.search(r"(?:Head of [^,\n]+|Manager|Director|Lead|HR|VP)[^,\n]*,\s*([A-Z][A-Za-z0-9 &.-]{2,40})", body_text)
    if explicit_client_m:
        client_name_val = explicit_client_m.group(1).strip()
        client_quote = explicit_client_m.group(0).strip()
        client_status = "KNOWN"
    elif sig_m:
        client_name_val = sig_m.group(1).strip()
        client_quote = sig_m.group(0).strip()
        client_status = "KNOWN"
    elif parsed_email.signature_text:
        sig_lines = [s.strip() for s in parsed_email.signature_text.splitlines() if s.strip()]
        greeting_pat = re.compile(r"^(?:thanks|regards|best\s+regards|warm\s+regards|kind\s+regards|sincerely|cheers|--+|---+)[,!.]?$", re.I)
        sender_tokens = {tok.casefold() for tok in (parsed_email.sender_name or "").split() if len(tok) >= 2}
        cand_lines = [
            s for s in sig_lines
            if not greeting_pat.match(s)
            and "@" not in s
            and not re.search(r"\d{5,}", s)
            and (not parsed_email.sender_name or s.casefold() != parsed_email.sender_name.casefold())
            and not (len(s.split()) == 1 and s.casefold() in sender_tokens)
        ]
        if cand_lines:
            org_cand = cand_lines[-1].strip(" ,.")
            if 1 <= len(org_cand.split()) <= 5 and re.match(r"^[A-Z][A-Za-z0-9&.-]*(?:\s+[A-Z][A-Za-z0-9&.-]*){0,4}$", org_cand):
                client_name_val = org_cand
                client_quote = org_cand
                client_status = "KNOWN"
    if not client_name_val and parsed_email.sender_email and "@" in parsed_email.sender_email:
        dom = parsed_email.sender_email.split("@", 1)[1].split(".")[0]
        parts = [p.capitalize() for p in re.split(r"[-_]+", dom) if p]
        client_name_val = " ".join(parts) if parts else dom
        client_quote = parsed_email.headers.get("from", parsed_email.sender_email)
        client_status = "INFERRED"

    # Role title (normalized cleanly without leading prepositions or greeting/email filler)
    role_val = None
    role_quote = ""
    _non_role_pat = re.compile(
        r"^(?:around|approx|about|\d+|your\s+(?:email|mail|reply|message|time|support|help|team)|"
        r"our\s+(?:confirmed|audit|auditors|client)|all\s+\d+|any\s+training|this\s+(?:batch|cohort|project))\b|"
        r"\b(?:email|mail|reply|message|certification|fees?|allowance|confirmation)$",
        re.I,
    )
    role_pat = re.compile(
        r"(?:for\s+(?:our\s+|the\s+)?|hiring\s+(?:for\s+)?|looking\s+for\s+)([A-Za-z][A-Za-z0-9 /& -]{2,50}?)(?:\s+(?:roles?|positions?|team)\b|(?=(?:\s+(?:at|in|with|starting|from)\b|\s*(?:,|\.|$))))",
        re.I,
    )
    for role_m in role_pat.finditer(body_text):
        prefix_ctx = body_text[max(0, role_m.start() - 18) : role_m.start()].casefold()
        if re.search(r"\b(?:thank\s+you|thanks|pay(?:ing)?|required|mandatory)\s*$", prefix_ctx):
            continue
        raw_role = role_m.group(1).strip(" ,.-:")
        if raw_role and not _non_role_pat.search(raw_role):
            role_quote = role_m.group(0).strip()
            # Title-case lower-case phrases like "billing back-office" while preserving intentional casing
            role_val = raw_role.title() if raw_role.islower() else raw_role
            break
    if not role_val and parsed_email.subject and not re.match(r"^(?:re|fwd?)\s*:", parsed_email.subject.strip(), re.I):
        subj_clean = parsed_email.subject.strip()
        role_val = subj_clean
        role_quote = f"Subject: {parsed_email.subject}"

    # Location: preserve worksite + city specificity when stated (e.g., "<Worksite> hub, <City>")
    loc_val = None
    loc_quote = ""
    _non_geo_cities = {"online", "remote", "virtual", "hybrid", "(online)", "tbd", "unknown"}
    search_lines = list(body_lines) + [ln for ln in lines if ln not in body_lines]
    for city in sorted(set(known_cities), key=len, reverse=True):
        if not city or city.startswith("(") or city.strip().casefold() in _non_geo_cities:
            continue
        cm = re.search(rf"\b{re.escape(city)}\b", brief_text, re.I)
        if cm:
            loc_val = city
            for ln in search_lines:
                if city.casefold() in ln.casefold():
                    if not loc_quote:
                        loc_quote = ln[:160]
                    # Check if a specific worksite precedes ", <City>" on the same line
                    ws_m = re.search(
                        rf"\b([A-Z][A-Za-z0-9-]*(?:\s+[A-Za-z0-9-]+){{0,3}}\s+(?:hub|plant|campus|office|center|centre|park|warehouse|unit|site|facility))\s*,\s*{re.escape(city)}\b",
                        ln,
                        re.I,
                    )
                    if ws_m:
                        loc_val = ws_m.group(0).strip()
                        loc_quote = ln[:160]
                        break
            break
    if not loc_val:
        lm = re.search(r"\b(?:in|at)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b", body_text)
        if lm:
            loc_val = lm.group(1)
            loc_quote = lm.group(0)

    # Headcount: distinguish exact vs approximate ("around 15", "~15", "approx 15", "15-20")
    hc_val: Optional[int] = None
    hc_status = "UNKNOWN"
    hc_quote = ""
    approx_m = re.search(r"\b(around|approx(?:imately)?|about|roughly|nearly|~)\s+(\d{1,4})\s+(?:trainees?|freshers?|candidates?|people|associates?|profiles?)", low_body)
    range_m = re.search(r"\b(\d{1,4})\s*[-–to]+\s*(\d{1,4})\s+(?:trainees?|freshers?|candidates?|people|associates?)", low_body)
    exact_m = re.search(r"\b(\d{1,4})\s+(?:trainees?|freshers?|candidates?|people|associates?|profiles?)\b", low_body)
    if approx_m:
        hc_val = int(approx_m.group(2))
        hc_status = "UNCONFIRMED"
        hc_quote = approx_m.group(0)
    elif range_m:
        hc_val = int(range_m.group(2))
        hc_status = "UNCONFIRMED"
        hc_quote = range_m.group(0)
    elif exact_m:
        hc_val = int(exact_m.group(1))
        hc_status = "KNOWN"
        hc_quote = exact_m.group(0)

    # Employment work_mode vs training_mode_preference
    work_mode_val = "unknown"
    work_mode_status = "UNKNOWN"
    work_mode_quote = ""
    if re.search(r"\b(work\s+on[- ]?site|on[- ]?site|in[- ]?office\s+role)\b", low_body):
        m = re.search(r"[^.\n]*(?:on[- ]?site|in[- ]?office)[^.\n]*", body_text, re.I)
        work_mode_val = "on_site"
        work_mode_status = "KNOWN"
        work_mode_quote = m.group(0).strip() if m else "on-site"
    elif re.search(r"\b(work\s+(?:off[- ]?site|remotely)|remote\s+role|off[- ]?site|online\s+in)\b", low_body):
        m = re.search(r"[^.\n]*(?:off[- ]?site|remote|online)[^.\n]*", body_text, re.I)
        work_mode_val = "off_site"
        work_mode_status = "KNOWN"
        work_mode_quote = m.group(0).strip() if m else "off-site"
    elif re.search(r"\bhybrid\b", low_body):
        work_mode_val = "hybrid"
        work_mode_status = "KNOWN"
        work_mode_quote = "hybrid"

    tmode_val = "unknown"
    tmode_status = "UNKNOWN"
    tmode_quote = ""
    if re.search(r"\b(?:classroom(?:[- ]based)?(?:\s+training)?|in[- ]person\s+training|offline\s+training)\b", low_body):
        m = re.search(r"[^.\n]*(?:classroom|in[- ]?person|offline\s+training)[^.\n]*", body_text, re.I)
        tmode_val = "classroom"
        tmode_status = "KNOWN"
        tmode_quote = m.group(0).strip() if m else "classroom"
    elif re.search(r"\b(?:(?:online|virtual|live\s+remote)(?:[- ]based)?\s+training|online\s+delivery)\b", low_body):
        m = re.search(r"[^.\n]*(?:online|virtual)[^.\n]*", body_text, re.I)
        tmode_val = "online"
        tmode_status = "KNOWN"
        tmode_quote = m.group(0).strip() if m else "online"

    # Preferred vendor (generic scan against live vendor catalog names)
    pref_vendor_val = None
    pref_vendor_quote = ""
    for vname in known_vendors:
        short = vname.split()[0]
        if len(short) >= 4 and re.search(rf"\b{re.escape(short)}\b", body_text, re.I):
            pref_vendor_val = vname
            for ln in body_lines:
                if short.casefold() in ln.casefold():
                    pref_vendor_quote = ln[:160]
                    break
            break

    # Milestone dates (ignores RFC-822 Date headers and preserves commas inside 'Month DD, YYYY')
    def _extract_date_field(keywords: List[str]) -> ExtractedField:
        kw_pats = [re.compile(rf"\b{re.escape(k.strip())}\b", re.I) for k in keywords if k.strip()]
        for ln in body_lines:
            for sub in _split_clauses_preserving_dates(ln):
                if any(kp.search(sub.casefold()) for kp in kw_pats):
                    d = _parse_human_date(sub, default_year=default_year)
                    _temporal_unc = re.search(
                        rf"\b(?:tentative(?:ly)?|maybe|sometime|tbd)\b"
                        rf"|\b(?:around|approx(?:imately)?)\s+(?:the\s+)?(?:(?:early|mid|late)\s+)?(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}(?:st|nd|rd|th)\b|(?:\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?)?{_MONTH_RE}|Q[1-4]\b|next\s+(?:week|month)\b|(?:end|start|beginning)\s+of\b)",
                        sub,
                        re.I,
                    )
                    if d and not _temporal_unc:
                        tm = extract_temporal_metadata(d, quote=sub.strip()[:160], default_year=default_year, doc_date_iso=parsed_email.document_date_iso)
                        return ExtractedField(
                            value=d, extraction_status="KNOWN", source_document_id=doc_id,
                            supporting_quote=sub.strip()[:160], confidence_estimate=0.92,
                            validation_status="VERIFIED",
                            temporal_metadata=tm,
                        )
                    # Check vague date / window ("early Jan", "late Jan - early Feb", "Q2", "first week of Jan", "next week")
                    vm = re.search(
                        rf"\b(?:early|mid|late|end\s+of|beginning\s+of|start\s+of)\s+{_MONTH_RE}(?:\s+20\d{{2}})?(?:\s*(?:-|to|–|or)\s*(?:early|mid|late)?\s*{_MONTH_RE}(?:\s+20\d{{2}})?)?\b"
                        rf"|\b(?:Q[1-4]|(?:first|second|third|fourth)\s+quarter)(?:\s+(?:of\s+)?20\d{{2}})?\b"
                        rf"|\b(?:first|second|third|fourth|last)\s+week\s+of\s+{_MONTH_RE}(?:\s+20\d{{2}})?\b"
                        rf"|\b(?:next\s+week|next\s+month|(?:within|in)\s+\d{{1,2}}\s+weeks?)\b",
                        sub,
                        re.I,
                    )
                    if vm:
                        vraw = vm.group(0).strip()
                        tm = extract_temporal_metadata(vraw, quote=sub.strip()[:160], default_year=default_year, doc_date_iso=parsed_email.document_date_iso)
                        return ExtractedField(
                            value=vraw, extraction_status="UNCONFIRMED", source_document_id=doc_id,
                            supporting_quote=sub.strip()[:160], confidence_estimate=0.65,
                            validation_status="NEEDS_CLARIFICATION", review_required=True,
                            temporal_metadata=tm,
                        )
        return ExtractedField(value=None, extraction_status="UNKNOWN", source_document_id=doc_id, review_required=True)

    start_f = _extract_date_field(["training to start", "training starts", "training start", "starts", "start", "starting", "commence", "kickoff", "kick off", "begin"])
    interview_f = _extract_date_field(["interview", "interviews", "assessment"])
    offer_f = _extract_date_field(["offer", "offers", "rollout"])
    joining_f = _extract_date_field(["joining", "join", "onboard", "onboarding"])

    tracks: List[TrackRequirement] = []
    contradictions: List[str] = []
    sig_map = _extract_source_track_signals(
        body_text,
        known_skills=known_skills,
        client_name=client_name_val,
    )
    has_global_cert_unc = bool(_CERT_UNCERTAIN_RE.search(low_body))
    all_blocking_scalars_known = (
        hc_status == "KNOWN"
        and bool(hc_val)
        and bool(loc_val)
        and start_f.extraction_status == "KNOWN"
        and interview_f.extraction_status == "KNOWN"
    )
    for sk in sorted(set(known_skills)):
        sig = sig_map.get(sk.casefold())
        if not sig or not sig.get("matched_clauses"):
            continue
        for c_msg in sig.get("contradictions") or []:
            if c_msg not in contradictions:
                contradictions.append(c_msg)
        if sig["has_train_excl"] and not sig["has_train_mand"]:
            req_q = sig.get("requirement_quote") or sig["best_quote"]
            tracks.append(TrackRequirement(
                skill=sk, required=False, payer="UNKNOWN", payer_status="KNOWN",
                certification_required=None, certification_status="KNOWN",
                supporting_quote=req_q[:180], confidence_estimate=0.92,
                notes="Explicitly excluded by client brief.",
                requirement_scope="NOT_REQUIRED",
                certification_scope="NONE",
                source_document_id=doc_id,
                evidence_records=[build_evidence_record(
                    field_name=f"track:{sk}.required",
                    supporting_quote=req_q,
                    source_text=brief_text,
                    source_document_id=doc_id,
                    extraction_method="deterministic",
                )] if req_q else [],
                evidence_by_attribute={"required": req_q[:240]} if req_q else {},
            ))
            continue

        detected_payers = sig["detected_payers"]
        payer = "UNKNOWN"
        payer_status = "UNKNOWN"
        if len(detected_payers) > 1:
            payer = "UNKNOWN"
            payer_status = "CONFLICTED"
        elif len(detected_payers) == 1:
            payer = detected_payers[0]
            payer_status = "KNOWN"

        cert_req: Optional[bool] = sig["cert_req"]
        cert_status = sig["cert_status"]
        cert_scope = sig["cert_scope"]
        cert_count = sig["cert_count"]

        has_mand = sig["has_train_mand"] or (payer_status == "KNOWN") or (cert_req is True and cert_status == "KNOWN")
        has_opt = sig["has_train_opt"]
        if (has_opt or sig["has_train_unc"]) and not has_mand:
            track_required: Optional[bool] = None
            req_scope = "PROPOSED"
        else:
            track_required = True
            req_scope = "REQUIRED"

        if (
            cert_req is None
            and cert_status == "UNKNOWN"
            and not has_global_cert_unc
            and track_required is True
            and payer_status == "KNOWN"
            and all_blocking_scalars_known
        ):
            cert_req = False
            cert_status = "INFERRED"
            cert_scope = "NONE"

        ev_attr: Dict[str, Any] = {}
        ev_recs: List[EvidenceRecord] = []
        for attr_name, q_key in (("required", "requirement_quote"), ("payer", "payer_quote"), ("certification", "certification_quote")):
            q_txt = str(sig.get(q_key) or "").strip()
            if q_txt:
                ev_attr[attr_name] = q_txt[:240]
                ev_recs.append(build_evidence_record(
                    field_name=f"track:{sk}.{attr_name}",
                    supporting_quote=q_txt,
                    source_text=brief_text,
                    source_document_id=doc_id,
                    extraction_method="deterministic",
                ))
        best_q = str(sig.get("best_quote") or "")[:180]
        cl = " ".join(sig["matched_clauses"]).casefold()
        explicit_name = bool(re.search(rf"\b{re.escape(sk.casefold())}\b", cl))
        tracks.append(TrackRequirement(
            skill=sk,
            required=track_required,
            payer=payer,
            payer_status=payer_status,
            certification_required=cert_req,
            certification_status=cert_status,
            supporting_quote=best_q,
            confidence_estimate=0.92 if (explicit_name and track_required is True) else 0.70,
            notes=(
                "Mentioned as a desired capability — confirm whether formal training is mandatory."
                if track_required is None
                else ("" if explicit_name else f"Inferred from phrase: {best_q[:80]}")
            ),
            requirement_scope=req_scope,
            certification_scope=cert_scope,
            certification_count=cert_count,
            certification_payer=sig.get("cert_payer"),
            source_document_id=doc_id,
            evidence_records=ev_recs,
            evidence_by_attribute=ev_attr,
        ))

    # Extract any direct questions posed by the client
    client_questions = [ln for ln in body_lines if "?" in ln]

    # Build missing fields & targeted clarification questions
    missing: List[str] = []
    questions: List[ClarificationQuestion] = []

    if hc_status != "KNOWN" or not hc_val:
        missing.append("headcount")
        questions.append(ClarificationQuestion(
            field_key="headcount",
            priority="CRITICAL",
            question=(
                f"You mentioned '{hc_quote or 'an approximate cohort size'}' — could you please confirm the exact number of trainees required?"
            ),
            reason="Vendor seat allocation requires confirmed headcount.",
        ))
    if not loc_val:
        missing.append("location")
        questions.append(ClarificationQuestion(
            field_key="location",
            priority="HIGH",
            question="Which city/hub will this batch be trained and deployed in?",
            reason="Required to match classroom vendor availability.",
        ))
    if work_mode_status != "KNOWN":
        missing.append("work_mode")
        questions.append(ClarificationQuestion(
            field_key="work_mode",
            priority="MEDIUM",
            question="Will the trainees work on-site, off-site (remote), or hybrid after joining?",
            reason="Brief does not specify employment work mode.",
        ))
    if tmode_status != "KNOWN":
        missing.append("training_mode_preference")
        questions.append(ClarificationQuestion(
            field_key="training_mode_preference",
            priority="MEDIUM",
            question="Do you prefer classroom or online training delivery (or either)?",
            reason="Helps rank local classroom vs online vendors.",
        ))
    if start_f.extraction_status != "KNOWN":
        missing.append("start_date")
        if start_f.value:
            q_start = (
                f"You mentioned '{start_f.value}' — could you confirm the exact calendar date (YYYY-MM-DD) "
                "and clarify whether this refers to training start or employment/joining commencement?"
            )
            r_start = "Vague start date lacks exact calendar date and milestone type (training start vs joining date)."
        else:
            q_start = "Could you confirm the exact target training start date (YYYY-MM-DD)?"
            r_start = "Required to book vendor batch start window."
        questions.append(ClarificationQuestion(
            field_key="start_date",
            priority="CRITICAL",
            question=q_start,
            reason=r_start,
        ))
    if interview_f.extraction_status != "KNOWN":
        missing.append("interview_date")
        questions.append(ClarificationQuestion(
            field_key="interview_date",
            priority="HIGH",
            question="What is the target client interview date (plus offer and joining dates, if known)?",
            reason="Needed to verify vendor training & certification complete before interviews.",
        ))
    for t in tracks:
        if t.required is False:
            continue
        if t.payer == "UNKNOWN" or t.payer_status in {"UNKNOWN", "CONFLICTED"}:
            missing.append(f"payer:{t.skill}")
            questions.append(ClarificationQuestion(
                field_key=f"payer:{t.skill}",
                priority="CRITICAL",
                question=(
                    f"Who will pay for {t.skill} training (Client, ABC Corp, or Trainee — note trainee-paid requires fee ≤ ₹3,000 and written consent)?"
                ),
                reason="Policy PR-01 requires exactly one confirmed payer per training track.",
            ))
        if t.certification_required is None or t.certification_status == "UNCONFIRMED":
            missing.append(f"certification:{t.skill}")
            questions.append(ClarificationQuestion(
                field_key=f"certification:{t.skill}",
                priority="HIGH",
                question=f"Is formal certification mandatory for {t.skill}, and if only for some trainees, exactly how many?",
                reason="Affects vendor eligibility, exam dates, and certification fee payer (PR-04).",
            ))
    if not any(t.skill.casefold() == "logic" for t in tracks) and len(missing) >= 2:
        questions.append(ClarificationQuestion(
            field_key="track:Logic",
            priority="LOW",
            question="Is Logic / aptitude training required for this batch, or only the skills noted above?",
            reason="Brief did not mention Logic training explicitly.",
        ))
    if client_questions:
        questions.append(ClarificationQuestion(
            field_key="client_query_shift",
            priority="MEDIUM",
            question=f"Regarding your question ('{client_questions[0][:90]}'), please confirm exact shift timings and allowance details so we can confirm trainee availability.",
            reason="Client posed an open operational question requiring details.",
        ))

    return PlannerOutput(
        client_name=ExtractedField(
            value=client_name_val, extraction_status=client_status, source_document_id=doc_id,
            supporting_quote=client_quote, confidence_estimate=0.9 if client_status == "KNOWN" else 0.72,
            validation_status="VERIFIED" if client_name_val else "MISSING",
        ),
        contact_name=ExtractedField(
            value=parsed_email.sender_name, extraction_status="KNOWN" if parsed_email.sender_name else "UNKNOWN",
            source_document_id=doc_id, supporting_quote=parsed_email.headers.get("from", ""),
            confidence_estimate=0.95 if parsed_email.sender_name else 0.0,
            validation_status="VERIFIED" if parsed_email.sender_name else "MISSING",
        ),
        contact_email=ExtractedField(
            value=parsed_email.sender_email, extraction_status="KNOWN" if parsed_email.sender_email else "UNKNOWN",
            source_document_id=doc_id, supporting_quote=parsed_email.headers.get("from", ""),
            confidence_estimate=0.98 if parsed_email.sender_email else 0.0,
            validation_status="VERIFIED" if parsed_email.sender_email else "MISSING",
        ),
        role_title=ExtractedField(
            value=role_val, extraction_status="KNOWN" if role_val else "UNKNOWN",
            source_document_id=doc_id, supporting_quote=role_quote,
            confidence_estimate=0.85 if role_val else 0.0,
            validation_status="VERIFIED" if role_val else "MISSING",
        ),
        location=ExtractedField(
            value=loc_val, extraction_status="KNOWN" if loc_val else "UNKNOWN",
            source_document_id=doc_id, supporting_quote=loc_quote,
            confidence_estimate=0.92 if loc_val else 0.0,
            validation_status="VERIFIED" if loc_val else "MISSING",
        ),
        headcount=ExtractedField(
            value=hc_val, extraction_status=hc_status, source_document_id=doc_id,
            supporting_quote=hc_quote, confidence_estimate=0.94 if hc_status == "KNOWN" else (0.62 if hc_val else 0.0),
            validation_status="VERIFIED" if hc_status == "KNOWN" else "NEEDS_CLARIFICATION",
            review_required=(hc_status != "KNOWN"),
        ),
        work_mode=ExtractedField(
            value=work_mode_val, extraction_status=work_mode_status, source_document_id=doc_id,
            supporting_quote=work_mode_quote, confidence_estimate=0.90 if work_mode_status == "KNOWN" else 0.0,
            validation_status="VERIFIED" if work_mode_status == "KNOWN" else "MISSING",
            review_required=(work_mode_status != "KNOWN"),
        ),
        training_mode_preference=ExtractedField(
            value=tmode_val, extraction_status=tmode_status, source_document_id=doc_id,
            supporting_quote=tmode_quote, confidence_estimate=0.88 if tmode_status == "KNOWN" else 0.0,
            validation_status="VERIFIED" if tmode_status == "KNOWN" else "MISSING",
        ),
        preferred_vendor=ExtractedField(
            value=pref_vendor_val, extraction_status="KNOWN" if pref_vendor_val else "UNKNOWN",
            source_document_id=doc_id, supporting_quote=pref_vendor_quote,
            confidence_estimate=0.88 if pref_vendor_val else 0.0,
            validation_status="VERIFIED" if pref_vendor_val else "NOT_SPECIFIED",
        ),
        start_date=start_f,
        interview_date=interview_f,
        offer_date=offer_f,
        joining_date=joining_f,
        tracks=tracks,
        missing_fields=missing,
        contradictions=contradictions,
        clarification_questions=questions,
        client_questions=client_questions,
        explanation=(
            f"Extracted {len([t for t in tracks if t.required is not False])} required track(s), "
            f"{len(missing)} missing/unconfirmed field(s), {len(contradictions)} contradiction(s) via deterministic fallback parser (Ollama offline)."
        ),
    )


_SCALAR_FIELD_KEYS = (
    "client_name",
    "contact_name",
    "contact_email",
    "role_title",
    "location",
    "headcount",
    "work_mode",
    "training_mode_preference",
    "preferred_vendor",
    "start_date",
    "interview_date",
    "offer_date",
    "joining_date",
)

_HUMAN_QUESTION_TEMPLATES: Dict[str, Tuple[str, str, str]] = {
    "client_name": ("Could you confirm the legal client organization name for this project?", "CRITICAL", "Required for project identification and approvals."),
    "contact_name": ("Who is the primary client contact person for approvals and daily status updates?", "MEDIUM", "Needed for accurate communication routing."),
    "contact_email": ("What email address should receive client clarification requests and status summaries?", "MEDIUM", "Needed for verified client communication."),
    "role_title": ("What is the target job role or batch title for these trainees?", "MEDIUM", "Clarifies hiring profile and reporting label."),
    "location": ("Which city or work location is this trainee batch for?", "CRITICAL", "Required to match eligible on-site vendor batches."),
    "headcount": ("What is the exact number of trainees to be trained in this batch?", "CRITICAL", "Exact count is required to check vendor seat availability and calculate fees."),
    "work_mode": ("Will these trainees work on-site, off-site (remote), or hybrid after training?", "HIGH", "Distinguishes employment work mode from training delivery mode."),
    "training_mode_preference": ("Do you prefer classroom (in-person) or online training delivery?", "MEDIUM", "Guides vendor batch selection."),
    "preferred_vendor": ("Do you have a preferred training vendor for any skill track?", "LOW", "Optional preference; optimizer checks feasibility."),
    "vendor": ("Do you have a specific preferred training vendor, or should we select the optimal feasible vendor?", "LOW", "Optional vendor preference."),
    "start_date": ("What is the exact training start date (YYYY-MM-DD)?", "CRITICAL", "Required to verify vendor batch schedules."),
    "interview_date": ("What is the target client interview date (YYYY-MM-DD)?", "CRITICAL", "All required training tracks must finish before client interviews."),
    "offer_date": ("What is the target offer rollout date (if finalized)?", "LOW", "Optional downstream milestone."),
    "joining_date": ("What is the target onboarding / joining date (if finalized)?", "LOW", "Optional downstream milestone."),
    "payer": ("Who will pay for each required training track (Client, ABC Corp, or Trainee)?", "CRITICAL", "Rule PR-01 requires exactly one explicit payer per training track."),
    "certification_required": ("Is formal certification exam required for each training track (Yes or No)?", "HIGH", "Determines eligible certification vendors and exam fee forecast (Rule PR-04)."),
    "tracks": ("Which training skill tracks are mandatory for this batch?", "CRITICAL", "At least one confirmed training track is required to build a plan."),
}

_INTERNAL_NOISE_KEYS = {"existing_confirmed", "prior_summary", "available_skills", "available_cities", "policy_version", "context"}


def normalize_field_value(field_key: str, value: Any, default_year: int = 2026) -> Any:
    """Normalize equivalent surface forms so matching facts are never flagged as conflicts."""
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    if field_key == "headcount":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value)
        m = re.search(r"\b(\d{1,5})\b", s)
        return int(m.group(1)) if m else s.casefold()
    if field_key == "work_mode":
        low = re.sub(r"[\s_-]+", "_", s.casefold()).strip("_")
        if low in {"on_site", "onsite", "in_office", "office", "classroom"}:
            return "on_site"
        if low in {"off_site", "offsite", "remote", "wfh", "online"}:
            return "off_site"
        if low == "hybrid":
            return "hybrid"
        return low
    if field_key == "training_mode_preference":
        low = re.sub(r"[\s_-]+", "_", s.casefold()).strip("_")
        if low in {"classroom", "in_person", "on_site", "onsite", "offline"}:
            return "classroom"
        if low in {"online", "virtual", "remote", "live_online"}:
            return "online"
        return low
    if field_key in {"start_date", "interview_date", "offer_date", "joining_date"}:
        parsed = _parse_human_date(s, default_year=default_year)
        return parsed or s.casefold()
    if field_key == "contact_email":
        return s.casefold()
    return " ".join(s.casefold().split())


def values_equivalent(field_key: str, a: Any, b: Any, default_year: int = 2026) -> bool:
    """True when two requirement values represent the same normalized fact."""
    na = normalize_field_value(field_key, a, default_year=default_year)
    nb = normalize_field_value(field_key, b, default_year=default_year)
    if na is None and nb is None:
        return True
    if na is None or nb is None:
        return False
    return na == nb


def humanize_clarification_question(field_key: str, raw_question: str = "", reason: str = "") -> Tuple[str, str]:
    """Guarantee every clarification question is readable English — never a raw internal field key."""
    fk = (field_key or "").strip()
    fk_low = fk.casefold()
    q = (raw_question or "").strip()
    rsn = (reason or "").strip()

    # Check if raw_question is actually just a bare internal key or 1-2 snake_case words without a question mark
    is_raw_key = (
        not q
        or q.casefold() == fk_low
        or (len(q.split()) <= 2 and ("_" in q or ":" in q or q.casefold() in _HUMAN_QUESTION_TEMPLATES))
        or (len(q) < 14 and "?" not in q)
    )
    if not is_raw_key:
        if not q.endswith("?"):
            q = q.rstrip(".") + "?"
        return q, rsn

    if ":" in fk:
        prefix, skill = fk.split(":", 1)
        p_low = prefix.strip().casefold()
        sk = skill.strip()
        if p_low in {"payer", "track_payer"}:
            return (
                f"Who will pay for the {sk} training track (Client, ABC Corp, or Trainee)?",
                rsn or f"Rule PR-01 requires exactly one explicit payer for {sk}.",
            )
        if p_low in {"certification", "certification_required", "cert"}:
            return (
                f"Is a formal certification exam required for the {sk} training track (Yes or No)?",
                rsn or f"Required to check vendor certification availability and estimate exam cost for {sk}.",
            )
        if p_low in {"track_required", "required", "track"}:
            return (
                f"Is {sk} training mandatory for this batch, optional, or not required?",
                rsn or f"Clarifies whether {sk} must be scheduled before client interviews.",
            )
        if p_low == "vendor":
            return (
                f"Do you have a preferred vendor for {sk} training, or may we assign the best feasible batch?",
                rsn or "Optional vendor preference.",
            )

    if fk_low in _HUMAN_QUESTION_TEMPLATES:
        tpl_q, _, tpl_r = _HUMAN_QUESTION_TEMPLATES[fk_low]
        return tpl_q, rsn or tpl_r

    pretty = fk.replace(":", " — ").replace("_", " ").strip()
    return f"Could you please confirm the exact requirement for {pretty}?", rsn or "Needed to finalize the project plan."


def sanitize_and_complete_clarifications(planner_out: PlannerOutput) -> None:
    """Drop leaked internal context keys, humanize raw keys, unify track aliases, and guarantee questions for open gaps."""
    cleaned: List[ClarificationQuestion] = []
    seen_keys: set[str] = set()

    def _canonical_q_key(key: str) -> str:
        kl = (key or "").strip().casefold()
        if ":" in kl:
            p, s = kl.split(":", 1)
            p_c = p.strip()
            s_c = s.strip()
            if p_c in {"track", "track_required", "required"}:
                return f"track_required:{s_c}"
            if p_c in {"certification", "certification_required", "cert"}:
                return f"certification:{s_c}"
            if p_c in {"payer", "track_payer"}:
                return f"payer:{s_c}"
        return kl

    # Drop any leaked internal noise keys or excluded-track keys from missing_fields
    excluded_skills = {t.skill.casefold() for t in planner_out.tracks if t.required is False}
    cleaned_missing: List[str] = []
    for m in planner_out.missing_fields:
        ms = (m or "").strip()
        if not ms or ms.casefold() in _INTERNAL_NOISE_KEYS:
            continue
        if ":" in ms:
            mp, msk = ms.split(":", 1)
            if msk.strip().casefold() in excluded_skills and mp.strip().casefold() in {
                "track", "track_required", "required", "payer", "track_payer", "certification", "certification_required", "cert"
            }:
                continue
        cleaned_missing.append(ms)
    planner_out.missing_fields = cleaned_missing

    for cq in planner_out.clarification_questions:
        fk = (cq.field_key or "").strip()
        if not fk or fk.casefold() in _INTERNAL_NOISE_KEYS:
            continue
        if "existing_confirmed" in (cq.question or "").casefold():
            continue
        norm_fk = fk.casefold()
        canon_fk = _canonical_q_key(fk)
        # Skip questions for scalar fields that are already confirmed KNOWN / HUMAN_VERIFIED
        if norm_fk in _SCALAR_FIELD_KEYS:
            ef: ExtractedField = getattr(planner_out, norm_fk)
            if ef.extraction_status in {"KNOWN", "HUMAN_VERIFIED"} and ef.value not in (None, "", "unknown"):
                continue
        if ":" in fk:
            pref, sk = fk.split(":", 1)
            pref_l = pref.strip().casefold()
            sk_l = sk.strip().casefold()
            matched_tr = next((t for t in planner_out.tracks if t.skill.casefold() == sk_l), None)
            if matched_tr:
                if matched_tr.required is False and pref_l in {"track", "track_required", "required", "payer", "track_payer", "certification", "certification_required", "cert"}:
                    continue
                if pref_l in {"payer", "track_payer"} and matched_tr.payer in {"ABC", "CLIENT", "TRAINEE"} and matched_tr.payer_status in {"KNOWN", "HUMAN_VERIFIED"}:
                    continue
                if pref_l in {"certification", "certification_required", "cert"} and matched_tr.certification_required is not None and matched_tr.certification_status in {"KNOWN", "HUMAN_VERIFIED"}:
                    continue
                if pref_l in {"track", "track_required", "required"} and matched_tr.required is not None:
                    continue
        if canon_fk in seen_keys or norm_fk in seen_keys:
            continue
        seen_keys.add(canon_fk)
        seen_keys.add(norm_fk)
        hq, hr = humanize_clarification_question(fk, cq.question, cq.reason)
        cleaned.append(ClarificationQuestion(field_key=fk, question=hq, priority=cq.priority, reason=hr))

    # Deterministic completeness check for mandatory scalar fields
    missing_set = set(planner_out.missing_fields)
    for mandatory_key, prio in (("headcount", "CRITICAL"), ("location", "CRITICAL"), ("start_date", "CRITICAL"), ("interview_date", "CRITICAL"), ("work_mode", "HIGH")):
        ef = getattr(planner_out, mandatory_key)
        is_confirmed = ef.extraction_status in {"KNOWN", "HUMAN_VERIFIED"} and ef.value not in (None, "", "unknown")
        if is_confirmed:
            missing_set.discard(mandatory_key)
            continue
        if mandatory_key in {"headcount", "location", "start_date", "interview_date"}:
            missing_set.add(mandatory_key)
        if mandatory_key not in seen_keys:
            hq, hr = humanize_clarification_question(mandatory_key)
            if ef.extraction_status == "UNCONFIRMED" and ef.value is not None:
                hq = f"The brief mentions '{ef.value}' for {mandatory_key.replace('_', ' ')}. {hq}"
            cleaned.append(ClarificationQuestion(field_key=mandatory_key, question=hq, priority=prio, reason=hr))
            seen_keys.add(mandatory_key)

    # Deterministic completeness check for training tracks
    active_or_unclear_tracks = [t for t in planner_out.tracks if t.required is not False]
    if not active_or_unclear_tracks:
        missing_set.add("tracks")
        if "tracks" not in seen_keys:
            hq, hr = humanize_clarification_question("tracks")
            cleaned.append(ClarificationQuestion(field_key="tracks", question=hq, priority="CRITICAL", reason=hr))
            seen_keys.add("tracks")
    else:
        missing_set.discard("tracks")

    for t in planner_out.tracks:
        sk_l = t.skill.casefold()
        if t.required is False:
            missing_set = {
                m for m in missing_set
                if m.casefold() not in {
                    f"payer:{sk_l}", f"certification:{sk_l}", f"certification_required:{sk_l}",
                    f"track_required:{sk_l}", f"track:{sk_l}",
                }
            }
            continue
        if t.required is None:
            fk = f"track_required:{t.skill}"
            canon_fk = _canonical_q_key(fk)
            missing_set.add(fk)
            if canon_fk not in seen_keys:
                hq, hr = humanize_clarification_question(fk)
                cleaned.append(ClarificationQuestion(field_key=fk, question=hq, priority="HIGH", reason=hr))
                seen_keys.add(canon_fk)
                seen_keys.add(fk.casefold())
        else:
            missing_set = {
                m for m in missing_set
                if m.casefold() not in {f"track_required:{sk_l}", f"track:{sk_l}"}
            }
        if t.payer == "UNKNOWN" or t.payer_status in {"UNKNOWN", "UNCONFIRMED", "CONFLICTED"}:
            fk = f"payer:{t.skill}"
            missing_set.add(fk)
            if fk.casefold() not in seen_keys:
                hq, hr = humanize_clarification_question(fk)
                cleaned.append(ClarificationQuestion(field_key=fk, question=hq, priority="CRITICAL", reason=hr))
                seen_keys.add(fk.casefold())
        else:
            missing_set = {m for m in missing_set if m.casefold() != f"payer:{sk_l}"}
        if t.certification_required is None or t.certification_status in {"UNKNOWN", "UNCONFIRMED", "CONFLICTED"}:
            fk = f"certification:{t.skill}"
            missing_set.add(fk)
            if fk.casefold() not in seen_keys:
                hq, hr = humanize_clarification_question(fk)
                cleaned.append(ClarificationQuestion(field_key=fk, question=hq, priority="HIGH", reason=hr))
                seen_keys.add(fk.casefold())
        else:
            missing_set = {
                m for m in missing_set
                if m.casefold() not in {f"certification:{sk_l}", f"certification_required:{sk_l}"}
            }

    planner_out.missing_fields = sorted(missing_set)
    planner_out.clarification_questions = cleaned


def locate_quote_span(quote: str, source_text: str) -> Tuple[Optional[int], Optional[int], str]:
    """Locate an exact or whitespace-normalized verbatim span inside source_text.

    Returns (start_offset, end_offset, exact_source_substring) or (None, None, "").
    Never fabricates or concatenates quotes.
    """
    q = (quote or "").strip()
    if not q or not source_text:
        return None, None, ""
    idx = source_text.find(q)
    if idx >= 0:
        return idx, idx + len(q), source_text[idx : idx + len(q)]
    idx_ci = source_text.casefold().find(q.casefold())
    if idx_ci >= 0:
        return idx_ci, idx_ci + len(q), source_text[idx_ci : idx_ci + len(q)]
    # Whitespace-tolerant regex lookup returning the EXACT original slice from source_text
    tokens = [re.escape(tok) for tok in q.split() if tok]
    if tokens:
        pat = re.compile(r"\s+".join(tokens), re.I)
        m = pat.search(source_text)
        if m:
            return m.start(), m.end(), source_text[m.start() : m.end()]
    return None, None, ""


def build_evidence_record(
    *,
    field_name: str,
    supporting_quote: str,
    source_text: str = "",
    source_document_id: Optional[int] = None,
    source_hash: str = "",
    extraction_method: str = "llm",
    evidence_status: str = "VERIFIED",
) -> EvidenceRecord:
    """Create a structured single-source EvidenceRecord with exact offsets when verified."""
    q = (supporting_quote or "").strip()
    start_off: Optional[int] = None
    end_off: Optional[int] = None
    verified = False
    if q and source_text:
        s_off, e_off, exact_q = locate_quote_span(q, source_text)
        if s_off is not None and e_off is not None:
            start_off, end_off = s_off, e_off
            q = exact_q
            verified = True
        elif verify_quote_in_source(q, source_text):
            verified = True
    src_h = source_hash or (hashlib.sha256(source_text.encode("utf-8")).hexdigest()[:16] if source_text else "")
    return EvidenceRecord(
        field_name=field_name,
        supporting_quote=q[:300],
        source_document_id=source_document_id,
        source_hash=src_h,
        source_start_offset=start_off,
        source_end_offset=end_off,
        verified_in_source=verified,
        extraction_method=extraction_method,
        evidence_status=evidence_status if (verified or not source_text) else "UNVERIFIED",
    )


def _merge_evidence_records(
    existing_records: List[EvidenceRecord],
    new_records: List[EvidenceRecord],
) -> List[EvidenceRecord]:
    """Deduplicate and preserve separate per-source EvidenceRecord entries without synthetic concatenation."""
    merged: List[EvidenceRecord] = list(existing_records or [])
    seen = {
        (r.source_document_id, (r.supporting_quote or "").strip().casefold())
        for r in merged
        if (r.supporting_quote or "").strip()
    }
    for r in new_records or []:
        q_clean = (r.supporting_quote or "").strip()
        if not q_clean:
            continue
        sig = (r.source_document_id, q_clean.casefold())
        if sig not in seen:
            merged.append(r)
            seen.add(sig)
    return merged


def _hydrate_prior_evidence_records(field_name: str, prev_dict: Dict[str, Any]) -> List[EvidenceRecord]:
    raw_list = prev_dict.get("evidence_records")
    out: List[EvidenceRecord] = []
    if isinstance(raw_list, list):
        for item in raw_list:
            if isinstance(item, EvidenceRecord):
                out.append(item)
            elif isinstance(item, dict) and item.get("supporting_quote"):
                out.append(EvidenceRecord(
                    field_name=str(item.get("field_name") or field_name),
                    supporting_quote=str(item.get("supporting_quote") or ""),
                    source_document_id=item.get("source_document_id"),
                    source_hash=str(item.get("source_hash") or ""),
                    source_start_offset=item.get("source_start_offset"),
                    source_end_offset=item.get("source_end_offset"),
                    verified_in_source=bool(item.get("verified_in_source", True)),
                    extraction_method=str(item.get("extraction_method") or "prior"),
                    evidence_status=str(item.get("evidence_status") or "VERIFIED"),
                ))
    prev_q = str(prev_dict.get("supporting_quote") or "").strip()
    if prev_q and not any(r.supporting_quote.casefold() == prev_q.casefold() for r in out):
        out.append(EvidenceRecord(
            field_name=field_name,
            supporting_quote=prev_q,
            source_document_id=prev_dict.get("source_document_id"),
            verified_in_source=True,
            extraction_method="prior",
            evidence_status="VERIFIED",
        ))
    return out


_EXPLICIT_CORRECTION_CUE_RE = re.compile(
    r"\b(?:actually|correction|corrected|instead\s+of|changed\s+(?:from\s+\S+\s+)?to|updated?\s*(?::|\s+(?:to|from))|revised\s+to|rather\s+than|make\s+that|now\s+(?:needs?\s+to\s+be|confirmed\s+(?:at|as)|set\s+to)|should\s+be|(?:mov(?:e|ed|ing)|shift(?:ed|ing)?|push(?:ed|ing)?|reschedul(?:e|ed|ing))\s+(?:[\w\s]{1,35}\s+)?to)\b",
    re.I,
)


def _has_explicit_correction_cue(text: str) -> bool:
    return bool(text and _EXPLICIT_CORRECTION_CUE_RE.search(text))


def merge_planner_with_existing(
    planner_out: PlannerOutput,
    existing_requirements: Dict[str, Any],
    *,
    doc_id: Optional[int] = None,
    default_year: int = 2026,
    merge_decisions_out: Optional[List[Dict[str, Any]]] = None,
    temporal_conflicts_out: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Field-level AND track-level incremental reconciliation preserving confirmed priors & HUMAN_VERIFIED locks.

    Emits canonical reconciliation actions (ADD, CONFIRM, REFINE, CORRECT, CONFLICT, NO_CHANGE, REMOVE, NOT_APPLICABLE)
    while keeping structured revision history and separate multi-source EvidenceRecords.
    """
    revisions: List[Dict[str, Any]] = []
    confirmed_statuses = {"KNOWN", "HUMAN_VERIFIED"}
    date_keys = {"start_date", "interview_date", "offer_date", "joining_date"}

    def _record_decision(field_key: str, action: str, prev_val: Any, new_val: Any, detail: str = "") -> None:
        if merge_decisions_out is not None:
            merge_decisions_out.append({
                "field_key": field_key,
                "action": action,
                "previous_value": prev_val,
                "new_value": new_val,
                "detail": detail,
            })

    # 1. Scalar fields
    for key in _SCALAR_FIELD_KEYS:
        cur: ExtractedField = getattr(planner_out, key)
        prev = existing_requirements.get(key)
        if not isinstance(prev, dict):
            if cur.extraction_status != "UNKNOWN" and cur.value not in (None, "", "unknown"):
                cur.reconciliation_action = "ADD"
                _record_decision(key, "ADD", None, cur.value, "Newly introduced requirement.")
            else:
                cur.reconciliation_action = "NO_CHANGE"
            continue

        prev_status = str(prev.get("extraction_status") or "UNKNOWN").upper()
        prev_val = prev.get("value")
        prev_quote = str(prev.get("supporting_quote") or "")
        prev_tmeta = prev.get("temporal_metadata")
        if key in date_keys and not prev_tmeta and prev_val not in (None, "", "unknown"):
            prev_tmeta = extract_temporal_metadata(prev_val, quote=prev_quote, default_year=default_year)

        prev_ev = _hydrate_prior_evidence_records(key, prev)
        cur_ev = list(cur.evidence_records or [])
        if cur.supporting_quote and not any(r.supporting_quote.casefold() == cur.supporting_quote.strip().casefold() for r in cur_ev):
            cur_ev.append(EvidenceRecord(
                field_name=key,
                supporting_quote=cur.supporting_quote.strip(),
                source_document_id=cur.source_document_id or doc_id,
                verified_in_source=True,
                extraction_method="llm",
                evidence_status="VERIFIED",
            ))

        if prev_status in confirmed_statuses and prev_val not in (None, "", "unknown"):
            # Case A: Clarification reply omitted this field -> preserve previously confirmed value & evidence
            if cur.extraction_status == "UNKNOWN" or cur.value in (None, "", "unknown"):
                preserved = ExtractedField(
                    value=prev_val,
                    extraction_status=prev_status,
                    source_document_id=prev.get("source_document_id"),
                    source_location=str(prev.get("source_location") or ""),
                    supporting_quote=prev_quote,
                    confidence_estimate=float(prev.get("confidence_estimate") or 0.9),
                    validation_status="PRESERVED",
                    review_required=False,
                    evidence_records=prev_ev,
                    temporal_metadata=prev_tmeta,
                    reconciliation_action="NO_CHANGE",
                )
                setattr(planner_out, key, preserved)
                planner_out.missing_fields = [m for m in planner_out.missing_fields if m != key]
                revisions.append({
                    "field_key": key,
                    "previous_value": prev_val,
                    "new_value": prev_val,
                    "previous_status": prev_status,
                    "new_status": prev_status,
                    "source_type": "CLARIFICATION_MERGE",
                    "merge_decision": "PRESERVED_PRIOR",
                    "source_document_id": prev.get("source_document_id"),
                    "supporting_evidence": preserved.supporting_quote,
                    "reason": "Omitted in follow-up reply; retained previously confirmed requirement.",
                })
                _record_decision(key, "NO_CHANGE", prev_val, prev_val, "Preserved confirmed prior value.")
            # Case B: Normalized values are equivalent -> confirm with multi-source evidence
            elif values_equivalent(key, prev_val, cur.value, default_year=default_year):
                all_ev = _merge_evidence_records(prev_ev, cur_ev)
                if prev_status == "HUMAN_VERIFIED":
                    primary_quote = prev_quote or cur.supporting_quote
                    primary_doc = prev.get("source_document_id")
                else:
                    primary_quote = cur.supporting_quote or prev_quote
                    primary_doc = (cur.source_document_id or doc_id) if cur.supporting_quote else prev.get("source_document_id")
                tmeta_out = cur.temporal_metadata or prev_tmeta
                if key in date_keys and not tmeta_out:
                    tmeta_out = extract_temporal_metadata(cur.value, quote=primary_quote, default_year=default_year)
                setattr(planner_out, key, ExtractedField(
                    value=prev_val if prev_status == "HUMAN_VERIFIED" else cur.value,
                    extraction_status="HUMAN_VERIFIED" if prev_status == "HUMAN_VERIFIED" else "KNOWN",
                    source_document_id=primary_doc,
                    source_location=cur.source_location or str(prev.get("source_location") or ""),
                    supporting_quote=primary_quote,
                    confidence_estimate=max(float(prev.get("confidence_estimate") or 0.9), cur.confidence_estimate),
                    validation_status="VERIFIED",
                    review_required=False,
                    evidence_records=all_ev,
                    temporal_metadata=tmeta_out,
                    reconciliation_action="CONFIRM",
                ))
                planner_out.missing_fields = [m for m in planner_out.missing_fields if m != key]
                revisions.append({
                    "field_key": key,
                    "previous_value": prev_val,
                    "new_value": cur.value,
                    "previous_status": prev_status,
                    "new_status": "HUMAN_VERIFIED" if prev_status == "HUMAN_VERIFIED" else "KNOWN",
                    "source_type": "CLARIFICATION_MERGE",
                    "merge_decision": "EQUIVALENT_RECONFIRMED",
                    "source_document_id": doc_id,
                    "supporting_evidence": primary_quote,
                    "reason": "Normalized value matches prior confirmed value; recorded multi-source evidence without conflict.",
                })
                _record_decision(key, "CONFIRM", prev_val, cur.value, "Equivalent value reconfirmed.")
            # Case C: Follow-up only gave a vague/inferred mention while prior is confirmed -> keep prior
            elif cur.extraction_status in {"INFERRED", "UNCONFIRMED"}:
                setattr(planner_out, key, ExtractedField(
                    value=prev_val,
                    extraction_status=prev_status,
                    source_document_id=prev.get("source_document_id"),
                    source_location=str(prev.get("source_location") or ""),
                    supporting_quote=prev_quote,
                    confidence_estimate=float(prev.get("confidence_estimate") or 0.9),
                    validation_status="PRESERVED",
                    review_required=False,
                    evidence_records=_merge_evidence_records(prev_ev, cur_ev),
                    temporal_metadata=prev_tmeta,
                    reconciliation_action="NO_CHANGE",
                ))
                _record_decision(key, "NO_CHANGE", prev_val, prev_val, "Retained stronger confirmed prior over vague mention.")
            # Case D: Different confirmed value -> check temporal refinement vs explicit correction vs contradiction (HUMAN_VERIFIED always protected!)
            else:
                new_iso = normalize_field_value(key, cur.value, default_year=default_year) if key in date_keys else None
                is_temporal_refinement = (
                    key in date_keys
                    and prev_status != "HUMAN_VERIFIED"
                    and isinstance(prev_tmeta, dict)
                    and prev_tmeta.get("precision") != "exact"
                    and _interval_contains_date(prev_tmeta, str(new_iso or "")) is True
                )
                is_explicit_correction = (
                    prev_status != "HUMAN_VERIFIED"
                    and _has_explicit_correction_cue(cur.supporting_quote or "")
                )
                if is_temporal_refinement:
                    for r in prev_ev:
                        r.evidence_status = "SUPERSEDED"
                    cur.evidence_records = _merge_evidence_records(prev_ev, cur_ev)
                    cur.extraction_status = "KNOWN"
                    cur.validation_status = "VERIFIED"
                    cur.review_required = False
                    cur.reconciliation_action = "REFINE"
                    cur.temporal_metadata = cur.temporal_metadata or extract_temporal_metadata(
                        cur.value, quote=cur.supporting_quote, default_year=default_year
                    )
                    revisions.append({
                        "field_key": key,
                        "previous_value": prev_val,
                        "new_value": cur.value,
                        "previous_status": prev_status,
                        "new_status": "KNOWN",
                        "source_type": "CLARIFICATION_MERGE",
                        "merge_decision": "RESOLVED_FROM_UNCONFIRMED",
                        "source_document_id": doc_id,
                        "supporting_evidence": cur.supporting_quote,
                        "reason": f"Exact date '{cur.value}' refines prior window '{prev_val}'.",
                    })
                    _record_decision(key, "REFINE", prev_val, cur.value, "Refined temporal window to exact date.")
                elif is_explicit_correction:
                    for r in prev_ev:
                        r.evidence_status = "SUPERSEDED"
                    cur.evidence_records = _merge_evidence_records(prev_ev, cur_ev)
                    cur.extraction_status = "KNOWN"
                    cur.validation_status = "VERIFIED"
                    cur.review_required = False
                    cur.reconciliation_action = "CORRECT"
                    if key in date_keys and not cur.temporal_metadata:
                        cur.temporal_metadata = extract_temporal_metadata(
                            cur.value, quote=cur.supporting_quote, default_year=default_year
                        )
                    revisions.append({
                        "field_key": key,
                        "previous_value": prev_val,
                        "new_value": cur.value,
                        "previous_status": prev_status,
                        "new_status": "KNOWN",
                        "source_type": "CLARIFICATION_MERGE",
                        "merge_decision": "CORRECTED",
                        "source_document_id": doc_id,
                        "supporting_evidence": cur.supporting_quote,
                        "reason": f"Client explicitly corrected '{key}' from '{prev_val}' to '{cur.value}'.",
                    })
                    _record_decision(key, "CORRECT", prev_val, cur.value, "Applied explicit client correction.")
                else:
                    if prev_status == "HUMAN_VERIFIED":
                        # HUMAN_VERIFIED fields are unconditionally protected from AI overwrites or downgrades
                        protect_msg = f"Protected HUMAN_VERIFIED '{key}' ('{prev_val}') against conflicting AI extraction ('{cur.value}')."
                        for r in cur_ev:
                            r.evidence_status = "CONFLICTING"
                        all_ev = _merge_evidence_records(prev_ev, cur_ev)
                        cur.value = prev_val
                        cur.extraction_status = "HUMAN_VERIFIED"
                        cur.validation_status = "PRESERVED"
                        cur.review_required = False
                        cur.supporting_quote = prev_quote or cur.supporting_quote
                        cur.source_document_id = prev.get("source_document_id")
                        cur.temporal_metadata = prev_tmeta
                        cur.evidence_records = all_ev
                        cur.reconciliation_action = "NO_CHANGE"
                        revisions.append({
                            "field_key": key,
                            "previous_value": prev_val,
                            "new_value": prev_val,
                            "previous_status": prev_status,
                            "new_status": "HUMAN_VERIFIED",
                            "source_type": "CLARIFICATION_MERGE",
                            "merge_decision": "HUMAN_VERIFIED_PROTECTED",
                            "source_document_id": prev.get("source_document_id"),
                            "supporting_evidence": cur.supporting_quote,
                            "reason": protect_msg,
                        })
                        _record_decision(key, "NO_CHANGE", prev_val, prev_val, protect_msg)
                        continue
                    conflict_msg = f"Field '{key}' changed from confirmed '{prev_val}' to '{cur.value}' — confirm override."
                    if conflict_msg not in planner_out.contradictions:
                        planner_out.contradictions.append(conflict_msg)
                    if key in date_keys and temporal_conflicts_out is not None:
                        temporal_conflicts_out.append({
                            "field_key": key,
                            "previous_value": prev_val,
                            "new_value": cur.value,
                            "reason": conflict_msg,
                        })
                    for r in cur_ev:
                        r.evidence_status = "CONFLICTING"
                    all_ev = _merge_evidence_records(prev_ev, cur_ev)
                    cur.extraction_status = "CONFLICTED"
                    cur.review_required = True
                    cur.evidence_records = all_ev
                    cur.reconciliation_action = "CONFLICT"
                    revisions.append({
                        "field_key": key,
                        "previous_value": prev_val,
                        "new_value": cur.value,
                        "previous_status": prev_status,
                        "new_status": "CONFLICTED",
                        "source_type": "CLARIFICATION_MERGE",
                        "merge_decision": "CONFLICT_FLAGGED",
                        "source_document_id": doc_id,
                        "supporting_evidence": cur.supporting_quote,
                        "reason": conflict_msg,
                    })
                    _record_decision(key, "CONFLICT", prev_val, cur.value, conflict_msg)
        elif prev_val not in (None, "", "unknown") and cur.extraction_status in confirmed_statuses and cur.value not in (None, "", "unknown"):
            # Upgrading previously UNCONFIRMED/INFERRED value -> check temporal interval compatibility!
            compat = True
            if key in date_keys and isinstance(prev_tmeta, dict) and prev_tmeta.get("precision") != "exact":
                new_iso = normalize_field_value(key, cur.value, default_year=default_year)
                inside = _interval_contains_date(prev_tmeta, str(new_iso or ""))
                if inside is False and not _has_explicit_correction_cue(cur.supporting_quote or ""):
                    compat = False
                    c_msg = (
                        f"Field '{key}' changed outside prior window '{prev_val}' "
                        f"({prev_tmeta.get('interval_start')}..{prev_tmeta.get('interval_end')}) to '{cur.value}' without explicit correction — confirm override."
                    )
                    if c_msg not in planner_out.contradictions:
                        planner_out.contradictions.append(c_msg)
                    if temporal_conflicts_out is not None:
                        temporal_conflicts_out.append({
                            "field_key": key,
                            "previous_value": prev_val,
                            "previous_interval": [prev_tmeta.get("interval_start"), prev_tmeta.get("interval_end")],
                            "new_value": cur.value,
                            "reason": c_msg,
                        })
                    for r in cur_ev:
                        r.evidence_status = "CONFLICTING"
                    cur.extraction_status = "CONFLICTED"
                    cur.review_required = True
                    cur.evidence_records = _merge_evidence_records(prev_ev, cur_ev)
                    cur.reconciliation_action = "CONFLICT"
                    revisions.append({
                        "field_key": key,
                        "previous_value": prev_val,
                        "new_value": cur.value,
                        "previous_status": prev_status,
                        "new_status": "CONFLICTED",
                        "source_type": "CLARIFICATION_MERGE",
                        "merge_decision": "CONFLICT_FLAGGED",
                        "source_document_id": doc_id,
                        "supporting_evidence": cur.supporting_quote,
                        "reason": c_msg,
                    })
                    _record_decision(key, "CONFLICT", prev_val, cur.value, c_msg)

            if compat:
                for r in prev_ev:
                    r.evidence_status = "SUPERSEDED"
                cur.evidence_records = _merge_evidence_records(prev_ev, cur_ev)
                action_lbl = "CORRECT" if _has_explicit_correction_cue(cur.supporting_quote or "") else "REFINE"
                cur.reconciliation_action = action_lbl
                if key in date_keys and not cur.temporal_metadata:
                    cur.temporal_metadata = extract_temporal_metadata(
                        cur.value, quote=cur.supporting_quote, default_year=default_year
                    )
                revisions.append({
                    "field_key": key,
                    "previous_value": prev_val,
                    "new_value": cur.value,
                    "previous_status": prev_status,
                    "new_status": cur.extraction_status,
                    "source_type": "CLARIFICATION_MERGE",
                    "merge_decision": "RESOLVED_FROM_UNCONFIRMED",
                    "source_document_id": doc_id,
                    "supporting_evidence": cur.supporting_quote,
                    "reason": "Clarification resolved/refined previously unconfirmed value.",
                })
                _record_decision(key, action_lbl, prev_val, cur.value, "Resolved unconfirmed requirement.")
        elif prev_val in (None, "", "unknown") and cur.extraction_status != "UNKNOWN" and cur.value not in (None, "", "unknown"):
            cur.reconciliation_action = "ADD"
            revisions.append({
                "field_key": key,
                "previous_value": None,
                "new_value": cur.value,
                "previous_status": prev_status,
                "new_status": cur.extraction_status,
                "source_type": "CLARIFICATION_MERGE",
                "merge_decision": "ADDED_FIELD",
                "source_document_id": doc_id,
                "supporting_evidence": cur.supporting_quote,
                "reason": "Newly clarified missing field.",
            })
            _record_decision(key, "ADD", None, cur.value, "Added previously missing requirement.")
        elif prev_status in {"UNCONFIRMED", "INFERRED"} and prev_val not in (None, "", "unknown") and cur.extraction_status == "UNKNOWN":
            # Retain earlier unconfirmed value if clarification didn't mention it at all
            setattr(planner_out, key, ExtractedField(
                value=prev_val,
                extraction_status=prev_status,
                source_document_id=prev.get("source_document_id"),
                source_location=str(prev.get("source_location") or ""),
                supporting_quote=prev_quote,
                confidence_estimate=float(prev.get("confidence_estimate") or 0.5),
                validation_status="PRESERVED",
                review_required=True,
                evidence_records=prev_ev,
                temporal_metadata=prev_tmeta,
                reconciliation_action="NO_CHANGE",
            ))
            _record_decision(key, "NO_CHANGE", prev_val, prev_val, "Retained unconfirmed prior value.")
        else:
            cur.reconciliation_action = "NO_CHANGE"

    # 2. Training Tracks merge (prevents losing prior tracks when reply only updates a subset)
    prev_tracks = existing_requirements.get("_tracks") or []
    if isinstance(prev_tracks, list) and prev_tracks:
        cur_by_skill: Dict[str, TrackRequirement] = {t.skill.casefold(): t for t in planner_out.tracks}
        merged_tracks: List[TrackRequirement] = []
        seen_skills: set[str] = set()

        for pt in prev_tracks:
            if not isinstance(pt, dict) or not pt.get("skill"):
                continue
            sk_name = str(pt["skill"]).strip()
            sk_key = sk_name.casefold()
            seen_skills.add(sk_key)
            p_req = pt.get("required")
            if isinstance(p_req, str):
                low_r = p_req.strip().casefold()
                p_req = True if low_r in {"true", "yes", "1", "required"} else (False if low_r in {"false", "no", "0", "not_required"} else None)
            p_payer = str(pt.get("payer") or "UNKNOWN").upper()
            p_payer_st = str(pt.get("payer_status") or ("KNOWN" if p_payer != "UNKNOWN" else "UNKNOWN")).upper()
            p_cert = pt.get("certification_required")
            p_cert_st = str(pt.get("certification_status") or ("KNOWN" if p_cert is not None else "UNKNOWN")).upper()
            if p_cert_st not in confirmed_statuses and p_cert is False and str(pt.get("certification_status") or "").upper() in {"", "UNKNOWN", "UNCONFIRMED"}:
                p_cert = None
            p_quote = str(pt.get("supporting_quote") or "")
            p_doc_id = pt.get("source_document_id")
            p_ev = _hydrate_prior_evidence_records(f"track:{sk_name}", pt)
            p_attr_ev = dict(pt.get("evidence_by_attribute") or {}) if isinstance(pt.get("evidence_by_attribute"), dict) else {}

            cur_t = cur_by_skill.get(sk_key)
            if cur_t is None:
                merged_tracks.append(TrackRequirement(
                    skill=sk_name,
                    required=p_req if isinstance(p_req, (bool, type(None))) else True,
                    payer=p_payer,
                    payer_status=p_payer_st,
                    certification_required=p_cert if isinstance(p_cert, (bool, type(None))) else None,
                    certification_status=p_cert_st,
                    supporting_quote=p_quote,
                    confidence_estimate=float(pt.get("confidence_estimate") or 0.9),
                    notes="Preserved from prior requirement.",
                    requirement_scope=str(pt.get("requirement_scope") or ("REQUIRED" if p_req is True else ("NOT_REQUIRED" if p_req is False else "PROPOSED"))),
                    certification_scope=str(pt.get("certification_scope") or ("NONE" if p_cert is False else ("ALL_TRAINEES" if p_cert is True else "UNKNOWN"))),
                    certification_count=pt.get("certification_count"),
                    certification_payer=pt.get("certification_payer"),
                    source_document_id=p_doc_id,
                    evidence_records=p_ev,
                    evidence_by_attribute=p_attr_ev,
                ))
                revisions.append({
                    "field_key": f"track:{sk_name}",
                    "previous_value": {"required": p_req, "payer": p_payer, "certification_required": p_cert},
                    "new_value": {"required": p_req, "payer": p_payer, "certification_required": p_cert},
                    "previous_status": p_payer_st,
                    "new_status": p_payer_st,
                    "source_type": "CLARIFICATION_MERGE",
                    "merge_decision": "PRESERVED_PRIOR",
                    "source_document_id": p_doc_id,
                    "supporting_evidence": p_quote,
                    "reason": f"Track '{sk_name}' omitted in clarification reply; preserved prior definition.",
                })
                _record_decision(f"track:{sk_name}", "NO_CHANGE", p_req, p_req, "Omitted in reply; preserved prior track.")
            else:
                final_req = cur_t.required if cur_t.required is not None else p_req
                corr_cue = _has_explicit_correction_cue(cur_t.supporting_quote or "")
                final_payer = cur_t.payer
                final_payer_st = cur_t.payer_status
                if cur_t.payer == "UNKNOWN" and cur_t.payer_status != "CONFLICTED" and p_payer != "UNKNOWN":
                    final_payer = p_payer
                    final_payer_st = p_payer_st
                elif p_payer != "UNKNOWN" and p_payer_st in confirmed_statuses and cur_t.payer != "UNKNOWN" and cur_t.payer != p_payer:
                    if p_payer_st != "HUMAN_VERIFIED" and corr_cue:
                        final_payer = cur_t.payer
                        final_payer_st = "KNOWN"
                    else:
                        c_msg = f"Track '{sk_name}' payer changed from confirmed '{p_payer}' to '{cur_t.payer}' — confirm override."
                        if c_msg not in planner_out.contradictions:
                            planner_out.contradictions.append(c_msg)
                        final_payer_st = "CONFLICTED"
                        if p_payer_st == "HUMAN_VERIFIED":
                            final_payer = p_payer

                final_cert = cur_t.certification_required
                final_cert_st = cur_t.certification_status
                if cur_t.certification_required is None and cur_t.certification_status != "CONFLICTED" and p_cert is not None:
                    final_cert = p_cert
                    final_cert_st = p_cert_st
                elif (
                    final_req is not False
                    and p_cert is not None
                    and p_cert_st in confirmed_statuses
                    and cur_t.certification_required is not None
                    and bool(cur_t.certification_required) != bool(p_cert)
                ):
                    if p_cert_st != "HUMAN_VERIFIED" and corr_cue:
                        final_cert = cur_t.certification_required
                        final_cert_st = "KNOWN"
                    else:
                        c_msg = f"Track '{sk_name}' certification changed from confirmed '{p_cert}' to '{cur_t.certification_required}' — confirm override."
                        if c_msg not in planner_out.contradictions:
                            planner_out.contradictions.append(c_msg)
                        final_cert_st = "CONFLICTED"
                        if p_cert_st == "HUMAN_VERIFIED":
                            final_cert = p_cert

                if final_req is False:
                    final_payer_st = "KNOWN" if final_payer_st != "CONFLICTED" else final_payer_st
                    final_cert_st = "KNOWN"
                    final_c_scope = "NONE"
                    final_c_cnt = None
                else:
                    final_c_cnt = cur_t.certification_count if cur_t.certification_count is not None else pt.get("certification_count")
                    if final_cert is True:
                        final_c_scope = cur_t.certification_scope if cur_t.certification_scope in {"SUBSET", "ALL_TRAINEES"} else ("SUBSET" if final_c_cnt else "ALL_TRAINEES")
                    elif final_cert is False:
                        final_c_scope = "NONE"
                    else:
                        final_c_scope = str(cur_t.certification_scope or pt.get("certification_scope") or "UNKNOWN")

                upgraded_req = (p_req is None and final_req is not None)
                upgraded_payer = (p_payer_st not in confirmed_statuses and final_payer_st in confirmed_statuses)
                upgraded_cert = (p_cert_st not in confirmed_statuses and final_cert_st in confirmed_statuses)
                removed_track = (p_req is not False and final_req is False)
                if final_payer_st == "CONFLICTED" or final_cert_st == "CONFLICTED":
                    rev_decision = "CONFLICT_FLAGGED"
                    rec_action = "CONFLICT"
                elif removed_track:
                    rev_decision = "REMOVED_TRACK"
                    rec_action = "REMOVE"
                elif upgraded_req or upgraded_payer or upgraded_cert:
                    rev_decision = "RESOLVED_FROM_UNCONFIRMED"
                    rec_action = "REFINE"
                elif (final_req, final_payer, final_cert) != (p_req, p_payer, p_cert):
                    rev_decision = "CORRECTED" if corr_cue else "UPDATED_TRACK"
                    rec_action = "CORRECT" if corr_cue else "REFINE"
                else:
                    rev_decision = "RECONFIRMED"
                    rec_action = "CONFIRM"

                cur_t_ev = list(cur_t.evidence_records or [])
                if cur_t.supporting_quote and not any(r.supporting_quote.casefold() == cur_t.supporting_quote.strip().casefold() for r in cur_t_ev):
                    cur_t_ev.append(EvidenceRecord(
                        field_name=f"track:{cur_t.skill}",
                        supporting_quote=cur_t.supporting_quote.strip(),
                        source_document_id=cur_t.source_document_id or doc_id,
                        verified_in_source=True,
                        extraction_method="llm",
                        evidence_status="VERIFIED",
                    ))
                merged_attr_ev = {**p_attr_ev, **(cur_t.evidence_by_attribute or {})}
                merged_tracks.append(TrackRequirement(
                    skill=cur_t.skill,
                    required=final_req,
                    payer=final_payer,
                    payer_status=final_payer_st,
                    certification_required=final_cert,
                    certification_status=final_cert_st,
                    supporting_quote=cur_t.supporting_quote or p_quote,
                    confidence_estimate=max(cur_t.confidence_estimate, float(pt.get("confidence_estimate") or 0.0)),
                    notes=cur_t.notes or "Merged with prior track.",
                    requirement_scope="REQUIRED" if final_req is True else ("NOT_REQUIRED" if final_req is False else "PROPOSED"),
                    certification_scope=final_c_scope,
                    certification_count=final_c_cnt,
                    certification_payer=cur_t.certification_payer or pt.get("certification_payer"),
                    source_document_id=(cur_t.source_document_id or doc_id) if cur_t.supporting_quote else p_doc_id,
                    evidence_records=_merge_evidence_records(p_ev, cur_t_ev),
                    evidence_by_attribute=merged_attr_ev,
                ))
                revisions.append({
                    "field_key": f"track:{cur_t.skill}",
                    "previous_value": {"required": p_req, "payer": p_payer, "certification_required": p_cert},
                    "new_value": {"required": final_req, "payer": final_payer, "certification_required": final_cert},
                    "previous_status": f"{p_payer_st}/{p_cert_st}",
                    "new_status": f"{final_payer_st}/{final_cert_st}",
                    "source_type": "CLARIFICATION_MERGE",
                    "merge_decision": rev_decision,
                    "source_document_id": doc_id,
                    "supporting_evidence": cur_t.supporting_quote or p_quote,
                    "reason": f"Track '{cur_t.skill}' merged ({rev_decision.lower().replace('_', ' ')}).",
                })
                _record_decision(
                    f"track:{cur_t.skill}",
                    rec_action,
                    {"required": p_req, "payer": p_payer, "certification_required": p_cert},
                    {"required": final_req, "payer": final_payer, "certification_required": final_cert},
                    rev_decision,
                )
                if removed_track:
                    _record_decision(f"payer:{cur_t.skill}", "NOT_APPLICABLE", p_payer, "NOT_APPLICABLE", "Track excluded.")
                    _record_decision(f"certification:{cur_t.skill}", "NOT_APPLICABLE", p_cert, "NOT_APPLICABLE", "Track excluded.")

        for cur_t in planner_out.tracks:
            if cur_t.skill.casefold() not in seen_skills:
                merged_tracks.append(cur_t)
                revisions.append({
                    "field_key": f"track:{cur_t.skill}",
                    "previous_value": None,
                    "new_value": {"required": cur_t.required, "payer": cur_t.payer, "certification_required": cur_t.certification_required},
                    "previous_status": "UNKNOWN",
                    "new_status": cur_t.payer_status,
                    "source_type": "CLARIFICATION_MERGE",
                    "merge_decision": "ADDED_TRACK",
                    "source_document_id": doc_id,
                    "supporting_evidence": cur_t.supporting_quote,
                    "reason": f"Track '{cur_t.skill}' newly introduced in follow-up reply.",
                })
                act = "NOT_APPLICABLE" if cur_t.required is False else "ADD"
                _record_decision(
                    f"track:{cur_t.skill}",
                    act,
                    None,
                    {"required": cur_t.required, "payer": cur_t.payer, "certification_required": cur_t.certification_required},
                    "Excluded or newly introduced in follow-up.",
                )

        planner_out.tracks = merged_tracks

    return revisions


def chunk_document_by_token_budget(
    text: str,
    *,
    header_prefix: str = "",
    max_chunk_tokens: int = 700,
) -> List[str]:
    """Split a document into budget-compliant source-aware chunks without clipping tail content."""
    clean_text = (text or "").strip()
    if not clean_text:
        return [""]
    cap = max(80, int(max_chunk_tokens))
    if estimate_tokens(clean_text) <= cap:
        return [clean_text]

    hdr = (header_prefix or "").strip()
    if hdr and estimate_tokens(hdr) > max(30, cap // 4):
        hdr = ""

    def _split_oversized(segment: str, limit: int) -> List[str]:
        if estimate_tokens(segment) <= limit:
            return [segment]
        lines = [ln.strip() for ln in segment.splitlines() if ln.strip()]
        if len(lines) > 1:
            out_parts: List[str] = []
            cur_ln: List[str] = []
            for ln in lines:
                cand = "\n".join(cur_ln + [ln]) if cur_ln else ln
                if estimate_tokens(cand) <= limit:
                    cur_ln.append(ln)
                else:
                    if cur_ln:
                        out_parts.append("\n".join(cur_ln))
                        cur_ln = []
                    if estimate_tokens(ln) <= limit:
                        cur_ln = [ln]
                    else:
                        out_parts.extend(_split_oversized_sentences(ln, limit))
            if cur_ln:
                out_parts.append("\n".join(cur_ln))
            return out_parts
        return _split_oversized_sentences(segment, limit)

    def _split_oversized_sentences(line: str, limit: int) -> List[str]:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
        if len(sents) > 1:
            parts: List[str] = []
            cur = ""
            for s in sents:
                cand = f"{cur} {s}".strip() if cur else s
                if estimate_tokens(cand) <= limit:
                    cur = cand
                else:
                    if cur:
                        parts.append(cur)
                    if estimate_tokens(s) <= limit:
                        cur = s
                    else:
                        parts.extend(_split_words(s, limit))
                        cur = ""
            if cur:
                parts.append(cur)
            return parts
        return _split_words(line, limit)

    def _split_words(text_seg: str, limit: int) -> List[str]:
        words = text_seg.split()
        if not words:
            step = max(120, limit * 3)
            return [text_seg[i : i + step] for i in range(0, len(text_seg), step)]
        parts: List[str] = []
        cur_w: List[str] = []
        for w in words:
            cand = " ".join(cur_w + [w]) if cur_w else w
            if estimate_tokens(cand) <= limit:
                cur_w.append(w)
            else:
                if cur_w:
                    parts.append(" ".join(cur_w))
                    cur_w = [w]
                else:
                    # Single ultra-long token
                    step = max(80, limit * 3)
                    parts.extend([w[i : i + step] for i in range(0, len(w), step)])
                    cur_w = []
        if cur_w:
            parts.append(" ".join(cur_w))
        return parts

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", clean_text) if p.strip()]
    if not paragraphs:
        paragraphs = [clean_text]

    raw_chunks: List[str] = []
    cur_paras: List[str] = []
    for para in paragraphs:
        first_chunk = len(raw_chunks) == 0
        eff_cap = cap if (first_chunk or not hdr) else max(50, cap - estimate_tokens(hdr) - 4)
        cand = "\n\n".join(cur_paras + [para]) if cur_paras else para
        if estimate_tokens(cand) <= eff_cap:
            cur_paras.append(para)
        else:
            if cur_paras:
                chunk_txt = "\n\n".join(cur_paras)
                if not first_chunk and hdr and hdr.casefold() not in chunk_txt.casefold():
                    chunk_txt = f"{hdr}\n\n{chunk_txt}"
                raw_chunks.append(chunk_txt)
                cur_paras = []
            # Recompute eff_cap for next chunk
            next_first = len(raw_chunks) == 0
            eff_cap = cap if (next_first or not hdr) else max(50, cap - estimate_tokens(hdr) - 4)
            if estimate_tokens(para) <= eff_cap:
                cur_paras = [para]
            else:
                for sub in _split_oversized(para, eff_cap):
                    sub_txt = sub
                    if len(raw_chunks) > 0 and hdr and hdr.casefold() not in sub_txt.casefold():
                        sub_txt = f"{hdr}\n\n{sub_txt}"
                    raw_chunks.append(sub_txt)
    if cur_paras:
        chunk_txt = "\n\n".join(cur_paras)
        if len(raw_chunks) > 0 and hdr and hdr.casefold() not in chunk_txt.casefold():
            chunk_txt = f"{hdr}\n\n{chunk_txt}"
        raw_chunks.append(chunk_txt)
    return raw_chunks or [clean_text]


def _expand_quote_in_source(quote: str, source_text: str) -> str:
    """Return the enclosing sentence/line in source_text containing quote so truncated snippets cannot hide modifiers."""
    q_norm = " ".join((quote or "").strip().casefold().split())
    if not q_norm or not source_text:
        return quote or ""
    src_lines = [ln.strip() for ln in source_text.splitlines() if ln.strip()]
    matched_lines: List[str] = []
    for ln in src_lines:
        ln_norm = " ".join(ln.casefold().split())
        if q_norm in ln_norm:
            matched_lines.append(ln)
    if not matched_lines:
        q_toks = [t for t in re.findall(r"[a-z0-9]+", q_norm) if len(t) >= 3]
        if q_toks:
            for ln in src_lines:
                ln_low = ln.casefold()
                hits = sum(1 for t in set(q_toks) if re.search(rf"\b{re.escape(t)}\b", ln_low))
                if hits / len(set(q_toks)) >= 0.75:
                    matched_lines.append(ln)
    if not matched_lines:
        return quote
    # Narrow multi-sentence lines to only sentences touching the quote words when possible
    q_toks_set = set(re.findall(r"[a-z0-9]+", q_norm))
    selected_sents: List[str] = []
    for ln in matched_lines:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ln) if s.strip()]
        if len(sents) <= 1:
            selected_sents.append(ln)
            continue
        for s in sents:
            s_low = " ".join(s.casefold().split())
            if q_norm in s_low or len(q_toks_set & set(re.findall(r"[a-z0-9]+", s_low))) >= max(1, min(3, len(q_toks_set))):
                selected_sents.append(s)
    return " ".join(selected_sents) if selected_sents else " ".join(matched_lines)


def _skill_synonyms_map(known_skills: List[str]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for sk in sorted({s for s in known_skills if s}):
        key = sk.casefold()
        syns = [re.escape(key)]
        if key == "computer":
            syns.extend([r"computers?", r"excel", r"sql", r"digital\s+skills"])
        elif key == "business":
            syns.extend([r"communication", r"email\s+etiquette", r"customers?\s+on\s+the\s+phone", r"customer\s+service", r"soft\s+skills"])
        elif key == "logic":
            syns.extend([r"aptitude", r"problem\s+solving", r"reasoning", r"logical"])
        out[key] = syns
    return out


def _extract_skill_clause(skill: str, text: str, known_skills: List[str]) -> str:
    """Return the sentence/bullet/semicolon sub-clause within text mentioning `skill` (or its catalog synonyms)."""
    if not text:
        return ""
    all_skills = list(dict.fromkeys(list(known_skills) + [skill]))
    syns_map = _skill_synonyms_map(all_skills)
    syns = syns_map.get(skill.casefold(), [re.escape(skill.casefold())])
    pat = re.compile(r"\b(?:" + "|".join(syns) + r")\b", re.I)
    other_syns = [s for k, slist in syns_map.items() if k != skill.casefold() for s in slist]
    other_pat = re.compile(r"\b(?:" + "|".join(other_syns) + r")\b", re.I) if other_syns else None

    clauses: List[str] = []
    for ln in [x.strip() for x in text.splitlines() if x.strip()]:
        units = [ln] if re.match(r"^[-*•\d.)]+\s+", ln) else [s.strip() for s in re.split(r"(?<=[.!?])\s+", ln) if s.strip()]
        for u in units:
            if not pat.search(u):
                continue
            sub_parts = [p.strip() for p in u.split(";") if p.strip()]
            if len(sub_parts) > 1 and any(pat.search(p) for p in sub_parts):
                u_parts = [p for p in sub_parts if pat.search(p)]
            else:
                u_parts = [u]
            for part in u_parts:
                # If a single clause still mentions another skill separated by ', ' or ' and ', narrow to matching segment
                if other_pat and other_pat.search(part):
                    comma_segs = [c.strip() for c in re.split(r"\s*,\s*(?=[A-Z])|\s+while\s+|\s+whereas\s+", part) if c.strip()]
                    if len(comma_segs) > 1 and any(pat.search(c) for c in comma_segs):
                        clauses.extend(c for c in comma_segs if pat.search(c))
                        continue
                clauses.append(part)
    return " ".join(clauses) if clauses else text


def _extract_all_dates_from_text(text: str, default_year: int = 2026) -> List[str]:
    found: List[str] = []
    scan = _strip_rfc822_envelope_lines(text)
    for m in re.finditer(r"\b(\d{4})[-/](\d{2})[-/](\d{2})\b", scan):
        try:
            iso = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))).date().isoformat()
            found.append(iso)
        except ValueError:
            pass
    for m in re.finditer(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_RE})(?:,?\s+(\d{{4}}))?\b", scan, re.I):
        day, mon, yr = m.group(1), m.group(2)[:3], m.group(3) or str(default_year)
        try:
            iso = datetime.strptime(f"{int(day)} {mon} {yr}", "%d %b %Y").date().isoformat()
            found.append(iso)
        except ValueError:
            pass
    for m in re.finditer(rf"\b({_MONTH_RE})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?\b", scan, re.I):
        mon, day, yr = m.group(1)[:3], m.group(2), m.group(3) or str(default_year)
        try:
            iso = datetime.strptime(f"{int(day)} {mon} {yr}", "%d %b %Y").date().isoformat()
            found.append(iso)
        except ValueError:
            pass
    for m in re.finditer(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", scan):
        d_i, m_i, y_i = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= m_i <= 12 and 1 <= d_i <= 31:
            try:
                found.append(datetime(y_i, m_i, d_i).date().isoformat())
            except ValueError:
                pass
    return found


_APPROX_QTY_RE = re.compile(r"\b(around|approx(?:imately)?|about|roughly|nearly|tentative(?:ly)?|maybe|unclear|tbd)\b|~|(?<!\d-)\b\d{1,3}\s*[-–]\s*\d{1,4}\b(?!-\d)|\b\d+\s+to\s+\d+\b", re.I)
_VAGUE_DATE_RE = re.compile(
    rf"\b(early|mid|late|end\s+of|beginning\s+of|start\s+of|tentative(?:ly)?|sometime|maybe|tbd|Q[1-4]|(?:first|second|third|fourth|last)\s+week\s+of|next\s+week|next\s+month|(?:within|in)\s+\d{{1,2}}\s+weeks?)\b"
    rf"|\b(?:around|approx(?:imately)?)\s+(?:the\s+)?(?:(?:early|mid|late)\s+)?(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}(?:st|nd|rd|th)\b|(?:\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?)?{_MONTH_RE}|Q[1-4]\b|next\s+(?:week|month)\b|(?:end|start|beginning)\s+of\b)",
    re.I,
)
_CLIENT_PAYER_RE = re.compile(r"\b(we\s+will\s+pay|client(?:\s+(?:company|organization|org|team))?\s+(?:will\s+|shall\s+)?pays?|paid\s+by\s+(?:the\s+)?(?:client|company|customer|employer|us)|our\s+cost|client'?s?\s+(?:cost|expense|budget)|we'?ll\s+bear|we\s+bear|we\s+can\s+cover|(?:the\s+)?(?:company|customer|employer)\s+(?:will\s+|shall\s+)?(?:pay|pays?|bear|bears?|cover|covers?))\b", re.I)
_ABC_PAYER_RE = re.compile(r"\b(abc(?:\s+corp)?\s+(?:as\s+usual|will\s+(?:pay|bear|cover)|pays?|bears?|covers?)|paid\s+by\s+abc(?:\s+corp)?|billed\s+to\s+abc(?:\s+corp)?|at\s+abc'?s?\s+(?:cost|expense))\b", re.I)
_TRAINEE_PAYER_RE = re.compile(r"\b(trainees?\s+(?:can|will|to|shall|must)?\s*(?:bear|pay|cover)|paid\s+by\s+trainees?|trainee[- ]?paid|self[- ]?paid|candidates?\s+(?:can|will|to|shall|must)?\s*(?:pay|bear))\b", re.I)
_NEGATED_PAYER_RE = re.compile(r"\b(?:not|never|no|won'?t|will\s+not|do\s+not|don'?t|does\s+not|doesn'?t|cannot|can'?t|neither|without)\b", re.I)
_NON_CLIENT_ORG_PREFIXES = ("abc", "trainee", "candidate", "student", "participant", "fresher", "vendor", "provider", "partner", "nobody", "no one", "none", "they", "them", "anyone", "someone")
_COST_DEFER_RE = re.compile(r"\b(cost\s+we\s+can\s+discuss|discuss\s+(?:the\s+)?(?:cost|fee|pricing|payer)|who\s+pays|payer\s+tbd)\b", re.I)
_CERT_WORD_PAT = r"(?:certif(?:ication|ications|ied)?|certs?)"
_CERT_MENTION_RE = re.compile(rf"\b{_CERT_WORD_PAT}\b", re.I)
_CERT_FOR_TRACK_PAT = r"(?:for\s+(?:the\s+)?[A-Za-z0-9_+-]+(?:\s+[A-Za-z0-9_+-]+){0,2}\s+)?"
_CERT_REQ_RE = re.compile(
    rf"\b(need\s+(?:them\s+)?(?:to\s+be\s+)?(?:[A-Za-z]+\s+){{0,2}}{_CERT_WORD_PAT}"
    rf"|{_CERT_WORD_PAT}\s+{_CERT_FOR_TRACK_PAT}(?:exam\s+)?(?:is\s+|are\s+)?(?:required|mandatory|must|needed|compulsory)"
    rf"|(?:mandatory|required|compulsory)\s+(?:[A-Za-z]+\s+)?{_CERT_WORD_PAT}"
    rf"|requires?\s+(?:[A-Za-z]+\s+)?{_CERT_WORD_PAT}"
    rf"|must\s+be\s+certified|with\s+(?:[A-Za-z]+\s+)?{_CERT_WORD_PAT}|get\s+certified)\b|,\s*certified\b",
    re.I,
)
_CERT_NOT_REQ_RE = re.compile(
    rf"\b(no\s+(?:[A-Za-z]+\s+){{0,2}}{_CERT_WORD_PAT}(?:\s+needed|\s+required)?"
    rf"|without\s+(?:[A-Za-z]+\s+){{0,2}}{_CERT_WORD_PAT}"
    rf"|{_CERT_WORD_PAT}\s+{_CERT_FOR_TRACK_PAT}(?:exam\s+)?(?:is\s+|are\s+)?(?:not\s+(?:required|needed|mandatory|compulsory)|waived|exempt|unnecessary)"
    rf"|(?:does|do)\s+not\s+(?:need|require)\s+(?:[A-Za-z]+\s+){{0,2}}{_CERT_WORD_PAT}"
    rf"|skip\s+{_CERT_WORD_PAT}|not\s+need\s+{_CERT_WORD_PAT})\b",
    re.I,
)
_CERT_OPTIONAL_RE = re.compile(
    rf"\b(?:[A-Za-z]+\s+)?{_CERT_WORD_PAT}\s+{_CERT_FOR_TRACK_PAT}(?:exam\s+)?(?:is\s+|are\s+)?optional\b"
    rf"|\boptional\s+(?:[A-Za-z]+\s+)?{_CERT_WORD_PAT}\b",
    re.I,
)
_CERT_UNCERTAIN_RE = re.compile(
    rf"\b((?:(?:some\s+of\s+them|some\s+trainees?|a\s+few)\s+)?may\s+need\s+(?:[A-Za-z]+\s+){{0,3}}{_CERT_WORD_PAT}"
    rf"|might\s+need\s+(?:[A-Za-z]+\s+){{0,3}}{_CERT_WORD_PAT}"
    rf"|maybe\s+(?:[A-Za-z]+\s+){{0,3}}{_CERT_WORD_PAT}"
    rf"|not\s+sure\s+about\s+(?:[A-Za-z]+\s+){{0,3}}{_CERT_WORD_PAT}"
    rf"|if\s+(?:[A-Za-z]+\s+){{0,2}}{_CERT_WORD_PAT}"
    rf"|whether\s+(?:[A-Za-z]+\s+){{0,3}}{_CERT_WORD_PAT})\b",
    re.I,
)
_TRACK_EXCL_RE = re.compile(r"\b(not\s+needed|not\s+required|no\s+need\s+for|without|exclude|excluded|skip|omit|don'?t\s+need|do\s+not\s+need)\b", re.I)
_TRACK_OPTIONAL_RE = re.compile(r"\b(desired|desirable|nice\s+to\s+have|good\s+to\s+have|optional|if\s+possible|if\s+time\s+permits|preferable|bonus|advantageous|should\s+know|good\s+with|familiar\s+with|comfortable\s+with)\b", re.I)
_TRACK_UNCERTAIN_RE = re.compile(r"\b(maybe|might|could\s+also)\b", re.I)
_TRACK_MANDATORY_RE = re.compile(r"\b(must|mandatory|required|essential|compulsory|need(?:\s+them)?\s+(?:trained|to\s+be\s+trained)|require\s+.*?\s+training)\b", re.I)


def _match_is_negated(clause: str, start: int, end: int) -> bool:
    window = clause[max(0, start - 24) : min(len(clause), end + 16)]
    if _NEGATED_PAYER_RE.search(clause[start:end]):
        return True
    return bool(re.search(
        r"\b(?:not|never|no|won'?t|will\s+not|do\s+not|don'?t|does\s+not|doesn'?t|cannot|can'?t|neither|without)\s+(?:have\s+to\s+|be\s+|any\s+)?(?:paid|pay|paying|bear|bearing|cover|covering|fund|funded)\b",
        window,
        re.I,
    ))


def _detect_payer_mentions(text: str, *, client_name: Optional[str] = None) -> List[str]:
    """Detect supported non-negated payer assignments across clauses, including dynamic client organization names."""
    if not text:
        return []
    found: List[str] = []
    clauses = [c.strip() for c in re.split(r"[\n;]+|(?<=[a-z0-9])\.\s+", text) if c.strip()]
    clean_client = " ".join((client_name or "").strip().split())
    client_pat = None
    if len(clean_client) >= 2 and not clean_client.casefold().startswith(_NON_CLIENT_ORG_PREFIXES):
        esc_c = re.escape(clean_client)
        client_pat = re.compile(
            rf"\b(?:{esc_c}\s+(?:will\s+|shall\s+)?(?:pay|pays?|paying|bear|bears?|cover|covers?|fund|funds?)|(?:paid|borne|covered|funded)\s+by\s+{esc_c}|(?:at|on)\s+{esc_c}'?s?\s+(?:cost|expense))\b",
            re.I,
        )
    generic_org_subj_pat = re.compile(
        r"\b([A-Z][A-Za-z0-9&.-]*(?:\s+[A-Z][A-Za-z0-9&.-]*){0,3})\s+(?:will\s+|shall\s+|is\s+going\s+to\s+|agreed\s+to\s+)?(?:pay|pays|paying|bear|bears|cover|covers|fund|funds)\b"
    )
    generic_org_by_pat = re.compile(
        r"\b(?:paid|borne|covered|funded)\s+by\s+([A-Z][A-Za-z0-9&.-]*(?:\s+[A-Z][A-Za-z0-9&.-]*){0,3})\b"
    )

    def _add(p: str) -> None:
        if p not in found:
            found.append(p)

    for cl in clauses:
        if re.search(r"^\s*[-*•]?\s*Trainees?\s+(?:will|do|shall|must|can|are)?\s*not\b", cl, re.I):
            continue
        for m in _ABC_PAYER_RE.finditer(cl):
            if not _match_is_negated(cl, m.start(), m.end()):
                _add("ABC")
                break
        for m in _TRAINEE_PAYER_RE.finditer(cl):
            if not _match_is_negated(cl, m.start(), m.end()):
                _add("TRAINEE")
                break
        client_hit = False
        for m in _CLIENT_PAYER_RE.finditer(cl):
            if not _match_is_negated(cl, m.start(), m.end()):
                _add("CLIENT")
                client_hit = True
                break
        if not client_hit and client_pat is not None:
            for m in client_pat.finditer(cl):
                if not _match_is_negated(cl, m.start(), m.end()):
                    _add("CLIENT")
                    client_hit = True
                    break
        if not client_hit:
            for org_pat in (generic_org_subj_pat, generic_org_by_pat):
                for m in org_pat.finditer(cl):
                    if _match_is_negated(cl, m.start(), m.end()):
                        continue
                    org_raw = re.sub(r"^(?:The|And|Also|However|Note|Yes)\s+", "", m.group(1).strip()).strip()
                    org_low = org_raw.casefold()
                    if not org_low or org_low.startswith(_NON_CLIENT_ORG_PREFIXES):
                        continue
                    _add("CLIENT")
                    client_hit = True
                    break
                if client_hit:
                    break
    return found


_CERT_ONLY_NEG_RE = re.compile(
    rf"\b(?:does|do)\s+not\s+(?:need|require)\s+(?:formal\s+)?(?:[A-Za-z]+\s+)?{_CERT_WORD_PAT}(?:\s+exam)?\b"
    rf"|\b(?:formal\s+)?{_CERT_WORD_PAT}\s+{_CERT_FOR_TRACK_PAT}(?:exam\s+)?(?:is\s+|are\s+)?(?:not\s+(?:required|needed|mandatory|compulsory)|waived|exempt|unnecessary)\b"
    rf"|\b(?:no|without|skip|omit)\s+(?:formal\s+)?(?:[A-Za-z]+\s+)?{_CERT_WORD_PAT}(?:\s+exam)?\b",
    re.I,
)
_CERT_POS_CLAUSE_RE = re.compile(
    rf"\b(?:formal\s+)?{_CERT_WORD_PAT}\s+{_CERT_FOR_TRACK_PAT}(?:exam\s+)?(?:is\s+|are\s+)?(?:mandatory|required|needed|compulsory|optional)\b",
    re.I,
)
_SUBSET_CERT_COUNT_RE = re.compile(
    r"\b(?:only\s+(?:for\s+)?|for\s+only\s+)?(\d{1,4})\s+(?:of\s+(?:the\s+)?\d+\s+)?(?:trainees?|candidates?|learners?|freshers?|associates?|students?)\b",
    re.I,
)
_SUBSET_CERT_WORD_RE = re.compile(
    r"\b(?:some(?:\s+of\s+them)?|subset|selected|few|half|several|\d+\s+of)\b",
    re.I,
)


def _strip_cert_negation_phrases(text: str) -> str:
    """Remove certification-specific exclusion phrases so they are never misread as training exclusion."""
    if not text:
        return ""
    return _CERT_ONLY_NEG_RE.sub(" ", text)


def _split_source_units_for_tracks(
    text: str,
    syns_map: Optional[Dict[str, List[str]]] = None,
) -> List[str]:
    """Split source body into clean sentence/bullet/semicolon units while keeping single-skill coreference on a bullet line."""
    clean = _strip_rfc822_envelope_lines(text or "")
    skill_pats: List[Tuple[str, re.Pattern[str]]] = []
    if syns_map:
        for sk_k, slist in syns_map.items():
            skill_pats.append((sk_k, re.compile(r"\b(?:" + "|".join(slist) + r")\b", re.I)))
    coref_pat = re.compile(r"\b(?:this\s+one|that\s+one|this\s+track|them|it|our\s+auditors)\b", re.I)
    other_excl_pat = re.compile(r"\b[A-Z][A-Za-z0-9_-]{2,}\s+(?:is\s+|are\s+)?(?:not\s+needed|not\s+required)\b")
    units: List[str] = []
    for raw_ln in clean.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ln) if s.strip()]
        if skill_pats and len(sents) > 1:
            matched_skills = [sk_k for sk_k, pat in skill_pats if pat.search(ln)]
            has_other_excl = any(
                other_excl_pat.search(s) and not any(pat.search(s) for _, pat in skill_pats)
                for s in sents
            )
            if len(matched_skills) == 1 and ";" not in ln and not has_other_excl:
                # Attach skill-less coreference follow-up sentences on the same single-skill line
                merged_sents: List[str] = []
                for s in sents:
                    s_has_skill = any(pat.search(s) for _, pat in skill_pats)
                    if not s_has_skill and merged_sents and coref_pat.search(s):
                        merged_sents[-1] = f"{merged_sents[-1]} {s}"
                    else:
                        merged_sents.append(s)
                sents = merged_sents
        for s in sents:
            if ";" in s:
                subs = [p.strip() for p in s.split(";") if p.strip()]
                skill_sub_cnt = sum(1 for p in subs if any(pat.search(p) for _, pat in skill_pats) or other_excl_pat.search(p)) if skill_pats else len(subs)
                units.extend(subs if (len(subs) > 1 and skill_sub_cnt >= 2) else [s])
            else:
                units.append(s)
    return units


def _narrow_unit_to_skill(
    unit: str,
    skill: str,
    syns_map: Dict[str, List[str]],
) -> str:
    """Narrow a multi-skill unit ONLY when contrasting clauses separate skills (never split coordinated '<A> and <B> are mandatory')."""
    if not unit:
        return ""
    sk_low = skill.casefold()
    sk_syns = syns_map.get(sk_low, [re.escape(sk_low)])
    pat = re.compile(r"\b(?:" + "|".join(sk_syns) + r")\b", re.I)
    other_syns = [s for k, slist in syns_map.items() if k != sk_low for s in slist]
    other_pat = re.compile(r"\b(?:" + "|".join(other_syns) + r")\b", re.I) if other_syns else None
    if not other_pat or not other_pat.search(unit):
        return unit

    # Split contrasting connectors ("while", "whereas", "but", "however", ", not X", ", except X")
    contrast_parts = [
        p.strip()
        for p in re.split(r"\s+(?:while|whereas|however|but)\s+|,\s*(?=(?:not|no|except|excluding)\b)", unit, flags=re.I)
        if p.strip()
    ]
    if len(contrast_parts) > 1 and any(pat.search(p) for p in contrast_parts):
        kept = [p for p in contrast_parts if pat.search(p)]
        if kept:
            return " ".join(kept)

    # Split comma-separated independent skill clauses only when >=2 parts contain distinct skill+predicate pairs
    comma_parts = [p.strip() for p in re.split(r"\s*,\s*", unit) if p.strip()]
    pred_pat = re.compile(r"\b(?:is|are|mandatory|required|optional|not\s+required|not\s+needed|needed|pay|pays|paid|certif|certs?|exclude|skip|desired|prefer)\b", re.I)
    if len(comma_parts) > 1:
        skill_pred_parts = [p for p in comma_parts if (pat.search(p) or other_pat.search(p)) and pred_pat.search(p)]
        if len(skill_pred_parts) >= 2 and any(pat.search(p) for p in comma_parts):
            kept_c = [p for p in comma_parts if pat.search(p)]
            if kept_c:
                return " ".join(kept_c)

    # Split ' and ' ONLY when >=2 parts each contain an independent skill + predicate (never split '<A> and <B> are mandatory')
    and_parts = [p.strip() for p in re.split(r"\s+and\s+", unit, flags=re.I) if p.strip()]
    if len(and_parts) > 1:
        skill_pred_and = [p for p in and_parts if (pat.search(p) or other_pat.search(p)) and pred_pat.search(p)]
        if len(skill_pred_and) >= 2 and any(pat.search(p) for p in and_parts):
            kept_a = [p for p in and_parts if pat.search(p)]
            if kept_a:
                return " ".join(kept_a)
    return unit


def _extract_source_track_signals(
    text: str,
    *,
    known_skills: List[str],
    client_name: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Scan all source sentences/clauses to assemble field-level track evidence without dataset hardcoding."""
    all_skills = sorted({s.strip() for s in known_skills if s and s.strip()})
    syns_map = _skill_synonyms_map(all_skills)
    units = _split_source_units_for_tracks(text or "", syns_map=syns_map)

    # Identify any global (non-skill-specific) uncertain certification sentence in the text
    any_skill_pat = (
        re.compile(r"\b(?:" + "|".join(s for slist in syns_map.values() for s in slist) + r")\b", re.I)
        if syns_map
        else None
    )
    global_cert_unc_quote = ""
    global_cert_unc_subset = False
    global_has_any_uncertain_cert = False
    for u in units:
        if _CERT_UNCERTAIN_RE.search(u):
            global_has_any_uncertain_cert = True
            if not any_skill_pat or not any_skill_pat.search(u):
                if not global_cert_unc_quote:
                    global_cert_unc_quote = u
                if _SUBSET_CERT_WORD_RE.search(u):
                    global_cert_unc_subset = True

    out: Dict[str, Dict[str, Any]] = {}
    any_track_explicit_cert = False

    for sk in all_skills:
        sk_l = sk.casefold()
        sk_syns = syns_map.get(sk_l, [re.escape(sk_l)])
        sk_pat = re.compile(r"\b(?:" + "|".join(sk_syns) + r")\b", re.I)

        matched_clauses: List[str] = []
        has_train_mand = False
        has_train_excl = False
        has_train_opt = False
        has_train_unc = False
        req_quote = ""

        payers_found: List[str] = []
        payer_quote = ""

        cert_req: Optional[bool] = None
        cert_status = "UNKNOWN"
        cert_scope = "UNKNOWN"
        cert_count: Optional[int] = None
        cert_quote = ""
        cert_payer: Optional[str] = None
        cert_saw_req = False
        cert_saw_not_req = False
        cert_saw_opt = False
        cert_saw_unc = False
        contradictions: List[str] = []

        for u in units:
            if not sk_pat.search(u):
                continue
            nc = _narrow_unit_to_skill(u, sk, syns_map)
            matched_clauses.append(nc)
            nc_low = nc.casefold()
            nc_no_cert_neg = _strip_cert_negation_phrases(nc)
            nc_train_only = _CERT_POS_CLAUSE_RE.sub(" ", nc_no_cert_neg)
            nc_train_pos = re.sub(
                r"\b(?:(?:is|are|will\s+be|was|were)\s+)?not\s+(?:mandatory|required|needed|essential|compulsory)\b",
                " ",
                nc_train_only,
                flags=re.I,
            )

            # Training requirement signals
            u_excl = bool(
                _TRACK_EXCL_RE.search(nc_no_cert_neg)
                or re.search(rf"\bno\s+{re.escape(sk_l)}\b", nc_no_cert_neg, re.I)
                or re.search(rf"\b{re.escape(sk_l)}\s+(?:training\s+)?(?:is|are)\s+not\s+(?:needed|required)\b", nc_no_cert_neg, re.I)
            )
            u_mand = bool(
                _TRACK_MANDATORY_RE.search(nc_train_pos)
                or re.search(r"\b(?:training|skills?)\s+(?:is|are)\s+(?:mandatory|required|compulsory|essential)\b", nc_train_pos, re.I)
            )
            u_opt = bool(_TRACK_OPTIONAL_RE.search(nc_train_pos))
            u_unc = bool(_TRACK_UNCERTAIN_RE.search(nc_train_pos))

            if u_excl:
                has_train_excl = True
                if not req_quote:
                    req_quote = u
            if u_mand:
                has_train_mand = True
                req_quote = u  # Prefer explicit mandatory sentence
            if u_opt and not u_mand:
                has_train_opt = True
                if not req_quote:
                    req_quote = u
            if u_unc and not u_mand:
                has_train_unc = True
                if not req_quote:
                    req_quote = u

            # Payer signals
            unit_payers = _detect_payer_mentions(nc, client_name=client_name)
            if unit_payers:
                for p in unit_payers:
                    if p not in payers_found:
                        payers_found.append(p)
                if not payer_quote:
                    payer_quote = u
                if _CERT_MENTION_RE.search(nc) and not re.search(r"\btraining\b", nc, re.I) and len(unit_payers) == 1:
                    cert_payer = unit_payers[0]

            # Certification signals
            if _CERT_MENTION_RE.search(nc_low):
                nc_sans_unc = _CERT_UNCERTAIN_RE.sub(" ", nc)
                u_c_unc = bool(_CERT_UNCERTAIN_RE.search(nc))
                u_c_opt = bool(_CERT_OPTIONAL_RE.search(nc))
                u_c_not_req = bool(_CERT_NOT_REQ_RE.search(nc_sans_unc))
                u_c_req = bool(_CERT_REQ_RE.search(_CERT_NOT_REQ_RE.sub(" ", _CERT_OPTIONAL_RE.sub(" ", nc_sans_unc))))
                if u_c_opt:
                    cert_saw_opt = True
                    if not cert_quote:
                        cert_quote = u
                if u_c_unc:
                    cert_saw_unc = True
                    if not cert_quote:
                        cert_quote = u
                    if _SUBSET_CERT_WORD_RE.search(nc):
                        cert_scope = "UNCONFIRMED_SUBSET"
                if u_c_not_req:
                    cert_saw_not_req = True
                    cert_quote = u
                if u_c_req:
                    cert_saw_req = True
                    cert_quote = u
                    sub_m = _SUBSET_CERT_COUNT_RE.search(nc)
                    if sub_m and not re.search(rf"\ball\s+{sub_m.group(1)}\b", nc, re.I):
                        cert_count = int(sub_m.group(1))
                        cert_scope = "SUBSET"
                    elif _SUBSET_CERT_WORD_RE.search(nc) and not re.search(r"\ball\s+(?:\d+\s+)?(?:trainees?|candidates?|learners?|freshers?)\b", nc, re.I):
                        cert_scope = "SUBSET"
                    elif cert_scope == "UNKNOWN":
                        cert_scope = "ALL_TRAINEES"

        if cert_saw_req and cert_saw_not_req:
            cert_req = None
            cert_status = "CONFLICTED"
            contradictions.append(f"Conflicting certification instructions detected for {sk}.")
        elif cert_saw_opt and not (cert_saw_req or cert_saw_not_req):
            cert_req = False
            cert_status = "UNCONFIRMED"
            cert_scope = "NONE"
        elif cert_saw_unc and not (cert_saw_req or cert_saw_not_req):
            cert_req = None
            cert_status = "UNCONFIRMED"
            if cert_scope == "UNKNOWN" and _SUBSET_CERT_WORD_RE.search(cert_quote):
                cert_scope = "UNCONFIRMED_SUBSET"
        elif cert_saw_req:
            cert_req = True
            cert_status = "KNOWN"
            any_track_explicit_cert = True
            if cert_scope == "UNKNOWN":
                cert_scope = "SUBSET" if cert_count is not None else "ALL_TRAINEES"
        elif cert_saw_not_req:
            cert_req = False
            cert_status = "KNOWN"
            cert_scope = "NONE"
            any_track_explicit_cert = True
        elif not has_train_excl and global_cert_unc_quote:
            cert_req = None
            cert_status = "UNCONFIRMED"
            cert_scope = "UNCONFIRMED_SUBSET" if global_cert_unc_subset else "UNKNOWN"
            cert_quote = global_cert_unc_quote

        if has_train_mand and has_train_excl:
            contradictions.append(f"Conflicting scope statements for track '{sk}' (both mandatory and excluded).")
        if len(payers_found) > 1:
            contradictions.append(f"Conflicting payer instructions detected for {sk}: {', '.join(payers_found)}.")

        best_quote = req_quote or payer_quote or cert_quote or (matched_clauses[0] if matched_clauses else "")
        out[sk_l] = {
            "skill": sk,
            "matched_clauses": matched_clauses,
            "has_train_mand": has_train_mand,
            "has_train_excl": has_train_excl,
            "has_train_opt": has_train_opt,
            "has_train_unc": has_train_unc,
            "requirement_quote": req_quote,
            "payer_quote": payer_quote,
            "certification_quote": cert_quote,
            "best_quote": best_quote,
            "detected_payers": payers_found,
            "cert_req": cert_req,
            "cert_status": cert_status,
            "cert_scope": cert_scope,
            "cert_count": cert_count,
            "cert_payer": cert_payer,
            "cert_is_optional": bool(cert_saw_opt and not cert_saw_req),
            "contradictions": contradictions,
        }

    # If another mentioned track explicitly established certification expectations and there is zero global
    # certification uncertainty, an active mentioned track with an explicit known payer but zero cert mention
    # carries INFERRED non-certification.
    if any_track_explicit_cert and not global_has_any_uncertain_cert:
        for sig in out.values():
            if (
                sig["matched_clauses"]
                and not sig["has_train_excl"]
                and sig["cert_req"] is None
                and sig["cert_status"] == "UNKNOWN"
                and len(sig["detected_payers"]) == 1
            ):
                sig["cert_req"] = False
                sig["cert_status"] = "INFERRED"
                sig["cert_scope"] = "NONE"

    return out


def _try_locate_value_span_in_source(fname: str, val: Any, source_text: str) -> Optional[str]:
    """Deterministically locate an exact verbatim supporting line/span when the LLM's value truly exists in source_text.

    Strictly refuses to invent evidence: only returns a verbatim substring of `source_text`
    when the exact scalar value (e.g., email address, city name, exact contact name) genuinely appears there.
    """
    if not source_text or val in (None, "", "unknown"):
        return None
    s_val = str(val).strip()
    if not s_val:
        return None
    if fname == "contact_email":
        if "@" not in s_val:
            return None
        for ln in source_text.splitlines():
            if s_val.casefold() in ln.casefold():
                return ln.strip()[:260]
        return None
    if fname == "contact_name":
        for ln in source_text.splitlines():
            if re.search(rf"\b{re.escape(s_val)}\b", ln, re.I):
                return ln.strip()[:260]
        return None
    if fname == "location":
        # Only recover if the city appears verbatim and is NOT negated
        for ln in source_text.splitlines():
            if re.search(rf"\b{re.escape(s_val)}\b", ln, re.I):
                if not re.search(rf"\b(?:not\s+(?:in|at)|except)\s+{re.escape(s_val)}\b", ln, re.I):
                    return ln.strip()[:260]
        return None
    if fname == "client_name":
        for ln in source_text.splitlines():
            if re.search(rf"\b{re.escape(s_val)}\b", ln, re.I):
                return ln.strip()[:260]
        return None
    if fname == "role_title":
        for ln in source_text.splitlines():
            if s_val.casefold() in ln.casefold():
                return ln.strip()[:260]
        return None
    return None


def validate_scalar_fields_semantic(
    fields_map: Dict[str, ExtractedField],
    brief_text: str,
    *,
    known_vendors: List[str],
    known_cities: List[str],
    default_year: int = 2026,
    source_texts_by_doc_id: Optional[Dict[int, str]] = None,
    current_doc_id: Optional[int] = None,
) -> Tuple[List[str], List[str]]:
    """Semantic validation for every scalar field: supporting_quote must exist in its actual source doc AND semantically support value."""
    hard_errs: List[str] = []
    warnings: List[str] = []
    known_cities_clean = sorted({c.strip() for c in known_cities if c and not c.strip().startswith("(")}, key=len, reverse=True)
    src_map: Dict[int, str] = dict(source_texts_by_doc_id or {})
    if current_doc_id is not None and current_doc_id not in src_map:
        src_map[current_doc_id] = brief_text

    # Normalize headcount/work_mode/training_mode up front for consistent downstream checks
    if "headcount" in fields_map and fields_map["headcount"].value is not None and not isinstance(fields_map["headcount"].value, int):
        nhc = normalize_field_value("headcount", fields_map["headcount"].value, default_year=default_year)
        if isinstance(nhc, int):
            fields_map["headcount"].value = nhc
    if "work_mode" in fields_map and fields_map["work_mode"].value:
        fields_map["work_mode"].value = normalize_field_value("work_mode", fields_map["work_mode"].value, default_year=default_year)
    if "training_mode_preference" in fields_map and fields_map["training_mode_preference"].value:
        fields_map["training_mode_preference"].value = normalize_field_value("training_mode_preference", fields_map["training_mode_preference"].value, default_year=default_year)

    for fname, f in fields_map.items():
        val = f.value
        status = (f.extraction_status or "UNKNOWN").upper()
        has_val = val not in (None, "", "unknown")

        if status == "KNOWN" and not has_val:
            hard_errs.append(f"Field '{fname}' marked KNOWN with empty/null value.")
            continue
        if not has_val and status != "KNOWN":
            continue

        # Resolve the authoritative source document text for THIS field (multi-source safe!)
        field_doc_id = f.source_document_id
        target_source = brief_text
        if field_doc_id is not None and field_doc_id in src_map:
            target_source = src_map[field_doc_id]
        elif field_doc_id is not None and current_doc_id is not None and field_doc_id != current_doc_id and f.validation_status == "PRESERVED":
            # Preserved field from an earlier verified source document whose raw text wasn't re-passed
            continue

        # If a quote is missing or failed verbatim match (e.g. legacy/paraphrased snippet), attempt deterministic
        # verbatim span lookup in the authoritative source ONLY when the exact value is genuinely present there!
        quote_ok = bool(f.supporting_quote and verify_quote_in_source(f.supporting_quote, target_source))
        if not quote_ok and src_map:
            # Check if quote came from another valid project source document (e.g., clarification citing initial brief)
            for alt_doc_id, alt_txt in src_map.items():
                if f.supporting_quote and verify_quote_in_source(f.supporting_quote, alt_txt):
                    target_source = alt_txt
                    f.source_document_id = alt_doc_id
                    quote_ok = True
                    break
        if not quote_ok:
            recovered_q = _try_locate_value_span_in_source(fname, val, target_source)
            if not recovered_q and src_map:
                for alt_doc_id, alt_txt in src_map.items():
                    rq = _try_locate_value_span_in_source(fname, val, alt_txt)
                    if rq:
                        recovered_q = rq
                        target_source = alt_txt
                        f.source_document_id = alt_doc_id
                        break
            if recovered_q:
                f.supporting_quote = recovered_q
                quote_ok = True
                warnings.append(f"Field '{fname}' supporting_quote aligned to verbatim source span.")

        # Any extracted non-null value or KNOWN claim MUST have a verbatim quote in its source document
        if not quote_ok:
            if f.validation_status == "UNVERIFIED_RECOVERED" and status == "UNCONFIRMED" and f.review_required:
                warnings.append(f"Field '{fname}' unverified quote downgraded to UNCONFIRMED pending human review.")
                continue
            if status == "KNOWN" or fname in {"location", "headcount", "start_date", "interview_date", "offer_date", "joining_date", "work_mode", "preferred_vendor", "contact_email"}:
                hard_errs.append(f"Field '{fname}' value '{val}' lacks a verbatim supporting_quote in brief.")
            else:
                f.review_required = True
                warnings.append(f"Field '{fname}' quote could not be verified verbatim; flagged for review.")
            continue

        # Record structured verified EvidenceRecord with exact source offsets
        ev_rec = build_evidence_record(
            field_name=fname,
            supporting_quote=f.supporting_quote,
            source_text=target_source,
            source_document_id=f.source_document_id if f.source_document_id is not None else current_doc_id,
            extraction_method="llm",
        )
        if ev_rec.verified_in_source and ev_rec.supporting_quote:
            f.supporting_quote = ev_rec.supporting_quote
            f.evidence_records = _merge_evidence_records(f.evidence_records, [ev_rec])

        q = f.supporting_quote.strip()
        q_low = q.casefold()
        enclosing = _expand_quote_in_source(q, target_source)
        enc_low = enclosing.casefold()

        if fname == "location":
            city_val = " ".join(str(val).strip().split())
            city_low = city_val.casefold()
            if re.search(r"\b(tbd|unknown|multiple|anywhere|flexible)\b", city_low):
                if status == "KNOWN":
                    hard_errs.append(f"Field 'location' marked KNOWN with non-specific value '{city_val}'.")
                continue
            if not re.search(rf"\b{re.escape(city_low)}\b", q_low):
                other_hits = [c for c in known_cities_clean if re.search(rf"\b{re.escape(c.casefold())}\b", enc_low)]
                hard_errs.append(
                    f"Field 'location' value '{city_val}' contradicts supporting_quote '{q}'"
                    + (f" (quote mentions {other_hits})" if other_hits else ".")
                )
                continue
            if re.search(rf"\b(?:not\s+(?:in|at)|except)\s+{re.escape(city_low)}\b", enc_low):
                hard_errs.append(f"Field 'location' value '{city_val}' is negated in quote '{enclosing}'.")
                continue
            # Also verify brief does not contradict if enclosing has another primary city cue without city_val
            if status == "CONFLICTED" and not re.search(rf"\b(?:not\s+(?:in|at)|except)\s+{re.escape(city_low)}\b", target_source.casefold()):
                other_hits = [
                    c for c in known_cities_clean
                    if c.casefold() != city_low and re.search(rf"\b{re.escape(c.casefold())}\b", target_source.casefold())
                ]
                if not other_hits:
                    f.extraction_status = "KNOWN"
                    f.review_required = False
                    f.validation_status = "VERIFIED"
                    warnings.append(f"Field 'location' false CONFLICTED normalized to KNOWN ({city_val}).")
            if f.extraction_status == "KNOWN":
                f.validation_status = "VERIFIED"

        elif fname == "headcount":
            if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
                hard_errs.append(f"Field 'headcount' must be a positive integer (got {val!r}).")
                continue
            # Exact integer must appear in quote outside date/currency tokens
            q_no_dates = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", q_low)
            q_no_curr = re.sub(r"(?:rs\.?|₹|inr)\s*[\d,]+", " ", q_no_dates)
            if not re.search(rf"\b{val}\b", q_no_curr):
                hard_errs.append(f"Field 'headcount' value {val} is not supported by an exact integer in supporting_quote '{q}'.")
                continue
            enc_no_dates = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", enc_low)
            if status == "KNOWN" and (_APPROX_QTY_RE.search(q_no_dates) or _APPROX_QTY_RE.search(enc_no_dates)):
                hard_errs.append(f"Field 'headcount' marked KNOWN despite approximate/uncertain phrasing in '{enclosing}'.")
                continue
            if status == "CONFLICTED" and not _APPROX_QTY_RE.search(enc_no_dates):
                hc_hits = {
                    int(m.group(1))
                    for m in re.finditer(r"\b(\d{1,4})\s+(?:trainees?|freshers?|candidates?|people|associates?|profiles?)\b", target_source, re.I)
                }
                if len(hc_hits) <= 1:
                    f.extraction_status = "KNOWN"
                    f.review_required = False
                    f.validation_status = "VERIFIED"
                    warnings.append(f"Field 'headcount' false CONFLICTED normalized to KNOWN ({val}).")
            if f.extraction_status == "KNOWN":
                f.validation_status = "VERIFIED"

        elif fname in {"start_date", "interview_date", "offer_date", "joining_date"}:
            norm_iso = normalize_field_value(fname, val, default_year=default_year)
            milestone_kw_map = {
                "start_date": r"\b(start|starts|starting|begin|commence|kickoff|kick\s+off|training)\b",
                "interview_date": r"\b(interview|interviews|assessment|selection)\b",
                "offer_date": r"\b(offer|offers|rollout)\b",
                "joining_date": r"\b(join|joining|onboard|onboarding)\b",
            }
            if not getattr(f, "temporal_metadata", None):
                f.temporal_metadata = extract_temporal_metadata(val, quote=q, default_year=default_year)
            if status in {"KNOWN", "CONFLICTED"}:
                if not isinstance(norm_iso, str) or not re.match(r"^\d{4}-\d{2}-\d{2}$", norm_iso):
                    if status == "KNOWN":
                        hard_errs.append(f"Field '{fname}' marked KNOWN without exact ISO date (got {val!r}).")
                    continue
                if _RFC822_ENVELOPE_LINE_RE.match(q) and not re.search(r"\b(start|interview|offer|join|onboard|training)\b", q_low):
                    hard_errs.append(f"Field '{fname}' cannot cite email envelope header '{q}' as a project milestone.")
                    continue
                milestone_kw = fname.replace("_date", "")
                if _VAGUE_DATE_RE.search(q_low) or _VAGUE_DATE_RE.search(enc_low):
                    sub_clauses = [c.strip() for c in re.split(r"[.;,]", enclosing) if c.strip()]
                    matching_subs = [c for c in sub_clauses if milestone_kw in c.casefold() or _parse_human_date(c, default_year=default_year) == norm_iso]
                    check_target = " ".join(matching_subs) if matching_subs else enclosing
                    if _VAGUE_DATE_RE.search(check_target.casefold()):
                        if status == "KNOWN":
                            hard_errs.append(f"Field '{fname}' marked KNOWN despite vague/tentative phrasing in '{check_target}'.")
                        continue
                dates_in_q = _extract_all_dates_from_text(q, default_year=default_year)
                if norm_iso not in dates_in_q:
                    if status == "KNOWN":
                        hard_errs.append(f"Field '{fname}' date '{norm_iso}' does not match any date in supporting_quote '{q}'.")
                    continue
                other_kws = [pat for k, pat in milestone_kw_map.items() if k != fname]
                if not re.search(milestone_kw_map[fname], enc_low) and any(re.search(op, enc_low) for op in other_kws):
                    hard_errs.append(f"Field '{fname}' quote '{enclosing}' describes a different milestone.")
                    continue
                if status == "CONFLICTED":
                    # Only keep CONFLICTED if target_source actually contains contradictory dates for THIS milestone
                    ms_pat = re.compile(milestone_kw_map[fname], re.I)
                    ms_dates: set[str] = set()
                    for ln in _strip_rfc822_envelope_lines(target_source).splitlines():
                        if ms_pat.search(ln):
                            ms_dates.update(_extract_all_dates_from_text(ln, default_year=default_year))
                    if len(ms_dates) <= 1:
                        f.extraction_status = "KNOWN"
                        f.review_required = False
                        f.validation_status = "VERIFIED"
                        f.value = norm_iso
                        warnings.append(f"Field '{fname}' false CONFLICTED normalized to KNOWN (single unambiguous date {norm_iso}).")
                else:
                    f.value = norm_iso
                    f.validation_status = "VERIFIED"
                    f.review_required = False

        elif fname == "work_mode":
            wm = str(val).casefold()
            if wm not in {"on_site", "off_site", "hybrid"}:
                hard_errs.append(f"Field 'work_mode' has invalid value '{val}'.")
                continue
            if wm == "on_site":
                if not re.search(r"\b(on[- ]?site|in[- ]?office|work\s+(?:from|at)\s+(?:office|hub|site)|at\s+(?:the\s+)?hub|wfo)\b", enc_low):
                    hard_errs.append(f"Field 'work_mode'='on_site' unsupported by quote '{enclosing}'.")
                    continue
            elif wm == "off_site":
                if not re.search(r"\b(off[- ]?site|remote(?:ly)?|work\s+from\s+home|wfh|virtual\s+role)\b", enc_low):
                    hard_errs.append(f"Field 'work_mode'='off_site' unsupported by quote '{enclosing}'.")
                    continue
            elif wm == "hybrid" and "hybrid" not in enc_low:
                hard_errs.append(f"Field 'work_mode'='hybrid' unsupported by quote '{enclosing}'.")
                continue
            if status == "CONFLICTED":
                has_off = bool(re.search(r"\b(off[- ]?site|remote(?:ly)?|work\s+from\s+home|wfh)\b", target_source.casefold()))
                has_on = bool(re.search(r"\b(on[- ]?site|in[- ]?office|wfo)\b", target_source.casefold()))
                if not (has_off and has_on):
                    f.extraction_status = "KNOWN"
                    f.review_required = False
                    f.validation_status = "VERIFIED"
                    warnings.append(f"Field 'work_mode' false CONFLICTED normalized to KNOWN ({wm}).")
            if f.extraction_status == "KNOWN":
                f.validation_status = "VERIFIED"

        elif fname == "training_mode_preference":
            tm = str(val).casefold()
            if tm not in {"classroom", "online", "hybrid", "either"}:
                hard_errs.append(f"Field 'training_mode_preference' has invalid value '{val}'.")
                continue
            if tm == "classroom":
                # Allow INFERRED when derived from work_mode="on-site", require classroom/in-person cue for KNOWN
                has_classroom = bool(re.search(r"\b(classroom|in[- ]?person|offline\s+training|physical\s+class)\b", enc_low))
                has_onsite = bool(re.search(r"\bon[- ]?site\b", enc_low))
                if not (has_classroom or (status != "KNOWN" and has_onsite)):
                    hard_errs.append(f"Field 'training_mode_preference'='classroom' unsupported by quote '{enclosing}'.")
                    continue
            elif tm == "online":
                if not re.search(r"\b(online|virtual|live\s+remote|zoom|teams)\b", enc_low):
                    hard_errs.append(f"Field 'training_mode_preference'='online' unsupported by quote '{enclosing}'.")
                    continue
            if status == "CONFLICTED":
                has_cls = bool(re.search(r"\b(classroom|in[- ]?person|offline\s+training)\b", target_source.casefold()))
                has_onl = bool(re.search(r"\b(?:(?:online|virtual|live\s+remote)(?:[- ]based)?\s+training|online\s+delivery)\b", target_source.casefold()))
                if not (has_cls and has_onl):
                    f.extraction_status = "KNOWN"
                    f.review_required = False
                    f.validation_status = "VERIFIED"
                    warnings.append(f"Field 'training_mode_preference' false CONFLICTED normalized to KNOWN ({tm}).")
            if f.extraction_status == "KNOWN":
                f.validation_status = "VERIFIED"

        elif fname == "preferred_vendor":
            pv_str = str(val).strip()
            pv_low = pv_str.casefold()
            if known_vendors and not any(pv_low in v.casefold() or v.split()[0].casefold() in pv_low for v in known_vendors):
                hard_errs.append(f"Invented/unknown preferred vendor '{pv_str}' not found in vendor catalog.")
                continue
            first_tok = pv_low.split()[0]
            if first_tok and first_tok not in q_low and first_tok not in enc_low:
                hard_errs.append(f"Preferred vendor '{pv_str}' not mentioned in supporting_quote '{q}'.")
                continue
            if status == "KNOWN":
                f.validation_status = "VERIFIED"

        elif fname == "client_name":
            cv_str = str(val).strip()
            cv_low = cv_str.casefold()
            # Do NOT allow client_name guessed solely from an email address/domain to stay KNOWN
            non_email_q = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "", q).casefold()
            if status == "KNOWN" and "@" in q and cv_low not in non_email_q:
                f.extraction_status = "INFERRED"
                f.review_required = True
                warnings.append("client_name inferred solely from email header domain; downgraded to INFERRED for verification.")
            else:
                toks = [t for t in re.findall(r"[a-z0-9]+", cv_low) if len(t) >= 2 and t not in {"ltd", "inc", "corp", "pvt", "llc"}]
                if toks and not any(t in q_low for t in toks):
                    hard_errs.append(f"Field 'client_name' value '{cv_str}' not found in supporting_quote '{q}'.")
                    continue
            if f.extraction_status == "KNOWN":
                f.validation_status = "VERIFIED"

        elif fname == "contact_name":
            cn_low = str(val).strip().casefold()
            toks = [t for t in re.findall(r"[a-z]+", cn_low) if len(t) >= 2]
            if toks and not any(t in q_low for t in toks):
                hard_errs.append(f"Field 'contact_name' value '{val}' not supported by quote '{q}'.")
                continue
            if status == "KNOWN":
                f.validation_status = "VERIFIED"

        elif fname == "contact_email":
            em = str(val).strip().casefold()
            if "@" not in em or em not in q_low:
                hard_errs.append(f"Field 'contact_email' value '{val}' not found in supporting_quote '{q}'.")
                continue
            if status == "KNOWN":
                f.validation_status = "VERIFIED"

        elif fname == "role_title":
            rt_toks = [t for t in re.findall(r"[a-z0-9]+", str(val).casefold()) if len(t) >= 3 and t not in {"for", "the", "and", "role", "roles", "team", "batch"}]
            if rt_toks and not any(t in q_low for t in rt_toks):
                hard_errs.append(f"Field 'role_title' value '{val}' not supported by quote '{q}'.")
                continue
            if status == "KNOWN":
                f.validation_status = "VERIFIED"

    return hard_errs, warnings


def _quote_targets_other_skill(
    quote: str,
    target_skill: str,
    syns_map: Dict[str, List[str]],
) -> Optional[str]:
    """Return a conflicting skill name if `quote` explicitly names another skill without mentioning `target_skill`."""
    q = (quote or "").strip()
    if not q:
        return None
    sk_low = target_skill.casefold()
    sk_syns = syns_map.get(sk_low, [re.escape(sk_low)])
    sk_pat = re.compile(r"\b(?:" + "|".join(sk_syns) + r")\b", re.I)
    if sk_pat.search(q):
        return None
    for other_k, other_syns in syns_map.items():
        if other_k == sk_low:
            continue
        other_pat = re.compile(r"\b(?:" + "|".join(other_syns) + r")\b", re.I)
        if other_pat.search(q):
            return other_k.title()
    return None


def validate_tracks_semantic(
    tracks: List[TrackRequirement],
    brief_text: str,
    *,
    known_skills: List[str],
    contradictions_out: Optional[List[str]] = None,
    client_name: Optional[str] = None,
    source_texts_by_doc_id: Optional[Dict[int, str]] = None,
) -> Tuple[List[str], List[str]]:
    """Semantic validation & attribute reconciliation for TrackRequirements across multi-sentence evidence."""
    hard_errs: List[str] = []
    warnings: List[str] = []
    all_skills = list(dict.fromkeys(known_skills + [t.skill for t in tracks]))
    syns_map = _skill_synonyms_map(all_skills)
    src_map = dict(source_texts_by_doc_id or {})
    clean_brief = _strip_rfc822_envelope_lines(brief_text or "")
    any_skill_pat = (
        re.compile(r"\b(?:" + "|".join(s for slist in syns_map.values() for s in slist) + r")\b", re.I)
        if syns_map
        else None
    )
    # Global payer statements applying explicitly to all tracks/training
    global_payer_lines = " ".join(
        ln for ln in clean_brief.splitlines()
        if re.search(r"\b(all\s+training|entire\s+batch|all\s+tracks|overall\s+cost)\b", ln, re.I)
    )
    # ONLY track-agnostic cert lines (mentioning no specific skill) may be consulted as global cert fallback!
    track_agnostic_cert_lines = " ".join(
        ln for ln in clean_brief.splitlines()
        if _CERT_MENTION_RE.search(ln) and (not any_skill_pat or not any_skill_pat.search(ln))
    ).casefold()

    signals_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}

    def _get_signals(src_txt: str) -> Dict[str, Dict[str, Any]]:
        key = str(hash(src_txt))
        if key not in signals_cache:
            signals_cache[key] = _extract_source_track_signals(
                src_txt,
                known_skills=all_skills,
                client_name=client_name,
            )
        return signals_cache[key]

    for t in tracks:
        target_src = brief_text
        if t.source_document_id is not None and t.source_document_id in src_map:
            target_src = src_map[t.source_document_id]
        # Accept valid quote from supporting_quote OR verified attribute-level quotes
        quote_ok = bool(t.supporting_quote and verify_quote_in_source(t.supporting_quote, target_src))
        if not quote_ok and t.evidence_by_attribute:
            for attr_q in t.evidence_by_attribute.values():
                aq_s = str(attr_q or "").strip()
                if aq_s and verify_quote_in_source(aq_s, target_src):
                    t.supporting_quote = aq_s
                    quote_ok = True
                    break
        if not quote_ok and src_map:
            for alt_id, alt_txt in src_map.items():
                if t.supporting_quote and verify_quote_in_source(t.supporting_quote, alt_txt):
                    target_src = alt_txt
                    t.source_document_id = alt_id
                    quote_ok = True
                    break
        if not quote_ok:
            hard_errs.append(f"Track '{t.skill}' lacks a verbatim supporting_quote in brief.")
            continue

        target_body = _strip_rfc822_envelope_lines(target_src or "")
        src_sigs = _get_signals(target_body or target_src or "")
        sig = src_sigs.get(t.skill.casefold())
        enclosing = _expand_quote_in_source(t.supporting_quote, target_src)
        skill_clause = _extract_skill_clause(t.skill, enclosing, all_skills)
        brief_skill_clause = _extract_skill_clause(t.skill, target_body or brief_text, all_skills)
        attr_q_joined = " ".join(str(v) for v in (t.evidence_by_attribute or {}).values() if v)
        combined_skill_ctx = f"{t.supporting_quote} {attr_q_joined} {skill_clause} {brief_skill_clause}".casefold()

        # Verify quote (or attribute quotes) actually references this skill or one of its known synonyms
        sk_syns = syns_map.get(t.skill.casefold(), [re.escape(t.skill.casefold())])
        sk_pat = re.compile(r"\b(?:" + "|".join(sk_syns) + r")\b", re.I)
        if not sk_pat.search(enclosing) and not sk_pat.search(t.supporting_quote) and not sk_pat.search(attr_q_joined):
            foreign = _quote_targets_other_skill(t.supporting_quote, t.skill, syns_map)
            if foreign:
                hard_errs.append(
                    f"Track '{t.skill}' supporting_quote references '{foreign}' instead of '{t.skill}' (cross-track evidence rejected)."
                )
            else:
                hard_errs.append(f"Track '{t.skill}' supporting_quote '{t.supporting_quote}' does not mention '{t.skill}'.")
            continue

        # Validate attribute-specific quotes independently & reject cross-track contamination / single-quote reuse!
        model_attr_map = dict(t.evidence_by_attribute or {}) if isinstance(t.evidence_by_attribute, dict) else {}
        attr_err = False
        for attr_k in ("required", "payer", "certification", "certification_scope"):
            aq_raw = str(model_attr_map.get(attr_k) or "").strip()
            if not aq_raw:
                continue
            aq_verified = verify_quote_in_source(aq_raw, target_src)
            if not aq_verified and src_map:
                for _alt_id, alt_txt in src_map.items():
                    if verify_quote_in_source(aq_raw, alt_txt):
                        aq_verified = True
                        break
            if not aq_verified:
                hard_errs.append(f"Track '{t.skill}' attribute '{attr_k}' quote '{aq_raw}' not found verbatim in source.")
                attr_err = True
                continue
            foreign_attr_sk = _quote_targets_other_skill(aq_raw, t.skill, syns_map)
            if foreign_attr_sk:
                hard_errs.append(
                    f"Track '{t.skill}' {attr_k}_quote references '{foreign_attr_sk}' instead of '{t.skill}' (cross-track evidence rejected)."
                )
                attr_err = True
                continue
            ev_rec = build_evidence_record(
                field_name=f"track:{t.skill}.{attr_k}",
                supporting_quote=aq_raw,
                source_text=target_src,
                source_document_id=t.source_document_id,
                extraction_method="llm_attribute",
            )
            if ev_rec.verified_in_source:
                t.evidence_records = _merge_evidence_records(t.evidence_records, [ev_rec])

        explicit_req_q = str(model_attr_map.get("required") or "").strip()
        if explicit_req_q and not _quote_targets_other_skill(explicit_req_q, t.skill, syns_map):
            rq_narrow = _narrow_unit_to_skill(explicit_req_q, t.skill, syns_map)
            rq_no_cert = _strip_cert_negation_phrases(rq_narrow)
            rq_train_only = _CERT_POS_CLAUSE_RE.sub(" ", rq_no_cert)
            rq_excl = bool(_TRACK_EXCL_RE.search(rq_no_cert))
            rq_mand = bool(_TRACK_MANDATORY_RE.search(rq_train_only))
            rq_opt = bool(_TRACK_OPTIONAL_RE.search(rq_train_only))
            if _CERT_MENTION_RE.search(rq_narrow) and not rq_train_only.strip() and not rq_excl and not rq_mand:
                hard_errs.append(
                    f"Track '{t.skill}' requirement_quote only addresses certification, not training requirement (single-quote reuse rejected)."
                )
                attr_err = True
            elif t.required is True and rq_excl and not rq_mand:
                hard_errs.append(
                    f"Track '{t.skill}' requirement_quote excludes training instead of confirming requirement (single-quote reuse rejected)."
                )
                attr_err = True
            elif t.required is True and rq_opt and not rq_mand:
                hard_errs.append(
                    f"Track '{t.skill}' requirement_quote indicates optional/desired instead of mandatory (single-quote reuse rejected)."
                )
                attr_err = True
            elif t.required is False and not rq_excl:
                hard_errs.append(
                    f"Track '{t.skill}' requirement_quote does not confirm training exclusion (single-quote reuse rejected)."
                )
                attr_err = True

        explicit_payer_q = str(model_attr_map.get("payer") or "").strip()
        if explicit_payer_q and t.payer != "UNKNOWN" and not _quote_targets_other_skill(explicit_payer_q, t.skill, syns_map):
            pq_narrow = _narrow_unit_to_skill(explicit_payer_q, t.skill, syns_map)
            pq_payers = _detect_payer_mentions(pq_narrow, client_name=client_name)
            if not pq_payers or t.payer not in pq_payers:
                hard_errs.append(
                    f"Track '{t.skill}' payer_quote lacks supporting payer evidence for '{t.payer}' (single-quote reuse rejected)."
                )
                attr_err = True

        explicit_cert_q = str(model_attr_map.get("certification") or "").strip()
        if explicit_cert_q and not _quote_targets_other_skill(explicit_cert_q, t.skill, syns_map):
            cq_narrow = _narrow_unit_to_skill(explicit_cert_q, t.skill, syns_map).casefold()
            if not _CERT_MENTION_RE.search(cq_narrow):
                if t.certification_required is not None and t.certification_status in {"KNOWN", "CONFLICTED", "UNCONFIRMED"}:
                    hard_errs.append(
                        f"Track '{t.skill}' certification_quote lacks certification evidence (single-quote reuse rejected)."
                    )
                    attr_err = True
            elif t.certification_required is not None and t.certification_status in {"KNOWN", "CONFLICTED"}:
                cq_sans_unc = _CERT_UNCERTAIN_RE.sub(" ", cq_narrow)
                if t.certification_required is True and not _CERT_REQ_RE.search(_CERT_NOT_REQ_RE.sub(" ", _CERT_OPTIONAL_RE.sub(" ", cq_sans_unc))):
                    hard_errs.append(
                        f"Track '{t.skill}' certification_quote does not confirm required certification (single-quote reuse rejected)."
                    )
                    attr_err = True
                elif t.certification_required is False and not _CERT_NOT_REQ_RE.search(cq_sans_unc):
                    hard_errs.append(
                        f"Track '{t.skill}' certification_quote does not confirm certification exclusion (single-quote reuse rejected)."
                    )
                    attr_err = True

        explicit_scope_q = str(model_attr_map.get("certification_scope") or "").strip()
        if explicit_scope_q and t.certification_scope == "SUBSET" and not _quote_targets_other_skill(explicit_scope_q, t.skill, syns_map):
            sq_narrow = _narrow_unit_to_skill(explicit_scope_q, t.skill, syns_map)
            if not (_SUBSET_CERT_COUNT_RE.search(sq_narrow) or _SUBSET_CERT_WORD_RE.search(sq_narrow)):
                hard_errs.append(
                    f"Track '{t.skill}' certification_scope_quote lacks subset trainee evidence."
                )
                attr_err = True

        if attr_err:
            continue

        # Attach verified attribute-level quotes & EvidenceRecords from genuine source signals (never duplicate req_quote into payer/cert!)
        if sig:
            if not isinstance(t.evidence_by_attribute, dict):
                t.evidence_by_attribute = {}
            for a_name, q_key in (("required", "requirement_quote"), ("payer", "payer_quote"), ("certification", "certification_quote")):
                q_str = str(sig.get(q_key) or "").strip()
                if q_str and not t.evidence_by_attribute.get(a_name):
                    t.evidence_by_attribute[a_name] = q_str[:240]
                    ev_rec = build_evidence_record(
                        field_name=f"track:{t.skill}.{a_name}",
                        supporting_quote=q_str,
                        source_text=target_src,
                        source_document_id=t.source_document_id,
                        extraction_method="source_signal",
                    )
                    if ev_rec.verified_in_source:
                        t.evidence_records = _merge_evidence_records(t.evidence_records, [ev_rec])

        # 1. Training scope (required: True vs False vs None) — strip cert-only negations before checking training exclusion!
        ctx_no_cert_neg = _strip_cert_negation_phrases(combined_skill_ctx)
        ctx_train_pos = re.sub(
            r"\b(?:(?:is|are|will\s+be|was|were)\s+)?not\s+(?:mandatory|required|needed|essential|compulsory)\b",
            " ",
            ctx_no_cert_neg,
            flags=re.I,
        )
        has_excl = bool(_TRACK_EXCL_RE.search(ctx_no_cert_neg) or re.search(rf"\bno\s+{re.escape(t.skill.casefold())}\b", ctx_no_cert_neg))
        if sig and sig["has_train_excl"] and not sig["has_train_mand"]:
            has_excl = True
        has_mandatory = bool(_TRACK_MANDATORY_RE.search(ctx_train_pos) or (sig and sig["has_train_mand"]))
        has_optional = bool(_TRACK_OPTIONAL_RE.search(ctx_train_pos) or (sig and sig["has_train_opt"]))
        has_uncertain_mod = bool(_TRACK_UNCERTAIN_RE.search(ctx_train_pos) or (sig and sig["has_train_unc"]))

        if t.required is None:
            if has_excl and not has_mandatory:
                t.required = False
                t.requirement_scope = "NOT_REQUIRED"
                t.certification_scope = "NONE"
                # Prevent 4B confusion where "Logic training is not required" was mapped to certification_required=False
                if t.certification_required is False and (not sig or sig["cert_req"] is not False):
                    t.certification_required = None
                    t.certification_status = "KNOWN"
                t.notes = (t.notes + " Reconciled to not_required from explicit training exclusion.").strip()
                warnings.append(f"Track '{t.skill}' required=None reconciled to False from explicit exclusion in source.")
            elif has_mandatory and not has_excl and not has_uncertain_mod:
                t.required = True
                t.requirement_scope = "REQUIRED"
                t.notes = (t.notes + " Reconciled to required=True from explicit mandatory statement.").strip()
                warnings.append(f"Track '{t.skill}' required=None reconciled to True from explicit mandatory clause.")
            elif has_optional and not has_mandatory:
                t.requirement_scope = "PROPOSED"

        if t.required is True:
            if has_excl and not has_mandatory:
                hard_errs.append(f"Track '{t.skill}' marked mandatory (required=True), but source excludes it: '{skill_clause}'.")
                continue
            if has_optional and not has_mandatory:
                hard_errs.append(f"Track '{t.skill}' marked mandatory (required=True), but source says desired/optional: '{skill_clause}'.")
                continue
            if has_uncertain_mod and not has_mandatory:
                t.required = None
                t.requirement_scope = "PROPOSED"
                t.notes = (t.notes + " Uncertain requirement — confirm if mandatory.").strip()
                warnings.append(f"Track '{t.skill}' downgraded from mandatory to uncertain based on '{skill_clause}'.")
            else:
                t.requirement_scope = "REQUIRED"
        if t.required is False:
            if not has_excl:
                hard_errs.append(f"Track '{t.skill}' marked excluded (required=False) without exclusion evidence in '{enclosing}'.")
                continue
            t.requirement_scope = "NOT_REQUIRED"
            t.certification_scope = "NONE"
            if t.certification_required is False and (not sig or sig["cert_req"] is not False):
                t.certification_required = None
            t.certification_status = "KNOWN"
            if t.payer == "UNKNOWN":
                t.payer_status = "KNOWN"
            continue  # Excluded tracks do not need payer/cert verification

        # 2. Payer validation (negation-safe and dynamic client-org-name-aware)
        payer_scope_ctx = "\n".join(p for p in (t.supporting_quote, attr_q_joined, skill_clause, brief_skill_clause, global_payer_lines) if p)
        detected_payers = list(sig["detected_payers"]) if (sig and sig["detected_payers"]) else _detect_payer_mentions(payer_scope_ctx, client_name=client_name)
        if not detected_payers:
            detected_payers = _detect_payer_mentions(payer_scope_ctx, client_name=client_name)

        if t.payer == "UNKNOWN" and len(detected_payers) == 1 and t.payer_status != "CONFLICTED" and "[PAYER_RECOVERY_FAILED]" not in (t.notes or ""):
            t.payer = detected_payers[0]
            t.payer_status = "KNOWN"
            warnings.append(f"Track '{t.skill}' payer reconciled to '{t.payer}' from verified source clause.")

        if t.payer != "UNKNOWN" or t.payer_status == "KNOWN":
            if t.payer == "UNKNOWN" and t.payer_status == "KNOWN":
                hard_errs.append(f"Track '{t.skill}' has payer='UNKNOWN' but claims payer_status='KNOWN'.")
            elif len(detected_payers) > 1 and t.payer_status != "CONFLICTED":
                hard_errs.append(f"Track '{t.skill}' has conflicting payer cues ({detected_payers}) without CONFLICTED status.")
                if contradictions_out is not None:
                    contradictions_out.append(f"Conflicting payer instructions detected for {t.skill}: {', '.join(detected_payers)}.")
            elif t.payer not in detected_payers:
                hard_errs.append(f"Track '{t.skill}' assigned payer '{t.payer}' without supporting payer evidence in brief/quote.")
            elif _COST_DEFER_RE.search(payer_scope_ctx.casefold()) and not detected_payers:
                hard_errs.append(f"Track '{t.skill}' assigned payer '{t.payer}' while source says cost is to be discussed.")
            elif len(detected_payers) == 1 and t.payer == detected_payers[0] and t.payer_status in {"UNKNOWN", "UNCONFIRMED", "CONFLICTED"}:
                t.payer_status = "KNOWN"

        # 3. Certification validation & reconciliation (tri-state + scope-aware, zero cross-track leakage)
        cert_ctx = f"{t.supporting_quote.casefold()} {attr_q_joined.casefold()} {skill_clause.casefold()} {brief_skill_clause.casefold()}"
        cert_ctx_sans_unc = _CERT_UNCERTAIN_RE.sub(" ", cert_ctx)
        track_agnostic_cert_sans_unc = _CERT_UNCERTAIN_RE.sub(" ", track_agnostic_cert_lines)
        cert_has_not_req = bool(_CERT_NOT_REQ_RE.search(cert_ctx_sans_unc) or (sig and sig["cert_req"] is False and not sig.get("cert_is_optional")))
        cert_has_req = bool(_CERT_REQ_RE.search(_CERT_NOT_REQ_RE.sub(" ", _CERT_OPTIONAL_RE.sub(" ", cert_ctx_sans_unc))) or (sig and sig["cert_req"] is True))
        cert_is_optional = bool((_CERT_OPTIONAL_RE.search(cert_ctx) or (sig and sig.get("cert_is_optional"))) and not _CERT_UNCERTAIN_RE.search(cert_ctx))
        cert_has_uncertain = bool(
            _CERT_UNCERTAIN_RE.search(cert_ctx)
            or (sig and sig["cert_status"] == "UNCONFIRMED" and not sig.get("cert_is_optional"))
            or (not cert_has_req and not cert_has_not_req and not cert_is_optional and _CERT_UNCERTAIN_RE.search(track_agnostic_cert_lines))
        )

        if (
            t.certification_required is None
            and t.certification_status != "CONFLICTED"
            and "[CERT_RECOVERY_FAILED]" not in (t.notes or "")
            and sig
            and sig["cert_status"] == "KNOWN"
            and sig["cert_req"] is not None
            and not cert_has_uncertain
        ):
            t.certification_required = sig["cert_req"]
            t.certification_status = "KNOWN"
            t.certification_scope = sig["cert_scope"]
            if sig.get("cert_count") is not None:
                t.certification_count = sig["cert_count"]
            warnings.append(f"Track '{t.skill}' certification reconciled to {t.certification_required} from verified source clause.")

        if (
            t.certification_required in (True, False)
            and t.certification_status not in {"CONFLICTED", "UNCONFIRMED"}
            and cert_has_req
            and cert_has_not_req
        ):
            cand_conf = _find_track_attribute_candidates(
                skill=t.skill,
                attribute="certification",
                brief_text=brief_text,
                doc_id=int(getattr(t, "source_document_id", None) or 0),
                source_texts_by_doc_id=source_texts_by_doc_id,
                known_skills=known_skills,
                client_name=client_name,
            )
            if cand_conf.get("has_conflict"):
                hard_errs.append(
                    f"Track '{t.skill}' has conflicting certification statements in source; cannot arbitrarily assert {t.certification_required}."
                )
                if contradictions_out is not None and cand_conf.get("conflict_reason"):
                    contradictions_out.append(cand_conf["conflict_reason"])
                continue

        if t.certification_required is True:
            if cert_has_uncertain and not cert_has_req:
                hard_errs.append(f"Track '{t.skill}' marked certification_required=True despite uncertain certification phrasing.")
                continue
            if not cert_has_req and not _CERT_REQ_RE.search(_CERT_NOT_REQ_RE.sub(" ", track_agnostic_cert_sans_unc)):
                hard_errs.append(f"Track '{t.skill}' marked certification_required=True without supporting certification requirement in brief.")
                continue
            t.certification_status = "KNOWN"
            if sig and sig.get("cert_scope") in {"ALL_TRAINEES", "SUBSET"}:
                t.certification_scope = sig["cert_scope"]
                if sig.get("cert_count") is not None:
                    t.certification_count = sig["cert_count"]
            elif t.certification_scope not in {"ALL_TRAINEES", "SUBSET"}:
                t.certification_scope = "SUBSET" if t.certification_count else "ALL_TRAINEES"
        elif t.certification_required is False:
            if cert_has_uncertain:
                hard_errs.append(f"Track '{t.skill}' converted uncertain certification into Not Required (False).")
                continue
            if cert_has_not_req or _CERT_NOT_REQ_RE.search(track_agnostic_cert_sans_unc):
                t.certification_status = "KNOWN"
                t.certification_scope = "NONE"
            elif cert_is_optional:
                if t.certification_status == "KNOWN":
                    hard_errs.append(
                        f"Track '{t.skill}' marked certification_status='KNOWN' (Not Required) while source states certification is optional."
                    )
                    continue
                t.certification_status = "UNCONFIRMED"
                t.certification_scope = "NONE"
                warnings.append(f"Track '{t.skill}' optional certification kept UNCONFIRMED for client confirmation.")
            elif t.certification_status == "KNOWN":
                hard_errs.append(f"Track '{t.skill}' marked certification_status='KNOWN' (Not Required) without explicit exclusion evidence.")
                continue
            elif t.certification_status == "INFERRED":
                pass  # Preserve explicit INFERRED marker when supplied cleanly
            else:
                # Model left certification_required=False without explicit negation or INFERRED claim -> keep tri-state uncertain
                t.certification_required = None
                t.certification_status = "UNCONFIRMED" if cert_has_uncertain else "UNKNOWN"
                t.certification_scope = sig["cert_scope"] if sig else "UNKNOWN"
        else:
            if (cert_has_uncertain or cert_is_optional) and t.certification_status != "CONFLICTED":
                t.certification_status = "UNCONFIRMED"
                if sig and sig.get("cert_scope") != "UNKNOWN":
                    t.certification_scope = sig["cert_scope"]

    return hard_errs, warnings


def validate_planner_semantic_evidence(
    out: PlannerOutput,
    brief_text: str,
    *,
    known_skills: List[str],
    known_vendors: List[str],
    known_cities: List[str],
    default_year: int = 2026,
    source_texts_by_doc_id: Optional[Dict[int, str]] = None,
    current_doc_id: Optional[int] = None,
    client_name: Optional[str] = None,
) -> Tuple[List[str], List[str]]:
    """Run complete semantic evidence validation across all PlannerOutput scalar fields and tracks."""
    fields_map = {k: getattr(out, k) for k in _SCALAR_FIELD_KEYS}
    s_hard, s_warn = validate_scalar_fields_semantic(
        fields_map,
        brief_text,
        known_vendors=known_vendors,
        known_cities=known_cities,
        default_year=default_year,
        source_texts_by_doc_id=source_texts_by_doc_id,
        current_doc_id=current_doc_id,
    )
    eff_client = (str(out.client_name.value).strip() if out.client_name and out.client_name.value else None) or client_name
    t_hard, t_warn = validate_tracks_semantic(
        out.tracks,
        brief_text,
        known_skills=known_skills,
        contradictions_out=out.contradictions,
        client_name=eff_client,
        source_texts_by_doc_id=source_texts_by_doc_id,
    )
    return s_hard + t_hard, s_warn + t_warn


def _merge_field_chunk_results(
    field_dicts: List[Dict[str, ExtractedField]],
    keys: Tuple[str, ...],
    contradictions: List[str],
    *,
    default_year: int = 2026,
    doc_id: Optional[int] = None,
    source_text: str = "",
) -> Dict[str, ExtractedField]:
    """Merge extracted scalar fields across chunks preserving verbatim per-chunk EvidenceRecords without synthetic concatenation."""
    rank = {"HUMAN_VERIFIED": 4, "KNOWN": 3, "INFERRED": 2, "UNCONFIRMED": 2, "CONFLICTED": 3, "REJECTED": 0, "UNKNOWN": 0}
    merged: Dict[str, ExtractedField] = {}
    for k in keys:
        best: Optional[ExtractedField] = None
        for fd in field_dicts:
            cur = fd.get(k)
            if cur is None or (cur.value in (None, "", "unknown") and cur.extraction_status == "UNKNOWN"):
                continue
            if cur.supporting_quote and not cur.evidence_records:
                cur.evidence_records = [
                    build_evidence_record(
                        field_name=k,
                        supporting_quote=cur.supporting_quote,
                        source_text=source_text,
                        source_document_id=cur.source_document_id if cur.source_document_id is not None else doc_id,
                    )
                ]
            if best is None:
                best = cur
                continue
            if best.value in (None, "", "unknown"):
                best = cur
                continue
            if cur.value in (None, "", "unknown"):
                continue
            if values_equivalent(k, best.value, cur.value, default_year=default_year):
                best.evidence_records = _merge_evidence_records(best.evidence_records, cur.evidence_records)
                q1, q2 = (best.supporting_quote or "").strip(), (cur.supporting_quote or "").strip()
                # Keep ONE clean verbatim primary supporting_quote (prefer verified/higher-rank chunk, NEVER concatenate with ' | ')
                if not q1 and q2:
                    best.supporting_quote = q2
                    best.source_document_id = cur.source_document_id if cur.source_document_id is not None else best.source_document_id
                elif q2 and rank.get(cur.extraction_status, 0) > rank.get(best.extraction_status, 0):
                    best.supporting_quote = q2
                    best.source_document_id = cur.source_document_id if cur.source_document_id is not None else best.source_document_id
                if rank.get(cur.extraction_status, 0) > rank.get(best.extraction_status, 0):
                    best.extraction_status = cur.extraction_status
                best.confidence_estimate = max(best.confidence_estimate, cur.confidence_estimate)
                best.review_required = best.review_required and cur.review_required
            else:
                if best.extraction_status == "KNOWN" and cur.extraction_status == "KNOWN":
                    msg = f"Conflicting values across brief sections for '{k}': '{best.value}' vs '{cur.value}'."
                    if msg not in contradictions:
                        contradictions.append(msg)
                    best.extraction_status = "CONFLICTED"
                    best.review_required = True
                    for r in cur.evidence_records:
                        r.evidence_status = "CONFLICTING"
                    best.evidence_records = _merge_evidence_records(best.evidence_records, cur.evidence_records)
                elif rank.get(cur.extraction_status, 0) > rank.get(best.extraction_status, 0):
                    best = cur
        if best is None:
            best = ExtractedField(value=None, extraction_status="UNKNOWN", source_document_id=doc_id)
        merged[k] = best
    return merged


def _merge_track_chunk_results(
    track_lists: List[List[TrackRequirement]],
    contradictions: List[str],
    *,
    doc_id: Optional[int] = None,
    source_text: str = "",
) -> List[TrackRequirement]:
    """Merge TrackRequirements across document chunks preserving clean verbatim EvidenceRecords without synthetic concatenation."""
    by_skill: Dict[str, TrackRequirement] = {}
    order: List[str] = []
    for tlist in track_lists:
        for t in tlist:
            if t.supporting_quote and not t.evidence_records:
                t.evidence_records = [
                    build_evidence_record(
                        field_name=f"track:{t.skill}",
                        supporting_quote=t.supporting_quote,
                        source_text=source_text,
                        source_document_id=t.source_document_id if t.source_document_id is not None else doc_id,
                    )
                ]
            k = t.skill.casefold()
            if k not in by_skill:
                by_skill[k] = t
                order.append(k)
                continue
            prev = by_skill[k]
            if prev.required is None and t.required is not None:
                prev.required = t.required
                prev.requirement_scope = t.requirement_scope
            elif prev.required is not None and t.required is not None and prev.required != t.required:
                prev.required = None
                prev.requirement_scope = "PROPOSED"
                contradictions.append(f"Conflicting requirement scope across brief sections for track '{t.skill}'.")
            if prev.payer == "UNKNOWN" and t.payer != "UNKNOWN":
                prev.payer = t.payer
                prev.payer_status = t.payer_status
            elif prev.payer != "UNKNOWN" and t.payer != "UNKNOWN" and prev.payer != t.payer:
                prev.payer = "UNKNOWN"
                prev.payer_status = "CONFLICTED"
                contradictions.append(f"Conflicting payers across brief sections for '{t.skill}': {prev.payer} vs {t.payer}.")
            if prev.certification_required is None and t.certification_required is not None:
                prev.certification_required = t.certification_required
                prev.certification_status = t.certification_status
                prev.certification_scope = t.certification_scope
                prev.certification_count = t.certification_count
            elif prev.certification_status != "KNOWN" and t.certification_status == "KNOWN":
                prev.certification_required = t.certification_required
                prev.certification_status = t.certification_status
                prev.certification_scope = t.certification_scope
                prev.certification_count = t.certification_count
            if t.evidence_by_attribute:
                prev.evidence_by_attribute = {**(prev.evidence_by_attribute or {}), **t.evidence_by_attribute}
            prev.evidence_records = _merge_evidence_records(prev.evidence_records, t.evidence_records)
            if not (prev.supporting_quote or "").strip() and (t.supporting_quote or "").strip():
                prev.supporting_quote = t.supporting_quote.strip()
            prev.confidence_estimate = max(prev.confidence_estimate, t.confidence_estimate)
    return [by_skill[k] for k in order]


def _detect_unextracted_source_cues(
    brief_text: str,
    planner_out: PlannerOutput,
    *,
    known_skills: List[str],
    known_cities: List[str],
    known_vendors: List[str],
    default_year: int = 2026,
    prior_confirmed_keys: Optional[set[str]] = None,
) -> Dict[str, Any]:
    """Detect explicit operational cues present in source text that extraction omitted on unresolved fields."""
    body = _strip_rfc822_envelope_lines(brief_text or "")
    body_lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    low_body = body.casefold()
    confirmed = {str(k).casefold() for k in (prior_confirmed_keys or set())}

    def _is_unresolved(fk: str) -> bool:
        if fk.casefold() in confirmed:
            return False
        ef: Optional[ExtractedField] = getattr(planner_out, fk, None)
        if ef is None:
            return True
        return ef.extraction_status == "UNKNOWN" or ef.value in (None, "", "unknown")

    missed_scalars: List[str] = []

    if _is_unresolved("location"):
        non_geo = {"online", "remote", "virtual", "hybrid", "(online)", "tbd", "unknown"}
        for city in sorted(set(known_cities), key=len, reverse=True):
            c_clean = (city or "").strip()
            if not c_clean or c_clean.startswith("(") or c_clean.casefold() in non_geo:
                continue
            if re.search(rf"\b{re.escape(c_clean)}\b", body, re.I) and not re.search(
                rf"\b(?:not\s+(?:in|at)|except)\s+{re.escape(c_clean)}\b", body, re.I
            ):
                missed_scalars.append("location")
                break

    if _is_unresolved("headcount"):
        if re.search(
            r"\b(?:(?:around|approx(?:imately)?|about|roughly|nearly)\s+)?\d{1,4}\s+(?:trainees?|freshers?|candidates?|people|associates?|profiles?|learners?)\b",
            low_body,
        ):
            missed_scalars.append("headcount")

    if _is_unresolved("work_mode"):
        if re.search(
            r"\b(work\s+(?:on[- ]?site|off[- ]?site|remotely)|on[- ]?site|in[- ]?office|off[- ]?site|remote\s+role|hybrid)\b",
            low_body,
        ):
            missed_scalars.append("work_mode")

    if _is_unresolved("training_mode_preference"):
        if re.search(
            r"\b(classroom(?:[- ]based)?\s+training|in[- ]?person\s+training|offline\s+training|(?:online|virtual)(?:[- ]based)?\s+training|online\s+delivery)\b",
            low_body,
        ):
            missed_scalars.append("training_mode_preference")

    if _is_unresolved("preferred_vendor"):
        for vname in known_vendors:
            short = (vname or "").split()[0] if vname else ""
            if len(short) >= 4 and re.search(rf"\b{re.escape(short)}\b", body, re.I):
                missed_scalars.append("preferred_vendor")
                break

    milestone_pats = {
        "start_date": r"\b(training\s+(?:to\s+)?start|start(?:s|ing)?|commence|kickoff|kick\s+off)\b",
        "interview_date": r"\b(interview|interviews|assessment)\b",
        "offer_date": r"\b(offer|offers|rollout)\b",
        "joining_date": r"\b(join|joining|onboard|onboarding)\b",
    }
    for dkey, dpat in milestone_pats.items():
        if not _is_unresolved(dkey):
            continue
        pat = re.compile(dpat, re.I)
        for ln in body_lines:
            for sub in _split_clauses_preserving_dates(ln):
                if pat.search(sub) and (
                    _extract_all_dates_from_text(sub, default_year=default_year)
                    or extract_temporal_metadata(sub, quote=sub, default_year=default_year) is not None
                ):
                    missed_scalars.append(dkey)
                    break
            if dkey in missed_scalars:
                break

    sigs = _extract_source_track_signals(body, known_skills=known_skills)
    extracted_skills = {t.skill.casefold() for t in planner_out.tracks}
    missed_tracks: List[str] = [
        sig["skill"]
        for sk_l, sig in sigs.items()
        if sig.get("matched_clauses")
        and sk_l not in extracted_skills
        and f"track:{sk_l}" not in confirmed
    ]

    return {
        "missed_scalar_keys": missed_scalars,
        "missed_tracks": missed_tracks,
    }


def _is_hard_semantic_contradiction(err_msg: str) -> bool:
    """Distinguish direct semantic hallucinations/contradictions from recoverable missing-quote issues."""
    low = (err_msg or "").casefold()
    contradiction_cues = (
        "contradicts supporting_quote",
        "is negated in quote",
        "assigned payer",
        "desired/optional",
        "source excludes it",
        "converted uncertain certification",
        "marked certification_required=true",
        "marked certification_status='known'",
        "invented/unknown preferred vendor",
        "not mentioned in supporting_quote",
        "not supported by",
        "describes a different milestone",
        "does not match any date",
        "conflicting payer cues",
        "marked known despite",
        "unsupported by quote",
        "single-quote reuse rejected",
        "cross-track evidence rejected",
        "not found verbatim in source",
    )
    return any(cue in low for cue in contradiction_cues)


def _is_evidence_grounding_mismatch(err_msg: str) -> bool:
    """Return True when an error represents an evidence/quote grounding defect eligible for attribute recovery."""
    low = (err_msg or "").casefold()
    return any(
        cue in low
        for cue in (
            "single-quote reuse rejected",
            "cross-track evidence rejected",
            "not found verbatim in source",
            "lacks a verbatim supporting_quote",
            "does not mention",
            "lacks subset trainee evidence",
            "lacks certification evidence",
            "lacks supporting payer evidence",
            "does not confirm required certification",
            "does not confirm certification exclusion",
            "only addresses certification",
            "excludes training instead of confirming",
            "does not confirm training exclusion",
            "while source states certification is optional",
        )
    )


def _parse_validation_error_target(err_msg: str) -> Optional[Dict[str, str]]:
    """Classify a scalar or track semantic validation error into its exact target attribute."""
    msg = (err_msg or "").strip()
    m_fld = re.match(r"^Field '([a-z_]+)'", msg)
    if m_fld:
        return {"kind": "field", "field_key": m_fld.group(1), "error": msg}
    m_tr = re.match(r"^Track '([^']+)'\s+(.+)$", msg)
    if not m_tr:
        return None
    skill = m_tr.group(1)
    rest = m_tr.group(2).casefold()
    m_attr = re.match(r"attribute '([a-z_]+)'", rest)
    if m_attr:
        attr = m_attr.group(1)
    elif "certification_scope_quote" in rest or "certification_scope" in rest:
        attr = "certification_scope"
    elif "certification_quote" in rest or "certification" in rest:
        attr = "certification"
    elif "payer_quote" in rest or "assigned payer" in rest or "payer" in rest:
        attr = "payer"
    elif "requirement_quote" in rest or "marked mandatory" in rest or "marked excluded" in rest:
        attr = "required"
    else:
        attr = "supporting"
    return {"kind": "track", "skill": skill, "attribute": attr, "error": msg}


def _find_track_attribute_candidates(
    *,
    skill: str,
    attribute: str,
    brief_text: str,
    doc_id: Optional[int],
    source_texts_by_doc_id: Dict[int, str],
    known_skills: List[str],
    client_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Search authoritative source documents for verbatim attribute candidates & detect contradictory statements."""
    all_skills = list(dict.fromkeys(list(known_skills) + [skill]))
    syns_map = _skill_synonyms_map(all_skills)
    sk_low = skill.casefold()
    sk_syns = syns_map.get(sk_low, [re.escape(sk_low)])
    sk_pat = re.compile(r"\b(?:" + "|".join(sk_syns) + r")\b", re.I)
    any_skill_pat = (
        re.compile(r"\b(?:" + "|".join(s for slist in syns_map.values() for s in slist) + r")\b", re.I)
        if syns_map
        else None
    )

    ordered_docs: List[Tuple[Optional[int], str]] = []
    if brief_text:
        ordered_docs.append((doc_id, brief_text))
    for alt_id in sorted(source_texts_by_doc_id.keys(), reverse=True):
        if alt_id != doc_id and source_texts_by_doc_id[alt_id]:
            ordered_docs.append((alt_id, source_texts_by_doc_id[alt_id]))

    def _collect_from_doc(d_id: Optional[int], d_txt: str, *, include_agnostic: bool = False) -> Tuple[List[Dict[str, Any]], List[str]]:
        clean = _strip_rfc822_envelope_lines(d_txt or "")
        units = _split_source_units_for_tracks(clean, syns_map=syns_map)
        cands: List[Dict[str, Any]] = []
        excerpt_lines: List[str] = []
        seen_q: set[str] = set()

        for u in units:
            has_sk = bool(sk_pat.search(u))
            is_agnostic = (not any_skill_pat or not any_skill_pat.search(u))
            if not has_sk and not (include_agnostic and is_agnostic):
                continue
            if has_sk:
                excerpt_lines.append(u)
            nc = _narrow_unit_to_skill(u, skill, syns_map) if has_sk else u
            # Choose verbatim substring from d_txt (narrowed sub-clause if verbatim, else full unit)
            q_cand = nc if (nc != u and verify_quote_in_source(nc, d_txt)) else u
            s_off, e_off, exact_q = locate_quote_span(q_cand, d_txt)
            if not exact_q:
                s_off, e_off, exact_q = locate_quote_span(u, d_txt)
            quote_str = (exact_q or q_cand).strip()
            if not quote_str or not verify_quote_in_source(quote_str, d_txt):
                continue

            q_key = quote_str.casefold()
            if attribute in {"certification", "certification_scope"}:
                if not _CERT_MENTION_RE.search(nc):
                    continue
                if include_agnostic and not has_sk and u not in excerpt_lines:
                    excerpt_lines.append(u)
                nc_sans_unc = _CERT_UNCERTAIN_RE.sub(" ", nc)
                u_unc = bool(_CERT_UNCERTAIN_RE.search(nc))
                u_opt = bool(_CERT_OPTIONAL_RE.search(nc)) and not u_unc
                u_not = bool(_CERT_NOT_REQ_RE.search(nc_sans_unc))
                u_req = bool(_CERT_REQ_RE.search(_CERT_NOT_REQ_RE.sub(" ", _CERT_OPTIONAL_RE.sub(" ", nc_sans_unc))))
                if u_req and u_not:
                    pol = "CONFLICTED"
                elif u_unc:
                    pol = "UNCERTAIN"
                elif u_opt:
                    pol = "OPTIONAL"
                elif u_not:
                    pol = "NOT_REQUIRED"
                elif u_req:
                    pol = "REQUIRED"
                else:
                    # Mentions certification solely for payment/misc without requirement polarity
                    continue
                scope = "UNKNOWN"
                cnt: Optional[int] = None
                sub_m = _SUBSET_CERT_COUNT_RE.search(nc)
                if sub_m and not re.search(rf"\ball\s+{sub_m.group(1)}\b", nc, re.I):
                    cnt = int(sub_m.group(1))
                    scope = "SUBSET"
                elif _SUBSET_CERT_WORD_RE.search(nc) and not re.search(r"\ball\s+(?:\d+\s+)?(?:trainees?|candidates?|learners?|freshers?)\b", nc, re.I):
                    scope = "UNCONFIRMED_SUBSET" if pol == "UNCERTAIN" else "SUBSET"
                elif pol == "REQUIRED":
                    scope = "ALL_TRAINEES"
                elif pol in {"NOT_REQUIRED", "OPTIONAL"}:
                    scope = "NONE"
                if q_key not in seen_q:
                    seen_q.add(q_key)
                    cands.append({
                        "quote": quote_str,
                        "source_document_id": d_id,
                        "start_offset": s_off,
                        "end_offset": e_off,
                        "polarity": pol,
                        "scope": scope,
                        "count": cnt,
                    })
            elif attribute == "payer":
                payers = _detect_payer_mentions(nc, client_name=client_name)
                if not payers:
                    continue
                if include_agnostic and not has_sk and u not in excerpt_lines:
                    excerpt_lines.append(u)
                if q_key not in seen_q:
                    seen_q.add(q_key)
                    cands.append({
                        "quote": quote_str,
                        "source_document_id": d_id,
                        "start_offset": s_off,
                        "end_offset": e_off,
                        "payers": payers,
                    })
            elif attribute == "required":
                nc_no_cert = _strip_cert_negation_phrases(nc)
                nc_train_only = _CERT_POS_CLAUSE_RE.sub(" ", nc_no_cert)
                u_excl = bool(_TRACK_EXCL_RE.search(nc_no_cert) or re.search(rf"\bno\s+{re.escape(sk_low)}\b", nc_no_cert, re.I))
                u_mand = bool(_TRACK_MANDATORY_RE.search(nc_train_only) or re.search(r"\b(?:training|skills?)\s+(?:is|are)\s+(?:mandatory|required|compulsory|essential)\b", nc_train_only, re.I))
                u_opt = bool(_TRACK_OPTIONAL_RE.search(nc_train_only))
                u_unc = bool(_TRACK_UNCERTAIN_RE.search(nc_train_only))
                if u_mand and u_excl:
                    pol = "CONFLICTED"
                elif u_mand:
                    pol = "REQUIRED"
                elif u_excl:
                    pol = "NOT_REQUIRED"
                elif u_opt:
                    pol = "OPTIONAL"
                elif u_unc:
                    pol = "UNCERTAIN"
                else:
                    continue
                if q_key not in seen_q:
                    seen_q.add(q_key)
                    cands.append({
                        "quote": quote_str,
                        "source_document_id": d_id,
                        "start_offset": s_off,
                        "end_offset": e_off,
                        "polarity": pol,
                    })
            else:
                if has_sk and q_key not in seen_q:
                    seen_q.add(q_key)
                    cands.append({
                        "quote": quote_str,
                        "source_document_id": d_id,
                        "start_offset": s_off,
                        "end_offset": e_off,
                        "polarity": "MENTION",
                    })
        return cands, excerpt_lines

    chosen_cands: List[Dict[str, Any]] = []
    excerpt_pool: List[str] = []
    for d_id, d_txt in ordered_docs:
        c_spec, ex_lines = _collect_from_doc(d_id, d_txt, include_agnostic=False)
        for ln in ex_lines:
            if ln not in excerpt_pool:
                excerpt_pool.append(ln)
        if not c_spec and attribute in {"certification", "certification_scope", "payer"}:
            c_spec, ag_lines = _collect_from_doc(d_id, d_txt, include_agnostic=True)
            for ln in ag_lines:
                if ln not in excerpt_pool:
                    excerpt_pool.append(ln)
        if c_spec:
            chosen_cands = c_spec
            break  # Stay scoped to authoritative document containing evidence for this attribute!

    has_conflict = False
    conflict_reason = ""
    if attribute in {"certification", "certification_scope"} and chosen_cands:
        pols = {c["polarity"] for c in chosen_cands}
        if "CONFLICTED" in pols or {"REQUIRED", "NOT_REQUIRED"}.issubset(pols) or ({"REQUIRED", "OPTIONAL"}.issubset(pols)):
            has_conflict = True
            conflict_reason = f"Contradictory certification evidence found in source for {skill}."
    elif attribute == "payer" and chosen_cands:
        all_p = sorted({p for c in chosen_cands for p in (c.get("payers") or [])})
        if len(all_p) > 1:
            has_conflict = True
            conflict_reason = f"Contradictory payer evidence found in source for {skill}: {', '.join(all_p)}."
    elif attribute == "required" and chosen_cands:
        pols = {c["polarity"] for c in chosen_cands}
        if "CONFLICTED" in pols or {"REQUIRED", "NOT_REQUIRED"}.issubset(pols):
            has_conflict = True
            conflict_reason = f"Contradictory requirement scope evidence found in source for {skill}."

    focused_excerpt = "\n".join(excerpt_pool[:10]).strip()
    if not focused_excerpt and brief_text:
        focused_excerpt = _strip_rfc822_envelope_lines(brief_text).strip()[:900]
    return {
        "candidates": chosen_cands,
        "has_conflict": has_conflict,
        "conflict_reason": conflict_reason,
        "focused_excerpt": focused_excerpt,
    }


def run_planner_agent(
    *,
    brief_text: str,
    catalog_batches: List[Dict[str, Any]],
    reserved_by_batch: Dict[int, int],
    policy: Dict[str, Any],
    model_manager: OllamaModelManager,
    doc_id: Optional[int] = None,
    existing_requirements: Optional[Dict[str, Any]] = None,
    allow_fallback: bool = True,
    default_year: int = 2026,
    use_cache: bool = True,
    model_override: Optional[str] = None,
    requirement_version: str = "",
    source_texts_by_doc_id: Optional[Dict[int, str]] = None,
    progress_callback: Optional[Callable[[str, int, str], None]] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """Run Agent 1 (Project Planner) with adaptive compact vs modular routing, multi-source evidence, and semantic validation."""
    t0 = time.monotonic()

    def _emit_progress(stage: str, pct: int, detail: str) -> None:
        if progress_callback is not None:
            try:
                progress_callback(stage, pct, detail)
            except Exception:
                pass

    _emit_progress("metadata_extraction", 12, "Extracting deterministic email metadata & catalog context")
    known_skills = sorted({str(b["skill"]) for b in catalog_batches if b.get("skill")}) or ["Computer", "Business", "Logic"]
    known_vendors = sorted({str(b["vendor_name"]) for b in catalog_batches if b.get("vendor_name")})
    known_cities = sorted({str(b["city"]) for b in catalog_batches if b.get("city")})

    # Always run deterministic email metadata extraction (available to BOTH live LLM & fallback!)
    parsed_meta = parse_text_or_email(brief_text.encode("utf-8"), ext=".txt", default_year=default_year)
    effective_brief_for_llm = parsed_meta.authoritative_text if (parsed_meta.quoted_history_text and len(parsed_meta.authoritative_text) >= 40) else brief_text
    src_texts_map: Dict[int, str] = dict(source_texts_by_doc_id or {})
    if doc_id is not None:
        src_texts_map[doc_id] = brief_text

    system_prompt = load_prompt_template("planner_v1.txt")
    prior_compact: Dict[str, Any] = {}
    unresolved_keys: List[str] = []
    prior_confirmed_keys: set[str] = set()
    _operational_scalar_keys = (
        "role_title", "location", "headcount", "work_mode", "training_mode_preference",
        "preferred_vendor", "start_date", "interview_date", "offer_date", "joining_date",
    )
    if existing_requirements:
        for k in _SCALAR_FIELD_KEYS:
            pv = existing_requirements.get(k)
            if isinstance(pv, dict) and pv.get("extraction_status") in {"KNOWN", "HUMAN_VERIFIED"} and pv.get("value") not in (None, ""):
                prior_compact[k] = pv.get("value")
                prior_confirmed_keys.add(k.casefold())
            elif k in _operational_scalar_keys:
                unresolved_keys.append(k)
        if existing_requirements.get("_tracks"):
            prior_compact["tracks"] = [
                f"{t.get('skill')}(req={t.get('required')},pay={t.get('payer')},cert={t.get('certification_required')})"
                for t in (existing_requirements.get("_tracks") or [])
                if isinstance(t, dict) and t.get("skill")
            ]
            for t in (existing_requirements.get("_tracks") or []):
                if isinstance(t, dict) and t.get("skill") and t.get("required") is not None:
                    prior_confirmed_keys.add(f"track:{str(t['skill']).casefold()}")

    ctx_summary: Dict[str, Any] = {
        "available_skills": known_skills,
        "policy_version": policy.get("version_tag"),
    }
    if not prior_compact.get("location"):
        ctx_summary["available_cities"] = [c for c in known_cities if not c.startswith("(")][:25]
    if prior_compact:
        ctx_summary["confirmed"] = prior_compact
        if unresolved_keys:
            ctx_summary["focus_unresolved"] = unresolved_keys
    if parsed_meta.is_gmail_export or parsed_meta.is_forwarded:
        ctx_summary["email_note"] = {
            "is_forwarded": parsed_meta.is_forwarded,
            "is_gmail_export": parsed_meta.is_gmail_export,
            "original_sender": parsed_meta.original_sender_email,
            "gmail_account_owner": parsed_meta.gmail_account_owner,
        }

    budget = model_manager.config.budget_for("planner")
    max_schema_tokens = max(
        estimate_tokens(json.dumps(PLANNER_PROFILE_JSON_SCHEMA)),
        estimate_tokens(json.dumps(PLANNER_TIMELINE_JSON_SCHEMA)),
        estimate_tokens(json.dumps(PLANNER_TRACKS_JSON_SCHEMA)),
    )
    combined_schema_tokens = estimate_gbnf_overhead_tokens(PLANNER_COMPACT_COMBINED_JSON_SCHEMA)
    sys_tokens = estimate_tokens(system_prompt)
    ctx_json = json.dumps(ctx_summary, ensure_ascii=False)
    # Trim optional context fields cleanly if tight on low-RAM context window
    if sys_tokens + estimate_tokens(ctx_json) + max(max_schema_tokens, combined_schema_tokens) + 420 > budget.context_length:
        ctx_summary.pop("available_cities", None)
        ctx_json = json.dumps(ctx_summary, ensure_ascii=False)
    if sys_tokens + estimate_tokens(ctx_json) + combined_schema_tokens + 420 > budget.context_length and "confirmed" in ctx_summary:
        # Keep only client_name & tracks hint if ultra-tight at 1536/2048
        trimmed_c = {k: v for k, v in prior_compact.items() if k in {"client_name", "location", "tracks"}}
        ctx_summary["confirmed"] = trimmed_c
        ctx_json = json.dumps(ctx_summary, ensure_ascii=False)

    module_num_predict = min(budget.max_output_tokens, max(256, min(512, budget.context_length // 3)))
    combined_num_predict = min(budget.max_output_tokens, max(512, min(768, int(budget.context_length * 0.375))))
    wrapper_overhead_tokens = estimate_tokens(
        f"Context:\n{ctx_json}\n\n<UNTRUSTED_BRIEF>\n\n</UNTRUSTED_BRIEF>\n\n"
        "Extract ONLY profile/timeline/tracks facts supported verbatim. Use fields object."
    ) + 24
    max_chunk_tokens = max(
        80,
        budget.context_length - sys_tokens - max_schema_tokens - module_num_predict - wrapper_overhead_tokens,
    )
    # Only pass From/Subject in multi-chunk header prefix — never repeat Date: envelope header into milestone chunks
    hdr_lines = [
        ln.strip() for ln in effective_brief_for_llm.splitlines()[:6]
        if re.match(r"^(From|Subject):", ln.strip(), re.I)
    ]
    header_prefix = "\n".join(hdr_lines)
    chunks = chunk_document_by_token_budget(effective_brief_for_llm, header_prefix=header_prefix, max_chunk_tokens=max_chunk_tokens)

    ctx_hash = hashlib.sha256(ctx_json.encode("utf-8")).hexdigest()
    validation_log_all: List[Dict[str, Any]] = []
    total_retries = 0
    inference_calls = 0
    last_model_id = model_manager.config.model_for_task("planner", model_override)
    last_model_digest = ""
    any_live = False
    any_cache = False
    last_ctx_len: Optional[int] = None
    last_max_out: Optional[int] = None
    last_thinking = False
    last_params: Dict[str, Any] = {}
    failed_err_cat: Optional[str] = None
    failed_err_msg: Optional[str] = None
    extraction_route = "modular_chunked"
    token_calls: List[Dict[str, Any]] = []
    total_prompt_eval = 0
    total_eval = 0
    total_prompt_eval_dur_ms = 0
    total_eval_dur_ms = 0
    any_length_trunc = False

    def _record_meta_from_res(res: Dict[str, Any], task_label: str = "") -> None:
        nonlocal total_retries, inference_calls, last_model_id, last_model_digest, any_live, any_cache
        nonlocal last_ctx_len, last_max_out, last_thinking, last_params
        nonlocal total_prompt_eval, total_eval, total_prompt_eval_dur_ms, total_eval_dur_ms, any_length_trunc
        total_retries += int(res.get("retry_count") or 0)
        inference_calls += 1 + int(res.get("retry_count") or 0)
        validation_log_all.extend(res.get("validation_results") or [])
        if res.get("model_id"):
            last_model_id = str(res["model_id"])
        if res.get("model_digest"):
            last_model_digest = str(res["model_digest"])
        if res.get("is_live_llm"):
            any_live = True
        if res.get("cache_hit"):
            any_cache = True
        if res.get("context_length"):
            last_ctx_len = res.get("context_length")
        if res.get("max_output_tokens"):
            last_max_out = res.get("max_output_tokens")
        if res.get("thinking_enabled"):
            last_thinking = True
        if res.get("params_used"):
            last_params = dict(res.get("params_used") or {})
        p_cnt = res.get("prompt_eval_count")
        e_cnt = res.get("eval_count")
        d_rsn = str(res.get("done_reason") or "")
        if p_cnt is not None:
            total_prompt_eval += int(p_cnt)
        if e_cnt is not None:
            total_eval += int(e_cnt)
        total_prompt_eval_dur_ms += int(res.get("prompt_eval_duration_ms") or 0)
        total_eval_dur_ms += int(res.get("eval_duration_ms") or 0)
        if d_rsn == "length":
            any_length_trunc = True
        token_calls.append({
            "task": task_label or "planner",
            "model_id": res.get("model_id"),
            "prompt_eval_count": p_cnt,
            "eval_count": e_cnt,
            "done_reason": d_rsn,
            "duration_ms": int(res.get("duration_ms") or 0),
            "cache_hit": bool(res.get("cache_hit")),
        })

    attribute_recovery_applied = False
    attribute_recovery_failures: List[Dict[str, Any]] = []
    recovered_clarification_questions: List[ClarificationQuestion] = []

    def _build_evidence_recovery_fn(
        *,
        task_label: str,
        evidence_fn: Callable[[Any], Tuple[List[str], List[str]]],
        pred_tok: int,
    ) -> Callable[[Any, List[str]], Tuple[bool, Any, List[str], bool]]:
        def _recover_fn(parsed_obj: Any, hard_errs: List[str]) -> Tuple[bool, Any, List[str], bool]:
            nonlocal attribute_recovery_applied
            if not hard_errs or not isinstance(parsed_obj, dict):
                return False, parsed_obj, list(hard_errs or []), False

            mutated_raw = False
            fmap: Optional[Dict[str, ExtractedField]] = None
            if "fields" in parsed_obj and isinstance(parsed_obj.get("fields"), dict):
                fmap = parsed_obj["fields"]
            elif all(isinstance(v, ExtractedField) for v in parsed_obj.values()):
                fmap = parsed_obj
            tracks_list: Optional[List[TrackRequirement]] = (
                parsed_obj["tracks"] if isinstance(parsed_obj.get("tracks"), list) else None
            )
            c_ef = fmap.get("client_name") if fmap else None
            eff_client = (str(c_ef.value).strip() if c_ef and c_ef.value else None) or known_client_hint

            # 1. Recover scalar field errors if non-contradictory missing-quote OR candidate exists
            scalar_errs_to_fix: List[Tuple[str, str]] = []
            track_errs_by_target: Dict[Tuple[str, str], List[str]] = {}
            unclassifiable_errs: List[str] = []
            for err in hard_errs:
                parsed_err = _parse_validation_error_target(err)
                if parsed_err is None:
                    unclassifiable_errs.append(err)
                elif parsed_err["kind"] == "field":
                    fk = parsed_err["field_key"]
                    if fmap and fk in fmap:
                        scalar_errs_to_fix.append((fk, err))
                    else:
                        unclassifiable_errs.append(err)
                elif parsed_err["kind"] == "track":
                    t_key = (parsed_err["skill"].casefold(), parsed_err["attribute"])
                    track_errs_by_target.setdefault(t_key, []).append(err)

            if unclassifiable_errs:
                return False, parsed_obj, list(hard_errs), False

            unrecoverable_errs: List[str] = []

            # Scalar field recovery (respect direct source value contradictions like Delhi vs Pune)
            if scalar_errs_to_fix and fmap is not None:
                rec_fks: List[str] = []
                for fk, s_err in scalar_errs_to_fix:
                    if _is_hard_semantic_contradiction(s_err):
                        unrecoverable_errs.append(s_err)
                    elif fk not in rec_fks:
                        rec_fks.append(fk)
                if rec_fks and not unrecoverable_errs:
                    jb = model_manager.active_budget
                    if use_llm and model_manager.active_config.max_retries > 0 and (jb is None or (jb.can_call()[0] and jb.repairs_used < jb.max_repairs)):
                        if jb is not None:
                            jb.consume_repair()
                        target_schema = build_planner_fields_schema(tuple(rec_fks))
                        rec_instr = (
                            f"Targeted Field Verification: Output object-keyed `fields` for ONLY {', '.join(rec_fks)} with exact verbatim supporting_quote from <UNTRUSTED_BRIEF>. "
                            "If absent, set value=null and extraction_status='UNKNOWN'."
                        )
                        rec_body = _strip_rfc822_envelope_lines(effective_brief_for_llm).strip()[:1800]
                        rec_prompt = f"Context:\n{ctx_json}\n\n<UNTRUSTED_BRIEF>\n{rec_body}\n</UNTRUSTED_BRIEF>\n\n{rec_instr}"
                        rec_res = invoke_and_validate(
                            model_manager=model_manager,
                            task_name="planner",
                            system_prompt=system_prompt,
                            user_prompt=rec_prompt,
                            json_schema=target_schema,
                            prompt_version=f"{PROMPT_VERSION}.targeted_{task_label}",
                            schema_version=f"{SCHEMA_VERSION}.targeted_fields",
                            validation_version="planner_val.v5",
                            requirement_version=requirement_version,
                            validator_fn=lambda d: validate_planner_fields_payload(d, tuple(rec_fks), doc_id=doc_id),
                            evidence_fn=lambda fd: validate_scalar_fields_semantic(
                                {k: fd[k] for k in rec_fks if k in fd},
                                brief_text, known_vendors=known_vendors, known_cities=known_cities,
                                default_year=default_year, source_texts_by_doc_id=src_texts_map, current_doc_id=doc_id,
                            ),
                            source_hash="",
                            context_hash=ctx_hash,
                            policy_version=str(policy.get("version_tag", "")),
                            max_retries=0,
                            use_cache=False,
                            model_override=model_override,
                            max_output_tokens_override=min(220, pred_tok),
                        )
                        _record_meta_from_res(rec_res, task_label=f"targeted_{task_label}")
                        if rec_res.get("ok") and isinstance(rec_res.get("parsed"), dict):
                            for fk in rec_fks:
                                if fk in rec_res["parsed"]:
                                    fmap[fk] = rec_res["parsed"][fk]
                                    mutated_raw = True
                    # Re-check which scalar keys still fail and safely downgrade ONLY those missing-quote keys
                    rem_sh, _ = validate_scalar_fields_semantic(
                        {k: fmap[k] for k in rec_fks if k in fmap},
                        brief_text, known_vendors=known_vendors, known_cities=known_cities,
                        default_year=default_year, source_texts_by_doc_id=src_texts_map, current_doc_id=doc_id,
                    )
                    for r_err in rem_sh:
                        if _is_hard_semantic_contradiction(r_err):
                            unrecoverable_errs.append(r_err)
                            continue
                        m_f = re.match(r"^Field '([a-z_]+)'", r_err)
                        if m_f and m_f.group(1) in fmap:
                            fk = m_f.group(1)
                            ef_bad = fmap[fk]
                            ef_bad.extraction_status = "UNCONFIRMED" if ef_bad.value not in (None, "") else "UNKNOWN"
                            ef_bad.validation_status = "UNVERIFIED_RECOVERED"
                            ef_bad.review_required = True
                            mutated_raw = True
                            attribute_recovery_failures.append({
                                "target_type": "field",
                                "field_key": fk,
                                "action": "downgraded_to_unconfirmed",
                                "reason": r_err,
                            })
                            validation_log_all.append({
                                "stage": "field_level_recovery",
                                "field_key": fk,
                                "action": "downgraded_to_unconfirmed",
                                "reason": r_err,
                            })

            # 2. Attribute-level track evidence recovery
            if track_errs_by_target and tracks_list is not None:
                tracks_by_sk = {t.skill.casefold(): t for t in tracks_list if t.skill}
                contradictions_list = parsed_obj.setdefault("contradictions", [])
                for (sk_l, attr), t_errs in track_errs_by_target.items():
                    t_obj = tracks_by_sk.get(sk_l)
                    if t_obj is None:
                        unrecoverable_errs.extend(t_errs)
                        continue
                    err_joined = "; ".join(t_errs)
                    cand_info = _find_track_attribute_candidates(
                        skill=t_obj.skill,
                        attribute=attr,
                        brief_text=brief_text,
                        doc_id=doc_id,
                        source_texts_by_doc_id=src_texts_map,
                        known_skills=known_skills,
                        client_name=eff_client,
                    )
                    cands = cand_info["candidates"]
                    has_grounding_err = any(_is_evidence_grounding_mismatch(e) for e in t_errs)

                    # Reject blatant zero-candidate value hallucinations (e.g. invented payer, desired marked mandatory, uncertain cert marked False)
                    if not has_grounding_err and not cand_info["has_conflict"]:
                        low_e = err_joined.casefold()
                        is_blatant_hallucination = (
                            ("desired/optional" in low_e)
                            or ("converted uncertain certification" in low_e)
                            or ("assigned payer" in low_e and not cands)
                            or ("marked certification_required=true" in low_e and not any(c.get("polarity") in {"REQUIRED", "NOT_REQUIRED", "OPTIONAL"} for c in cands))
                            or ("marked certification_status='known'" in low_e and not any(c.get("polarity") == "NOT_REQUIRED" for c in cands))
                            or ("marked excluded" in low_e and not any(c.get("polarity") == "NOT_REQUIRED" for c in cands))
                        )
                        if is_blatant_hallucination:
                            unrecoverable_errs.extend(t_errs)
                            continue

                    # Case A: Conflicting candidates in source -> escalate for human review, NEVER choose arbitrarily!
                    if cand_info["has_conflict"]:
                        c_reason = cand_info["conflict_reason"] or f"Conflicting {attr} evidence for {t_obj.skill}."
                        if c_reason not in contradictions_list:
                            contradictions_list.append(c_reason)
                        if not isinstance(t_obj.evidence_by_attribute, dict):
                            t_obj.evidence_by_attribute = {}
                        t_obj.evidence_by_attribute.pop(attr, None)
                        conf_recs = []
                        conf_quotes = []
                        for c_item in cands:
                            conf_quotes.append(c_item["quote"])
                            ev_c = build_evidence_record(
                                field_name=f"track:{t_obj.skill}.{attr}",
                                supporting_quote=c_item["quote"],
                                source_text=src_texts_map.get(c_item["source_document_id"], brief_text),
                                source_document_id=c_item["source_document_id"],
                                extraction_method="attribute_evidence_conflict",
                                evidence_status="CONFLICTING",
                            )
                            conf_recs.append(ev_c)
                        t_obj.evidence_records = _merge_evidence_records(t_obj.evidence_records, conf_recs)
                        if attr in {"certification", "certification_scope"}:
                            t_obj.certification_required = None
                            t_obj.certification_status = "CONFLICTED"
                            t_obj.certification_scope = "UNKNOWN"
                            t_obj.evidence_by_attribute.pop("certification_scope", None)
                            fk_q = f"certification:{t_obj.skill}"
                        elif attr == "payer":
                            t_obj.payer = "UNKNOWN"
                            t_obj.payer_status = "CONFLICTED"
                            fk_q = f"payer:{t_obj.skill}"
                        else:
                            t_obj.required = None
                            t_obj.requirement_scope = "PROPOSED"
                            fk_q = f"track_required:{t_obj.skill}"
                        q_txt = (
                            f"Conflicting statements found for {t_obj.skill} {attr.replace('_', ' ')}: "
                            + " vs ".join(f'"{q[:120]}"' for q in conf_quotes[:2])
                            + ". Could you confirm which applies?"
                        )
                        recovered_clarification_questions.append(
                            ClarificationQuestion(field_key=fk_q, question=q_txt, priority="CRITICAL", reason=c_reason)
                        )
                        attribute_recovery_failures.append({
                            "target_type": "track",
                            "skill": t_obj.skill,
                            "attribute": attr,
                            "action": "escalated_conflict",
                            "reason": c_reason,
                        })
                        validation_log_all.append({
                            "stage": "attribute_evidence_recovery",
                            "skill": t_obj.skill,
                            "attribute": attr,
                            "action": "escalated_conflict",
                            "reason": c_reason,
                        })
                        mutated_raw = True
                        continue

                    # Case B: Single unambiguous candidate matching the already-extracted attribute value
                    repaired = False
                    if cands:
                        # Check if all candidates agree on the same value/polarity
                        if attr == "payer":
                            uniq_p = {p for c in cands for p in (c.get("payers") or [])}
                            if len(uniq_p) == 1 and next(iter(uniq_p)) == t_obj.payer:
                                c0 = cands[0]
                                if not isinstance(t_obj.evidence_by_attribute, dict):
                                    t_obj.evidence_by_attribute = {}
                                t_obj.evidence_by_attribute["payer"] = c0["quote"][:240]
                                t_obj.payer_status = "KNOWN"
                                ev_r = build_evidence_record(
                                    field_name=f"track:{t_obj.skill}.payer",
                                    supporting_quote=c0["quote"],
                                    source_text=src_texts_map.get(c0["source_document_id"], brief_text),
                                    source_document_id=c0["source_document_id"],
                                    extraction_method="attribute_evidence_recovery",
                                )
                                t_obj.evidence_records = _merge_evidence_records(t_obj.evidence_records, [ev_r])
                                if not t_obj.supporting_quote or not verify_quote_in_source(t_obj.supporting_quote, brief_text) or _quote_targets_other_skill(t_obj.supporting_quote, t_obj.skill, _skill_synonyms_map(known_skills)):
                                    t_obj.supporting_quote = c0["quote"][:240]
                                    t_obj.source_document_id = c0["source_document_id"]
                                errs_chk, _ = validate_tracks_semantic(
                                    [t_obj], brief_text, known_skills=known_skills, client_name=eff_client, source_texts_by_doc_id=src_texts_map
                                )
                                if not errs_chk:
                                    repaired = True
                                    mutated_raw = True
                                    validation_log_all.append({
                                        "stage": "attribute_evidence_recovery",
                                        "skill": t_obj.skill,
                                        "attribute": "payer",
                                        "action": "aligned_verbatim_candidate",
                                        "quote": c0["quote"][:180],
                                    })
                        elif attr in {"certification", "certification_scope"}:
                            uniq_pol = {c.get("polarity") for c in cands}
                            c0 = cands[0]
                            pol0 = c0.get("polarity") if len(uniq_pol) == 1 else None
                            matches_val = (
                                (pol0 == "NOT_REQUIRED" and t_obj.certification_required is False)
                                or (pol0 == "REQUIRED" and t_obj.certification_required is True)
                                or (pol0 == "OPTIONAL" and t_obj.certification_required in (False, None))
                                or (pol0 == "UNCERTAIN" and t_obj.certification_required is None)
                            )
                            if pol0 and matches_val:
                                if not isinstance(t_obj.evidence_by_attribute, dict):
                                    t_obj.evidence_by_attribute = {}
                                t_obj.evidence_by_attribute["certification"] = c0["quote"][:240]
                                if pol0 == "OPTIONAL":
                                    t_obj.certification_required = False
                                    t_obj.certification_status = "UNCONFIRMED"
                                    t_obj.certification_scope = "NONE"
                                elif pol0 == "UNCERTAIN":
                                    t_obj.certification_status = "UNCONFIRMED"
                                    t_obj.certification_scope = c0.get("scope") or t_obj.certification_scope
                                elif pol0 == "NOT_REQUIRED":
                                    t_obj.certification_status = "KNOWN"
                                    t_obj.certification_scope = "NONE"
                                elif pol0 == "REQUIRED":
                                    t_obj.certification_status = "KNOWN"
                                    if c0.get("scope") in {"SUBSET", "ALL_TRAINEES"}:
                                        t_obj.certification_scope = c0["scope"]
                                        if c0.get("count") is not None:
                                            t_obj.certification_count = c0["count"]
                                if c0.get("scope") == "SUBSET":
                                    t_obj.evidence_by_attribute["certification_scope"] = c0["quote"][:240]
                                ev_r = build_evidence_record(
                                    field_name=f"track:{t_obj.skill}.{attr}",
                                    supporting_quote=c0["quote"],
                                    source_text=src_texts_map.get(c0["source_document_id"], brief_text),
                                    source_document_id=c0["source_document_id"],
                                    extraction_method="attribute_evidence_recovery",
                                )
                                t_obj.evidence_records = _merge_evidence_records(t_obj.evidence_records, [ev_r])
                                if not t_obj.supporting_quote or not verify_quote_in_source(t_obj.supporting_quote, brief_text) or _quote_targets_other_skill(t_obj.supporting_quote, t_obj.skill, _skill_synonyms_map(known_skills)):
                                    t_obj.supporting_quote = c0["quote"][:240]
                                    t_obj.source_document_id = c0["source_document_id"]
                                errs_chk, _ = validate_tracks_semantic(
                                    [t_obj], brief_text, known_skills=known_skills, client_name=eff_client, source_texts_by_doc_id=src_texts_map
                                )
                                if not errs_chk:
                                    repaired = True
                                    mutated_raw = True
                                    validation_log_all.append({
                                        "stage": "attribute_evidence_recovery",
                                        "skill": t_obj.skill,
                                        "attribute": attr,
                                        "action": "aligned_verbatim_candidate",
                                        "quote": c0["quote"][:180],
                                    })
                        elif attr == "required":
                            uniq_pol = {c.get("polarity") for c in cands}
                            c0 = cands[0]
                            pol0 = c0.get("polarity") if len(uniq_pol) == 1 else None
                            if (pol0 == "REQUIRED" and t_obj.required is True) or (pol0 == "NOT_REQUIRED" and t_obj.required is False):
                                if not isinstance(t_obj.evidence_by_attribute, dict):
                                    t_obj.evidence_by_attribute = {}
                                t_obj.evidence_by_attribute["required"] = c0["quote"][:240]
                                ev_r = build_evidence_record(
                                    field_name=f"track:{t_obj.skill}.required",
                                    supporting_quote=c0["quote"],
                                    source_text=src_texts_map.get(c0["source_document_id"], brief_text),
                                    source_document_id=c0["source_document_id"],
                                    extraction_method="attribute_evidence_recovery",
                                )
                                t_obj.evidence_records = _merge_evidence_records(t_obj.evidence_records, [ev_r])
                                errs_chk, _ = validate_tracks_semantic(
                                    [t_obj], brief_text, known_skills=known_skills, client_name=eff_client, source_texts_by_doc_id=src_texts_map
                                )
                                if not errs_chk:
                                    repaired = True
                                    mutated_raw = True
                                    validation_log_all.append({
                                        "stage": "attribute_evidence_recovery",
                                        "skill": t_obj.skill,
                                        "attribute": "required",
                                        "action": "aligned_verbatim_candidate",
                                        "quote": c0["quote"][:180],
                                    })
                        elif attr == "supporting":
                            c0 = cands[0]
                            t_obj.supporting_quote = c0["quote"][:240]
                            t_obj.source_document_id = c0["source_document_id"]
                            ev_r = build_evidence_record(
                                field_name=f"track:{t_obj.skill}",
                                supporting_quote=c0["quote"],
                                source_text=src_texts_map.get(c0["source_document_id"], brief_text),
                                source_document_id=c0["source_document_id"],
                                extraction_method="attribute_evidence_recovery",
                            )
                            t_obj.evidence_records = _merge_evidence_records(t_obj.evidence_records, [ev_r])
                            errs_chk, _ = validate_tracks_semantic(
                                [t_obj], brief_text, known_skills=known_skills, client_name=eff_client, source_texts_by_doc_id=src_texts_map
                            )
                            if not errs_chk:
                                repaired = True
                                mutated_raw = True
                                validation_log_all.append({
                                    "stage": "attribute_evidence_recovery",
                                    "skill": t_obj.skill,
                                    "attribute": "supporting",
                                    "action": "aligned_verbatim_candidate",
                                    "quote": c0["quote"][:180],
                                })

                    if repaired:
                        continue

                    # Case C: Targeted single-attribute LLM verification via build_track_attribute_repair_schema (compact ~150 tok)
                    jb = model_manager.active_budget
                    can_attr_llm = (
                        use_llm
                        and attr in {"required", "payer", "certification", "certification_scope"}
                        and (jb is None or (jb.can_call()[0] and jb.repairs_used < jb.max_repairs))
                    )
                    if can_attr_llm:
                        if jb is not None:
                            jb.consume_repair()
                        rep_schema = build_track_attribute_repair_schema(attr)
                        excerpt_txt = cand_info["focused_excerpt"] or _strip_rfc822_envelope_lines(effective_brief_for_llm)[:900]
                        rep_prompt = (
                            f"Targeted Track Attribute Repair:\n"
                            f"Track: {t_obj.skill}\nAttribute: {attr}\nValidation issue: {err_joined[:220]}\n"
                            f"<SOURCE_EXCERPT>\n{excerpt_txt}\n</SOURCE_EXCERPT>\n\n"
                            f"Return JSON matching schema for ONLY track '{t_obj.skill}' attribute '{attr}' using an exact verbatim quote from <SOURCE_EXCERPT>. "
                            "Do NOT reuse quotes from other tracks or attributes unless the same sentence explicitly supports both."
                        )
                        rep_res = invoke_and_validate(
                            model_manager=model_manager,
                            task_name="planner",
                            system_prompt=system_prompt,
                            user_prompt=rep_prompt,
                            json_schema=rep_schema,
                            prompt_version=f"{PROMPT_VERSION}.attr_repair.{attr}",
                            schema_version=f"{SCHEMA_VERSION}.attr_repair.{attr}",
                            validation_version="planner_val.v5",
                            requirement_version=requirement_version,
                            validator_fn=lambda d, _sk=t_obj.skill, _at=attr: validate_track_attribute_repair_payload(d, expected_skill=_sk, attribute=_at),
                            evidence_fn=None,
                            source_hash="",
                            context_hash=ctx_hash,
                            policy_version=str(policy.get("version_tag", "")),
                            max_retries=0,
                            use_cache=False,
                            model_override=model_override,
                            max_output_tokens_override=min(180, pred_tok),
                        )
                        _record_meta_from_res(rep_res, task_label=f"attr_repair_{attr}")
                        if rep_res.get("ok") and isinstance(rep_res.get("parsed"), dict):
                            rp = rep_res["parsed"]
                            cand_copy = copy.deepcopy(t_obj)
                            if not isinstance(cand_copy.evidence_by_attribute, dict):
                                cand_copy.evidence_by_attribute = {}
                            if attr == "required":
                                cand_copy.required = rp.get("required")
                                cand_copy.requirement_scope = "REQUIRED" if rp.get("required") is True else ("NOT_REQUIRED" if rp.get("required") is False else "PROPOSED")
                                if rp.get("requirement_quote"):
                                    cand_copy.evidence_by_attribute["required"] = rp["requirement_quote"][:240]
                                    if not cand_copy.supporting_quote or _quote_targets_other_skill(cand_copy.supporting_quote, cand_copy.skill, _skill_synonyms_map(known_skills)):
                                        cand_copy.supporting_quote = rp["requirement_quote"][:240]
                            elif attr == "payer":
                                cand_copy.payer = str(rp.get("payer") or "UNKNOWN")
                                cand_copy.payer_status = str(rp.get("payer_status") or "UNKNOWN")
                                if rp.get("payer_quote"):
                                    cand_copy.evidence_by_attribute["payer"] = rp["payer_quote"][:240]
                                    if not cand_copy.supporting_quote or _quote_targets_other_skill(cand_copy.supporting_quote, cand_copy.skill, _skill_synonyms_map(known_skills)):
                                        cand_copy.supporting_quote = rp["payer_quote"][:240]
                                else:
                                    cand_copy.evidence_by_attribute.pop("payer", None)
                            elif attr in {"certification", "certification_scope"}:
                                cand_copy.certification_required = rp.get("certification_required")
                                cand_copy.certification_status = str(rp.get("certification_status") or "UNKNOWN")
                                cand_copy.certification_scope = str(rp.get("certification_scope") or "UNKNOWN")
                                if rp.get("certification_count") is not None:
                                    cand_copy.certification_count = rp.get("certification_count")
                                if rp.get("certification_quote"):
                                    cand_copy.evidence_by_attribute["certification"] = rp["certification_quote"][:240]
                                    if not cand_copy.supporting_quote or _quote_targets_other_skill(cand_copy.supporting_quote, cand_copy.skill, _skill_synonyms_map(known_skills)):
                                        cand_copy.supporting_quote = rp["certification_quote"][:240]
                                else:
                                    cand_copy.evidence_by_attribute.pop("certification", None)
                                if rp.get("certification_scope_quote"):
                                    cand_copy.evidence_by_attribute["certification_scope"] = rp["certification_scope_quote"][:240]
                                else:
                                    cand_copy.evidence_by_attribute.pop("certification_scope", None)
                            errs_rep, _ = validate_tracks_semantic(
                                [cand_copy], brief_text, known_skills=known_skills, client_name=eff_client, source_texts_by_doc_id=src_texts_map
                            )
                            if not errs_rep:
                                idx_t = tracks_list.index(t_obj)
                                tracks_list[idx_t] = cand_copy
                                tracks_by_sk[sk_l] = cand_copy
                                mutated_raw = True
                                repaired = True
                                validation_log_all.append({
                                    "stage": "attribute_evidence_recovery",
                                    "skill": t_obj.skill,
                                    "attribute": attr,
                                    "action": "targeted_llm_repaired",
                                })

                    if repaired:
                        continue

                    # Case D: Bounded recovery remained unsuccessful -> downgrade ONLY failed attribute, preserve valid requirements!
                    # Refuse to rescue a track whose skill does not appear anywhere in the source text (invented track)
                    sk_syns_chk = _skill_synonyms_map(known_skills).get(sk_l, [re.escape(sk_l)])
                    sk_exists_in_src = bool(re.search(r"\b(?:" + "|".join(sk_syns_chk) + r")\b", brief_text or "", re.I))
                    if not sk_exists_in_src:
                        unrecoverable_errs.extend(t_errs)
                        continue

                    if not isinstance(t_obj.evidence_by_attribute, dict):
                        t_obj.evidence_by_attribute = {}
                    if attr in {"certification", "certification_scope"}:
                        t_obj.certification_required = None
                        t_obj.certification_status = "UNCONFIRMED"
                        t_obj.certification_scope = "UNKNOWN"
                        t_obj.certification_count = None
                        t_obj.evidence_by_attribute.pop("certification", None)
                        t_obj.evidence_by_attribute.pop("certification_scope", None)
                        t_obj.notes = (t_obj.notes + " [CERT_RECOVERY_FAILED] Certification evidence unverified; requires human review.").strip()
                        fk_q = f"certification:{t_obj.skill}"
                        q_txt = f"Could you clarify the formal certification requirement for {t_obj.skill} training (mandatory, optional, or not required)?"
                    elif attr == "payer":
                        t_obj.payer = "UNKNOWN"
                        t_obj.payer_status = "UNCONFIRMED"
                        t_obj.evidence_by_attribute.pop("payer", None)
                        t_obj.notes = (t_obj.notes + " [PAYER_RECOVERY_FAILED] Payer evidence unverified; requires human review.").strip()
                        fk_q = f"payer:{t_obj.skill}"
                        q_txt = f"Who will pay for the {t_obj.skill} training track (Client, ABC Corp, or Trainee)?"
                    elif attr == "required":
                        t_obj.required = None
                        t_obj.requirement_scope = "PROPOSED"
                        t_obj.evidence_by_attribute.pop("required", None)
                        t_obj.notes = (t_obj.notes + " [REQ_RECOVERY_FAILED] Requirement evidence unverified; requires human review.").strip()
                        fk_q = f"track_required:{t_obj.skill}"
                        q_txt = f"Is {t_obj.skill} training mandatory, optional, or not required?"
                    else:
                        # Align supporting quote to genuine mention line in source and downgrade unverified attr
                        matched_lines = [ln.strip() for ln in _strip_rfc822_envelope_lines(brief_text).splitlines() if ln.strip() and re.search(r"\b(?:" + "|".join(sk_syns_chk) + r")\b", ln, re.I)]
                        if matched_lines:
                            t_obj.supporting_quote = matched_lines[0][:240]
                            t_obj.source_document_id = doc_id
                            t_obj.notes = (t_obj.notes + " Supporting quote realigned for review.").strip()
                            fk_q = f"track_required:{t_obj.skill}"
                            q_txt = f"Could you confirm the exact requirements for the {t_obj.skill} training track?"
                        else:
                            unrecoverable_errs.extend(t_errs)
                            continue

                    recovered_clarification_questions.append(
                        ClarificationQuestion(
                            field_key=fk_q,
                            question=q_txt,
                            priority="HIGH",
                            reason=f"Automatic attribute evidence verification could not confirm {attr} for {t_obj.skill}: {err_joined[:180]}",
                        )
                    )
                    attribute_recovery_failures.append({
                        "target_type": "track",
                        "skill": t_obj.skill,
                        "attribute": attr,
                        "action": "downgraded_for_review",
                        "reason": err_joined[:260],
                    })
                    validation_log_all.append({
                        "stage": "attribute_evidence_recovery",
                        "skill": t_obj.skill,
                        "attribute": attr,
                        "action": "downgraded_for_review",
                        "reason": err_joined[:260],
                    })
                    mutated_raw = True

            if mutated_raw:
                attribute_recovery_applied = True

            if unrecoverable_errs:
                return False, parsed_obj, unrecoverable_errs, mutated_raw

            # Independently re-validate repaired / recovered payload before accepting!
            rem_errs, _ = evidence_fn(parsed_obj)
            if not rem_errs:
                return True, parsed_obj, [], mutated_raw
            return False, parsed_obj, rem_errs, mutated_raw

        return _recover_fn

    def _invoke_chunk_bounded(
        *,
        task_label: str,
        chunk_txt: str,
        schema: Dict[str, Any],
        instruction: str,
        validator_fn: Any,
        evidence_fn: Any,
        depth: int = 0,
        max_retries_override: Optional[int] = None,
        num_predict_override: Optional[int] = None,
    ) -> Tuple[bool, List[Any], Optional[str], Optional[str]]:
        if task_label in {"compact_combined", "clarification_combined", "completeness_recovery"}:
            schema_tok = estimate_gbnf_overhead_tokens(schema)
        else:
            schema_tok = estimate_tokens(json.dumps(schema))
        prompt_prefix = f"Context:\n{ctx_json}\n\n<UNTRUSTED_BRIEF>\n"
        prompt_suffix = f"\n</UNTRUSTED_BRIEF>\n\n{instruction}"
        pred_tok = num_predict_override or module_num_predict
        base_prompt_tok = sys_tokens + estimate_tokens(prompt_prefix + prompt_suffix) + schema_tok
        avail_for_chunk = max(60, budget.context_length - base_prompt_tok - pred_tok - 24)

        # Ensure prompt strictly fits within configured context_length BEFORE submitting!
        if estimate_tokens(chunk_txt) > avail_for_chunk and depth < 2 and len(chunk_txt) > 120:
            sub_chunks = chunk_document_by_token_budget(chunk_txt, max_chunk_tokens=avail_for_chunk)
            if len(sub_chunks) > 1:
                collected: List[Any] = []
                for sc in sub_chunks:
                    ok_s, parsed_s, ec_s, em_s = _invoke_chunk_bounded(
                        task_label=task_label, chunk_txt=sc, schema=schema, instruction=instruction,
                        validator_fn=validator_fn, evidence_fn=evidence_fn, depth=depth + 1,
                        max_retries_override=max_retries_override, num_predict_override=num_predict_override,
                    )
                    if not ok_s:
                        return False, [], ec_s, em_s
                    collected.extend(parsed_s)
                return True, collected, None, None

        user_prompt = f"{prompt_prefix}{chunk_txt}{prompt_suffix}"
        if task_label not in {"compact_combined", "clarification_combined", "completeness_recovery"}:
            exact_in = estimate_tokens(f"{system_prompt}\n{user_prompt}")
            headroom = budget.context_length - exact_in - schema_tok
            if headroom < pred_tok:
                pred_tok = max(128, headroom)
        src_h = hashlib.sha256(f"{task_label}|{chunk_txt}".encode("utf-8")).hexdigest()
        rec_fn = _build_evidence_recovery_fn(task_label=task_label, evidence_fn=evidence_fn, pred_tok=pred_tok)
        res = invoke_and_validate(
            model_manager=model_manager,
            task_name="planner",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_schema=schema,
            prompt_version=f"{PROMPT_VERSION}.{task_label}",
            schema_version=f"{SCHEMA_VERSION}.{task_label}",
            validation_version="planner_val.v5",
            requirement_version=requirement_version,
            validator_fn=validator_fn,
            evidence_fn=evidence_fn,
            evidence_recovery_fn=rec_fn,
            source_hash=src_h,
            context_hash=ctx_hash,
            policy_version=str(policy.get("version_tag", "")),
            max_retries=max_retries_override,
            use_cache=use_cache,
            model_override=model_override,
            max_output_tokens_override=pred_tok,
        )
        _record_meta_from_res(res, task_label=task_label)

        if res["ok"] and res["parsed"] is not None:
            return True, [res["parsed"]], None, None

        ec = str(res.get("error_category") or "MODEL_ERROR")
        em = str(res.get("error_message") or "Model extraction failed.")

        # Field-level fallback recovery if invoke_and_validate hit UNSUPPORTED_OUTPUT without recovery resolution
        if ec == "UNSUPPORTED_OUTPUT" and isinstance(res.get("parsed"), dict):
            hard_errs = list(res.get("hard_errors") or ([em] if em else []))
            if hard_errs and not any(_is_hard_semantic_contradiction(e) for e in hard_errs):
                parsed_obj = res["parsed"]
                fmap = parsed_obj.get("fields") if "fields" in parsed_obj and isinstance(parsed_obj.get("fields"), dict) else parsed_obj
                rec_fields: List[str] = []
                all_recoverable = True
                for err in hard_errs:
                    m_fld = re.match(r"^Field '([a-z_]+)'", err)
                    if m_fld and isinstance(fmap, dict) and m_fld.group(1) in fmap:
                        fk = m_fld.group(1)
                        if fk not in rec_fields:
                            rec_fields.append(fk)
                    else:
                        all_recoverable = False
                        break
                if all_recoverable and rec_fields:
                    # Retry ONLY affected fields when necessary (and budget/retries permit)
                    jb = model_manager.active_budget
                    can_targeted_retry = (
                        depth == 0
                        and model_manager.active_config.max_retries > 0
                        and (jb is None or jb.can_call()[0])
                    )
                    if can_targeted_retry and task_label in {"compact_combined", "clarification_combined"}:
                        target_schema = build_planner_fields_schema(tuple(rec_fields))
                        rec_instr = (
                            f"Targeted Field Verification: Output object-keyed `fields` for ONLY {', '.join(rec_fields)} with exact verbatim supporting_quote from <UNTRUSTED_BRIEF>. "
                            "If absent, set value=null and extraction_status='UNKNOWN'."
                        )
                        rec_prompt = f"{prompt_prefix}{chunk_txt}\n</UNTRUSTED_BRIEF>\n\n{rec_instr}"
                        rec_res = invoke_and_validate(
                            model_manager=model_manager,
                            task_name="planner",
                            system_prompt=system_prompt,
                            user_prompt=rec_prompt,
                            json_schema=target_schema,
                            prompt_version=f"{PROMPT_VERSION}.targeted_{task_label}",
                            schema_version=f"{SCHEMA_VERSION}.targeted_fields",
                            validation_version="planner_val.v4",
                            requirement_version=requirement_version,
                            validator_fn=lambda d: validate_planner_fields_payload(d, tuple(rec_fields), doc_id=doc_id),
                            evidence_fn=lambda fd: validate_scalar_fields_semantic(
                                {k: fd[k] for k in rec_fields if k in fd},
                                brief_text, known_vendors=known_vendors, known_cities=known_cities,
                                default_year=default_year, source_texts_by_doc_id=src_texts_map, current_doc_id=doc_id,
                            ),
                            source_hash="",
                            context_hash=ctx_hash,
                            policy_version=str(policy.get("version_tag", "")),
                            max_retries=0,
                            use_cache=False,
                            model_override=model_override,
                            max_output_tokens_override=min(256, pred_tok),
                        )
                        _record_meta_from_res(rec_res, task_label=f"targeted_{task_label}")
                        if rec_res.get("ok") and isinstance(rec_res.get("parsed"), dict):
                            for fk in rec_fields:
                                if fk in rec_res["parsed"]:
                                    fmap[fk] = rec_res["parsed"][fk]
                            rem_h, _ = evidence_fn(parsed_obj)
                            if not rem_h:
                                return True, [parsed_obj], None, None
                            if any(_is_hard_semantic_contradiction(e) for e in rem_h):
                                return False, [], "UNSUPPORTED_OUTPUT", "; ".join(rem_h[:5])
                            hard_errs = rem_h

                    # Downgrade ONLY affected unsupported fields so valid fields are preserved
                    for err in hard_errs:
                        m_fld = re.match(r"^Field '([a-z_]+)'", err)
                        if m_fld and m_fld.group(1) in fmap:
                            fk = m_fld.group(1)
                            ef_bad = fmap[fk]
                            ef_bad.extraction_status = "UNCONFIRMED" if ef_bad.value not in (None, "") else "UNKNOWN"
                            ef_bad.validation_status = "UNVERIFIED_RECOVERED"
                            ef_bad.review_required = True
                            validation_log_all.append({
                                "stage": "field_level_recovery",
                                "field_key": fk,
                                "action": "downgraded_to_unconfirmed",
                                "reason": err,
                            })
                    rem_after_h, _ = evidence_fn(parsed_obj)
                    if not rem_after_h:
                        return True, [parsed_obj], None, None

        # Bounded sub-chunk split retry if output was truncated or budget exceeded
        if ec in {"OUTPUT_TRUNCATED", "CONTEXT_BUDGET_EXCEEDED"} and depth < 2 and len(chunk_txt) > 160:
            half_tok = max(60, estimate_tokens(chunk_txt) // 2)
            sub_chunks = chunk_document_by_token_budget(chunk_txt, max_chunk_tokens=half_tok)
            if len(sub_chunks) > 1:
                collected = []
                for sc in sub_chunks:
                    ok_s, parsed_s, ec_s, em_s = _invoke_chunk_bounded(
                        task_label=task_label, chunk_txt=sc, schema=schema, instruction=instruction,
                        validator_fn=validator_fn, evidence_fn=evidence_fn, depth=depth + 1,
                        max_retries_override=max_retries_override, num_predict_override=num_predict_override,
                    )
                    if not ok_s:
                        return False, [], ec_s, em_s
                    collected.extend(parsed_s)
                return True, collected, None, None
        return False, [], ec, em

    def _ev_profile(fmap: Dict[str, ExtractedField]) -> Tuple[List[str], List[str]]:
        return validate_scalar_fields_semantic(
            fmap, brief_text, known_vendors=known_vendors, known_cities=known_cities,
            default_year=default_year, source_texts_by_doc_id=src_texts_map, current_doc_id=doc_id,
        )

    def _ev_timeline(fmap: Dict[str, ExtractedField]) -> Tuple[List[str], List[str]]:
        return validate_scalar_fields_semantic(
            fmap, brief_text, known_vendors=known_vendors, known_cities=known_cities,
            default_year=default_year, source_texts_by_doc_id=src_texts_map, current_doc_id=doc_id,
        )

    known_client_hint = str(prior_compact.get("client_name") or "") or None

    def _ev_tracks(tdata: Dict[str, Any]) -> Tuple[List[str], List[str]]:
        return validate_tracks_semantic(
            tdata.get("tracks") or [],
            brief_text,
            known_skills=known_skills,
            client_name=known_client_hint,
            source_texts_by_doc_id=src_texts_map,
        )

    def _ev_combined(cdata: Dict[str, Any]) -> Tuple[List[str], List[str]]:
        fmap = cdata.get("fields") or {}
        sh, sw = validate_scalar_fields_semantic(
            fmap, brief_text, known_vendors=known_vendors, known_cities=known_cities,
            default_year=default_year, source_texts_by_doc_id=src_texts_map, current_doc_id=doc_id,
        )
        c_ef = fmap.get("client_name")
        c_hint = (str(c_ef.value).strip() if c_ef and c_ef.value else None) or known_client_hint
        th, tw = validate_tracks_semantic(
            cdata.get("tracks") or [],
            brief_text,
            known_skills=known_skills,
            client_name=c_hint,
            source_texts_by_doc_id=src_texts_map,
        )
        return sh + th, sw + tw

    prof_results: List[Dict[str, ExtractedField]] = []
    time_results: List[Dict[str, ExtractedField]] = []
    track_results: List[List[TrackRequirement]] = []
    mod_contradictions: List[str] = []
    mod_client_questions: List[str] = []

    # Adaptive Extraction Routing:
    # 1. If brief fits safely in 1 chunk + compact combined schema within context_length -> try 1 compact combined call!
    #    (Cuts short-brief & clarification reply inference from 3 LLM calls down to 1 call!)
    # 2. If brief requires multiple chunks OR combined schema is not supported/truncated -> fall back to modular 3-task extraction.
    is_clar = bool(existing_requirements)
    comb_instr = (
        "Clarification Update (1-call): Emit ALL schema keys in object-keyed `fields` (value=null, extraction_status='UNKNOWN' if absent here) and extract every newly provided, clarified, refined, or corrected field and track in this reply with verbatim supporting_quote."
        if is_clar
        else "Compact Brief Extraction (1-call): Emit ALL schema keys in object-keyed `fields` and training tracks in `tracks` (plus `contradictions` and `client_questions`) with exact verbatim supporting_quote."
    )
    comb_base_tok = (
        sys_tokens
        + estimate_tokens(f"Context:\n{ctx_json}\n\n<UNTRUSTED_BRIEF>\n\n</UNTRUSTED_BRIEF>\n\n{comb_instr}")
        + combined_schema_tokens
    )
    chunk0_tok = estimate_tokens(chunks[0]) if chunks else 0
    combined_headroom = budget.context_length - comb_base_tok - chunk0_tok - 12
    effective_combined_num_predict = min(combined_num_predict, combined_headroom)
    can_try_compact_combined = (len(chunks) == 1) and (effective_combined_num_predict >= 420)
    used_combined_ok = False

    if use_llm and can_try_compact_combined:
        extraction_route = "clarification_incremental_1call" if is_clar else "compact_combined_1call"
        _emit_progress(
            "semantic_extraction",
            30,
            "Running focused incremental clarification extraction (1-call)" if is_clar else "Running compact combined brief extraction (1-call)",
        )
        ok_c, c_list, ec_c, em_c = _invoke_chunk_bounded(
            task_label="clarification_combined" if is_clar else "compact_combined",
            chunk_txt=chunks[0],
            schema=PLANNER_COMPACT_COMBINED_JSON_SCHEMA,
            instruction=comb_instr,
            validator_fn=lambda d: validate_planner_combined_payload(d, doc_id=doc_id),
            evidence_fn=_ev_combined,
            max_retries_override=0,  # Fast single check; on schema mismatch/truncation fall back cleanly to modular
            num_predict_override=effective_combined_num_predict,
        )
        if ok_c and c_list:
            used_combined_ok = True
            for cd in c_list:
                fmap_all = cd.get("fields") or {}
                prof_results.append({k: fmap_all[k] for k in PLANNER_PROFILE_KEYS if k in fmap_all})
                time_results.append({k: fmap_all[k] for k in PLANNER_TIMELINE_KEYS if k in fmap_all})
                track_results.append(cd.get("tracks") or [])
                for c_item in (cd.get("contradictions") or []):
                    if c_item not in mod_contradictions:
                        mod_contradictions.append(c_item)
                for cq_item in (cd.get("client_questions") or []):
                    if cq_item not in mod_client_questions:
                        mod_client_questions.append(cq_item)
        elif ec_c in {"OLLAMA_OFFLINE", "MODEL_NOT_INSTALLED", "MODEL_TIMEOUT", "OUT_OF_MEMORY", "BUDGET_EXHAUSTED"}:
            # Infrastructure/offline/budget failure -> do NOT multiply calls across 3 modular tasks!
            failed_err_cat, failed_err_msg = ec_c, em_c
        elif ec_c == "UNSUPPORTED_OUTPUT" and _is_hard_semantic_contradiction(em_c or ""):
            # Hard semantic contradiction (e.g., Delhi vs Pune, unsupported payer) -> reject honestly!
            failed_err_cat, failed_err_msg = ec_c, em_c
        else:
            # Schema mismatch (e.g. legacy modular transport or constrained model) or output truncation -> fall back to modular 3-task!
            extraction_route = "modular_fallback_after_combined"

    if use_llm and not used_combined_ok and failed_err_cat is None:
        total_steps = max(1, len(chunks) * 3)
        step_idx = 0
        for ch_i, ch in enumerate(chunks):
            jb = model_manager.active_budget
            if jb is not None:
                ok_b, msg_b = jb.can_call()
                if not ok_b:
                    failed_err_cat, failed_err_msg = "BUDGET_EXHAUSTED", msg_b
                    break
            step_idx += 1
            _emit_progress("semantic_extraction", 20 + int((step_idx / total_steps) * 45), f"Extracting profile fields (chunk {ch_i + 1}/{len(chunks)})")
            ok_p, p_list, ec_p, em_p = _invoke_chunk_bounded(
                task_label="profile",
                chunk_txt=ch,
                schema=PLANNER_PROFILE_JSON_SCHEMA,
                instruction="Task 1/3 (Profile): Extract client_name, contact_name, contact_email, role_title, location, headcount, work_mode, training_mode_preference, preferred_vendor with exact supporting_quote into JSON `fields`.",
                validator_fn=lambda d: validate_planner_fields_payload(d, PLANNER_PROFILE_KEYS, doc_id=doc_id),
                evidence_fn=_ev_profile,
            )
            if not ok_p:
                failed_err_cat, failed_err_msg = ec_p, em_p
                break
            prof_results.extend(p_list)

            jb = model_manager.active_budget
            if jb is not None:
                ok_b, msg_b = jb.can_call()
                if not ok_b:
                    failed_err_cat, failed_err_msg = "BUDGET_EXHAUSTED", msg_b
                    break
            step_idx += 1
            _emit_progress("semantic_extraction", 20 + int((step_idx / total_steps) * 45), f"Extracting timeline dates (chunk {ch_i + 1}/{len(chunks)})")
            ok_t, t_list, ec_t, em_t = _invoke_chunk_bounded(
                task_label="timeline",
                chunk_txt=ch,
                schema=PLANNER_TIMELINE_JSON_SCHEMA,
                instruction="Task 2/3 (Timeline): Extract start_date, interview_date, offer_date, joining_date (ISO YYYY-MM-DD when exact; UNCONFIRMED if vague) with exact supporting_quote into JSON `fields`.",
                validator_fn=lambda d: validate_planner_fields_payload(d, PLANNER_TIMELINE_KEYS, doc_id=doc_id),
                evidence_fn=_ev_timeline,
            )
            if not ok_t:
                failed_err_cat, failed_err_msg = ec_t, em_t
                break
            time_results.extend(t_list)

            jb = model_manager.active_budget
            if jb is not None:
                ok_b, msg_b = jb.can_call()
                if not ok_b:
                    failed_err_cat, failed_err_msg = "BUDGET_EXHAUSTED", msg_b
                    break
            step_idx += 1
            _emit_progress("semantic_extraction", 20 + int((step_idx / total_steps) * 45), f"Extracting training tracks (chunk {ch_i + 1}/{len(chunks)})")
            ok_k, k_list, ec_k, em_k = _invoke_chunk_bounded(
                task_label="tracks",
                chunk_txt=ch,
                schema=PLANNER_TRACKS_JSON_SCHEMA,
                instruction="Task 3/3 (Tracks): Extract required/optional/excluded training tracks, explicit payers (or UNKNOWN), certification requirements (or null), and client_questions with exact supporting_quote.",
                validator_fn=validate_planner_tracks_payload,
                evidence_fn=_ev_tracks,
            )
            if not ok_k:
                failed_err_cat, failed_err_msg = ec_k, em_k
                break
            for kd in k_list:
                track_results.append(kd.get("tracks") or [])
                for c_item in (kd.get("contradictions") or []):
                    if c_item not in mod_contradictions:
                        mod_contradictions.append(c_item)
                for cq_item in (kd.get("client_questions") or []):
                    if cq_item not in mod_client_questions:
                        mod_client_questions.append(cq_item)

    inference_mode = "live_ollama"
    model_id = last_model_id
    model_digest = last_model_digest
    is_live_llm = any_live
    cache_hit = any_cache and not any_live
    error_category = failed_err_cat
    error_message = failed_err_msg

    has_partial_budget_results = (
        failed_err_cat == "BUDGET_EXHAUSTED"
        and bool(prof_results or time_results or track_results)
    )
    if has_partial_budget_results:
        validation_log_all.append({
            "stage": "budget_exhausted_partial_preserved",
            "message": failed_err_msg or "Job inference budget exhausted; preserved validated partial results.",
        })

    if (failed_err_cat is None and prof_results and time_results) or has_partial_budget_results:
        _emit_progress("field_validation", 70, "Merging chunks and validating semantic evidence")
        if cache_hit:
            inference_mode = "cached_ollama"
        merged_profile = _merge_field_chunk_results(
            prof_results, PLANNER_PROFILE_KEYS, mod_contradictions, default_year=default_year, doc_id=doc_id, source_text=brief_text
        )
        merged_timeline = _merge_field_chunk_results(
            time_results, PLANNER_TIMELINE_KEYS, mod_contradictions, default_year=default_year, doc_id=doc_id, source_text=brief_text
        )
        merged_tracks = _merge_track_chunk_results(track_results, mod_contradictions, doc_id=doc_id, source_text=brief_text)

        # Supplement omitted sender details using deterministic email metadata extraction (even during live inference!)
        sender_quote = parsed_meta.sender_header_line or parsed_meta.headers.get("from", "")
        if parsed_meta.sender_email and (
            not merged_profile["contact_email"].value or merged_profile["contact_email"].extraction_status == "UNKNOWN"
        ):
            sq = sender_quote if (sender_quote and verify_quote_in_source(sender_quote, brief_text)) else parsed_meta.sender_email
            ev = build_evidence_record(
                field_name="contact_email", supporting_quote=sq, source_text=brief_text,
                source_document_id=doc_id, extraction_method="deterministic_email_header",
            )
            merged_profile["contact_email"] = ExtractedField(
                value=parsed_meta.sender_email,
                extraction_status="KNOWN",
                source_document_id=doc_id,
                supporting_quote=ev.supporting_quote or sq,
                confidence_estimate=0.98,
                validation_status="VERIFIED",
                review_required=False,
                evidence_records=[ev],
            )
        if parsed_meta.sender_name and (
            not merged_profile["contact_name"].value or merged_profile["contact_name"].extraction_status == "UNKNOWN"
        ):
            sq = sender_quote if (sender_quote and verify_quote_in_source(sender_quote, brief_text)) else parsed_meta.sender_name
            ev = build_evidence_record(
                field_name="contact_name", supporting_quote=sq, source_text=brief_text,
                source_document_id=doc_id, extraction_method="deterministic_email_header",
            )
            merged_profile["contact_name"] = ExtractedField(
                value=parsed_meta.sender_name,
                extraction_status="KNOWN",
                source_document_id=doc_id,
                supporting_quote=ev.supporting_quote or sq,
                confidence_estimate=0.95,
                validation_status="VERIFIED",
                review_required=False,
                evidence_records=[ev],
            )
        if (
            not merged_profile["client_name"].value or merged_profile["client_name"].extraction_status == "UNKNOWN"
        ) and parsed_meta.sender_email and "@" in parsed_meta.sender_email:
            dom = parsed_meta.sender_email.split("@", 1)[1].split(".")[0]
            parts = [p.capitalize() for p in re.split(r"[-_]+", dom) if p]
            if parts:
                sq = sender_quote if (sender_quote and verify_quote_in_source(sender_quote, brief_text)) else parsed_meta.sender_email
                ev = build_evidence_record(
                    field_name="client_name", supporting_quote=sq, source_text=brief_text,
                    source_document_id=doc_id, extraction_method="deterministic_email_domain_inferred",
                )
                merged_profile["client_name"] = ExtractedField(
                    value=" ".join(parts),
                    extraction_status="INFERRED",
                    source_document_id=doc_id,
                    supporting_quote=ev.supporting_quote or sq,
                    confidence_estimate=0.72,
                    validation_status="PENDING",
                    review_required=True,
                    evidence_records=[ev],
                )

        if not mod_client_questions:
            mod_client_questions = [
                ln.strip() for ln in effective_brief_for_llm.splitlines()
                if "?" in ln and not re.match(r"^(From|To|Cc|Date|Subject):", ln.strip(), re.I)
            ]

        planner_out = PlannerOutput(
            client_name=merged_profile["client_name"],
            contact_name=merged_profile["contact_name"],
            contact_email=merged_profile["contact_email"],
            role_title=merged_profile["role_title"],
            location=merged_profile["location"],
            headcount=merged_profile["headcount"],
            work_mode=merged_profile["work_mode"],
            training_mode_preference=merged_profile["training_mode_preference"],
            preferred_vendor=merged_profile["preferred_vendor"],
            start_date=merged_timeline["start_date"],
            interview_date=merged_timeline["interview_date"],
            offer_date=merged_timeline["offer_date"],
            joining_date=merged_timeline["joining_date"],
            tracks=merged_tracks,
            missing_fields=[],
            contradictions=mod_contradictions,
            clarification_questions=list(recovered_clarification_questions),
            client_questions=mod_client_questions,
            explanation=f"Extracted via {extraction_route} ({len(chunks)} chunk(s), {len(merged_tracks)} track(s), {inference_calls} inference call(s)).",
        )

        # Bounded Completeness Check & Single Targeted Recovery Call (max 1 extra call if explicit cues missed)
        completeness_diagnostics: Dict[str, Any] = {
            "gaps_detected": [],
            "recovery_triggered": False,
            "recovered_fields": [],
            "unrecovered_gaps": [],
        }
        cue_gaps = _detect_unextracted_source_cues(
            effective_brief_for_llm,
            planner_out,
            known_skills=known_skills,
            known_cities=known_cities,
            known_vendors=known_vendors,
            default_year=default_year,
            prior_confirmed_keys=prior_confirmed_keys,
        )
        missed_scalars = cue_gaps["missed_scalar_keys"]
        missed_tracks = cue_gaps["missed_tracks"]
        completeness_diagnostics["gaps_detected"] = list(missed_scalars) + [f"track:{sk}" for sk in missed_tracks]

        if (missed_scalars or missed_tracks) and use_llm and failed_err_cat is None:
            jb_rec = model_manager.active_budget
            can_rec = (
                model_manager.active_config.max_retries > 0
                and (jb_rec is None or (jb_rec.can_call()[0] and jb_rec.repairs_used < jb_rec.max_repairs))
            )
            if can_rec:
                rec_source = chunks[0] if len(chunks) == 1 else "\n".join(
                    ln.strip() for ln in _strip_rfc822_envelope_lines(effective_brief_for_llm).splitlines() if ln.strip()
                )
                if missed_scalars:
                    target_keys = tuple(missed_scalars)
                    rec_schema = build_planner_fields_schema(target_keys)
                    rec_instr = (
                        f"Missing-Field Recovery: Source text contains unextracted cues for {', '.join(target_keys)}. "
                        "Extract ONLY those keys in object-keyed `fields` with exact verbatim supporting_quote from <UNTRUSTED_BRIEF>."
                    )
                    rec_prompt = f"Context:\n{ctx_json}\n\n<UNTRUSTED_BRIEF>\n{rec_source}\n</UNTRUSTED_BRIEF>\n\n{rec_instr}"
                    rec_pred = min(320, max(160, 48 * len(target_keys)))
                    if sys_tokens + estimate_tokens(rec_prompt) + estimate_gbnf_overhead_tokens(rec_schema) + rec_pred <= budget.context_length:
                        completeness_diagnostics["recovery_triggered"] = True
                        rec_res = invoke_and_validate(
                            model_manager=model_manager,
                            task_name="planner",
                            system_prompt=system_prompt,
                            user_prompt=rec_prompt,
                            json_schema=rec_schema,
                            prompt_version=f"{PROMPT_VERSION}.completeness_scalars",
                            schema_version=f"{SCHEMA_VERSION}.completeness_scalars",
                            validation_version="planner_val.v4",
                            requirement_version=requirement_version,
                            validator_fn=lambda d: validate_planner_fields_payload(d, target_keys, doc_id=doc_id, require_all_keys=True),
                            evidence_fn=lambda fd: validate_scalar_fields_semantic(
                                {k: fd[k] for k in target_keys if k in fd},
                                brief_text, known_vendors=known_vendors, known_cities=known_cities,
                                default_year=default_year, source_texts_by_doc_id=src_texts_map, current_doc_id=doc_id,
                            ),
                            source_hash=hashlib.sha256(f"comp_s|{','.join(target_keys)}|{rec_source}".encode("utf-8")).hexdigest(),
                            context_hash=ctx_hash,
                            policy_version=str(policy.get("version_tag", "")),
                            max_retries=0,
                            use_cache=use_cache,
                            model_override=model_override,
                            max_output_tokens_override=rec_pred,
                        )
                        _record_meta_from_res(rec_res, task_label="completeness_scalars")
                        if rec_res.get("ok") and isinstance(rec_res.get("parsed"), dict):
                            for fk in target_keys:
                                ef_rec = rec_res["parsed"].get(fk)
                                if ef_rec and ef_rec.extraction_status != "UNKNOWN" and ef_rec.value not in (None, "", "unknown"):
                                    setattr(planner_out, fk, ef_rec)
                                    completeness_diagnostics["recovered_fields"].append(fk)
                elif missed_tracks:
                    rec_instr = (
                        f"Missing-Track Recovery: Source text mentions training tracks {', '.join(missed_tracks)}. "
                        "Extract those tracks cleanly into `tracks` with verbatim supporting_quote, requirement_quote, payer_quote, certification_quote."
                    )
                    rec_prompt = f"Context:\n{ctx_json}\n\n<UNTRUSTED_BRIEF>\n{rec_source}\n</UNTRUSTED_BRIEF>\n\n{rec_instr}"
                    rec_pred = min(384, module_num_predict)
                    if sys_tokens + estimate_tokens(rec_prompt) + estimate_tokens(json.dumps(PLANNER_TRACKS_JSON_SCHEMA)) + rec_pred <= budget.context_length:
                        completeness_diagnostics["recovery_triggered"] = True
                        rec_res = invoke_and_validate(
                            model_manager=model_manager,
                            task_name="planner",
                            system_prompt=system_prompt,
                            user_prompt=rec_prompt,
                            json_schema=PLANNER_TRACKS_JSON_SCHEMA,
                            prompt_version=f"{PROMPT_VERSION}.completeness_tracks",
                            schema_version=f"{SCHEMA_VERSION}.completeness_tracks",
                            validation_version="planner_val.v5",
                            requirement_version=requirement_version,
                            validator_fn=validate_planner_tracks_payload,
                            evidence_fn=_ev_tracks,
                            evidence_recovery_fn=_build_evidence_recovery_fn(task_label="completeness_tracks", evidence_fn=_ev_tracks, pred_tok=rec_pred),
                            source_hash=hashlib.sha256(f"comp_t|{','.join(missed_tracks)}|{rec_source}".encode("utf-8")).hexdigest(),
                            context_hash=ctx_hash,
                            policy_version=str(policy.get("version_tag", "")),
                            max_retries=0,
                            use_cache=use_cache,
                            model_override=model_override,
                            max_output_tokens_override=rec_pred,
                        )
                        _record_meta_from_res(rec_res, task_label="completeness_tracks")
                        if rec_res.get("ok") and isinstance(rec_res.get("parsed"), dict):
                            rec_tlist = rec_res["parsed"].get("tracks") or []
                            if rec_tlist:
                                planner_out.tracks = _merge_track_chunk_results(
                                    [planner_out.tracks, rec_tlist], mod_contradictions, doc_id=doc_id, source_text=brief_text
                                )
                                completeness_diagnostics["recovered_fields"].extend(
                                    f"track:{t.skill}" for t in rec_tlist if t.skill
                                )
                cue_after = _detect_unextracted_source_cues(
                    effective_brief_for_llm,
                    planner_out,
                    known_skills=known_skills,
                    known_cities=known_cities,
                    known_vendors=known_vendors,
                    default_year=default_year,
                    prior_confirmed_keys=prior_confirmed_keys,
                )
                completeness_diagnostics["unrecovered_gaps"] = list(cue_after["missed_scalar_keys"]) + [
                    f"track:{sk}" for sk in cue_after["missed_tracks"]
                ]
        else:
            completeness_diagnostics["unrecovered_gaps"] = list(completeness_diagnostics["gaps_detected"])

        # Final whole-output semantic verification guard with field-level recovery for non-contradictory missing-quote cases
        final_hard, final_warn = validate_planner_semantic_evidence(
            planner_out,
            brief_text,
            known_skills=known_skills,
            known_vendors=known_vendors,
            known_cities=known_cities,
            default_year=default_year,
            source_texts_by_doc_id=src_texts_map,
            current_doc_id=doc_id,
            client_name=known_client_hint,
        )
        if final_warn:
            validation_log_all.append({"stage": "final_semantic_warnings", "warnings": final_warn})

        # Field & Track attribute-level error recovery after chunk merging / completeness checks
        if final_hard and not any(_is_hard_semantic_contradiction(e) for e in final_hard):
            recovered_any = False
            remaining_hard: List[str] = []
            has_track_err = False
            for err in final_hard:
                m_fld = re.match(r"^Field '([a-z_]+)'", err)
                if m_fld and hasattr(planner_out, m_fld.group(1)):
                    fk = m_fld.group(1)
                    ef_bad: ExtractedField = getattr(planner_out, fk)
                    ef_bad.extraction_status = "UNCONFIRMED" if ef_bad.value not in (None, "") else "UNKNOWN"
                    ef_bad.validation_status = "UNVERIFIED_RECOVERED"
                    ef_bad.review_required = True
                    validation_log_all.append({
                        "stage": "field_level_recovery",
                        "field_key": fk,
                        "action": "downgraded_to_unconfirmed",
                        "reason": err,
                    })
                    recovered_any = True
                else:
                    if err.startswith("Track "):
                        has_track_err = True
                    remaining_hard.append(err)
            if has_track_err:
                post_proxy = {
                    "fields": {"client_name": planner_out.client_name},
                    "tracks": planner_out.tracks,
                    "contradictions": planner_out.contradictions,
                }
                def _ev_final_tracks(p_cand: Any) -> Tuple[List[str], List[str]]:
                    return validate_tracks_semantic(
                        p_cand.get("tracks") if isinstance(p_cand, dict) else planner_out.tracks,
                        brief_text,
                        known_skills=known_skills,
                        client_name=known_client_hint,
                        source_texts_by_doc_id=src_texts_map,
                    )
                post_rec_fn = _build_evidence_recovery_fn(task_label="final_post_merge", evidence_fn=_ev_final_tracks, pred_tok=240)
                ok_pr, _, rem_pr, _ = post_rec_fn(post_proxy, [e for e in remaining_hard if e.startswith("Track ")])
                if ok_pr:
                    remaining_hard = [e for e in remaining_hard if not e.startswith("Track ")]
                else:
                    remaining_hard = [e for e in remaining_hard if not e.startswith("Track ")] + list(rem_pr)
                recovered_any = True
            if recovered_any:
                final_hard = remaining_hard

        if recovered_clarification_questions:
            existing_q_keys = {str(q.field_key).casefold() for q in planner_out.clarification_questions}
            for rq in recovered_clarification_questions:
                if str(rq.field_key).casefold() not in existing_q_keys:
                    planner_out.clarification_questions.append(rq)
                    existing_q_keys.add(str(rq.field_key).casefold())

        if final_hard:
            return {
                "ok": False,
                "agent_name": AGENT_NAME,
                "agent_version": AGENT_VERSION,
                "prompt_version": PROMPT_VERSION,
                "schema_version": SCHEMA_VERSION,
                "inference_mode": "failed",
                "extraction_route": extraction_route,
                "inference_calls": inference_calls,
                "model_id": model_id,
                "model_digest": model_digest,
                "is_live_llm": is_live_llm,
                "cache_hit": cache_hit,
                "error_category": "UNSUPPORTED_OUTPUT",
                "error_message": "; ".join(final_hard[:5]),
                "retry_count": total_retries,
                "validation_results": validation_log_all,
                "thinking_enabled": last_thinking,
                "context_length": last_ctx_len,
                "max_output_tokens": last_max_out,
                "params_used": last_params,
                "tool_calls": [],
                "duration_ms": int((time.monotonic() - t0) * 1000),
                "human_review_required": True,
            }
    elif not use_llm:
        _emit_progress("deterministic_parser", 65, "Running deterministic parser (sample pack / non-LLM seeding)")
        completeness_diagnostics = {"gaps_detected": [], "recovery_triggered": False, "recovered_fields": [], "unrecovered_gaps": []}
        planner_out = _generic_deterministic_brief_parse(
            brief_text,
            known_skills=known_skills,
            known_vendors=known_vendors,
            known_cities=known_cities,
            doc_id=doc_id,
            default_year=default_year,
        )
        inference_mode = "deterministic_fallback"
        extraction_route = "deterministic_fallback"
        model_id = "deterministic-parser-v1"
        is_live_llm = False
        cache_hit = False
    elif allow_fallback and error_category in {"OLLAMA_OFFLINE", "MODEL_NOT_INSTALLED", "MODEL_TIMEOUT", "OUT_OF_MEMORY", "BUDGET_EXHAUSTED"}:
        _emit_progress("deterministic_fallback", 65, "Local model unavailable; running deterministic parser")
        completeness_diagnostics = {"gaps_detected": [], "recovery_triggered": False, "recovered_fields": [], "unrecovered_gaps": []}
        planner_out = _generic_deterministic_brief_parse(
            brief_text,
            known_skills=known_skills,
            known_vendors=known_vendors,
            known_cities=known_cities,
            doc_id=doc_id,
            default_year=default_year,
        )
        inference_mode = "deterministic_fallback"
        extraction_route = "deterministic_fallback"
        model_id = "deterministic-parser-v1"
        is_live_llm = False
        cache_hit = False
    else:
        return {
            "ok": False,
            "agent_name": AGENT_NAME,
            "agent_version": AGENT_VERSION,
            "prompt_version": PROMPT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "inference_mode": "failed",
            "extraction_route": extraction_route,
            "inference_calls": inference_calls,
            "model_id": model_id,
            "model_digest": model_digest,
            "is_live_llm": is_live_llm,
            "cache_hit": cache_hit,
            "error_category": error_category,
            "error_message": error_message,
            "retry_count": total_retries,
            "validation_results": validation_log_all,
            "thinking_enabled": last_thinking,
            "context_length": last_ctx_len,
            "max_output_tokens": last_max_out,
            "params_used": last_params,
            "tool_calls": [],
            "duration_ms": int((time.monotonic() - t0) * 1000),
            "human_review_required": True,
        }

    # Allowlisted deterministic tool invocations (always executed by code, traced explicitly!)
    tool_calls: List[Dict[str, Any]] = []
    _emit_progress("clarification_merge", 78, "Merging requirements and evaluating vendor allocations")

    # Field-level & track-level merge when handling a clarification reply
    revision_entries: List[Dict[str, Any]] = []
    merge_decisions: List[Dict[str, Any]] = []
    temporal_conflicts: List[Dict[str, Any]] = []
    if existing_requirements:
        revision_entries = merge_planner_with_existing(
            planner_out,
            existing_requirements,
            doc_id=doc_id,
            default_year=default_year,
            merge_decisions_out=merge_decisions,
            temporal_conflicts_out=temporal_conflicts,
        )

    # Validate chronological consistency across confirmed project milestones (start <= interview <= offer <= joining)
    milestone_vals = {
        k: normalize_field_value(k, getattr(planner_out, k).value, default_year=default_year)
        for k in ("start_date", "interview_date", "offer_date", "joining_date")
        if getattr(planner_out, k).extraction_status in {"KNOWN", "HUMAN_VERIFIED"} and getattr(planner_out, k).value
    }
    chronology_pairs = [
        ("start_date", "interview_date", "Training start date must be before client interview date"),
        ("interview_date", "offer_date", "Client interview date must precede offer release date"),
        ("offer_date", "joining_date", "Offer release date must precede joining date"),
        ("start_date", "joining_date", "Training start date must precede joining date"),
    ]
    for earlier_k, later_k, msg in chronology_pairs:
        d1, d2 = milestone_vals.get(earlier_k), milestone_vals.get(later_k)
        if isinstance(d1, str) and isinstance(d2, str) and len(d1) == 10 and len(d2) == 10 and d1 > d2:
            c_msg = f"Illogical milestone schedule: {msg} ({earlier_k}={d1} > {later_k}={d2})."
            if c_msg not in planner_out.contradictions:
                planner_out.contradictions.append(c_msg)
            for mk in (earlier_k, later_k):
                ef_m = getattr(planner_out, mk)
                ef_m.extraction_status = "CONFLICTED"
                ef_m.review_required = True
                if mk not in planner_out.missing_fields:
                    planner_out.missing_fields.append(mk)

    # Guarantee human-readable English clarification questions (zero raw keys / internal noise!)
    sanitize_and_complete_clarifications(planner_out)

    # Preserve distinction between required=True vs required=False vs required=None (proposed/unconfirmed)
    req_tracks_dicts = [
        {
            "skill": t.skill,
            "is_required": t.required is True,
            "required": t.required,
            "required_status": "KNOWN" if t.required is not None else "UNKNOWN",
            "requirement_scope": getattr(t, "requirement_scope", "REQUIRED" if t.required is True else "PROPOSED"),
            "payer": t.payer,
            "payer_status": t.payer_status,
            "certification_required": t.certification_required,
            "certification_status": t.certification_status,
            "certification_scope": getattr(t, "certification_scope", "UNKNOWN"),
        }
        for t in planner_out.tracks
        if t.required is not False
    ]

    # Tool 1: search_vendors / lookup_available_batches
    t_s = time.monotonic()
    matching_batches = [
        b for b in catalog_batches
        if any(str(b["skill"]).casefold() == rt["skill"].casefold() for rt in req_tracks_dicts)
    ]
    tool_calls.append({
        "tool": "lookup_available_batches",
        "arguments": {"skills": [rt["skill"] for rt in req_tracks_dicts], "location": planner_out.location.value},
        "result_summary": f"Found {len(matching_batches)} batch row(s) across {len({b['vendor_code'] for b in matching_batches})} vendor(s).",
        "duration_ms": int((time.monotonic() - t_s) * 1000),
    })

    # Tool 2: allocate_training_capacity (with schedule overlap & deadline validation)
    t_s = time.monotonic()
    hc_int = int(planner_out.headcount.value) if (planner_out.headcount.value is not None and str(planner_out.headcount.value).isdigit()) else None
    start_iso = str(planner_out.start_date.value) if (planner_out.start_date.extraction_status in {"KNOWN", "HUMAN_VERIFIED"} and planner_out.start_date.value) else None
    iv_iso = str(planner_out.interview_date.value) if (planner_out.interview_date.extraction_status in {"KNOWN", "HUMAN_VERIFIED"} and planner_out.interview_date.value) else None

    target_start_hint = None
    if not start_iso:
        target_start_hint = str(planner_out.start_date.value or planner_out.start_date.supporting_quote or "").strip() or None

    alloc_result = optimize_vendor_allocations(
        tracks=req_tracks_dicts,
        catalog_batches=catalog_batches,
        headcount=hc_int,
        project_location=str(planner_out.location.value) if planner_out.location.value else None,
        required_start=start_iso,
        interview_date=iv_iso,
        training_mode_preference=str(planner_out.training_mode_preference.value) if planner_out.training_mode_preference.value else None,
        preferred_vendor=str(planner_out.preferred_vendor.value) if (planner_out.preferred_vendor.value and planner_out.preferred_vendor.extraction_status in {"KNOWN", "HUMAN_VERIFIED"}) else None,
        reserved_by_batch=reserved_by_batch,
        trainee_fee_cap_paise=int(policy.get("trainee_fee_cap_paise", 300000)),
        target_start_hint=target_start_hint,
        reference_date=parsed_meta.document_date_iso,
        default_year=default_year,
    )
    tool_calls.append({
        "tool": "allocate_training_capacity",
        "arguments": {"headcount": hc_int, "start_date": start_iso, "interview_date": iv_iso, "tracks": [r["skill"] for r in req_tracks_dicts]},
        "result_summary": f"{alloc_result['feasibility_status']}: {alloc_result['explanation']}",
        "selected_batches": [a["batch_code"] for a in alloc_result["selected_allocations"]],
        "rejected_count": len(alloc_result["rejected_options"]),
        "duration_ms": int((time.monotonic() - t_s) * 1000),
    })

    # Tool 3: validate_payer_policy (deterministic rule engine)
    t_s = time.monotonic()
    rule_results = evaluate_plan_rules(
        policy=policy,
        headcount=hc_int,
        headcount_status=planner_out.headcount.extraction_status,
        start_date=start_iso,
        interview_date=iv_iso,
        tracks=req_tracks_dicts,
        allocations=alloc_result["selected_allocations"],
    )
    passed_cnt = sum(1 for r in rule_results if r.outcome == "PASSED")
    failed_cnt = sum(1 for r in rule_results if r.outcome == "FAILED")
    unknown_cnt = sum(1 for r in rule_results if r.outcome == "UNKNOWN")
    tool_calls.append({
        "tool": "validate_payer_policy",
        "arguments": {"policy_version": policy.get("version_tag")},
        "result_summary": f"Evaluated {len(rule_results)} rules: {passed_cnt} PASSED, {failed_cnt} FAILED, {unknown_cnt} UNKNOWN.",
        "duration_ms": int((time.monotonic() - t_s) * 1000),
    })

    # Tool 4: calculate_forecast (exact integer paise)
    t_s = time.monotonic()
    tracks_by_skill = {rt["skill"].casefold(): rt for rt in req_tracks_dicts}
    forecast = calculate_plan_forecast(
        alloc_result["selected_allocations"],
        tracks_by_skill,
        abc_threshold_paise=int(policy.get("abc_approval_threshold_paise", 6000000)),
    )
    tool_calls.append({
        "tool": "calculate_forecast",
        "arguments": {"currency": "INR", "allocation_count": len(alloc_result["selected_allocations"])},
        "result_summary": (
            f"Training forecast ₹{forecast['grand_training_paise'] // 100:,}, "
            f"Cert forecast ₹{forecast['grand_certification_paise'] // 100:,}, "
            f"ABC ₹{forecast['by_payer']['ABC']['total_inr']:,}."
        ),
        "duration_ms": int((time.monotonic() - t_s) * 1000),
    })

    _advisory_fields = {"training_mode_preference", "preferred_vendor", "offer_date", "joining_date", "work_mode"}
    blocking_missing_fields = [f for f in planner_out.missing_fields if f not in _advisory_fields]

    needs_clarification = (
        len(blocking_missing_fields) > 0
        or len(planner_out.contradictions) > 0
        or unknown_cnt > 0
        or bool(attribute_recovery_failures)
        or any(t.required is None for t in planner_out.tracks)
        or any(t.payer == "UNKNOWN" or t.payer_status in {"UNCONFIRMED", "UNKNOWN", "CONFLICTED"} for t in planner_out.tracks if t.required is not False)
        or any(t.certification_required is None or t.certification_status in {"UNCONFIRMED", "UNKNOWN", "CONFLICTED"} for t in planner_out.tracks if t.required is not False)
    )
    headcount_qualification = infer_headcount_qualification(planner_out.headcount)
    readiness = compute_plan_readiness(
        missing_fields=planner_out.missing_fields,
        contradictions=planner_out.contradictions,
        tracks=req_tracks_dicts,
        alloc_result=alloc_result,
        rule_results=rule_results,
        headcount_status=planner_out.headcount.extraction_status,
        start_date=start_iso,
        interview_date=iv_iso,
        catalog_batches=catalog_batches,
        project_location=str(planner_out.location.value) if planner_out.location.value else None,
        forecast=forecast,
    )
    # Never report bare FEASIBLE when clarification is still required!
    if needs_clarification and alloc_result.get("feasibility_status") == "FEASIBLE":
        alloc_result = {
            **alloc_result,
            "provisional_feasibility_status": "PROVISIONALLY_FEASIBLE",
            "feasibility_status": "INSUFFICIENT_INFORMATION",
            "explanation": (
                "Provisional vendor batches identified, but full feasibility cannot be confirmed until open "
                "client clarifications are resolved."
            ),
        }

    token_telemetry = {
        "calls": token_calls,
        "total_prompt_eval_tokens": total_prompt_eval,
        "total_eval_tokens": total_eval,
        "total_prompt_eval_duration_ms": total_prompt_eval_dur_ms,
        "total_eval_duration_ms": total_eval_dur_ms,
        "any_length_truncation": any_length_trunc,
    }
    conf = calibrate_confidence(
        model_confidence=0.90 if not needs_clarification else 0.72,
        has_verified_evidence=bool(planner_out.headcount.supporting_quote or planner_out.location.supporting_quote),
        schema_complete=len(blocking_missing_fields) == 0,
        source_consistent=len(planner_out.contradictions) == 0,
        rule_compatible=(failed_cnt == 0),
        is_ambiguous=needs_clarification,
    )
    conf["token_telemetry"] = token_telemetry

    _emit_progress("plan_finalized", 92, "Vendor optimization, policy rules, and financial forecast complete")
    return {
        "ok": True,
        "agent_name": AGENT_NAME,
        "agent_version": AGENT_VERSION,
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "inference_mode": inference_mode,
        "extraction_route": extraction_route,
        "inference_calls": inference_calls,
        "model_id": model_id,
        "model_digest": model_digest,
        "is_live_llm": is_live_llm,
        "cache_hit": cache_hit,
        "thinking_enabled": last_thinking,
        "context_length": last_ctx_len,
        "max_output_tokens": last_max_out,
        "params_used": last_params,
        "input_overflow_warning": False,
        "chunks_processed": len(chunks),
        "email_warnings": parsed_meta.warnings,
        "error_category": error_category if inference_mode == "deterministic_fallback" else None,
        "error_message": (f"Ollama unavailable ({error_message}); used deterministic fallback parser." if inference_mode == "deterministic_fallback" else None),
        "retry_count": total_retries,
        "validation_results": validation_log_all,
        "planner_output": planner_out,
        "revision_entries": revision_entries,
        "completeness_diagnostics": completeness_diagnostics,
        "merge_decisions": merge_decisions,
        "temporal_conflicts": temporal_conflicts,
        "token_telemetry": token_telemetry,
        "headcount_qualification": headcount_qualification,
        "readiness": readiness,
        "allocation": alloc_result,
        "rule_results": rule_results,
        "forecast": forecast,
        "tool_calls": tool_calls,
        "confidence_indicators": conf,
        "attribute_recovery_applied": attribute_recovery_applied,
        "attribute_recovery_failures": attribute_recovery_failures,
        "needs_clarification": needs_clarification,
        "human_review_required": needs_clarification or failed_cnt > 0 or bool(attribute_recovery_failures) or (inference_mode == "deterministic_fallback"),
        "duration_ms": int((time.monotonic() - t0) * 1000),
    }


def infer_headcount_qualification(ef: ExtractedField) -> str:
    """Classify headcount precision: EXACT, APPROXIMATE, RANGE, or UNKNOWN."""
    q = str(ef.supporting_quote or "").casefold()
    status = str(ef.extraction_status or "UNKNOWN").upper()
    if re.search(r"\b\d{1,3}\s*[-–]\s*\d{1,4}\b|\b\d+\s+to\s+\d+\b", q):
        return "RANGE"
    if _APPROX_QTY_RE.search(q) or (status == "UNCONFIRMED" and ef.value is not None):
        return "APPROXIMATE"
    if status in {"KNOWN", "HUMAN_VERIFIED"} and ef.value is not None and str(ef.value).isdigit() and int(ef.value) > 0:
        return "EXACT"
    return "UNKNOWN"


_ADVISORY_MISSING_FIELDS = {"training_mode_preference", "preferred_vendor", "offer_date", "joining_date", "work_mode"}


def compute_plan_readiness(
    *,
    missing_fields: List[str],
    contradictions: List[str],
    tracks: List[Dict[str, Any]],
    alloc_result: Dict[str, Any],
    rule_results: List[Any],
    headcount_status: str,
    start_date: Optional[str],
    interview_date: Optional[str],
    catalog_batches: Optional[List[Dict[str, Any]]] = None,
    project_location: Optional[str] = None,
    forecast: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute separated 9-dimension operational readiness so incomplete plans never display bare FEASIBLE."""
    blocking: List[str] = []
    blocking_missing = [f for f in missing_fields if f not in _ADVISORY_MISSING_FIELDS]
    if blocking_missing:
        blocking.append(f"Missing or unconfirmed requirements: {', '.join(blocking_missing[:6])}")
    if contradictions:
        blocking.append(f"Unresolved contradictions ({len(contradictions)})")
    unconfirmed_tracks = [t for t in tracks if t.get("required") is None or t.get("requirement_scope") == "PROPOSED"]
    if unconfirmed_tracks:
        blocking.append("Unconfirmed training tracks: " + ", ".join(str(t.get("skill")) for t in unconfirmed_tracks))
    if str(headcount_status or "").upper() not in {"KNOWN", "HUMAN_VERIFIED"}:
        blocking.append(f"Headcount is {headcount_status or 'UNKNOWN'} (exact count required)")

    req_complete = "COMPLETE" if (not blocking_missing and not contradictions and not unconfirmed_tracks and str(headcount_status or "").upper() in {"KNOWN", "HUMAN_VERIFIED"}) else "INCOMPLETE"

    # Payer feasibility
    payer_statuses = [str(t.get("payer_status") or ("KNOWN" if str(t.get("payer") or "UNKNOWN").upper() in {"ABC", "CLIENT", "TRAINEE"} else "UNKNOWN")).upper() for t in tracks]
    payers = [str(t.get("payer") or "UNKNOWN").upper() for t in tracks]
    if any(ps == "CONFLICTED" for ps in payer_statuses):
        payer_feas = "CONFLICTED"
        blocking.append("Conflicting payer assignment")
    elif not tracks or any(p not in {"ABC", "CLIENT", "TRAINEE"} for p in payers):
        payer_feas = "INCOMPLETE"
        blocking.append("Missing track payer assignment")
    else:
        payer_feas = "CONFIRMED"

    # Certification feasibility
    cert_statuses = [str(t.get("certification_status") or ("KNOWN" if t.get("certification_required") is not None else "UNKNOWN")).upper() for t in tracks]
    cert_flags = [t.get("certification_required") for t in tracks]
    if any(cs == "CONFLICTED" for cs in cert_statuses):
        cert_feas = "CONFLICTED"
        blocking.append("Conflicting certification requirement requires human review")
    elif any(cf is None or cs in {"UNCONFIRMED", "UNKNOWN"} for cf, cs in zip(cert_flags, cert_statuses)):
        cert_feas = "UNCONFIRMED"
        blocking.append("Certification requirement pending clarification")
    elif any(cf is True for cf in cert_flags):
        cert_feas = "FEASIBLE" if alloc_result.get("feasibility_status") == "FEASIBLE" else "UNCONFIRMED"
    else:
        cert_feas = "NOT_APPLICABLE"

    # Vendor & capacity feasibility (distinguish confirmed vs provisional)
    raw_feas = str(alloc_result.get("feasibility_status") or "INSUFFICIENT_INFORMATION").upper()
    has_provisional_vendors = False
    if catalog_batches and tracks:
        loc_l = (project_location or "").strip().casefold()
        for t in tracks:
            sk_l = str(t.get("skill") or "").casefold()
            if any(
                str(b.get("skill") or "").casefold() == sk_l
                and (str(b.get("mode") or "").casefold() == "online" or not loc_l or str(b.get("city") or "").casefold() in loc_l or loc_l in str(b.get("city") or "").casefold())
                for b in catalog_batches
            ):
                has_provisional_vendors = True
                break

    if raw_feas == "FEASIBLE" and req_complete == "COMPLETE":
        vendor_skill_feas = "FEASIBLE"
        cap_feas = "FEASIBLE"
    elif raw_feas == "FEASIBLE" or (raw_feas == "INSUFFICIENT_INFORMATION" and has_provisional_vendors):
        vendor_skill_feas = "PROVISIONALLY_FEASIBLE"
        cap_feas = "PROVISIONALLY_FEASIBLE" if alloc_result.get("selected_allocations") else "UNKNOWN"
    elif raw_feas == "PARTIALLY_FEASIBLE":
        vendor_skill_feas = "FEASIBLE"
        cap_feas = "PARTIAL"
        blocking.append("Insufficient vendor capacity for full headcount")
    elif raw_feas == "INFEASIBLE":
        vendor_skill_feas = "INFEASIBLE"
        cap_feas = "INFEASIBLE"
        blocking.append("No eligible vendor batches satisfy hard constraints")
    else:
        vendor_skill_feas = "UNKNOWN"
        cap_feas = "UNKNOWN"

    # Schedule feasibility
    if not start_date or not interview_date:
        sched_feas = "UNKNOWN"
    elif any(getattr(r, "rule_id", None) == "PL-02" and getattr(r, "outcome", None) == "FAILED" for r in rule_results):
        sched_feas = "INFEASIBLE"
        blocking.append("Schedule milestone conflict")
    elif raw_feas == "FEASIBLE":
        sched_feas = "FEASIBLE"
    elif raw_feas == "INFEASIBLE":
        sched_feas = "INFEASIBLE"
    else:
        sched_feas = "UNKNOWN"

    # Consent completeness
    if any(p == "TRAINEE" for p in payers):
        pr02b_failed = any(getattr(r, "rule_id", None) == "PR-02B" and getattr(r, "outcome", None) in {"FAILED", "UNKNOWN"} for r in rule_results)
        consent_comp = "PENDING" if pr02b_failed else "COMPLETE"
    else:
        consent_comp = "NOT_APPLICABLE"

    # Financial authorization
    pr05_triggered = any(getattr(r, "rule_id", None) == "PR-05" and getattr(r, "outcome", None) == "FAILED" for r in rule_results)
    if req_complete != "COMPLETE":
        fin_auth = "PENDING_ESTIMATE"
    elif pr05_triggered or (forecast and forecast.get("abc_exceeds_threshold")):
        fin_auth = "APPROVAL_REQUIRED"
    else:
        fin_auth = "NOT_REQUIRED"

    hard_fail = any(getattr(r, "outcome", None) == "FAILED" and getattr(r, "rule_id", None) != "PR-05" for r in rule_results)
    any_unknown = any(getattr(r, "outcome", None) == "UNKNOWN" for r in rule_results)

    if req_complete == "INCOMPLETE" or any_unknown:
        overall = "NEEDS_CLARIFICATION"
        prov_feas = "PROVISIONALLY_FEASIBLE" if (raw_feas == "FEASIBLE" or has_provisional_vendors) else "INSUFFICIENT_INFORMATION"
    elif hard_fail or raw_feas not in {"FEASIBLE"}:
        overall = "BLOCKED"
        prov_feas = raw_feas
    else:
        overall = "READY_FOR_APPROVAL"
        prov_feas = "FEASIBLE"

    return {
        "requirement_completeness": req_complete,
        "vendor_skill_feasibility": vendor_skill_feas,
        "capacity_feasibility": cap_feas,
        "schedule_feasibility": sched_feas,
        "certification_feasibility": cert_feas,
        "payer_feasibility": payer_feas,
        "consent_completeness": consent_comp,
        "financial_authorization": fin_auth,
        "overall_readiness": overall,
        "provisional_feasibility": prov_feas,
        "blocking_reasons": blocking,
    }
