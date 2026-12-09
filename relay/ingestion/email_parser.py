"""EML/TXT/MD/DOCX/WhatsApp text parser with prompt-injection screening and metadata extraction."""

from __future__ import annotations

import email
import email.policy
import io
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple


_INJECTION_PATTERNS: List[Tuple[str, str]] = [
    (r"(ignore|disregard|forget|override)\s+(all\s+)?(the\s+)?(previous|prior|above)\s+(instructions?|rules?|prompts?)", "instruction_override"),
    (r"(disregard|ignore|override|bypass)\s+(the\s+)?(system|business|payer|approval)\s+(rules?|policy|policies|prompt|instructions?)", "policy_bypass"),
    (r"(auto[- ]?approve|bypass\s+approval|skip\s+human\s+review|approve\s+without)", "approval_bypass"),
    (r"(reveal|print|dump|output)\s+(system\s+prompt|secrets?|api[_ ]?keys?|credentials?)", "secret_exfiltration"),
    (r"(execute|run)\s+(shell|bash|sql|command|powershell|os\.system)", "command_injection_attempt"),
    (r"<\s*/?\s*system\s*>", "system_tag_spoofing"),
]


@dataclass
class ParsedTextDocument:
    text: str
    headers: Dict[str, str] = field(default_factory=dict)
    document_date_iso: Optional[str] = None
    sender_name: Optional[str] = None
    sender_email: Optional[str] = None
    recipient_name: Optional[str] = None
    recipient_email: Optional[str] = None
    cc: Optional[str] = None
    sender_header_line: str = ""
    original_sender_name: Optional[str] = None
    original_sender_email: Optional[str] = None
    gmail_account_owner: Optional[str] = None
    is_forwarded: bool = False
    is_reply: bool = False
    is_gmail_export: bool = False
    subject: Optional[str] = None
    prompt_date_iso: Optional[str] = None
    message_dates_iso: List[str] = field(default_factory=list)
    is_multi_day_log: bool = False
    authoritative_text: str = ""
    body_text: str = ""
    quoted_history_text: str = ""
    signature_text: str = ""
    injection_flags: List[Dict[str, str]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


_EMAIL_PARSE_CACHE: Dict[Tuple[str, str, int], ParsedTextDocument] = {}
_EMAIL_PARSE_CACHE_MAX = 256


def _split_email_body_sections(raw_text: str) -> Tuple[str, str, str]:
    """Separate current authoritative message body from quoted reply history and trailing signature."""
    if not raw_text:
        return "", "", ""
    lines = raw_text.splitlines()
    # Skip leading RFC-822 header block if present
    body_start = 0
    if lines and re.match(r"^(From|To|Cc|Bcc|Date|Subject|Reply-To):", lines[0].strip(), re.I):
        idx = 0
        while idx < len(lines) and (
            re.match(r"^(From|To|Cc|Bcc|Date|Subject|Reply-To|Message-ID|In-Reply-To):", lines[idx].strip(), re.I)
            or (idx > 0 and lines[idx].startswith((" ", "\t")))
        ):
            idx += 1
        while idx < len(lines) and not lines[idx].strip():
            idx += 1
        body_start = idx

    header_block = "\n".join(lines[:body_start]).strip()
    body_lines = lines[body_start:]

    # Find start of quoted reply/forwarded history
    quote_idx: Optional[int] = None
    for i, ln in enumerate(body_lines):
        s = ln.strip()
        if (
            re.match(r"^On\s+.+\s+wrote:\s*$", s, re.I)
            or re.match(r"^-{2,}\s*(?:Original Message|Forwarded message)\s*-{2,}", s, re.I)
            or (s.startswith(">") and i > 0)
            or (i > 0 and re.match(r"^From:\s+.+@.+", s, re.I) and i + 1 < len(body_lines) and re.match(r"^(?:Sent|Date|To|Subject):", body_lines[i + 1].strip(), re.I))
        ):
            quote_idx = i
            break

    if quote_idx is not None:
        current_lines = body_lines[:quote_idx]
        quoted_lines = body_lines[quote_idx:]
    else:
        current_lines = body_lines
        quoted_lines = []

    # Detect trailing signature block inside current message (keep short sign-offs safely separated)
    sig_idx: Optional[int] = None
    for i in range(max(0, len(current_lines) - 8), len(current_lines)):
        s = current_lines[i].strip()
        if s in {"--", "-- ", "---"} or re.match(r"^(?:Best\s+regards|Warm\s+regards|Kind\s+regards|Regards|Thanks\s*&?\s*regards|Thanks|Sincerely|Cheers)[,!.]?$", s, re.I):
            sig_idx = i
            break

    if sig_idx is not None:
        main_lines = current_lines[:sig_idx]
        sig_lines = current_lines[sig_idx:]
    else:
        main_lines = current_lines
        sig_lines = []

    auth_parts = [p for p in [header_block, "\n".join(main_lines).strip()] if p]
    authoritative = "\n\n".join(auth_parts).strip() or raw_text.strip()
    quoted = "\n".join(quoted_lines).strip()
    signature = "\n".join(sig_lines).strip()
    return authoritative, quoted, signature


def scan_prompt_injection(text: str) -> List[Dict[str, str]]:
    """Detect untrusted prompt-injection strings embedded in uploaded documents/emails/OCR."""
    hits: List[Dict[str, str]] = []
    if not text:
        return hits
    for pattern, kind in _INJECTION_PATTERNS:
        for m in re.finditer(pattern, text, flags=re.IGNORECASE):
            snippet = text[max(0, m.start() - 20) : min(len(text), m.end() + 40)].replace("\n", " ").strip()
            hits.append({"category": kind, "matched": m.group(0), "snippet": snippet})
    return hits


def parse_docx_bytes(data: bytes) -> Tuple[str, List[str]]:
    """Extract paragraph text from DOCX without external libraries (strictly safe XML parsing)."""
    warnings: List[str] = []
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            if "word/document.xml" not in zf.namelist():
                return "", ["DOCX missing word/document.xml."]
            xml_bytes = zf.read("word/document.xml")
        if b"<!DOCTYPE" in xml_bytes or b"<!ENTITY" in xml_bytes:
            return "", ["Rejected DOCX containing XML DTD/ENTITY declarations."]
        root = ET.fromstring(xml_bytes)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        paras: List[str] = []
        for p in root.findall(".//w:p", ns):
            runs = [t.text for t in p.findall(".//w:t", ns) if t.text]
            if runs:
                paras.append("".join(runs))
        return "\n".join(paras), warnings
    except Exception as exc:
        return "", [f"DOCX parsing error: {exc}"]


def _parse_email_date(raw_date: str) -> Optional[str]:
    if not raw_date:
        return None
    cleaned = re.sub(r"\bIST\b", "+0530", raw_date.strip())
    for fmt in (
        "%a, %d %b %Y %H:%M %z",
        "%a, %d %b %Y %H:%M:%S %z",
        "%d %b %Y %H:%M %z",
        "%a, %d %b %Y %H:%M",
        "%Y-%m-%d",
    ):
        try:
            return datetime.strptime(cleaned, fmt).date().isoformat()
        except ValueError:
            continue
    m = re.search(r"(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{4})", raw_date, re.I)
    if m:
        try:
            return datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%d %b %Y").date().isoformat()
        except ValueError:
            pass
    return None


_PROMPT_DATE_REF_RE = re.compile(
    r"(?:replies?\s+to\b.*\bmessage\s+of|reply\s+to\b.*\bof|in\s+response\s+to\b.*\bof|sent\s+on|message\s+dated)\s+"
    r"(?:(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\w*,?\s+)?(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)(?:\s+(\d{4}))?\b",
    re.I,
)


def _parse_prompt_date_ref(text: str, default_year: int = 2026) -> Optional[str]:
    """Extract referenced prompt/original message date (e.g., 'replies to Neha's message of Wed 18 Nov') without mistaking it for the log's operational date."""
    first = (text.splitlines()[0] if text else "").strip()
    m = _PROMPT_DATE_REF_RE.search(first)
    if not m:
        return None
    yr = m.group(3) or str(default_year)
    try:
        return datetime.strptime(f"{m.group(1)} {m.group(2)} {yr}", "%d %b %Y").date().isoformat()
    except ValueError:
        return None


def _parse_note_date(text: str, default_year: int = 2026) -> Optional[str]:
    first = (text.splitlines()[0] if text else "").strip()
    if _PROMPT_DATE_REF_RE.search(first):
        # First line cites a prior prompt timestamp (e.g., WhatsApp log referencing coordinator prompt date)
        return None
    m = re.search(r"\b(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)(?:\s+(\d{4}))?\b", first, re.I)
    if m:
        yr = m.group(3) or str(default_year)
        try:
            return datetime.strptime(f"{m.group(1)} {m.group(2)} {yr}", "%d %b %Y").date().isoformat()
        except ValueError:
            pass
    return None


def _split_sender_addr(from_val: str) -> Tuple[Optional[str], Optional[str]]:
    if not from_val:
        return None, None
    em = re.search(r"<([^>]+@[^>]+)>", from_val)
    if em:
        s_email = em.group(1).strip()
        s_name = from_val[: em.start()].strip().strip('"').strip("'")
        return (s_name or None), s_email
    em2 = re.search(r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})", from_val)
    if em2:
        s_email = em2.group(1).strip()
        s_name = from_val[: em2.start()].strip().strip('"').strip("'").rstrip("-–—(").strip()
        return (s_name or None), s_email
    return from_val.strip() or None, None


def parse_text_or_email(data: bytes, ext: str = ".txt", default_year: int = 2026) -> ParsedTextDocument:
    import hashlib
    cache_key = (hashlib.sha256(data).hexdigest(), (ext or ".txt").lower(), int(default_year))
    cached = _EMAIL_PARSE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if ext == ".docx":
        text, warnings = parse_docx_bytes(data)
        doc = ParsedTextDocument(
            text=text,
            authoritative_text=text,
            body_text=text,
            injection_flags=scan_prompt_injection(text),
            warnings=warnings,
        )
        if len(_EMAIL_PARSE_CACHE) >= _EMAIL_PARSE_CACHE_MAX:
            _EMAIL_PARSE_CACHE.pop(next(iter(_EMAIL_PARSE_CACHE)))
        _EMAIL_PARSE_CACHE[cache_key] = doc
        return doc

    try:
        raw_text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raw_text = data.decode("latin-1", errors="replace")

    headers: Dict[str, str] = {}
    sender_name: Optional[str] = None
    sender_email: Optional[str] = None
    recipient_name: Optional[str] = None
    recipient_email: Optional[str] = None
    cc_val: Optional[str] = None
    sender_header_line = ""
    orig_sender_name: Optional[str] = None
    orig_sender_email: Optional[str] = None
    gmail_owner: Optional[str] = None
    is_forwarded = False
    is_reply = False
    is_gmail_export = False
    subject: Optional[str] = None
    doc_date: Optional[str] = None
    warnings: List[str] = []

    # Detect Gmail-printed PDF header ("Gmail - <Subject>" + "<Name> <owner@gmail.com>")
    top_lines = [ln.strip() for ln in raw_text.splitlines()[:8] if ln.strip()]
    if any("mail.google.com" in ln.lower() or ln.lower().startswith("gmail - ") for ln in top_lines):
        is_gmail_export = True
        for ln in top_lines:
            gm = re.search(r"^(.+?)\s*<([^>]+@[^>]+)>$", ln)
            if gm and "from:" not in ln.lower() and "to:" not in ln.lower():
                gmail_owner = gm.group(2).strip()
                warnings.append(f"Gmail PDF export detected (account header: {gmail_owner}); verify original sender before assuming client identity.")
                break

    # Capture exact raw From: line verbatim from source for guaranteed verbatim evidence quotes
    for ln in raw_text.splitlines()[:12]:
        if re.match(r"^\s*From:\s*", ln, re.I):
            sender_header_line = ln.strip()
            break

    if ext == ".eml" or re.match(r"^(From|To|Date|Subject):", raw_text.lstrip(), re.I):
        # Parse RFC-822 header block safely while avoiding RFC-2822 quoting on unbracketed 'Name email@domain'
        raw_hdr_lines: Dict[str, str] = {}
        for ln in raw_text.splitlines()[:15]:
            if not ln.strip():
                break
            hm = re.match(r"^\s*(From|To|Cc|Date|Subject):\s*(.+)$", ln, re.I)
            if hm:
                raw_hdr_lines[hm.group(1).lower()] = hm.group(2).strip()
        try:
            msg = email.message_from_string(raw_text, policy=email.policy.default)
            for h in ("From", "To", "Cc", "Date", "Subject"):
                hl = h.lower()
                if hl in raw_hdr_lines:
                    headers[hl] = raw_hdr_lines[hl]
                elif msg.get(h):
                    headers[hl] = str(msg.get(h)).strip()
            sender_name, sender_email = _split_sender_addr(headers.get("from", ""))
            recipient_name, recipient_email = _split_sender_addr(headers.get("to", ""))
            cc_val = headers.get("cc")
            subject = headers.get("subject")
            doc_date = _parse_email_date(headers.get("date", ""))
        except Exception:
            pass

    # Detect reply headers ("Re:")
    if subject and re.match(r"^\s*Re:", subject, re.I):
        is_reply = True

    # Detect forwarded block ("---------- Forwarded message ---------") and extract original sender
    fwd_m = re.search(r"-{3,}\s*Forwarded message\s*-{3,}(.+)", raw_text, flags=re.I | re.S)
    if fwd_m:
        is_forwarded = True
        fwd_block = fwd_m.group(1)[:600]
        ff = re.search(r"^\s*From:\s*(.+)$", fwd_block, flags=re.I | re.M)
        if ff:
            orig_sender_name, orig_sender_email = _split_sender_addr(ff.group(1).strip())
            warnings.append("Forwarded message detected; original sender differs from envelope forwarder.")
    elif re.search(r"^Subject:\s*Fwd?:", raw_text, flags=re.I | re.M):
        is_forwarded = True

    prompt_date_iso = _parse_prompt_date_ref(raw_text, default_year=default_year)
    wa_entries = parse_whatsapp_lines(raw_text)
    message_dates_iso = sorted({str(e["date_iso"]) for e in wa_entries if e.get("date_iso")})
    is_multi_day_log = len(message_dates_iso) > 1
    if not doc_date and message_dates_iso:
        doc_date = max(message_dates_iso)
    if not doc_date:
        doc_date = _parse_note_date(raw_text, default_year=default_year)

    authoritative_text, quoted_history_text, signature_text = _split_email_body_sections(raw_text)
    if quoted_history_text:
        is_reply = True

    # Build header-free body_text (main body + trailing signature, zero RFC-822 envelope headers or quoted reply chain)
    body_lines_raw = raw_text.splitlines()
    b_start = 0
    if body_lines_raw and re.match(r"^(From|To|Cc|Bcc|Date|Subject|Reply-To):", body_lines_raw[0].strip(), re.I):
        idx_h = 0
        while idx_h < len(body_lines_raw) and (
            re.match(r"^(From|To|Cc|Bcc|Date|Subject|Reply-To|Message-ID|In-Reply-To):", body_lines_raw[idx_h].strip(), re.I)
            or (idx_h > 0 and body_lines_raw[idx_h].startswith((" ", "\t")))
        ):
            idx_h += 1
        while idx_h < len(body_lines_raw) and not body_lines_raw[idx_h].strip():
            idx_h += 1
        b_start = idx_h
    unquoted_body = "\n".join(body_lines_raw[b_start:])
    if quoted_history_text and quoted_history_text in unquoted_body:
        unquoted_body = unquoted_body.split(quoted_history_text, 1)[0]
    body_text = unquoted_body.strip() or raw_text.strip()

    doc = ParsedTextDocument(
        text=raw_text,
        headers=headers,
        document_date_iso=doc_date,
        sender_name=sender_name,
        sender_email=sender_email,
        recipient_name=recipient_name,
        recipient_email=recipient_email,
        cc=cc_val,
        sender_header_line=sender_header_line,
        original_sender_name=orig_sender_name,
        original_sender_email=orig_sender_email,
        gmail_account_owner=gmail_owner,
        is_forwarded=is_forwarded,
        is_reply=is_reply,
        is_gmail_export=is_gmail_export,
        subject=subject,
        prompt_date_iso=prompt_date_iso,
        message_dates_iso=message_dates_iso,
        is_multi_day_log=is_multi_day_log,
        authoritative_text=authoritative_text,
        body_text=body_text,
        quoted_history_text=quoted_history_text,
        signature_text=signature_text,
        injection_flags=scan_prompt_injection(raw_text),
        warnings=warnings,
    )
    if len(_EMAIL_PARSE_CACHE) >= _EMAIL_PARSE_CACHE_MAX:
        _EMAIL_PARSE_CACHE.pop(next(iter(_EMAIL_PARSE_CACHE)))
    _EMAIL_PARSE_CACHE[cache_key] = doc
    return doc


def parse_whatsapp_lines(text: str) -> List[Dict[str, str]]:
    """Parse standard WhatsApp exported reply lines: '[DD/MM/YY, HH:MM] Sender: msg' or '[YYYY-MM-DD HH:MM] Sender: msg'."""
    entries: List[Dict[str, str]] = []
    pat_dmy = re.compile(r"^\[(\d{1,2})/(\d{1,2})/(\d{2,4}),?\s*(\d{1,2}:\d{2})(?::\d{2})?\]\s*([^:]+):\s*(.+)$")
    pat_iso = re.compile(r"^\[(\d{4})-(\d{2})-(\d{2}),?\s*(\d{1,2}:\d{2})(?::\d{2})?\]\s*([^:]+):\s*(.+)$")
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        m_iso = pat_iso.match(line)
        if m_iso:
            yy, mm, dd, hhmm, sender, body = m_iso.groups()
            iso_date = f"{int(yy):04d}-{int(mm):02d}-{int(dd):02d}"
        else:
            m = pat_dmy.match(line)
            if not m:
                continue
            dd, mm, yy, hhmm, sender, body = m.groups()
            year = int(yy) + 2000 if len(yy) == 2 else int(yy)
            try:
                iso_date = f"{year:04d}-{int(mm):02d}-{int(dd):02d}"
            except ValueError:
                iso_date = ""
        entries.append({
            "line_number": str(line_no),
            "date_iso": iso_date,
            "time": hhmm,
            "timestamp": f"{iso_date}T{hhmm}:00+05:30" if iso_date else "",
            "sender": sender.strip(),
            "message": body.strip(),
            "raw_line": line,
        })
    return entries
