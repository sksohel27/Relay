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
    original_sender_name: Optional[str] = None
    original_sender_email: Optional[str] = None
    gmail_account_owner: Optional[str] = None
    is_forwarded: bool = False
    is_gmail_export: bool = False
    subject: Optional[str] = None
    injection_flags: List[Dict[str, str]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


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


def _parse_note_date(text: str, default_year: int = 2026) -> Optional[str]:
    first = (text.splitlines()[0] if text else "").strip()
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
    if ext == ".docx":
        text, warnings = parse_docx_bytes(data)
        return ParsedTextDocument(
            text=text,
            injection_flags=scan_prompt_injection(text),
            warnings=warnings,
        )

    try:
        raw_text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raw_text = data.decode("latin-1", errors="replace")

    headers: Dict[str, str] = {}
    sender_name: Optional[str] = None
    sender_email: Optional[str] = None
    orig_sender_name: Optional[str] = None
    orig_sender_email: Optional[str] = None
    gmail_owner: Optional[str] = None
    is_forwarded = False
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

    if ext == ".eml" or re.match(r"^(From|To|Date|Subject):", raw_text.lstrip(), re.I):
        # Parse simple RFC-822 header block safely
        try:
            msg = email.message_from_string(raw_text, policy=email.policy.default)
            for h in ("From", "To", "Cc", "Date", "Subject"):
                if msg.get(h):
                    headers[h.lower()] = str(msg.get(h)).strip()
            sender_name, sender_email = _split_sender_addr(headers.get("from", ""))
            subject = headers.get("subject")
            doc_date = _parse_email_date(headers.get("date", ""))
        except Exception:
            pass

    # Detect forwarded block ("---------- Forwarded message ---------") and extract original sender
    fwd_m = re.search(r"-{3,}\s*Forwarded message\s*-{3,}(.+)", raw_text, flags=re.I | re.S)
    if fwd_m:
        is_forwarded = True
        fwd_block = fwd_m.group(1)[:600]
        ff = re.search(r"^\s*From:\s*(.+)$", fwd_block, flags=re.I | re.M)
        if ff:
            orig_sender_name, orig_sender_email = _split_sender_addr(ff.group(1).strip())
            warnings.append(f"Forwarded message detected; original sender differs from envelope forwarder.")
    elif re.search(r"^Subject:\s*Fwd?:", raw_text, flags=re.I | re.M):
        is_forwarded = True

    if not doc_date:
        doc_date = _parse_note_date(raw_text, default_year=default_year)

    return ParsedTextDocument(
        text=raw_text,
        headers=headers,
        document_date_iso=doc_date,
        sender_name=sender_name,
        sender_email=sender_email,
        original_sender_name=orig_sender_name,
        original_sender_email=orig_sender_email,
        gmail_account_owner=gmail_owner,
        is_forwarded=is_forwarded,
        is_gmail_export=is_gmail_export,
        subject=subject,
        injection_flags=scan_prompt_injection(raw_text),
        warnings=warnings,
    )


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
