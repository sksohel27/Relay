"""Content-based file validation, safety checks (traversal/zip-bomb), and document classification."""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from relay.config import RelayConfig


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".eml", ".txt", ".md", ".csv", ".png", ".jpg", ".jpeg", ".zip"}

_MAGIC_SIGNATURES = {
    b"%PDF-": "application/pdf",
    b"\x89PNG\r\n\x1a\n": "image/png",
    b"\xff\xd8\xff": "image/jpeg",
    b"PK\x03\x04": "application/zip",
}


@dataclass
class ValidatedUpload:
    safe_filename: str
    extension: str
    mime_type: str
    sha256_hash: str
    byte_size: int
    doc_type: str
    effective_date: Optional[str] = None
    batch_code_hint: Optional[str] = None
    vendor_hint: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    is_valid: bool = True
    error_message: Optional[str] = None


def sanitize_filename(filename: str) -> str:
    if not filename:
        return "unnamed.txt"
    # Reject raw traversal patterns and extract safe basename
    base = Path(filename.replace("\\", "/")).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    return (cleaned[:120] or "document.txt")


def detect_mime_from_bytes(data: bytes, ext: str) -> str:
    for sig, mime in _MAGIC_SIGNATURES.items():
        if data.startswith(sig):
            if mime == "application/zip" and ext == ".docx":
                return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            return mime
    if ext == ".csv":
        return "text/csv"
    if ext == ".eml":
        return "message/rfc822"
    if ext == ".md":
        return "text/markdown"
    if ext == ".txt":
        return "text/plain"
    # Fallback binary vs UTF-8 text check
    if b"\x00" in data[:2048]:
        return "application/octet-stream"
    return "text/plain"


def validate_zip_archive(data: bytes, config: RelayConfig) -> Tuple[bool, Optional[str], List[Tuple[str, bytes]]]:
    """Safely inspect and expand ZIP archives blocking path traversal (Zip Slip) and archive bombs."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        return False, "Corrupted or invalid ZIP archive.", []

    total_uncompressed = 0
    extracted: List[Tuple[str, bytes]] = []
    with zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            member_name = info.filename.replace("\\", "/")
            if member_name.startswith("/") or ".." in Path(member_name).parts or ":" in member_name:
                return False, f"Unsafe archive path detected: {info.filename!r}", []
            if info.file_size > config.max_file_size_bytes:
                return False, f"Archive member {info.filename!r} exceeds max file size limit.", []
            total_uncompressed += info.file_size
            if total_uncompressed > config.max_archive_uncompressed_bytes:
                return False, "Archive exceeds maximum allowed uncompressed size (archive bomb protection).", []
            if info.compress_size > 0 and (info.file_size / info.compress_size) > config.max_archive_ratio:
                return False, f"Suspicious compression ratio on {info.filename!r} (archive bomb protection).", []
            content = zf.read(info)
            extracted.append((sanitize_filename(member_name), content))
    return True, None, extracted


def extract_date_from_filename(filename: str) -> Optional[str]:
    m = re.search(r"(\d{4}-\d{2}-\d{2})", filename)
    return m.group(1) if m else None


def classify_document(filename: str, text_preview: str, mime_type: str) -> Tuple[str, Optional[str], Optional[str]]:
    """Classify document generically by content headers first, filename hints second."""
    low_name = filename.casefold()
    low_text = (text_preview or "")[:2000].casefold()
    first_line = (text_preview.splitlines()[0].casefold() if text_preview else "")

    # CSV classification strictly by schema header tokens first
    if mime_type == "text/csv" or low_name.endswith(".csv"):
        if "trainee_id" in first_line and "full_name" in first_line and "sourced_from" in first_line:
            return "roster_csv", None, None
        if "vendor_id" in first_line and "fee_per_trainee" in first_line:
            return "vendors_csv", None, None
        if "vendor_id" in first_line and "batch_code" in first_line and "seats_left" in first_line:
            return "vendor_batches_csv", None, None
        if any(tok in first_line for tok in ("score", "marks", "test")):
            if "retest" in low_name or "retest" in low_text:
                return "retest_results_csv", None, None
            return "test_results_csv", None, None
        if any(tok in first_line for tok in ("status", "present", "attendance")):
            batch_m = re.search(r"\b([A-Z]{2,4}-[A-Z]-\d{2,4})\b", text_preview[:500])
            return "attendance_csv", (batch_m.group(1) if batch_m else None), None
        return "generic_csv", None, None

    if mime_type == "application/pdf":
        return "pdf_document", None, None
    if mime_type in {"image/png", "image/jpeg"}:
        return "image_document", None, None
    if mime_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return "docx_document", None, None

    # Text / Email / Markdown classification by structure & content
    has_wa_timestamps = bool(re.search(r"\[\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}\]", text_preview[:800]))
    is_coord_note_header = "coordinator" in low_name or bool(re.match(r"^(mon|tue|wed|thu|fri|sat|sun)\s+\d{1,2}\s+\w+", low_text.strip()))
    if has_wa_timestamps or ("whatsapp" in low_text[:180] and not is_coord_note_header):
        return "whatsapp_log", None, None
    if "brief" in low_name:
        return "client_brief", None, None
    if "from:" in low_text[:300] and "subject:" in low_text[:500]:
        if "vendor" in low_name or any(k in low_text for k in ("resending", "seats left", "batch availability", "joining links")):
            return "vendor_email", None, None
        if "client" in low_name or any(k in low_text for k in ("add it for all trainees", "wants this batch", "interview date stays")):
            return "client_email", None, None
        if "trainee" in low_name or any(k in low_text for k in ("remove my name", "not allowed in", "my attendance")):
            return "trainee_email", None, None
        return "email", None, None
    if is_coord_note_header:
        return "coordinator_note", None, None
    if "payer" in low_name and low_name.endswith(".md"):
        return "policy_doc", None, None
    if low_name.endswith(".md"):
        return "reference_doc", None, None
    return "unstructured_text", None, None


def validate_upload_bytes(filename: str, data: bytes, config: RelayConfig, override_doc_type: Optional[str] = None) -> ValidatedUpload:
    raw_sha = hashlib.sha256(data).hexdigest()
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.casefold() or ".txt"
    warnings: List[str] = []

    if len(data) == 0:
        return ValidatedUpload(
            safe_filename=safe_name, extension=ext, mime_type="application/octet-stream",
            sha256_hash=raw_sha, byte_size=0, doc_type="empty", is_valid=False,
            error_message="Uploaded file is empty (0 bytes).",
        )
    if len(data) > config.max_file_size_bytes:
        return ValidatedUpload(
            safe_filename=safe_name, extension=ext, mime_type="application/octet-stream",
            sha256_hash=raw_sha, byte_size=len(data), doc_type="oversized", is_valid=False,
            error_message=f"File size ({len(data):,} bytes) exceeds configured limit ({config.max_file_size_bytes:,} bytes).",
        )
    if ext not in SUPPORTED_EXTENSIONS:
        return ValidatedUpload(
            safe_filename=safe_name, extension=ext, mime_type="application/octet-stream",
            sha256_hash=raw_sha, byte_size=len(data), doc_type="unsupported", is_valid=False,
            error_message=f"Unsupported file extension '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}.",
        )

    mime = detect_mime_from_bytes(data, ext)
    # Content vs extension mismatch protection
    if ext == ".pdf" and mime != "application/pdf":
        return ValidatedUpload(
            safe_filename=safe_name, extension=ext, mime_type=mime,
            sha256_hash=raw_sha, byte_size=len(data), doc_type="corrupted_pdf", is_valid=False,
            error_message=f"File claims .pdf extension but lacks %PDF- signature (detected {mime}).",
        )
    if ext in {".png"} and mime != "image/png":
        return ValidatedUpload(
            safe_filename=safe_name, extension=ext, mime_type=mime,
            sha256_hash=raw_sha, byte_size=len(data), doc_type="corrupted_image", is_valid=False,
            error_message=f"File claims .png extension but lacks PNG signature (detected {mime}).",
        )
    if ext in {".jpg", ".jpeg"} and mime != "image/jpeg":
        return ValidatedUpload(
            safe_filename=safe_name, extension=ext, mime_type=mime,
            sha256_hash=raw_sha, byte_size=len(data), doc_type="corrupted_image", is_valid=False,
            error_message=f"File claims JPEG extension but lacks JPEG signature (detected {mime}).",
        )
    if ext in {".csv", ".txt", ".md", ".eml"} and mime == "application/octet-stream":
        return ValidatedUpload(
            safe_filename=safe_name, extension=ext, mime_type=mime,
            sha256_hash=raw_sha, byte_size=len(data), doc_type="binary_rejected", is_valid=False,
            error_message="Text/CSV document contains null bytes (binary content rejected).",
        )
    if ext in {".docx", ".zip"}:
        try:
            with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
                total_uncomp = 0
                for info in zf.infolist():
                    mname = info.filename.replace("\\", "/")
                    if mname.startswith("/") or ".." in Path(mname).parts or ":" in mname:
                        return ValidatedUpload(
                            safe_filename=safe_name, extension=ext, mime_type=mime,
                            sha256_hash=raw_sha, byte_size=len(data), doc_type="unsafe_archive", is_valid=False,
                            error_message=f"Unsafe archive member path detected: {info.filename!r}",
                        )
                    total_uncomp += info.file_size
                    if total_uncomp > config.max_archive_uncompressed_bytes or (
                        info.compress_size > 0 and (info.file_size / info.compress_size) > config.max_archive_ratio
                    ):
                        return ValidatedUpload(
                            safe_filename=safe_name, extension=ext, mime_type=mime,
                            sha256_hash=raw_sha, byte_size=len(data), doc_type="unsafe_archive", is_valid=False,
                            error_message="Archive failed decompression bomb protection limits.",
                        )
        except zipfile.BadZipFile:
            return ValidatedUpload(
                safe_filename=safe_name, extension=ext, mime_type=mime,
                sha256_hash=raw_sha, byte_size=len(data), doc_type="corrupted_archive", is_valid=False,
                error_message=f"File claims {ext} extension but is not a valid ZIP archive.",
            )

    preview = ""
    if mime.startswith("text/") or mime == "message/rfc822":
        preview = data[:4096].decode("utf-8", errors="replace")

    doc_type, batch_hint, vendor_hint = classify_document(safe_name, preview, mime)
    if override_doc_type:
        doc_type = override_doc_type

    if "resend" in safe_name.casefold():
        warnings.append("Filename indicates a resent file; verifying against prior deliveries.")

    return ValidatedUpload(
        safe_filename=safe_name,
        extension=ext,
        mime_type=mime,
        sha256_hash=raw_sha,
        byte_size=len(data),
        doc_type=doc_type,
        effective_date=extract_date_from_filename(safe_name),
        batch_code_hint=batch_hint,
        vendor_hint=vendor_hint,
        warnings=warnings,
        is_valid=True,
    )
