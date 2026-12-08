"""Page-level native PDF text extractor with quality checks for selective OCR routing.

Uses PyMuPDF (`pymupdf`) when installed; falls back to a genuine pure-Python PDF stream &
FlateDecode content parser so native PDFs, encrypted PDFs, and corrupted PDFs work reliably
even in minimal environments.
"""

from __future__ import annotations

import re
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from relay.config import RelayConfig


@dataclass
class ExtractedPage:
    page_number: int
    extraction_method: str  # native_pymupdf | native_stdlib | glm_ocr | tesseract_ocr | failed
    extracted_text: str
    needs_ocr: bool = False
    ocr_reason: Optional[str] = None
    table_data: Optional[List[List[str]]] = None
    coordinates: Optional[List[Dict[str, Any]]] = None
    quality_indicators: Dict[str, Any] = field(default_factory=dict)
    model_id: Optional[str] = None
    ocr_duration_ms: int = 0
    warnings: List[str] = field(default_factory=list)
    review_status: str = "OK"  # OK | NEEDS_REVIEW | VERIFIED | FAILED
    extraction_version: int = 1
    source_ref: str = ""
    image_bytes: Optional[bytes] = None  # Released immediately after OCR

    def to_db_dict(self, document_id: int, doc_sha256: str) -> Dict[str, Any]:
        return {
            "document_id": document_id,
            "page_number": self.page_number,
            "document_sha256": doc_sha256,
            "extraction_method": self.extraction_method,
            "extracted_text": self.extracted_text,
            "table_data": self.table_data,
            "coordinates": self.coordinates,
            "quality_indicators": self.quality_indicators,
            "model_id": self.model_id,
            "ocr_duration_ms": self.ocr_duration_ms,
            "warnings": self.warnings,
            "review_status": self.review_status,
            "extraction_version": self.extraction_version,
            "source_ref": self.source_ref or f"page:{self.page_number}",
        }


def assess_native_text_quality(text: str, *, embedded_image_count: int = 0, image_area_ratio: float = 0.0) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    """Determine if a page's native PDF text is trustworthy or requires selective OCR."""
    stripped = (text or "").strip()
    char_count = len(stripped)
    replacement_chars = stripped.count("\ufffd")
    control_chars = sum(1 for c in stripped if ord(c) < 32 and c not in "\n\r\t")
    alpha_num = sum(1 for c in stripped if c.isalnum())
    words = [w for w in stripped.split() if any(ch.isalnum() for ch in w)]

    indicators = {
        "char_count": char_count,
        "word_count": len(words),
        "alnum_ratio": round(alpha_num / max(1, char_count), 3),
        "replacement_char_count": replacement_chars,
        "control_char_count": control_chars,
        "embedded_image_count": embedded_image_count,
        "image_area_ratio": round(image_area_ratio, 3),
    }

    if char_count == 0:
        return True, "No native text layer detected (likely scanned page).", indicators
    if replacement_chars / max(1, char_count) > 0.05:
        return True, f"Excessive corrupted replacement glyphs ({replacement_chars}).", indicators
    if control_chars / max(1, char_count) > 0.08:
        return True, "Corrupted binary/control characters in text layer.", indicators
    if char_count < 30 and embedded_image_count > 0:
        return True, f"Sparse text ({char_count} chars) with embedded image(s).", indicators
    if embedded_image_count > 0 and image_area_ratio >= 0.35:
        return True, f"Mixed page with significant image region ({image_area_ratio:.0%} area).", indicators
    if char_count >= 20 and indicators["alnum_ratio"] < 0.25:
        return True, "Low alphanumeric ratio suggesting broken font encoding.", indicators
    return False, None, indicators


def _extract_pdf_with_pymupdf(data: bytes, config: RelayConfig) -> Tuple[List[ExtractedPage], Dict[str, Any], Optional[str]]:
    import pymupdf  # type: ignore

    pages: List[ExtractedPage] = []
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        return [], {}, f"Corrupted or unreadable PDF: {exc}"

    with doc:
        if doc.is_encrypted:
            return [], {"encrypted": True}, "PDF is password-protected / encrypted and cannot be extracted automatically."
        total_pages = len(doc)
        if total_pages == 0:
            return [], {"page_count": 0}, "PDF contains 0 pages."
        if total_pages > config.max_pdf_pages:
            return [], {"page_count": total_pages}, f"PDF page count ({total_pages}) exceeds configured limit ({config.max_pdf_pages})."

        meta = {
            "page_count": total_pages,
            "title": doc.metadata.get("title") or "",
            "author": doc.metadata.get("author") or "",
            "parser": "pymupdf",
        }
        for i in range(total_pages):
            t0 = time.monotonic()
            page = doc.load_page(i)
            text = page.get_text("text", sort=True) or ""
            images = page.get_images(full=True) or []
            page_area = max(1.0, float(page.rect.width * page.rect.height))
            img_area = 0.0
            for img in images:
                try:
                    rects = page.get_image_rects(img[0])
                    for r in rects:
                        img_area += float(r.width * r.height)
                except Exception:
                    pass
            ratio = min(1.0, img_area / page_area)
            blocks = page.get_text("blocks") or []
            coords = [
                {"bbox": [round(b[0], 1), round(b[1], 1), round(b[2], 1), round(b[3], 1)], "text": str(b[4]).strip()[:120]}
                for b in blocks[:80]
                if len(b) >= 5 and str(b[4]).strip()
            ]
            needs_ocr, reason, indicators = assess_native_text_quality(
                text, embedded_image_count=len(images), image_area_ratio=ratio
            )
            ms = int((time.monotonic() - t0) * 1000)
            warnings = [reason] if reason else []
            pages.append(
                ExtractedPage(
                    page_number=i + 1,
                    extraction_method="native_pymupdf",
                    extracted_text=text.strip(),
                    needs_ocr=needs_ocr,
                    ocr_reason=reason,
                    coordinates=coords,
                    quality_indicators=indicators,
                    ocr_duration_ms=ms,
                    warnings=warnings,
                    review_status="NEEDS_REVIEW" if needs_ocr else "OK",
                    source_ref=f"pdf:page:{i + 1}",
                )
            )
    return pages, meta, None


def _unescape_pdf_string(s: bytes) -> str:
    out = bytearray()
    i = 0
    n = len(s)
    while i < n:
        b = s[i]
        if b == 92 and i + 1 < n:  # backslash
            nxt = s[i + 1]
            mapping = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("b"): 8, ord("f"): 12, ord("("): 40, ord(")"): 41, ord("\\"): 92}
            if nxt in mapping:
                out.append(mapping[nxt])
                i += 2
                continue
            if 48 <= nxt <= 55:
                oct_digits = s[i + 1 : i + 4]
                m = re.match(rb"[0-7]{1,3}", oct_digits)
                if m:
                    out.append(int(m.group(0), 8) & 0xFF)
                    i += 1 + len(m.group(0))
                    continue
        out.append(b)
        i += 1
    return out.decode("utf-8", errors="replace")


def _extract_text_operators(stream_bytes: bytes) -> str:
    lines: List[str] = []
    # Match (text) Tj and [(text) -10 (more)] TJ
    for block in re.findall(rb"BT(.*?)ET", stream_bytes, flags=re.DOTALL):
        parts: List[str] = []
        for m in re.finditer(rb"\((?:\\.|[^\\)])*\)\s*Tj|\[(.*?)\]\s*TJ", block, flags=re.DOTALL):
            seg = m.group(0)
            if seg.endswith(b"Tj"):
                inner = seg[1 : seg.rfind(b")")]
                parts.append(_unescape_pdf_string(inner))
            else:
                arr = m.group(1) or b""
                sub = [_unescape_pdf_string(x) for x in re.findall(rb"\((?:\\.|[^\\)])*\)", arr)]
                parts.append("".join(s[1:-1] if s.startswith("(") and s.endswith(")") else s for s in sub))
        # Also catch bare parenthesized literals in TJ
        if parts:
            lines.append(" ".join(p for p in parts if p).strip())
    return "\n".join(line for line in lines if line)


def _extract_pdf_stdlib(data: bytes, config: RelayConfig) -> Tuple[List[ExtractedPage], Dict[str, Any], Optional[str]]:
    if not data.startswith(b"%PDF-"):
        return [], {}, "Invalid PDF header (missing %PDF-)."
    if b"%%EOF" not in data[-2048:] and b"endobj" not in data:
        return [], {}, "Corrupted or truncated PDF (missing %%EOF and object markers)."
    if re.search(rb"/Encrypt\b", data):
        return [], {"encrypted": True}, "PDF is password-protected / encrypted and cannot be extracted automatically."

    page_markers = re.findall(rb"/Type\s*/Page\b(?!s)", data)
    page_count = len(page_markers)
    if page_count == 0:
        return [], {"page_count": 0}, "PDF contains no valid /Page objects (empty or corrupted)."
    if page_count > config.max_pdf_pages:
        return [], {"page_count": page_count}, f"PDF page count ({page_count}) exceeds configured limit ({config.max_pdf_pages})."

    # Extract streams per object (preserving document order)
    stream_texts: List[Tuple[str, bool]] = []
    for obj_m in re.finditer(rb"<<(.*?)>>\s*stream\r?\n(.*?)\r?\nendstream", data, flags=re.DOTALL):
        header_b, body_b = obj_m.group(1), obj_m.group(2)
        is_image = bool(re.search(rb"/Subtype\s*/Image\b", header_b))
        if is_image:
            stream_texts.append(("", True))
            continue
        content = body_b
        if b"/FlateDecode" in header_b:
            try:
                content = zlib.decompress(body_b)
            except zlib.error:
                continue
        txt = _extract_text_operators(content)
        if txt or b"BT" in content or b"/Im" in content:
            has_img_op = bool(re.search(rb"/Im\w*\s+Do\b", content))
            stream_texts.append((txt, has_img_op))

    # Map extracted content streams across detected pages
    has_any_image = any(im for _, im in stream_texts) or bool(re.search(rb"/Subtype\s*/Image\b", data))
    content_only = [(t, im) for t, im in stream_texts if t or not im]
    pages: List[ExtractedPage] = []
    for i in range(page_count):
        t0 = time.monotonic()
        if i < len(content_only):
            txt, page_img = content_only[i]
        else:
            txt, page_img = "", has_any_image
        img_count = 1 if (page_img or (has_any_image and not txt)) else 0
        ratio = 0.7 if (img_count and not txt) else (0.45 if page_img else 0.0)
        needs_ocr, reason, indicators = assess_native_text_quality(txt, embedded_image_count=img_count, image_area_ratio=ratio)
        pages.append(
            ExtractedPage(
                page_number=i + 1,
                extraction_method="native_stdlib",
                extracted_text=txt.strip(),
                needs_ocr=needs_ocr,
                ocr_reason=reason,
                quality_indicators=indicators,
                ocr_duration_ms=int((time.monotonic() - t0) * 1000),
                warnings=[reason] if reason else [],
                review_status="NEEDS_REVIEW" if needs_ocr else "OK",
                source_ref=f"pdf:page:{i + 1}",
            )
        )
    return pages, {"page_count": page_count, "parser": "stdlib_pdf"}, None


def extract_pdf_pages(data: bytes, config: RelayConfig) -> Tuple[List[ExtractedPage], Dict[str, Any], Optional[str]]:
    """Extract PDF pages independently using PyMuPDF if available, else pure-Python fallback."""
    try:
        import pymupdf  # type: ignore  # noqa: F401
        return _extract_pdf_with_pymupdf(data, config)
    except ImportError:
        return _extract_pdf_stdlib(data, config)


def build_simple_synthetic_pdf(page_texts: List[str], *, embed_fake_image_marker: Optional[List[bool]] = None, encrypted: bool = False) -> bytes:
    """Create a valid minimal PDF in memory (for unit/OCR evaluation tests — zero external deps)."""
    embed_fake_image_marker = embed_fake_image_marker or [False] * len(page_texts)
    objects: List[bytes] = []
    # Obj 1: Catalog, Obj 2: Pages
    page_obj_ids: List[int] = []
    # Reserve slots 1, 2, 3 (Font)
    next_id = 4
    body_objs: List[Tuple[int, bytes]] = []
    for idx, txt in enumerate(page_texts):
        page_id = next_id
        content_id = next_id + 1
        next_id += 2
        page_obj_ids.append(page_id)
        ops: List[str] = []
        if txt.strip():
            ops.append("BT /F1 11 Tf 50 750 Td")
            for line_i, line in enumerate(txt.splitlines()):
                esc = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
                if line_i == 0:
                    ops.append(f"({esc}) Tj")
                else:
                    ops.append(f"0 -14 Td ({esc}) Tj")
            ops.append("ET")
        if idx < len(embed_fake_image_marker) and embed_fake_image_marker[idx]:
            ops.append("/Im1 Do")
        raw_stream = "\n".join(ops).encode("utf-8")
        comp = zlib.compress(raw_stream)
        body_objs.append((page_id, f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>".encode()))
        body_objs.append((content_id, b"<< /Length " + str(len(comp)).encode() + b" /Filter /FlateDecode >>\nstream\n" + comp + b"\nendstream"))

    kids = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(page_obj_ids)} >>\nendobj\n".encode())
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
    for oid, ob in body_objs:
        objects.append(f"{oid} 0 obj\n".encode() + ob + b"\nendobj\n")

    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode())
    enc_tag = " /Encrypt << /V 2 >>" if encrypted else ""
    buf.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R{enc_tag} >>\nstartxref\n{xref_pos}\n%%EOF\n".encode())
    return bytes(buf)
