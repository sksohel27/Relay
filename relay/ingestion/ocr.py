"""Hybrid selective local OCR pipeline using Ollama GLM-OCR (glm-ocr:q8_0) + optional local Tesseract fallback.

Strictly local: never transmits documents to external OCR APIs.
Processes one page at a time, enforces image dimension/pixel limits, preserves uncertainty for
ambiguous digits (0/O, 1/I/l, 5/S) and financial amounts, and releases image buffers immediately.
"""

from __future__ import annotations

import base64
import re
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from relay.config import RelayConfig
from relay.ingestion.pdf_parser import ExtractedPage


_SUSPICIOUS_OCR_PATTERNS = [
    (r"(?:Rs\.?|₹)\s*[0-9,]*[OIlSB][0-9,OIlSB]*", "ambiguous_currency_digits"),
    (r"\b[0-9]+[OIl][0-9]+\b", "digit_letter_confusion"),
    (r"\b\d{4}[-/][0-9OIl]{2}[-/][0-9OIl]{2}\b", "check_date_digits"),
    (r"\bT[0-9OIl]{2}\b", "check_trainee_id_digits"),
]


def inspect_image_dimensions(image_bytes: bytes) -> Tuple[Optional[int], Optional[int]]:
    """Read PNG/JPEG dimensions without decoding the entire bitmap into RAM."""
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n") and len(image_bytes) >= 24:
        w, h = struct.unpack(">II", image_bytes[16:24])
        return int(w), int(h)
    if image_bytes.startswith(b"\xff\xd8"):
        idx = 2
        n = len(image_bytes)
        while idx + 9 < n:
            if image_bytes[idx] != 0xFF:
                idx += 1
                continue
            marker = image_bytes[idx + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", image_bytes[idx + 5 : idx + 9])
                return int(w), int(h)
            if idx + 4 > n:
                break
            seg_len = struct.unpack(">H", image_bytes[idx + 2 : idx + 4])[0]
            if seg_len < 2:
                break
            idx += 2 + seg_len
    return None, None


def validate_image_limits(image_bytes: bytes, config: RelayConfig) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    w, h = inspect_image_dimensions(image_bytes)
    meta = {"width": w, "height": h, "pixels": (w * h) if (w and h) else None}
    if w and h:
        if w > config.max_image_dimension or h > config.max_image_dimension:
            return False, f"Image dimensions {w}x{h} exceed limit {config.max_image_dimension}px.", meta
        if w * h > config.max_decoded_pixels:
            return False, f"Image pixels ({w * h:,}) exceed limit ({config.max_decoded_pixels:,}).", meta
    return True, None, meta


def flag_ocr_uncertainties(text: str) -> List[Dict[str, str]]:
    """Detect likely OCR character confusions (e.g., 0/O, 1/I) without guessing financial amounts."""
    flags: List[Dict[str, str]] = []
    for pat, kind in _SUSPICIOUS_OCR_PATTERNS:
        for m in re.finditer(pat, text or ""):
            val = m.group(0)
            if kind in {"check_date_digits", "check_trainee_id_digits"} and not any(ch in val for ch in "OIl"):
                continue
            flags.append({"kind": kind, "token": val, "note": "Verify visually against original scan before accepting."})
    return flags


def merge_overlapping_tiles(tile_texts: List[str], overlap_window: int = 4) -> str:
    """Merge OCR outputs from overlapping vertical page tiles without dropping boundary lines."""
    if not tile_texts:
        return ""
    merged: List[str] = [ln for ln in tile_texts[0].splitlines()]
    for nxt in tile_texts[1:]:
        nxt_lines = [ln for ln in nxt.splitlines()]
        if not nxt_lines:
            continue
        tail = [ln.strip().casefold() for ln in merged[-overlap_window:]]
        skip = 0
        for k in range(min(overlap_window, len(nxt_lines)), 0, -1):
            head = [ln.strip().casefold() for ln in nxt_lines[:k]]
            if head == tail[-k:] and any(head):
                skip = k
                break
        merged.extend(nxt_lines[skip:])
    return "\n".join(merged)


def compute_cer_wer(reference: str, hypothesis: str) -> Dict[str, float]:
    """Compute exact Character Error Rate (CER) and Word Error Rate (WER) for OCR evaluation."""
    from relay.tools.identity_resolver import levenshtein_distance

    ref_c = " ".join((reference or "").split())
    hyp_c = " ".join((hypothesis or "").split())
    cer = levenshtein_distance(ref_c, hyp_c) / max(1, len(ref_c))

    ref_w = ref_c.split()
    hyp_w = hyp_c.split()
    # Token-level Levenshtein
    m, n = len(ref_w), len(hyp_w)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i]
        for j in range(1, n + 1):
            sub = prev[j - 1] + (0 if ref_w[i - 1] == hyp_w[j - 1] else 1)
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, sub))
        prev = cur
    wer = prev[-1] / max(1, m)
    return {"cer": round(cer, 4), "wer": round(wer, 4), "ref_chars": len(ref_c), "ref_words": m}


def render_pdf_page_to_png(pdf_bytes: bytes, page_index: int, dpi: int = 200) -> Optional[bytes]:
    """Render a single PDF page sequentially using PyMuPDF and release pixmap immediately."""
    try:
        import pymupdf  # type: ignore

        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        try:
            page = doc.load_page(page_index)
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            png_bytes = pix.tobytes("png")
            del pix
            return png_bytes
        finally:
            doc.close()
    except Exception:
        return None


def _run_local_tesseract(image_bytes: bytes, timeout_seconds: int = 45) -> Tuple[Optional[str], Optional[str]]:
    binary = shutil.which("tesseract")
    if not binary:
        return None, "Local tesseract binary not installed."
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tf.write(image_bytes)
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [binary, str(tmp_path), "stdout", "--psm", "6"],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip(), None
        return None, proc.stderr.strip()[:200] or "Tesseract returned non-zero status."
    except Exception as exc:
        return None, str(exc)
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _downscale_image_bytes(image_bytes: bytes, max_dim: int = 1280) -> Optional[bytes]:
    """Best-effort image resize for bounded OCR OOM recovery when Pillow or PyMuPDF is available."""
    try:
        from PIL import Image  # type: ignore
        import io

        with Image.open(io.BytesIO(image_bytes)) as im:
            im.thumbnail((max_dim, max_dim))
            out = io.BytesIO()
            im.save(out, format="PNG", optimize=True)
            return out.getvalue()
    except Exception:
        pass
    try:
        import pymupdf  # type: ignore

        pix = pymupdf.Pixmap(image_bytes)
        try:
            scale = min(1.0, max_dim / max(1, pix.width, pix.height))
            if scale >= 0.95:
                return None
            nw = max(64, int(pix.width * scale))
            nh = max(64, int(pix.height * scale))
            doc = pymupdf.open()
            try:
                page = doc.new_page(width=nw, height=nh)
                page.insert_image(page.rect, stream=image_bytes)
                small_pix = page.get_pixmap(alpha=False)
                data = small_pix.tobytes("png")
                del small_pix
                return data
            finally:
                doc.close()
        finally:
            del pix
    except Exception:
        return None


def ocr_single_image(
    image_bytes: bytes,
    *,
    page_number: int,
    config: RelayConfig,
    model_manager: Any = None,
    mode: str = "text",  # "text" | "table"
    source_ref: str = "",
) -> ExtractedPage:
    """Run local GLM-OCR via ModelManager on one image, falling back to local Tesseract if configured."""
    ok, err, dim_meta = validate_image_limits(image_bytes, config)
    if not ok:
        return ExtractedPage(
            page_number=page_number,
            extraction_method="failed",
            extracted_text="",
            needs_ocr=True,
            quality_indicators=dim_meta,
            warnings=[err or "Image exceeded safety limits."],
            review_status="FAILED",
            source_ref=source_ref or f"image:page:{page_number}",
        )

    prompt = (
        "Table Recognition: transcribe all table rows and columns accurately using pipe '|' separators. Preserve exact digits and mark unclear characters with [?]. Handle rotated text if present."
        if mode == "table"
        else "Text Recognition: transcribe all visible text faithfully in reading order (even if rotated or skewed). Preserve exact numbers, names, dates, and currency amounts. Do not guess unclear characters; mark them [?]."
    )

    t0 = time.monotonic()
    glm_text: Optional[str] = None
    glm_err: Optional[str] = None
    glm_err_cat: Optional[str] = None
    model_used: Optional[str] = None
    ocr_ctx_used: Optional[int] = None
    oom_recovered = False

    if model_manager is not None:
        b64 = base64.b64encode(image_bytes).decode("ascii")

        def _smaller_b64() -> Optional[str]:
            resized = _downscale_image_bytes(image_bytes, max_dim=1200)
            if not resized:
                return None
            return base64.b64encode(resized).decode("ascii")

        try:
            res = model_manager.generate_ocr(image_b64=b64, prompt=prompt, retry_image_b64_fn=_smaller_b64)
        except TypeError:
            res = model_manager.generate_ocr(image_b64=b64, prompt=prompt)
        del b64
        if res.get("ok") and res.get("text"):
            glm_text = str(res["text"]).strip()
            model_used = str(res.get("model_id") or config.ocr_model)
            ocr_ctx_used = res.get("context_length")
            oom_recovered = bool(res.get("oom_recovered"))
        else:
            glm_err_cat = str(res.get("error_category") or "OCR_MODEL_UNAVAILABLE")
            glm_err = str(res.get("error_message") or "GLM-OCR unavailable.")
    else:
        glm_err = "Local Ollama model manager not connected."

    if glm_text:
        flags = flag_ocr_uncertainties(glm_text)
        ms = int((time.monotonic() - t0) * 1000)
        warnings = [f"{f['kind']}: {f['token']}" for f in flags]
        if oom_recovered:
            warnings.append("Recovered from OCR OOM via reduced context/image resolution; verify digits carefully.")
        return ExtractedPage(
            page_number=page_number,
            extraction_method="glm_ocr",
            extracted_text=glm_text,
            needs_ocr=False,
            quality_indicators={
                **dim_meta,
                "char_count": len(glm_text),
                "uncertainty_flags": flags,
                "ocr_mode": mode,
                "ocr_context_length": ocr_ctx_used,
                "oom_recovered": oom_recovered,
            },
            model_id=model_used,
            ocr_duration_ms=ms,
            warnings=warnings,
            review_status="NEEDS_REVIEW" if (flags or "[?]" in glm_text or oom_recovered) else "OK",
            source_ref=source_ref or f"ocr:page:{page_number}",
        )

    # Optional local Tesseract fallback
    if config.enable_tesseract_fallback:
        tess_text, tess_err = _run_local_tesseract(image_bytes, timeout_seconds=min(45, config.ocr_timeout_seconds))
        if tess_text:
            flags = flag_ocr_uncertainties(tess_text)
            ms = int((time.monotonic() - t0) * 1000)
            warnings = [f"GLM-OCR failed ({glm_err}); used local Tesseract fallback."] + [f"{f['kind']}: {f['token']}" for f in flags]
            return ExtractedPage(
                page_number=page_number,
                extraction_method="tesseract_ocr",
                extracted_text=tess_text,
                needs_ocr=False,
                quality_indicators={**dim_meta, "char_count": len(tess_text), "uncertainty_flags": flags},
                model_id="tesseract-local",
                ocr_duration_ms=ms,
                warnings=warnings,
                review_status="NEEDS_REVIEW",
                source_ref=source_ref or f"ocr:page:{page_number}",
            )
        err_msg = f"GLM-OCR unavailable ({glm_err}); Tesseract fallback unavailable ({tess_err}). Page queued for human transcription/review."
    else:
        err_msg = f"GLM-OCR unavailable ({glm_err}); Tesseract fallback disabled. Page queued for human review."

    return ExtractedPage(
        page_number=page_number,
        extraction_method="ocr_pending_review",
        extracted_text="",
        needs_ocr=True,
        quality_indicators={**dim_meta, "glm_error": glm_err},
        model_id=config.ocr_model,
        ocr_duration_ms=int((time.monotonic() - t0) * 1000),
        warnings=[err_msg],
        review_status="NEEDS_REVIEW",
        source_ref=source_ref or f"ocr:page:{page_number}",
    )


def enrich_pdf_pages_with_selective_ocr(
    pdf_bytes: bytes,
    pages: List[ExtractedPage],
    *,
    config: RelayConfig,
    model_manager: Any = None,
) -> List[ExtractedPage]:
    """Run sequential one-page-at-a-time OCR ONLY on PDF pages flagged `needs_ocr=True`."""
    output: List[ExtractedPage] = []
    for p in pages:
        if not p.needs_ocr:
            output.append(p)
            continue
        png_bytes = render_pdf_page_to_png(pdf_bytes, p.page_number - 1, dpi=config.ocr_initial_dpi)
        if not png_bytes:
            p.warnings.append(
                "Selective OCR required, but page rasterization unavailable (install PyMuPDF) or local OCR offline; flagged for human review."
            )
            p.review_status = "NEEDS_REVIEW"
            output.append(p)
            continue
        ocr_res = ocr_single_image(
            png_bytes,
            page_number=p.page_number,
            config=config,
            model_manager=model_manager,
            source_ref=p.source_ref,
        )
        del png_bytes  # Immediately release image buffer before next page!
        if ocr_res.extracted_text:
            # Merge native text with OCR if page was mixed-content
            if p.extracted_text:
                combined = p.extracted_text + "\n\n[OCR Region]\n" + ocr_res.extracted_text
                ocr_res.extracted_text = combined
                ocr_res.extraction_method = f"hybrid_{ocr_res.extraction_method}"
            output.append(ocr_res)
        else:
            p.warnings.extend(ocr_res.warnings)
            p.review_status = "NEEDS_REVIEW"
            output.append(p)
    return output
