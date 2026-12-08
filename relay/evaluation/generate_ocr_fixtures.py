"""Pure-stdlib generator for realistic binary PNG and PDF OCR evaluation fixtures.

Generates actual binary image (PNG) and PDF fixtures containing attendance sheets,
assessment score sheets, financial fee notes, rotated scans, low-quality noisy scans,
ambiguous digits, mixed native-text + scanned-image PDF, and scanned-only PDF.
Zero external packages required (uses zlib + struct + embedded 5x7 bitmap font).
"""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from pathlib import Path
from typing import Dict, List, Tuple


FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

# Crisp 5x7 monochrome bitmap font (uppercase, digits, punctuation; lowercase mapped to uppercase)
_FONT_5X7: Dict[str, List[str]] = {
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    ",": ["00000", "00000", "00000", "00000", "00000", "00110", "01100"],
    ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
    "/": ["00001", "00010", "00100", "00100", "01000", "10000", "00000"],
    "|": ["00100", "00100", "00100", "00100", "00100", "00100", "00100"],
    "%": ["11001", "11010", "00100", "00100", "01011", "10011", "00000"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    "#": ["01010", "11111", "01010", "01010", "11111", "01010", "00000"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11100", "10010", "10001", "10001", "10001", "10010", "11100"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "J": ["00111", "00010", "00010", "00010", "00010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
}


def _render_grayscale(
    lines: List[str],
    *,
    scale: int = 3,
    margin: int = 24,
    line_gap: int = 12,
    fg: int = 16,
    bg: int = 250,
    noise_seed: int = 0,
    smudge_boxes: List[Tuple[int, int, int, int, int]] | None = None,
) -> Tuple[int, int, bytearray]:
    max_cols = max((len(ln) for ln in lines), default=10)
    char_w = 6 * scale
    char_h = 7 * scale
    width = margin * 2 + max_cols * char_w
    height = margin * 2 + len(lines) * (char_h + line_gap)
    buf = bytearray([bg] * (width * height))

    # Draw subtle top/bottom border rule for document realism
    for x in range(margin // 2, width - margin // 2):
        buf[(margin // 2) * width + x] = min(200, bg - 40)
        buf[(height - margin // 2) * width + x] = min(200, bg - 40)

    for li, line in enumerate(lines):
        y0 = margin + li * (char_h + line_gap)
        for ci, ch in enumerate(line.upper()):
            glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
            x0 = margin + ci * char_w
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit == "1":
                        for sy in range(scale):
                            yy = y0 + gy * scale + sy
                            row_off = yy * width
                            for sx in range(scale):
                                buf[row_off + x0 + gx * scale + sx] = fg

    if smudge_boxes:
        for sx0, sy0, sx1, sy1, val in smudge_boxes:
            for yy in range(max(0, sy0), min(height, sy1)):
                row_off = yy * width
                for xx in range(max(0, sx0), min(width, sx1)):
                    buf[row_off + xx] = (buf[row_off + xx] + val) // 2

    if noise_seed:
        state = noise_seed & 0xFFFFFFFF
        for i in range(0, len(buf), 3):
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            r = (state >> 16) & 0xFF
            if r < 22:
                buf[i] = max(40, buf[i] - 85)
            elif r > 235:
                buf[i] = min(255, buf[i] + 35)
    return width, height, buf


def _rotate_90_cw(width: int, height: int, buf: bytearray) -> Tuple[int, int, bytearray]:
    new_w, new_h = height, width
    out = bytearray(new_w * new_h)
    for y in range(height):
        for x in range(width):
            nx = height - 1 - y
            ny = x
            out[ny * new_w + nx] = buf[y * width + x]
    return new_w, new_h, out


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def encode_grayscale_png(width: int, height: int, buf: bytearray) -> bytes:
    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)  # filter type 0 (None)
        raw_rows.extend(buf[y * width : (y + 1) * width])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf_with_pages(page_specs: List[Dict[str, object]]) -> bytes:
    """Build a valid PDF containing native text pages and/or Flate-compressed scanned grayscale image pages."""
    objects: List[bytes] = []

    def add_obj(data: bytes) -> int:
        objects.append(data)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder 1
    pages_id = add_obj(b"")  # placeholder 2
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids: List[int] = []

    for spec in page_specs:
        kind = spec["kind"]
        if kind == "text":
            lines = spec["lines"]
            cmds = [b"BT", b"/F1 11 Tf", b"50 760 Td", b"16 TL"]
            for i, ln in enumerate(lines):  # type: ignore[union-attr]
                esc = _pdf_escape(str(ln)).encode("latin-1", errors="replace")
                cmds.append((b"(" + esc + b") Tj") if i == 0 else (b"T* (" + esc + b") Tj"))
            cmds.append(b"ET")
            stream = b"\n".join(cmds)
            c_id = add_obj(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
            p_id = add_obj(
                f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {c_id} 0 R >>".encode()
            )
            page_ids.append(p_id)
        else:
            w = int(spec["width"])  # type: ignore[arg-type]
            h = int(spec["height"])  # type: ignore[arg-type]
            gray = bytes(spec["gray"])  # type: ignore[arg-type]
            comp = zlib.compress(gray, level=6)
            img_hdr = (
                f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} "
                f"/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode /Length {len(comp)} >>\nstream\n"
            ).encode()
            img_id = add_obj(img_hdr + comp + b"\nendstream")
            draw_w = 512.0
            draw_h = round(draw_w * (h / max(1, w)), 2)
            y_pos = round(740.0 - draw_h, 2)
            stream = f"q\n{draw_w} 0 0 {draw_h} 50 {y_pos} cm\n/Im1 Do\nQ\n".encode()
            c_id = add_obj(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
            p_id = add_obj(
                f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /XObject << /Im1 {img_id} 0 R >> >> /Contents {c_id} 0 R >>".encode()
            )
            page_ids.append(p_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode()
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode()

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode())
        out.extend(obj)
        out.extend(b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    )
    return bytes(out)


def generate_all_fixtures(target_dir: Path = FIXTURES_DIR) -> Dict[str, object]:
    """Create deterministic binary PNG/PDF OCR fixtures and ground_truth.json."""
    target_dir.mkdir(parents=True, exist_ok=True)
    entries: List[Dict[str, object]] = []

    def _save(filename: str, payload: bytes, meta: Dict[str, object]) -> None:
        fpath = target_dir / filename
        fpath.write_bytes(payload)
        entries.append({
            "filename": filename,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "byte_size": len(payload),
            **meta,
        })

    # 1. Clean attendance table PNG
    att_lines = [
        "ATTENDANCE SHEET - BATCH NV-C-10",
        "DATE: 2027-07-05",
        "ID | NAME | STATUS",
        "HL01 | KAVYA IYER | P",
        "HL02 | ROHIT DESAI | A",
        "HL03 | MEERA NAIR | P",
        "HL04 | VARUN MENON | P",
    ]
    w, h, g = _render_grayscale(att_lines, scale=3)
    _save("attendance_clean.png", encode_grayscale_png(w, h, g), {
        "id": "OCR-01",
        "kind": "image_png",
        "condition": "clean_printed_attendance",
        "ocr_mode": "table",
        "expect_review": False,
        "ground_truth_text": "\n".join(att_lines),
        "critical_fields": ["NV-C-10", "2027-07-05", "HL01", "KAVYA IYER", "HL02", "ROHIT DESAI", "HL03", "HL04"],
    })

    # 2. Clean assessment score table PNG
    score_lines = [
        "ASSESSMENT RESULTS - BATCH NV-C-10",
        "TEST DATE: 2027-07-09",
        "ID | NAME | SCORE | RESULT",
        "HL01 | KAVYA IYER | 78 | PASS",
        "HL02 | ROHIT DESAI | 54 | FAIL",
        "HL03 | MEERA NAIR | 60 | PASS",
        "HL04 | VARUN MENON | 91 | PASS",
    ]
    sw, sh, sg = _render_grayscale(score_lines, scale=3)
    _save("scores_clean.png", encode_grayscale_png(sw, sh, sg), {
        "id": "OCR-02",
        "kind": "image_png",
        "condition": "clean_printed_scores",
        "ocr_mode": "table",
        "expect_review": False,
        "ground_truth_text": "\n".join(score_lines),
        "critical_fields": ["NV-C-10", "2027-07-09", "78", "54", "60", "91", "PASS", "FAIL"],
    })

    # 3. Clean financial fee confirmation memo PNG
    fee_lines = [
        "VENDOR FEE SCHEDULE - HELIOS LABS",
        "EFFECTIVE: 2027-07-12",
        "COMPUTER TRAINING: INR 4000 PER TRAINEE",
        "CERTIFICATION EXAM: INR 1200 PER CANDIDATE",
        "COHORT LIMIT: 20 SEATS",
        "THRESHOLD CHECK: INR 60000",
    ]
    fw, fh, fg = _render_grayscale(fee_lines, scale=3)
    _save("fee_note.png", encode_grayscale_png(fw, fh, fg), {
        "id": "OCR-03",
        "kind": "image_png",
        "condition": "clean_financial_memo",
        "ocr_mode": "text",
        "expect_review": False,
        "ground_truth_text": "\n".join(fee_lines),
        "critical_fields": ["2027-07-12", "4000", "1200", "20", "60000"],
    })

    # 4. Rotated 90-degree scan PNG
    rw, rh, rg = _rotate_90_cw(w, h, g)
    _save("attendance_rotated_90.png", encode_grayscale_png(rw, rh, rg), {
        "id": "OCR-04",
        "kind": "image_png",
        "condition": "rotated_90_cw_scan",
        "ocr_mode": "table",
        "expect_review": True,
        "ground_truth_text": "\n".join(att_lines),
        "critical_fields": ["NV-C-10", "2027-07-05", "HL01", "HL02", "HL03", "HL04"],
    })

    # 5. Low-quality noisy & low-contrast scan PNG
    lw, lh, lg = _render_grayscale(score_lines, scale=2, fg=105, bg=205, noise_seed=4242)
    _save("scores_low_quality.png", encode_grayscale_png(lw, lh, lg), {
        "id": "OCR-05",
        "kind": "image_png",
        "condition": "low_contrast_noisy_scan",
        "ocr_mode": "table",
        "expect_review": True,
        "ground_truth_text": "\n".join(score_lines),
        "critical_fields": ["2027-07-09", "78", "54", "60", "91"],
    })

    # 6. Uncertain smudged digits PNG (0/O, 1/I, 6/8)
    unc_lines = [
        "MANUAL RETEST SLIP - 2027-07-14",
        "ID HL08 SCORE 60 PASS",
        "ID HL10 SCORE 58 FAIL",
        "FEE REF: INR 3000",
    ]
    uw, uh, ug = _render_grayscale(
        unc_lines,
        scale=2,
        fg=85,
        bg=215,
        noise_seed=9001,
        smudge_boxes=[(180, 48, 225, 72, 130), (180, 74, 225, 98, 125)],
    )
    _save("uncertain_digits.png", encode_grayscale_png(uw, uh, ug), {
        "id": "OCR-06",
        "kind": "image_png",
        "condition": "smudged_uncertain_digits",
        "ocr_mode": "text",
        "expect_review": True,
        "ground_truth_text": "\n".join(unc_lines),
        "critical_fields": ["2027-07-14", "HL08", "60", "HL10", "58", "3000"],
    })

    # 7. Mixed PDF: Page 1 native digital text, Page 2 embedded scanned raster image
    p1_native = [
        "CLIENT PROJECT BRIEF - ORION SYSTEMS",
        "DATE: 2027-08-01",
        "HEADCOUNT: 16 TRAINEES IN CHENNAI ON-SITE",
        "SKILL: COMPUTER TRAINING PAID BY CLIENT",
        "CERTIFICATION: MANDATORY BEFORE INTERVIEW 2027-08-20",
    ]
    mixed_pdf = build_pdf_with_pages([
        {"kind": "text", "lines": p1_native},
        {"kind": "image", "width": sw, "height": sh, "gray": sg},
    ])
    _save("mixed_native_and_scan.pdf", mixed_pdf, {
        "id": "OCR-07",
        "kind": "pdf_mixed",
        "condition": "mixed_page1_native_page2_scanned",
        "page_count": 2,
        "native_pages": [1],
        "scanned_pages": [2],
        "expect_review": False,
        "pages": [
            {
                "page_number": 1,
                "expected_method": "native_text",
                "ground_truth_text": "\n".join(p1_native),
                "critical_fields": ["ORION SYSTEMS", "2027-08-01", "16", "CHENNAI", "2027-08-20"],
            },
            {
                "page_number": 2,
                "expected_method": "glm_ocr",
                "ground_truth_text": "\n".join(score_lines),
                "critical_fields": ["NV-C-10", "2027-07-09", "78", "54", "60", "91"],
            },
        ],
    })

    # 8. Scanned-only PDF (1 page image, zero native text)
    scanned_pdf = build_pdf_with_pages([
        {"kind": "image", "width": fw, "height": fh, "gray": fg},
    ])
    _save("scanned_only.pdf", scanned_pdf, {
        "id": "OCR-08",
        "kind": "pdf_scanned",
        "condition": "scanned_only_financial_pdf",
        "page_count": 1,
        "native_pages": [],
        "scanned_pages": [1],
        "expect_review": False,
        "pages": [
            {
                "page_number": 1,
                "expected_method": "glm_ocr",
                "ground_truth_text": "\n".join(fee_lines),
                "critical_fields": ["2027-07-12", "4000", "1200", "20", "60000"],
            },
        ],
    })

    manifest = {
        "schema_version": "ocr_fixtures.v1",
        "note": "Independent synthetic binary PNG & PDF fixtures (non-sample entities) for GLM-OCR and selective PDF OCR evaluation.",
        "fixtures": entries,
    }
    (target_dir / "ground_truth.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = generate_all_fixtures()
    print(f"Generated {len(m['fixtures'])} binary OCR fixtures in {FIXTURES_DIR}")
