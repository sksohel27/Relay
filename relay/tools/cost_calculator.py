"""Exact integer minor-unit (paise) financial calculation helpers — zero binary float arithmetic."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Dict, List


def inr_to_paise(amount: Any) -> int:
    if amount is None or str(amount).strip() == "":
        return 0
    cleaned = str(amount).strip().replace(",", "")
    for prefix in ("₹", "INR", "inr", "Rs.", "rs.", "Rs", "rs"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):].strip()
            break
    try:
        dec = Decimal(cleaned)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid INR currency amount: {amount!r}") from exc
    return int((dec * Decimal(100)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def paise_to_inr(paise: int) -> int:
    """Return exact whole INR when divisible by 100, else floor-safe Decimal string helper below."""
    return int(Decimal(int(paise)) // Decimal(100))


def format_inr(paise: int) -> str:
    sign = "-" if paise < 0 else ""
    abs_p = abs(int(paise))
    rupees, rem = divmod(abs_p, 100)
    if rem == 0:
        return f"{sign}₹{rupees:,}"
    return f"{sign}₹{rupees:,}.{rem:02d}"


def calculate_plan_forecast(
    allocations: List[Dict[str, Any]],
    tracks_by_skill: Dict[str, Dict[str, Any]],
    existing_abc_paise: int = 0,
    abc_threshold_paise: int = 6000000,
) -> Dict[str, Any]:
    """Compute deterministic payer-wise training and certification forecast in exact paise."""
    training_by_payer: Dict[str, int] = {"ABC": 0, "CLIENT": 0, "TRAINEE": 0, "PROVISIONAL": 0}
    cert_by_payer: Dict[str, int] = {"ABC": 0, "CLIENT": 0, "TRAINEE": 0, "PROVISIONAL": 0}
    track_breakdown: List[Dict[str, Any]] = []

    for a in allocations:
        if a.get("allocation_status") not in {"PROPOSED", "RESERVED", "ACTIVE"}:
            continue
        skill = str(a.get("skill", ""))
        track = tracks_by_skill.get(skill.lower(), {})
        payer_raw = str(track.get("payer", "UNKNOWN")).upper()
        payer = payer_raw if payer_raw in {"ABC", "CLIENT", "TRAINEE"} else "PROVISIONAL"
        seats = int(a.get("allocated_seats", 0))
        fee_p = int(a.get("fee_per_trainee_paise", 0))
        cert_req = bool(track.get("certification_required", False))
        cert_fee_p = int(a.get("certification_fee_paise") or 0) if cert_req else 0
        line_training = fee_p * seats
        line_cert = cert_fee_p * seats
        training_by_payer[payer] += line_training
        cert_by_payer[payer] += line_cert
        track_breakdown.append({
            "skill": skill,
            "vendor_code": a.get("vendor_code"),
            "vendor_name": a.get("vendor_name"),
            "batch_code": a.get("batch_code"),
            "payer": payer,
            "seats": seats,
            "fee_per_trainee_paise": fee_p,
            "training_total_paise": line_training,
            "certification_required": cert_req,
            "certification_fee_per_trainee_paise": cert_fee_p,
            "certification_total_paise": line_cert,
            "combined_total_paise": line_training + line_cert,
        })

    totals_by_payer = {
        p: {
            "training_paise": training_by_payer[p],
            "certification_paise": cert_by_payer[p],
            "total_paise": training_by_payer[p] + cert_by_payer[p],
            "training_inr": paise_to_inr(training_by_payer[p]),
            "certification_inr": paise_to_inr(cert_by_payer[p]),
            "total_inr": paise_to_inr(training_by_payer[p] + cert_by_payer[p]),
        }
        for p in ("ABC", "CLIENT", "TRAINEE", "PROVISIONAL")
    }
    abc_projected = max(training_by_payer["ABC"] + cert_by_payer["ABC"], existing_abc_paise)
    return {
        "currency": "INR",
        "by_payer": totals_by_payer,
        "grand_training_paise": sum(training_by_payer.values()),
        "grand_certification_paise": sum(cert_by_payer.values()),
        "grand_total_paise": sum(training_by_payer.values()) + sum(cert_by_payer.values()),
        "abc_threshold_paise": abc_threshold_paise,
        "abc_exceeds_threshold": (training_by_payer["ABC"] + cert_by_payer["ABC"]) > abc_threshold_paise,
        "abc_projected_paise": abc_projected,
        "tracks": track_breakdown,
    }
