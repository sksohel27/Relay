"""Centralized, auditable, content-hash-bound Human Approval Service.

Enforces:
- Exact content-hash approval (if content changes after review, approval is rejected as stale!).
- Role enforcement (COORDINATOR vs ACCOUNT_LEAD; local single-user role simulation is documented).
- Immutable audit log of every approval, rejection, or change request.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Tuple

from relay.database import Database, rows_to_dicts, utc_now_iso


VALID_ROLES = {"COORDINATOR", "ACCOUNT_LEAD", "ADMIN"}
VALID_DECISIONS = {"APPROVED", "REJECTED", "CHANGES_REQUESTED"}

ROLE_AUTHORITY = {
    # Handbook (how_we_run_projects.md): "Ops drafts the plan, the account lead checks the payer rules, then it goes live."
    "INITIAL_PLAN": {"ACCOUNT_LEAD", "ADMIN"},
    "REVISED_PLAN": {"ACCOUNT_LEAD", "ADMIN"},
    "FINANCIAL_COMMITMENT": {"ACCOUNT_LEAD", "ADMIN"},
    # Handbook: Coordinator approves outgoing messages and confirms every dropout.
    "OUTGOING_MESSAGE": {"COORDINATOR", "ACCOUNT_LEAD", "ADMIN"},
    "ENROLMENT_CONFIRMATION": {"COORDINATOR", "ACCOUNT_LEAD", "ADMIN"},
    "DROPOUT_CONFIRMATION": {"COORDINATOR", "ACCOUNT_LEAD", "ADMIN"},
    "CONFLICT_RESOLUTION": {"COORDINATOR", "ACCOUNT_LEAD", "ADMIN"},
    "STATE_CORRECTION": {"COORDINATOR", "ACCOUNT_LEAD", "ADMIN"},
    "FINANCIAL_ADJUSTMENT": {"ACCOUNT_LEAD", "ADMIN"},
}


def compute_content_hash(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def record_approval(
    db: Database,
    *,
    project_id: int,
    target_type: str,
    target_id: str,
    target_version: str,
    expected_content_hash: str,
    actual_content_hash: str,
    reviewer_name: str,
    reviewer_role: str,
    decision: str,
    comments: str = "",
    evidence: Optional[Dict[str, Any]] = None,
    require_account_lead: bool = False,
    require_content_hash: bool = False,
    conn: Any = None,
) -> Tuple[bool, Optional[int], str]:
    role = (reviewer_role or "").strip().upper()
    dec = (decision or "").strip().upper()
    name = (reviewer_name or "").strip()

    if not name:
        return False, None, "Reviewer name is required for audit trail."
    if role not in VALID_ROLES:
        return False, None, f"Invalid reviewer role '{role}'. Allowed: {sorted(VALID_ROLES)}."
    if dec not in VALID_DECISIONS:
        return False, None, f"Invalid decision '{dec}'. Allowed: {sorted(VALID_DECISIONS)}."

    allowed_roles = ROLE_AUTHORITY.get(target_type, {"COORDINATOR", "ACCOUNT_LEAD", "ADMIN"})
    if require_account_lead:
        allowed_roles = {"ACCOUNT_LEAD", "ADMIN"}
    if dec == "APPROVED" and role not in allowed_roles:
        return False, None, (
            f"Role '{role}' is not authorized to approve '{target_type}'. "
            f"Required role: {', '.join(sorted(allowed_roles))}."
        )

    # Stale approval protection: hash MUST match current authoritative object content!
    if dec == "APPROVED" and require_content_hash and not (expected_content_hash or "").strip():
        return False, None, (
            f"Approval rejected: expected content_hash is required to prevent stale approvals for '{target_type}'."
        )
    if expected_content_hash and expected_content_hash != actual_content_hash:
        return False, None, (
            f"Stale approval rejected: content changed since preview "
            f"(expected hash {expected_content_hash[:12]}, current {actual_content_hash[:12]}). Refresh and re-approve."
        )

    params = (
        project_id, target_type, str(target_id), str(target_version), actual_content_hash,
        name, role, dec, comments.strip(), json.dumps(evidence or {}, default=str), utc_now_iso(),
    )
    sql = """
        INSERT INTO approvals (
            project_id, target_type, target_id, target_version, content_hash,
            reviewer_name, reviewer_role, decision, comments, evidence_json, decided_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    if conn is not None:
        cur = conn.execute(sql, params)
        return True, int(cur.lastrowid), f"{target_type} {dec.lower()} by {name} ({role})."

    with db.write() as own_conn:
        cur = own_conn.execute(sql, params)
        return True, int(cur.lastrowid), f"{target_type} {dec.lower()} by {name} ({role})."


def has_valid_approval(
    db: Database,
    *,
    project_id: int,
    target_type: str,
    target_id: str,
    current_content_hash: str,
    required_roles: Optional[set[str]] = None,
) -> Optional[Dict[str, Any]]:
    with db.read() as conn:
        rows = conn.execute(
            """
            SELECT * FROM approvals
            WHERE project_id = ? AND target_type = ? AND target_id = ? AND content_hash = ? AND decision = 'APPROVED'
            ORDER BY id DESC
            """,
            (project_id, target_type, str(target_id), current_content_hash),
        ).fetchall()
    for r in rows:
        if not required_roles or r["reviewer_role"] in required_roles:
            return dict(r)
    return None


def list_approvals(db: Database, project_id: int) -> List[Dict[str, Any]]:
    with db.read() as conn:
        rows = conn.execute(
            "SELECT * FROM approvals WHERE project_id = ? ORDER BY id DESC",
            (project_id,),
        ).fetchall()
    items = []
    for d in rows_to_dicts(rows):
        d["evidence"] = json.loads(d.pop("evidence_json") or "{}")
        items.append(d)
    return items
