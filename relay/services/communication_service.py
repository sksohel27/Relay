"""Safe communication draft lifecycle, editing, content-hash approval, EML/TXT export, and local simulated outbox.

Enforces:
- NO external email is ever dispatched without explicit human approval on the exact content hash.
- Editing a previously approved draft automatically resets approval_status to NEEDS_REAPPROVAL.
- Fictional .example.com addresses are ALWAYS routed to local SIMULATED_OUTBOX (never live SMTP).
- Duplicate dispatch of an already-dispatched draft is blocked cleanly.
"""

from __future__ import annotations

import json
from email.message import EmailMessage
from typing import Any, Dict, List, Optional, Tuple

from relay.approvals import compute_content_hash, record_approval
from relay.database import Database, rows_to_dicts, utc_now_iso


def _draft_hash(subject: str, body: str, recipient_contact: str) -> str:
    return compute_content_hash({"subject": subject.strip(), "body": body.strip(), "recipient_contact": (recipient_contact or "").strip().lower()})


def create_draft(
    db: Database,
    *,
    project_id: int,
    purpose: str,
    recipient_role: str,
    recipient_ref: str,
    recipient_name: str,
    recipient_contact: str,
    subject: str,
    body: str,
    supporting_fact_ids: List[str],
    idempotency_key: str,
    inference_mode: str = "deterministic_template",
    related_alert_id: Optional[int] = None,
    related_event_id: Optional[int] = None,
) -> Tuple[bool, int]:
    chash = _draft_hash(subject, body, recipient_contact)
    now = utc_now_iso()
    with db.write() as conn:
        existing = conn.execute(
            "SELECT id FROM message_drafts WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if existing:
            return False, int(existing["id"])
        cur = conn.execute(
            """
            INSERT INTO message_drafts (
                project_id, purpose, recipient_role, recipient_ref, recipient_name, recipient_contact,
                subject, body, supporting_fact_ids_json, related_alert_id, related_event_id,
                content_hash, approval_status, dispatch_status, inference_mode, idempotency_key,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'DRAFTED', 'NOT_SENT', ?, ?, ?, ?)
            """,
            (
                project_id, purpose, recipient_role, recipient_ref, recipient_name, recipient_contact,
                subject.strip(), body.strip(), json.dumps(supporting_fact_ids), related_alert_id, related_event_id,
                chash, inference_mode, idempotency_key, now, now,
            ),
        )
        return True, int(cur.lastrowid)


def update_draft_content(db: Database, draft_id: int, subject: str, body: str) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    with db.read() as conn:
        row = conn.execute("SELECT * FROM message_drafts WHERE id = ?", (draft_id,)).fetchone()
    if not row:
        return False, f"Draft {draft_id} not found.", None
    cur = dict(row)
    if cur["dispatch_status"] in {"SIMULATED_OUTBOX", "SENT"}:
        return False, "Cannot edit a message that has already been dispatched.", None
    new_hash = _draft_hash(subject, body, cur.get("recipient_contact") or "")
    changed = new_hash != cur["content_hash"]
    new_status = "NEEDS_REAPPROVAL" if (changed and cur["approval_status"] == "APPROVED") else cur["approval_status"]
    with db.write() as conn:
        conn.execute(
            "UPDATE message_drafts SET subject = ?, body = ?, content_hash = ?, approval_status = ?, updated_at = ? WHERE id = ?",
            (subject.strip(), body.strip(), new_hash, new_status, utc_now_iso(), draft_id),
        )
        updated = dict(conn.execute("SELECT * FROM message_drafts WHERE id = ?", (draft_id,)).fetchone())
    updated["supporting_fact_ids"] = json.loads(updated.pop("supporting_fact_ids_json") or "[]")
    msg = "Draft updated; re-approval required because approved content changed." if new_status == "NEEDS_REAPPROVAL" else "Draft updated."
    return True, msg, updated


def decide_draft(
    db: Database,
    *,
    draft_id: int,
    decision: str,
    reviewer_name: str,
    reviewer_role: str,
    expected_content_hash: str = "",
    comments: str = "",
    require_content_hash: bool = False,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    with db.read() as conn:
        row = conn.execute("SELECT * FROM message_drafts WHERE id = ?", (draft_id,)).fetchone()
    if not row:
        return False, f"Draft {draft_id} not found.", None
    cur = dict(row)
    ok, app_id, msg = record_approval(
        db,
        project_id=int(cur["project_id"]),
        target_type="OUTGOING_MESSAGE",
        target_id=str(draft_id),
        target_version="1",
        expected_content_hash=expected_content_hash if require_content_hash else (expected_content_hash or cur["content_hash"]),
        actual_content_hash=cur["content_hash"],
        reviewer_name=reviewer_name,
        reviewer_role=reviewer_role,
        decision=decision,
        comments=comments,
        evidence={"purpose": cur["purpose"], "recipient": cur.get("recipient_contact")},
        require_content_hash=require_content_hash,
    )
    if not ok:
        return False, msg, None
    new_status = "APPROVED" if decision.upper() == "APPROVED" else "REJECTED"
    with db.write() as conn:
        conn.execute(
            "UPDATE message_drafts SET approval_status = ?, updated_at = ? WHERE id = ?",
            (new_status, utc_now_iso(), draft_id),
        )
        updated = dict(conn.execute("SELECT * FROM message_drafts WHERE id = ?", (draft_id,)).fetchone())
    updated["supporting_fact_ids"] = json.loads(updated.pop("supporting_fact_ids_json") or "[]")
    updated["approval_id"] = app_id
    return True, msg, updated


def dispatch_approved_draft(db: Database, draft_id: int, auto_send_enabled: bool = False) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Safely dispatch ONLY an approved draft whose content hash matches its approval.

    Blocks unapproved drafts, blocks duplicate dispatch, and routes fictional sample addresses
    or default draft-only configs to SIMULATED_OUTBOX.
    """
    with db.read() as conn:
        row = conn.execute("SELECT * FROM message_drafts WHERE id = ?", (draft_id,)).fetchone()
    if not row:
        return False, f"Draft {draft_id} not found.", None
    cur = dict(row)
    if cur["dispatch_status"] in {"SIMULATED_OUTBOX", "SENT", "QUEUED"}:
        return False, f"Duplicate dispatch blocked: draft #{draft_id} already has dispatch_status='{cur['dispatch_status']}'.", cur
    if cur["approval_status"] != "APPROVED":
        return False, f"Unauthorized dispatch blocked (CM-01): draft #{draft_id} status is '{cur['approval_status']}', not APPROVED.", None

    # Double-check authoritative approval table matches exact content hash
    with db.read() as conn:
        app = conn.execute(
            "SELECT id FROM approvals WHERE project_id = ? AND target_type = 'OUTGOING_MESSAGE' AND target_id = ? AND content_hash = ? AND decision = 'APPROVED' ORDER BY id DESC LIMIT 1",
            (cur["project_id"], str(draft_id), cur["content_hash"]),
        ).fetchone()
    if not app:
        return False, "Dispatch blocked: no matching approval record for current draft content hash (stale approval).", None

    contact = (cur.get("recipient_contact") or "").strip().lower()
    is_fictional = contact.endswith(".example.com") or "@example." in contact or not contact

    # Local draft-only / safe simulated outbox is the default; never send to .example.com!
    new_dispatch = "SIMULATED_OUTBOX"
    note = (
        "Placed in local simulated outbox (fictional sample address blocked from live SMTP)."
        if is_fictional
        else (
            "Placed in local simulated outbox (AUTO_SEND_ENABLED=false; export .eml to send manually)."
            if not auto_send_enabled
            else "Placed in local simulated outbox (no external SMTP connector configured)."
        )
    )
    with db.write() as conn:
        conn.execute(
            "UPDATE message_drafts SET dispatch_status = ?, updated_at = ? WHERE id = ?",
            (new_dispatch, utc_now_iso(), draft_id),
        )
        updated = dict(conn.execute("SELECT * FROM message_drafts WHERE id = ?", (draft_id,)).fetchone())
    updated["supporting_fact_ids"] = json.loads(updated.pop("supporting_fact_ids_json") or "[]")
    return True, note, updated


def export_draft_eml(draft: Dict[str, Any]) -> str:
    msg = EmailMessage()
    msg["From"] = "ops-coordinator@abccorp.example.com"
    msg["To"] = draft.get("recipient_contact") or "unverified@abccorp.example.com"
    msg["Subject"] = draft.get("subject") or ""
    msg["X-Relay-Approval-Status"] = draft.get("approval_status") or "DRAFTED"
    msg["X-Relay-Content-Hash"] = draft.get("content_hash") or ""
    msg["X-Relay-Inference-Mode"] = draft.get("inference_mode") or ""
    msg.set_content(draft.get("body") or "")
    return msg.as_string()


def list_drafts(db: Database, project_id: int) -> List[Dict[str, Any]]:
    with db.read() as conn:
        rows = conn.execute(
            "SELECT * FROM message_drafts WHERE project_id = ? ORDER BY id DESC",
            (project_id,),
        ).fetchall()
    out = []
    for d in rows_to_dicts(rows):
        d["supporting_fact_ids"] = json.loads(d.pop("supporting_fact_ids_json") or "[]")
        out.append(d)
    return out
