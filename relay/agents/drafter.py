"""Agent 3: Communication Drafter.

Generates grounded communication drafts from verified backend facts only.
Resolves recipient contacts strictly from trusted database records.
Never sends messages. Clearly labels deterministic template fallbacks.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Dict, List, Optional, Tuple

from relay.agents.llm import invoke_and_validate, load_prompt_template
from relay.schemas import DRAFTER_JSON_SCHEMA, DraftOutput, validate_drafter_payload
from relay.services.model_manager import OllamaModelManager, estimate_tokens


AGENT_NAME = "CommunicationDrafterAgent"
AGENT_VERSION = "1.0.0"
PROMPT_VERSION = "drafter.v1.0.0"
SCHEMA_VERSION = "drafter.v1"


def _deterministic_template_draft(
    *,
    purpose: str,
    recipient_role: str,
    recipient_name: str,
    project_code: str,
    project_title: str,
    verified_facts: Dict[str, Any],
    unresolved_items: List[str],
    fact_ids: List[str],
) -> DraftOutput:
    greeting = f"Hi {recipient_name or recipient_role.title()},"
    footer = "\n\nRegards,\nCoordinator Operations — ABC Corp\n[Draft generated via deterministic template — awaiting human approval]"

    if purpose == "CLIENT_CLARIFICATION":
        qs = verified_facts.get("questions") or []
        q_lines = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(qs)) or "1. Please confirm exact project specifications."
        subject = f"Clarifications needed before finalizing plan — {project_title} ({project_code})"
        body = (
            f"{greeting}\n\n"
            f"Thank you for sharing the brief for {project_title}. Before we lock vendor seats and finalize plan v1, "
            f"could you please confirm the following items?\n\n{q_lines}\n\n"
            "Once confirmed, we will share the checked vendor plan and schedule for go-live approval."
            f"{footer}"
        )
    elif purpose == "TRAINEE_NUDGE":
        reason = verified_facts.get("reason", "recent missed training sessions")
        subject = f"Action needed: Attendance check-in — {project_code}"
        body = (
            f"{greeting}\n\n"
            f"We noticed {reason} for project {project_code}. Please reply to confirm your status and whether you "
            "plan to attend the upcoming session. Remember that at least 80% attendance is required to sit the final test."
            f"{footer}"
        )
    elif purpose == "CONSENT_REMINDER":
        skill = verified_facts.get("skill", "additional")
        fee_str = verified_facts.get("fee_display", "up to ₹3,000")
        subject = f"Written consent required: {skill} training fee — {project_code}"
        body = (
            f"{greeting}\n\n"
            f"The client has proposed adding {skill} training ({fee_str} per trainee). "
            "Per ABC Corp policy, trainee-paid enrolment requires your explicit written confirmation before we can enrol you. "
            "Please reply with 'YES, I agree to pay' or 'NO' at your earliest convenience."
            f"{footer}"
        )
    elif purpose == "VENDOR_ESCALATION":
        issue = verified_facts.get("issue", "enrolment/attendance discrepancy")
        batch = verified_facts.get("batch_code", "")
        subject = f"Escalation: {issue} — Batch {batch} ({project_code})"
        body = (
            f"{greeting}\n\n"
            f"Please review and resolve the following operational issue for project {project_code}"
            + (f" (batch {batch})" if batch else "")
            + f":\n- {verified_facts.get('details', issue)}\n\n"
            "Please confirm resolution and updated register at your earliest convenience."
            f"{footer}"
        )
    elif purpose == "FINANCIAL_APPROVAL":
        abc_spend = verified_facts.get("abc_spend_display", "N/A")
        threshold = verified_facts.get("threshold_display", "₹60,000")
        subject = f"Account Lead approval required: {project_code} spend exceeds {threshold}"
        body = (
            f"{greeting}\n\n"
            f"A proposed plan version for {project_title} ({project_code}) brings aggregate ABC Corp training spend to "
            f"{abc_spend}, exceeding the {threshold} policy threshold (Rule PR-05).\n\n"
            f"Summary: {verified_facts.get('summary', 'See attached plan version comparison.')}\n"
            "Please review and approve or reject in Relay before activation."
            f"{footer}"
        )
    elif purpose == "PLAN_CHANGE_SUMMARY":
        skill = verified_facts.get("skill", "new training")
        subject = f"Impact assessment: proposed {skill} training — {project_code}"
        body = (
            f"{greeting}\n\n"
            f"We evaluated your request to add {skill} training for {project_code} while keeping the existing interview milestone.\n\n"
            f"Key findings:\n{verified_facts.get('findings_text', '- See plan v2 comparison.')}\n"
        )
        if unresolved_items:
            body += "\nDecisions required before activating Plan v2:\n" + "\n".join(f"- {u}" for u in unresolved_items)
        body += footer
    elif purpose in {"DAILY_CLIENT_STATUS", "FINAL_PROJECT_STATUS"}:
        date_str = verified_facts.get("project_date", "")
        counts = verified_facts.get("stage_counts") or {}
        stage_lines = "\n".join(f"- {k.replace('_', ' ').title()}: {v}" for k, v in counts.items() if v)
        cost_lines = verified_facts.get("cost_summary_text", "")
        label = "Final Project Status Report" if purpose == "FINAL_PROJECT_STATUS" else f"Daily Status Update ({date_str})"
        subject = f"{label} — {project_title} ({project_code})"
        body = (
            f"{greeting}\n\n"
            f"Here is the verified status summary for {project_title} ({project_code}) as of {date_str} "
            f"(Active Plan v{verified_facts.get('active_plan_version', 1)}, {verified_facts.get('total_trainees', 0)} trainees):\n\n"
            f"Trainees by lifecycle stage:\n{stage_lines or '- No trainees loaded yet.'}\n\n"
            f"Highlights:\n{verified_facts.get('highlights', '- Daily records processed.')}\n"
        )
        if cost_lines:
            body += f"\nCommitted & incurred expenditure by payer:\n{cost_lines}\n"
        if unresolved_items:
            body += "\nPending items / awaiting confirmation:\n" + "\n".join(f"- {u}" for u in unresolved_items[:8])
        body += footer
    else:
        subject = f"Operational update — {project_code}"
        body = f"{greeting}\n\n{verified_facts.get('summary', 'Please review pending items in Relay.')}{footer}"

    return DraftOutput(
        purpose=purpose,
        recipient_role=recipient_role,
        subject=subject,
        body=body,
        supporting_fact_ids=fact_ids,
        unresolved_items=unresolved_items,
    )


def run_drafter_agent(
    *,
    purpose: str,
    recipient_role: str,
    recipient_name: str,
    project_code: str,
    project_title: str,
    verified_facts: Dict[str, Any],
    unresolved_items: List[str],
    fact_ids: List[str],
    model_manager: OllamaModelManager,
    policy_version: str = "",
    allow_fallback: bool = True,
    use_cache: bool = True,
    model_override: Optional[str] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """Run Agent 3 (Communication Drafter) grounded strictly in verified backend facts."""
    t0 = time.monotonic()
    system_prompt = load_prompt_template("drafter_v1.txt")
    budget = model_manager.config.budget_for("drafter")
    schema_tokens = estimate_tokens(json.dumps(DRAFTER_JSON_SCHEMA))
    sys_tokens = estimate_tokens(system_prompt)
    drafter_num_predict = min(budget.max_output_tokens, max(256, min(640, budget.context_length // 3)))
    compact_facts = dict(verified_facts)
    compact_unresolved = list(unresolved_items)
    payload_ctx = {
        "purpose": purpose,
        "recipient_role": recipient_role,
        "recipient_name": recipient_name,
        "project_code": project_code,
        "project_title": project_title,
        "verified_facts": compact_facts,
        "fact_ids": fact_ids,
        "unresolved_items": compact_unresolved,
    }
    user_prompt = f"Verified Input:\n{json.dumps(payload_ctx, ensure_ascii=False)}\n\nDraft the message as JSON."
    # Compact verbose descriptive fields if input exceeds context window, preserving all fact_ids
    avail_in_tokens = max(120, budget.context_length - sys_tokens - schema_tokens - drafter_num_predict - 16)
    if estimate_tokens(user_prompt) > avail_in_tokens:
        for txt_key in ("findings_text", "highlights", "cost_summary_text", "summary", "details"):
            if isinstance(compact_facts.get(txt_key), str) and len(compact_facts[txt_key]) > 240:
                compact_facts[txt_key] = compact_facts[txt_key][:240] + "..."
        if len(compact_unresolved) > 8:
            compact_unresolved = compact_unresolved[:8]
        payload_ctx["verified_facts"] = compact_facts
        payload_ctx["unresolved_items"] = compact_unresolved
        user_prompt = f"Verified Input:\n{json.dumps(payload_ctx, ensure_ascii=False)}\n\nDraft the message as JSON."

    src_hash = hashlib.sha256(user_prompt.encode("utf-8")).hexdigest()

    def _evidence_check(out: DraftOutput) -> Tuple[List[str], List[str]]:
        hard: List[str] = []
        soft: List[str] = []
        allowed = set(fact_ids)
        bad_refs = [f for f in out.supporting_fact_ids if allowed and f not in allowed]
        if bad_refs:
            hard.append(f"Cited unknown supporting_fact_ids not in verified input: {bad_refs}")
        return hard, soft

    if not use_llm:
        llm_res = {
            "ok": False,
            "error_category": "SKIPPED_NON_LLM_SEEDING",
            "error_message": "Deterministic template selected for non-LLM sample seeding",
            "retry_count": 0,
            "validation_results": [{"stage": "deterministic_template", "reason": "non_llm_seeding"}],
        }
    else:
        llm_res = invoke_and_validate(
            model_manager=model_manager,
            task_name="drafter",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_schema=DRAFTER_JSON_SCHEMA,
            prompt_version=PROMPT_VERSION,
            schema_version=SCHEMA_VERSION,
            validator_fn=lambda d: validate_drafter_payload(d, purpose=purpose, recipient_role=recipient_role),
            evidence_fn=_evidence_check,
            source_hash=src_hash,
            policy_version=policy_version,
            use_cache=use_cache,
            model_override=model_override,
            max_output_tokens_override=drafter_num_predict,
        )

    if llm_res.get("ok") and llm_res.get("parsed") is not None:
        return {
            "ok": True,
            "agent_name": AGENT_NAME,
            "agent_version": AGENT_VERSION,
            "prompt_version": PROMPT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "inference_mode": "cached_ollama" if llm_res.get("cache_hit") else "live_ollama",
            "model_id": llm_res.get("model_id"),
            "model_digest": llm_res.get("model_digest", ""),
            "is_live_llm": bool(llm_res.get("is_live_llm")),
            "cache_hit": bool(llm_res.get("cache_hit")),
            "retry_count": llm_res.get("retry_count", 0),
            "validation_results": llm_res.get("validation_results", []),
            "draft": llm_res["parsed"],
            "duration_ms": int((time.monotonic() - t0) * 1000),
        }

    if allow_fallback:
        tpl = _deterministic_template_draft(
            purpose=purpose,
            recipient_role=recipient_role,
            recipient_name=recipient_name,
            project_code=project_code,
            project_title=project_title,
            verified_facts=verified_facts,
            unresolved_items=unresolved_items,
            fact_ids=fact_ids,
        )
        return {
            "ok": True,
            "agent_name": AGENT_NAME,
            "agent_version": AGENT_VERSION,
            "prompt_version": PROMPT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "inference_mode": "deterministic_template",
            "model_id": "deterministic-template-v1",
            "model_digest": "",
            "is_live_llm": False,
            "cache_hit": False,
            "error_category": llm_res.get("error_category"),
            "error_message": f"Ollama unavailable ({llm_res.get('error_message')}); used labelled deterministic draft template.",
            "retry_count": llm_res.get("retry_count", 0),
            "validation_results": llm_res.get("validation_results", []),
            "draft": tpl,
            "duration_ms": int((time.monotonic() - t0) * 1000),
        }

    return {
        "ok": False,
        "agent_name": AGENT_NAME,
        "agent_version": AGENT_VERSION,
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "inference_mode": "failed",
        "model_id": llm_res.get("model_id", model_manager.config.text_model),
        "error_category": llm_res.get("error_category"),
        "error_message": llm_res.get("error_message"),
        "retry_count": llm_res.get("retry_count", 0),
        "validation_results": llm_res.get("validation_results", []),
        "duration_ms": int((time.monotonic() - t0) * 1000),
    }
