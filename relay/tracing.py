"""Structured audit logging, agent execution traces, and deterministic rule traces with PII minimization."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from relay.database import Database, rows_to_dicts, utc_now_iso
from relay.schemas import RuleResult


_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\+?\d[\d\s-]{8,14}\d")


def redact_pii(text: Optional[str]) -> str:
    if not text:
        return ""
    s = _EMAIL_RE.sub("[redacted-email]", text)
    s = _PHONE_RE.sub("[redacted-phone]", s)
    return s


def record_agent_trace(
    db: Database,
    *,
    run_id: Optional[str],
    project_id: Optional[int],
    job_id: Optional[str],
    processing_stage: str,
    agent_name: str,
    agent_version: str = "1.0.0",
    model_id: str,
    model_digest: str = "",
    prompt_version: str = "",
    schema_version: str = "",
    input_reference: str = "",
    input_summary: str = "",
    output_reference: str = "",
    output_payload: Any = None,
    tool_calls: Optional[List[Dict[str, Any]]] = None,
    validation_results: Optional[List[Dict[str, Any]]] = None,
    confidence_indicators: Optional[Dict[str, Any]] = None,
    retry_count: int = 0,
    processing_status: str = "OK",
    human_review_required: bool = False,
    cache_hit: bool = False,
    is_live_llm: bool = False,
    execution_duration_ms: int = 0,
    error_category: Optional[str] = None,
    error_message: Optional[str] = None,
    thinking_enabled: bool = False,
    context_length: Optional[int] = None,
    max_output_tokens: Optional[int] = None,
    params_used: Optional[Dict[str, Any]] = None,
) -> int:
    out_str = json.dumps(output_payload, ensure_ascii=False, default=str)[:8000] if output_payload is not None else None
    with db.write() as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(agent_traces)").fetchall()}
        if "thinking_enabled" in cols:
            cur = conn.execute(
                """
                INSERT INTO agent_traces (
                    run_id, project_id, job_id, processing_stage, agent_name, agent_version,
                    model_id, model_digest, prompt_version, schema_version,
                    input_reference, input_summary, output_reference, output_json,
                    tool_calls_json, validation_results_json, confidence_indicators_json,
                    retry_count, processing_status, human_review_required,
                    cache_hit, is_live_llm, execution_duration_ms,
                    error_category, error_message, timestamp,
                    thinking_enabled, context_length, max_output_tokens, params_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id, project_id, job_id, processing_stage, agent_name, agent_version,
                    model_id, model_digest, prompt_version, schema_version,
                    input_reference, redact_pii(input_summary)[:500], output_reference, out_str,
                    json.dumps(tool_calls or [], ensure_ascii=False, default=str),
                    json.dumps(validation_results or [], ensure_ascii=False, default=str),
                    json.dumps(confidence_indicators or {}, ensure_ascii=False, default=str),
                    int(retry_count), processing_status, 1 if human_review_required else 0,
                    1 if cache_hit else 0, 1 if is_live_llm else 0, max(0, int(execution_duration_ms)),
                    error_category, (error_message or "")[:500] if error_message else None, utc_now_iso(),
                    1 if thinking_enabled else 0,
                    int(context_length) if context_length is not None else None,
                    int(max_output_tokens) if max_output_tokens is not None else None,
                    json.dumps(params_used, ensure_ascii=False, default=str) if params_used else None,
                ),
            )
        else:
            cur = conn.execute(
                """
                INSERT INTO agent_traces (
                    run_id, project_id, job_id, processing_stage, agent_name, agent_version,
                    model_id, model_digest, prompt_version, schema_version,
                    input_reference, input_summary, output_reference, output_json,
                    tool_calls_json, validation_results_json, confidence_indicators_json,
                    retry_count, processing_status, human_review_required,
                    cache_hit, is_live_llm, execution_duration_ms,
                    error_category, error_message, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id, project_id, job_id, processing_stage, agent_name, agent_version,
                    model_id, model_digest, prompt_version, schema_version,
                    input_reference, redact_pii(input_summary)[:500], output_reference, out_str,
                    json.dumps(tool_calls or [], ensure_ascii=False, default=str),
                    json.dumps(validation_results or [], ensure_ascii=False, default=str),
                    json.dumps(confidence_indicators or {}, ensure_ascii=False, default=str),
                    int(retry_count), processing_status, 1 if human_review_required else 0,
                    1 if cache_hit else 0, 1 if is_live_llm else 0, max(0, int(execution_duration_ms)),
                    error_category, (error_message or "")[:500] if error_message else None, utc_now_iso(),
                ),
            )
        return int(cur.lastrowid)


def record_rule_evaluations(
    db: Database,
    *,
    run_id: Optional[str],
    project_id: int,
    plan_version_id: Optional[int],
    results: List[RuleResult],
) -> None:
    now = utc_now_iso()
    with db.write() as conn:
        if plan_version_id is not None:
            conn.execute(
                "DELETE FROM rule_evaluations WHERE project_id = ? AND plan_version_id = ?",
                (project_id, plan_version_id),
            )
        conn.executemany(
            """
            INSERT INTO rule_evaluations (
                run_id, project_id, plan_version_id, rule_id, policy_version,
                outcome, severity, explanation, evaluated_facts_json,
                source_reference, required_next_action, evaluated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run_id, project_id, plan_version_id, r.rule_id, r.policy_version,
                    r.outcome, r.severity, r.explanation,
                    json.dumps(r.evaluated_facts, ensure_ascii=False, default=str),
                    r.source_reference, r.required_next_action, now,
                )
                for r in results
            ],
        )


def _derive_execution_mode(row: Dict[str, Any]) -> str:
    st = str(row.get("processing_status") or "").upper()
    model = str(row.get("model_id") or "").lower()
    if row.get("error_category") and st in {"FAILED", "ERROR", "PENDING_REVIEW"}:
        return "failed"
    if row.get("cache_hit"):
        return "cached_ollama"
    if row.get("is_live_llm"):
        return "live_ollama"
    if "deterministic" in model or "fallback" in st.lower():
        return "deterministic_fallback"
    return "deterministic"


def list_traces(
    db: Database,
    project_id: Optional[int] = None,
    limit: int = 100,
    offset: int = 0,
    *,
    agent_name: str = "",
    model_id: str = "",
    status: str = "",
    search: str = "",
) -> Dict[str, Any]:
    clauses: List[str] = []
    params: List[Any] = []
    if project_id is not None:
        clauses.append("project_id = ?")
        params.append(project_id)
    if agent_name.strip():
        clauses.append("agent_name = ?")
        params.append(agent_name.strip())
    if model_id.strip():
        clauses.append("model_id = ?")
        params.append(model_id.strip())
    if status.strip():
        clauses.append("UPPER(processing_status) = ?")
        params.append(status.strip().upper())
    if search.strip():
        like = f"%{search.strip()}%"
        clauses.append("(agent_name LIKE ? OR processing_stage LIKE ? OR model_id LIKE ? OR input_reference LIKE ? OR input_summary LIKE ? OR error_message LIKE ?)")
        params.extend([like, like, like, like, like, like])
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with db.read() as conn:
        total = int(conn.execute(f"SELECT COUNT(*) AS c FROM agent_traces {where_sql}", params).fetchone()["c"])
        rows = conn.execute(
            f"SELECT * FROM agent_traces {where_sql} ORDER BY id DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        ).fetchall()
    items = []
    for d in rows_to_dicts(rows):
        d["tool_calls"] = json.loads(d.pop("tool_calls_json") or "[]")
        d["validation_results"] = json.loads(d.pop("validation_results_json") or "[]")
        d["confidence_indicators"] = json.loads(d.pop("confidence_indicators_json") or "{}")
        raw_out = d.pop("output_json", None)
        if raw_out:
            try:
                d["output_payload"] = json.loads(raw_out)
            except Exception:
                d["output_payload"] = raw_out
        else:
            d["output_payload"] = None
        raw_params = d.pop("params_json", None)
        d["params_used"] = json.loads(raw_params) if raw_params else {}
        d["human_review_required"] = bool(d.get("human_review_required"))
        d["cache_hit"] = bool(d.get("cache_hit"))
        d["is_live_llm"] = bool(d.get("is_live_llm"))
        d["thinking_enabled"] = bool(d.get("thinking_enabled"))
        # Expose both `timestamp` and `created_at` consistently for UI clients
        ts = str(d.get("timestamp") or d.get("created_at") or "")
        d["timestamp"] = ts
        d["created_at"] = ts
        d["execution_mode"] = _derive_execution_mode(d)
        items.append(d)
    return {"total": total, "items": items, "limit": limit, "offset": offset}
