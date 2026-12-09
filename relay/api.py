"""Typed REST API for Relay — authoritative backend bound strictly to loopback (127.0.0.1:8000).

Exposes a genuine FastAPI `app` when FastAPI is installed (e.g., on the user's Windows laptop via
`uvicorn relay.api:app --host 127.0.0.1 --port 8000`), AND executes identically via Python 3.11's
built-in ThreadingHTTPServer (`python3 -m relay.api`) when running with zero third-party packages.
"""

from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import inspect
import json
import os
import re
import sqlite3
import sys
import threading
import time
import traceback
import urllib.parse
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple

from relay.agents.planner import humanize_clarification_question
from relay.approvals import list_approvals
from relay.config import (
    MODEL_SLOT_KEYS,
    PARAMETER_METADATA,
    RESOURCE_PRESETS,
    ROOT_DIR,
    RelayConfig,
    default_project_date,
    detect_hardware,
    validate_setting_patch,
)
from relay.database import rows_to_dicts, utc_now_iso
from relay.ledger import (
    confirm_trainee_enrolment,
    get_financial_summary,
    record_financial_adjustment,
)
from relay.orchestrator import RelayOrchestrator
from relay.runner import (
    recalculate_project_states,
    recover_project_documents,
    reprocess_source_document,
    run_daily_batch,
)
from relay.sample_manifest import SAMPLE_PACK_MANIFEST
from relay.services.communication_service import (
    decide_draft,
    dispatch_approved_draft,
    export_draft_eml,
    list_drafts,
    update_draft_content,
)
from relay.services.model_manager import JobInferenceBudget
from relay.services.review_service import list_review_items, resolve_review_item
from relay.services.risk_service import list_alerts
from relay.tracing import list_traces
from relay.ingestion.classifier import validate_upload_bytes
from relay.ingestion.ocr import enrich_pdf_pages_with_selective_ocr, ocr_single_image
from relay.ingestion.pdf_parser import extract_pdf_pages
from relay.tools.vendor_optimizer import evaluate_single_batch_eligibility
from relay.versioning import (
    approve_and_activate_plan_version,
    compare_plan_versions,
    get_consent_summary,
    propose_add_track_version,
    select_alternative_vendor_batch,
    update_proposed_version_payer,
)


ALLOWED_LOOPBACK_ORIGINS = {
    "http://127.0.0.1:3000",
    "http://localhost:3000",
    "http://127.0.0.1:8000",
    "http://localhost:8000",
}


def is_allowed_mutation_origin(origin: str, host_header: str = "", forwarded_host: str = "") -> bool:
    """Allow requests without Origin (same-origin server/curl) or matching loopback/same-host Origin."""
    if not origin:
        return True
    if origin in ALLOWED_LOOPBACK_ORIGINS:
        return True
    try:
        parsed = urllib.parse.urlparse(origin)
        if parsed.scheme not in {"http", "https"}:
            return False
        ohost = (parsed.hostname or "").lower()
        if ohost in {"127.0.0.1", "localhost", "::1"}:
            return True
        origin_netloc = parsed.netloc.lower()
        if host_header and origin_netloc == host_header.strip().lower():
            return True
        if forwarded_host:
            first_fwd = forwarded_host.split(",")[0].strip().lower()
            if first_fwd and origin_netloc == first_fwd:
                return True
    except Exception:
        return False
    return False


EVAL_RESULTS_PATH = ROOT_DIR / "relay" / "evaluation" / "latest_eval.json"


VALID_PAYERS = {"ABC", "CLIENT", "TRAINEE", "UNKNOWN"}
VALID_ROLES = {"COORDINATOR", "ACCOUNT_LEAD", "ADMIN"}
VALID_DECISIONS = {"APPROVED", "REJECTED", "CHANGES_REQUESTED"}
VALID_HARDWARE_MODES = {"auto", "cpu", "low_memory", "gpu"}
VALID_JOB_STATUSES = {"QUEUED", "IN_PROGRESS", "COMPLETED", "FAILED_RETRYABLE", "FAILED_PERMANENT"}


def _int_param(val: Any, default: int, lo: int = 0, hi: int = 500) -> int:
    try:
        n = int(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, n))


def _parse_strict_bool(body: Dict[str, Any], key: str, default: bool = False) -> bool:
    """Parse a JSON boolean strictly — rejects strings like 'false', numbers like 0/1, lists, and dicts."""
    if key not in body or body[key] is None:
        return default
    val = body[key]
    if isinstance(val, bool):
        return val
    raise ValueError(f"Field '{key}' must be a JSON boolean (true or false), got {type(val).__name__}.")


def _parse_query_bool(query: Dict[str, str], key: str, default: bool = False) -> bool:
    if key not in query or query[key] == "":
        return default
    low = str(query[key]).strip().lower()
    if low in {"1", "true"}:
        return True
    if low in {"0", "false"}:
        return False
    raise ValueError(f"Query parameter '{key}' must be one of true, false, 1, 0.")


def _parse_strict_int(val: Any, key: str, min_val: int = 1, max_val: Optional[int] = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Field '{key}' must be an integer, got {type(val).__name__}.")
    if val < min_val:
        raise ValueError(f"Field '{key}' must be >= {min_val}.")
    if max_val is not None and val > max_val:
        raise ValueError(f"Field '{key}' must be <= {max_val}.")
    return val


def _parse_optional_str(body: Dict[str, Any], key: str, default: str = "", max_len: int = 2000) -> str:
    if key not in body or body[key] is None:
        return default
    val = body[key]
    if not isinstance(val, str):
        raise ValueError(f"Field '{key}' must be a string, got {type(val).__name__}.")
    return val.strip()[:max_len]


def _parse_iso_date(val: Any, key: str) -> str:
    if not isinstance(val, str) or not re.match(r"^\d{4}-\d{2}-\d{2}$", val.strip()):
        raise ValueError(f"Field '{key}' must be an ISO date in YYYY-MM-DD format.")
    s = val.strip()
    try:
        datetime.strptime(s, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"Field '{key}' is not a valid calendar date: '{s}'.") from exc
    return s


def _compute_payload_hash(payload_obj: Any) -> str:
    canonical = json.dumps(payload_obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _decode_file_payload(item: Dict[str, Any]) -> Tuple[str, bytes]:
    if not isinstance(item, dict):
        raise ValueError("Each uploaded file item must be a JSON object.")
    fname = _parse_optional_str(item, "filename", "upload.txt", max_len=240) or "upload.txt"
    if item.get("content_base64") is not None:
        if not isinstance(item["content_base64"], str):
            raise ValueError(f"File '{fname}' content_base64 must be a string.")
        return fname, base64.b64decode(item["content_base64"], validate=False)
    if item.get("content_text") is not None:
        if not isinstance(item["content_text"], str):
            raise ValueError(f"File '{fname}' content_text must be a string.")
        return fname, item["content_text"].encode("utf-8")
    raise ValueError(f"File '{fname}' missing content_base64 or content_text.")


class RelayRouter:
    """Framework-agnostic validated API dispatcher shared by FastAPI and stdlib HTTP server."""

    def __init__(self, orchestrator: RelayOrchestrator):
        self.orch = orchestrator
        self.db = orchestrator.db
        self.config = orchestrator.config
        self.mm = orchestrator.model_manager
        # Bounded background pool (max 2 workers; local Ollama inference stays serial inside ModelManager)
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="relay-job")
        self._admin_op_lock = threading.Lock()
        self._admin_op_name: Optional[str] = None
        self._recover_interrupted_jobs()

    def _recover_interrupted_jobs(self) -> int:
        """Mark any QUEUED/IN_PROGRESS jobs left behind by an earlier process restart as FAILED_RETRYABLE."""
        try:
            with self.db.write() as conn:
                cur = conn.execute(
                    """
                    UPDATE processing_jobs
                    SET status = 'FAILED_RETRYABLE',
                        current_step = 'Interrupted on restart',
                        error_category = 'INTERRUPTED_ON_RESTART',
                        error_message = 'Backend restarted before this job completed. Safe to resubmit.',
                        updated_at = ?
                    WHERE status IN ('QUEUED', 'IN_PROGRESS')
                    """,
                    (utc_now_iso(),),
                )
                return int(cur.rowcount or 0)
        except Exception:
            return 0

    def _serialize_job(self, row: Any) -> Dict[str, Any]:
        d = dict(row)
        raw_res = d.pop("result_json", None)
        parsed = json.loads(raw_res) if raw_res else None
        if isinstance(parsed, dict) and "_progress" in parsed:
            d["progress"] = parsed.get("_progress")
            d["result"] = None if set(parsed.keys()) == {"_progress"} else {k: v for k, v in parsed.items() if k != "_progress"}
        else:
            d["progress"] = None
            d["result"] = parsed
        return d

    def _submit_async_job(
        self,
        *,
        project_id: Optional[int],
        job_type: str,
        step_label: str,
        idempotency_key: str,
        payload_hash: str,
        work_fn: Callable[..., Dict[str, Any]],
    ) -> Tuple[int, Dict[str, Any]]:
        clean_key = idempotency_key.strip()[:120] if idempotency_key else ""
        if clean_key and not re.match(r"^[A-Za-z0-9._:/-]{1,120}$", clean_key):
            return 400, {
                "ok": False,
                "error": "Idempotency-Key must contain only alphanumeric characters and . _ : / - (max 120 chars).",
            }

        job_id = f"job_{uuid.uuid4().hex[:16]}"
        now = utc_now_iso()
        max_queue = max(1, int(getattr(self.config, "max_queue_size", 16) or 16))
        scope_prefix = str(project_id) if project_id is not None else "global"
        scoped_key = f"{scope_prefix}:{job_type}:{clean_key}:{payload_hash[:16]}" if clean_key else None

        def _check_existing_key(conn: Any) -> Optional[Tuple[int, Dict[str, Any]]]:
            if not clean_key:
                return None
            existing = conn.execute(
                """
                SELECT * FROM processing_jobs
                WHERE caller_idempotency_key = ? OR request_idempotency_key = ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (clean_key, clean_key),
            ).fetchone()
            if not existing:
                return None
            ex_d = dict(existing)
            same_project = ex_d.get("project_id") == project_id
            same_type = ex_d.get("job_type") == job_type
            same_payload = ex_d.get("payload_hash") in {None, payload_hash}
            if same_project and same_type and same_payload:
                return 200, {"ok": True, "deduplicated": True, "job": self._serialize_job(existing)}
            return 409, {
                "ok": False,
                "error": (
                    "Idempotency-Key conflict: key was already used for a different project, "
                    "operation, or request payload."
                ),
                "existing_job_id": ex_d["id"],
            }

        with self.db.write() as conn:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(processing_jobs)").fetchall()}
            has_scope_cols = "payload_hash" in cols and "caller_idempotency_key" in cols

            if has_scope_cols:
                dup_resp = _check_existing_key(conn)
                if dup_resp is not None:
                    return dup_resp
                # Also coalesce concurrent identical in-flight requests even without an explicit header
                active_same = conn.execute(
                    """
                    SELECT * FROM processing_jobs
                    WHERE project_id IS ? AND job_type = ? AND payload_hash = ?
                      AND status IN ('QUEUED', 'IN_PROGRESS')
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (project_id, job_type, payload_hash),
                ).fetchone()
                if active_same:
                    return 200, {"ok": True, "deduplicated": True, "job": self._serialize_job(active_same)}
            elif clean_key:
                existing = conn.execute(
                    "SELECT * FROM processing_jobs WHERE request_idempotency_key = ?",
                    (clean_key,),
                ).fetchone()
                if existing:
                    return 200, {"ok": True, "deduplicated": True, "job": self._serialize_job(existing)}

            pending_count = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM processing_jobs WHERE status IN ('QUEUED', 'IN_PROGRESS')"
                ).fetchone()["c"]
                or 0
            )
            if pending_count >= max_queue:
                return 429, {
                    "ok": False,
                    "error": (
                        f"Async job queue is full ({pending_count}/{max_queue} pending). "
                        "Wait for active jobs to finish before retrying."
                    ),
                    "queue_depth": pending_count,
                    "max_queue_size": max_queue,
                }

            try:
                if has_scope_cols:
                    conn.execute(
                        """
                        INSERT INTO processing_jobs (
                            id, project_id, job_type, status, progress_pct, current_step,
                            request_idempotency_key, payload_hash, caller_idempotency_key,
                            created_at, updated_at
                        ) VALUES (?, ?, ?, 'QUEUED', 5, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            job_id, project_id, job_type, step_label,
                            scoped_key, payload_hash, clean_key or None, now, now,
                        ),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO processing_jobs (
                            id, project_id, job_type, status, progress_pct, current_step,
                            request_idempotency_key, created_at, updated_at
                        ) VALUES (?, ?, ?, 'QUEUED', 5, ?, ?, ?, ?)
                        """,
                        (job_id, project_id, job_type, step_label, clean_key or None, now, now),
                    )
            except sqlite3.IntegrityError:
                dup_resp = _check_existing_key(conn) if has_scope_cols else None
                if dup_resp is not None:
                    return dup_resp
                existing = conn.execute(
                    "SELECT * FROM processing_jobs WHERE request_idempotency_key = ?",
                    (scoped_key or clean_key,),
                ).fetchone()
                if existing:
                    return 200, {"ok": True, "deduplicated": True, "job": self._serialize_job(existing)}
                raise

            created_row = conn.execute("SELECT * FROM processing_jobs WHERE id = ?", (job_id,)).fetchone()

        job_cfg_snapshot = self.config.snapshot()
        budget_max_calls = 20 if job_type in {"DAILY_RUN", "SAMPLE_DAY_RUN", "EVALUATION_RUN"} else 12
        job_budget = JobInferenceBudget(max_calls=budget_max_calls, max_repairs=4, max_chunk_depth=2, max_duration_sec=300.0)

        def _run() -> None:
            t_job0 = time.monotonic()
            completed_stages: List[str] = []
            progress_state: Dict[str, Any] = {
                "stage": "starting",
                "detail": f"Starting {step_label}",
                "pct": 10,
                "completed_stages": [],
                "elapsed_ms": 0,
                "model_id": job_cfg_snapshot.text_model,
                "budget": job_budget.snapshot(),
            }
            last_key: Tuple[str, int, str] = ("", -1, "")

            def _progress_cb(stage: str, pct: int, detail: str) -> None:
                nonlocal last_key
                pct_c = max(8, min(99, int(pct)))
                detail_s = str(detail or stage)[:200]
                if (stage, pct_c, detail_s) == last_key:
                    return
                last_key = (stage, pct_c, detail_s)
                prev_stage = progress_state.get("stage")
                if prev_stage and prev_stage != stage and prev_stage not in completed_stages:
                    completed_stages.append(str(prev_stage))
                progress_state.update({
                    "stage": stage,
                    "detail": detail_s,
                    "pct": pct_c,
                    "completed_stages": list(completed_stages),
                    "elapsed_ms": int((time.monotonic() - t_job0) * 1000),
                    "model_id": (self.mm.in_flight_status or {}).get("model") or job_cfg_snapshot.text_model,
                    "budget": job_budget.snapshot(),
                })
                try:
                    with self.db.write() as conn:
                        conn.execute(
                            "UPDATE processing_jobs SET status = 'IN_PROGRESS', progress_pct = ?, current_step = ?, result_json = ?, updated_at = ? WHERE id = ?",
                            (pct_c, detail_s, json.dumps({"_progress": progress_state}, default=str), utc_now_iso(), job_id),
                        )
                except Exception:
                    pass

            try:
                _progress_cb("starting", 10, f"Starting {step_label}")
                with self.mm.use_job_config_snapshot(job_cfg_snapshot, job_id=job_id, budget=job_budget):
                    try:
                        n_params = len(inspect.signature(work_fn).parameters)
                    except (TypeError, ValueError):
                        n_params = 0
                    res = work_fn(_progress_cb) if n_params >= 1 else work_fn()
                ok_res = res.get("ok", True) if isinstance(res, dict) else True
                err_cat = str(res.get("error_category") or "") if (isinstance(res, dict) and not ok_res) else None
                retryable_cats = {
                    "OLLAMA_OFFLINE",
                    "MODEL_TIMEOUT",
                    "OUT_OF_MEMORY",
                    "BUDGET_EXHAUSTED",
                    "MODEL_ERROR",
                    "RATE_LIMITED",
                }
                if ok_res:
                    final_status = "COMPLETED"
                elif err_cat in retryable_cats:
                    final_status = "FAILED_RETRYABLE"
                else:
                    final_status = "FAILED_PERMANENT"
                err_msg = None if ok_res else str(res.get("error") or res.get("message") or "Job returned ok=false")
                final_stage = "completed" if ok_res else "failed"
                if progress_state.get("stage") and progress_state["stage"] not in completed_stages:
                    completed_stages.append(str(progress_state["stage"]))
                progress_state.update({
                    "stage": final_stage,
                    "detail": "Completed" if ok_res else (err_msg or "Failed")[:200],
                    "pct": 100,
                    "completed_stages": list(completed_stages),
                    "elapsed_ms": int((time.monotonic() - t_job0) * 1000),
                    "model_id": (res.get("model_id") if isinstance(res, dict) else None) or job_cfg_snapshot.text_model,
                    "cache_hit": bool(res.get("cache_hit")) if isinstance(res, dict) else False,
                    "inference_mode": res.get("inference_mode") if isinstance(res, dict) else None,
                    "budget": job_budget.snapshot(),
                })
                stored_payload = dict(res) if isinstance(res, dict) else {"value": res}
                stored_payload["_progress"] = progress_state
                with self.db.write() as conn:
                    conn.execute(
                        """
                        UPDATE processing_jobs
                        SET status = ?, progress_pct = 100, current_step = ?, result_json = ?,
                            error_category = ?, error_message = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            final_status,
                            "Completed" if ok_res else "Failed",
                            json.dumps(stored_payload, ensure_ascii=False, default=str),
                            err_cat,
                            err_msg,
                            utc_now_iso(),
                            job_id,
                        ),
                    )
            except Exception as exc:
                progress_state.update({
                    "stage": "error",
                    "detail": str(exc)[:200],
                    "pct": 100,
                    "elapsed_ms": int((time.monotonic() - t_job0) * 1000),
                    "budget": job_budget.snapshot(),
                })
                with self.db.write() as conn:
                    conn.execute(
                        """
                        UPDATE processing_jobs
                        SET status = 'FAILED_RETRYABLE', progress_pct = 100, current_step = 'Error',
                            result_json = ?, error_category = ?, error_message = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            json.dumps({"_progress": progress_state}, default=str),
                            type(exc).__name__,
                            str(exc)[:500],
                            utc_now_iso(),
                            job_id,
                        ),
                    )

        self._executor.submit(_run)
        return 202, {"ok": True, "deduplicated": False, "job": self._serialize_job(created_row)}

    def dispatch(
        self,
        method: str,
        raw_path: str,
        query: Dict[str, str],
        body: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Any, str]:
        """Return (http_status, payload_or_text, content_type)."""
        path = raw_path.rstrip("/") or "/"
        if body is not None and not isinstance(body, dict):
            return 400, {"ok": False, "error": "Request body must be a JSON object."}, "application/json"
        body = body or {}
        req_headers = {k.lower(): v for k, v in (headers or {}).items()}
        try:
            body_idem = _parse_optional_str(body, "idempotency_key", "", max_len=120)
            hdr_idem = str(req_headers.get("idempotency-key", "") or "").strip()[:120]
            idem_key = hdr_idem or body_idem
            is_async = _parse_query_bool(query, "async", False) or _parse_strict_bool(body, "async", False)
            # --- Health, Models, Settings ---
            if method == "GET" and path == "/api/health":
                health = self.mm.check_health(force=query.get("refresh") == "1")
                return 200, {
                    "ok": True,
                    "service": "relay-backend",
                    "version": "1.0.0",
                    "database_ok": self.db.db_path.exists(),
                    "ollama_status": health["ollama_status"],
                    "ollama_version": health.get("ollama_version"),
                    "text_model": self.config.text_model,
                    "fallback_model": self.config.fallback_model,
                    "ocr_model": self.config.ocr_model,
                    "planner_model": self.config.planner_model,
                    "extractor_model": self.config.extractor_model,
                    "drafter_model": self.config.drafter_model,
                    "text_model_ready": health["text_model_ready"],
                    "fallback_model_ready": health.get("fallback_model_ready", False),
                    "ocr_model_ready": health["ocr_model_ready"],
                    "planner_model_ready": health.get("planner_model_ready", False),
                    "extractor_model_ready": health.get("extractor_model_ready", False),
                    "drafter_model_ready": health.get("drafter_model_ready", False),
                    "model_verification_status": health.get("model_verification_status"),
                    "applied_models": health.get("applied_models") or self.config.applied_models_dict(),
                    "unverified_preferences": health.get("unverified_preferences") or dict(self.config.unverified_model_preferences or {}),
                    "model_validation_errors": health.get("model_validation_errors", []),
                    "think_mode": self.config.think_mode,
                    "cloud_enabled": self.config.cloud_enabled,
                    "auto_send_enabled": self.config.auto_send_enabled,
                    "hardware_mode": self.config.hardware_mode,
                    "resource_preset": getattr(self.config, "resource_preset", "low_memory"),
                    "text_context_length": self.config.text_context_length,
                    "low_memory_context_length": self.config.low_memory_context_length,
                    "effective_text_context_length": self.config.to_safe_dict().get("effective_text_context_length", self.config.text_context_length),
                    "ocr_context_length": self.config.ocr_context_length,
                    "ocr_max_output_tokens": self.config.ocr_max_output_tokens,
                    "ollama_max_loaded_models": self.config.ollama_max_loaded_models,
                    "ollama_num_parallel": self.config.ollama_num_parallel,
                    "max_concurrent_inference": self.config.max_concurrent_inference,
                    "gpu_offload_active": health.get("gpu_offload_active", False),
                    "loaded_models": health.get("loaded_models", []),
                    "in_flight": self.mm.in_flight_status,
                    "error": health.get("error"),
                    "recovery_hint": health.get("recovery_hint"),
                    "env_overridden_keys": self.config.env_overridden_keys(),
                    "timezone": self.config.timezone,
                    "env_file_loaded": self.config.env_file_loaded,
                    "hardware": health["hardware"],
                }, "application/json"

            # --- Async Processing Jobs ---
            if method == "GET" and path == "/api/jobs":
                clauses = []
                params: List[Any] = []
                if query.get("project_id"):
                    if not query["project_id"].isdigit():
                        return 400, {"ok": False, "error": "Query parameter 'project_id' must be a positive integer."}, "application/json"
                    clauses.append("project_id = ?")
                    params.append(int(query["project_id"]))
                if query.get("job_type"):
                    clauses.append("job_type = ?")
                    params.append(query["job_type"].strip().upper())
                if query.get("status"):
                    st_u = query["status"].strip().upper()
                    if st_u not in VALID_JOB_STATUSES:
                        return 400, {"ok": False, "error": f"Invalid job status '{st_u}'."}, "application/json"
                    clauses.append("status = ?")
                    params.append(st_u)
                where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
                lim = _int_param(query.get("limit"), 30, 1, 200)
                with self.db.read() as conn:
                    jrows = conn.execute(
                        f"SELECT * FROM processing_jobs {where_sql} ORDER BY created_at DESC LIMIT ?",
                        (*params, lim),
                    ).fetchall()
                    pending_c = int(conn.execute("SELECT COUNT(*) AS c FROM processing_jobs WHERE status IN ('QUEUED','IN_PROGRESS')").fetchone()["c"] or 0)
                return 200, {
                    "ok": True,
                    "data": [self._serialize_job(r) for r in jrows],
                    "queue_depth": pending_c,
                    "max_queue_size": int(getattr(self.config, "max_queue_size", 16) or 16),
                }, "application/json"

            mj = re.match(r"^/api/jobs/([A-Za-z0-9_-]+)$", path)
            if method == "GET" and mj:
                with self.db.read() as conn:
                    jrow = conn.execute("SELECT * FROM processing_jobs WHERE id = ?", (mj.group(1),)).fetchone()
                if not jrow:
                    return 404, {"ok": False, "error": "Processing job not found."}, "application/json"
                return 200, {"ok": True, "data": self._serialize_job(jrow)}, "application/json"

            if method == "GET" and path == "/api/models/status":
                return 200, {"ok": True, "data": self.mm.check_health(force=True)}, "application/json"

            if method == "GET" and path == "/api/models/discover":
                inc_show = _parse_query_bool(query, "include_show", True)
                return 200, {"ok": True, "data": self.mm.discover_models(include_show=inc_show)}, "application/json"

            if method == "POST" and path == "/api/models/test":
                model_name = _parse_optional_str(body, "model", "", max_len=160)
                if not model_name:
                    return 400, {"ok": False, "error": "Field 'model' is required."}, "application/json"
                task_type = _parse_optional_str(body, "task_type", "text", max_len=24).lower()
                if task_type not in {"text", "ocr"}:
                    return 400, {"ok": False, "error": "Field 'task_type' must be 'text' or 'ocr'."}, "application/json"
                res = self.mm.test_model_inference(model_name, task_type=task_type)
                if res.get("status") == "ACTIVE_JOB_IN_PROGRESS":
                    return 409, {"ok": False, "error": res.get("error"), "data": res}, "application/json"
                return 200, {"ok": bool(res.get("ok")), "data": res}, "application/json"

            if method == "GET" and path == "/api/hardware":
                health = self.mm.check_health(force=query.get("refresh") == "1")
                with self.db.read() as conn:
                    active_jobs = [
                        self._serialize_job(r)
                        for r in conn.execute(
                            "SELECT * FROM processing_jobs WHERE status IN ('QUEUED', 'IN_PROGRESS') ORDER BY created_at DESC LIMIT 20"
                        ).fetchall()
                    ]
                return 200, {
                    "ok": True,
                    "data": {
                        "hardware": health.get("hardware") or detect_hardware(),
                        "ollama_status": health.get("ollama_status"),
                        "ollama_version": health.get("ollama_version"),
                        "loaded_models": health.get("loaded_models", []),
                        "gpu_offload_active": health.get("gpu_offload_active", False),
                        "in_flight": self.mm.in_flight_status,
                        "active_jobs": active_jobs,
                        "error": health.get("error"),
                        "recovery_hint": health.get("recovery_hint"),
                    },
                }, "application/json"

            if method == "POST" and path == "/api/models/unload":
                active_jobs = self.mm.active_job_configurations
                in_flight = (
                    self.mm.in_flight_status
                    or (
                        {"model": getattr(self.mm, "_loaded_model", None) or "active job", "active_inferences": getattr(self.mm, "_active_inferences", 0)}
                        if getattr(self.mm, "_active_inferences", 0) > 0
                        else None
                    )
                    or ({"model": "active job", "active_jobs": list(active_jobs.keys())} if active_jobs else None)
                )
                if in_flight:
                    return 409, {
                        "ok": False,
                        "unloaded": False,
                        "error": (
                            "Cannot unload local model while inference is actively running "
                            f"({in_flight.get('model') or 'active job'}). Wait for completion first."
                        ),
                        "in_flight": in_flight,
                    }, "application/json"
                model_name = _parse_optional_str(body, "model", "", max_len=160) or None
                unloaded = self.mm.unload_model(model_name)
                return 200, {"ok": True, "unloaded": unloaded}, "application/json"

            if method == "GET" and path == "/api/settings":
                with self.db.read() as conn:
                    active_jobs = int(
                        conn.execute(
                            "SELECT COUNT(*) AS c FROM processing_jobs WHERE status IN ('QUEUED', 'IN_PROGRESS')"
                        ).fetchone()["c"]
                        or 0
                    )
                return 200, {
                    "ok": True,
                    "data": {
                        "config": self.config.to_safe_dict(),
                        "hardware": detect_hardware(),
                        "policy": self.db.get_active_policy(),
                        "parameter_metadata": PARAMETER_METADATA,
                        "resource_presets": RESOURCE_PRESETS,
                        "env_overridden_keys": self.config.env_overridden_keys(),
                        "in_flight": self.mm.in_flight_status,
                        "active_job_configuration": self.mm.active_job_configurations,
                        "active_jobs": active_jobs,
                        "sample_days": [
                            {"day": d["day"], "date": d["date"], "label": d["label"], "file_count": len(d["files"])}
                            for d in SAMPLE_PACK_MANIFEST["days"]
                        ],
                    },
                }, "application/json"

            if method == "POST" and path == "/api/settings":
                apply_only = _parse_strict_bool(body, "apply_only", False)
                preset_name = _parse_optional_str(body, "preset", "", max_len=40).lower()
                updated_by = _parse_optional_str(body, "updated_by", "coordinator", max_len=80) or "coordinator"
                changed_keys: List[str] = []
                warnings: List[str] = []

                raw_patch = {
                    k: v
                    for k, v in body.items()
                    if k not in {"preset", "apply_only", "updated_by", "async", "idempotency_key"}
                }
                cleaned: Dict[str, Any] = {}
                if raw_patch:
                    cleaned, patch_warnings = validate_setting_patch(raw_patch)
                    warnings.extend(patch_warnings)

                submitted_models: Dict[str, str] = {
                    k: str(cleaned[k]) for k in MODEL_SLOT_KEYS if k in cleaned
                }
                model_val_res: Optional[Dict[str, Any]] = None
                if submitted_models:
                    model_val_res = self.mm.validate_model_selection(submitted_models)
                    if not model_val_res["ok"]:
                        disc_models = ((model_val_res.get("discovery") or {}).get("models") or [])
                        return 400, {
                            "ok": False,
                            "error": "; ".join(model_val_res["errors"]),
                            "errors": model_val_res["errors"],
                            "rejected_models": submitted_models,
                            "installed_models": [m.get("name") for m in disc_models if isinstance(m, dict) and m.get("name")],
                            "data": self.config.to_safe_dict(),
                        }, "application/json"
                    warnings.extend(model_val_res.get("warnings") or [])
                    for slot, canonical in (model_val_res.get("resolved") or {}).items():
                        cleaned[slot] = canonical

                pre_applied = self.config.applied_models_dict()
                if preset_name:
                    applied = self.config.apply_preset(preset_name)
                    changed_keys.extend(list(applied.keys()))
                    if "resource_preset" not in changed_keys:
                        changed_keys.append("resource_preset")

                if cleaned:
                    for k, v in cleaned.items():
                        setattr(self.config, k, v)
                        if k not in changed_keys:
                            changed_keys.append(k)
                    if not preset_name and "resource_preset" not in cleaned and any(
                        k in cleaned
                        for k in {
                            "hardware_mode",
                            "text_context_length",
                            "low_memory_context_length",
                            "ocr_context_length",
                            "ocr_max_output_tokens",
                            "max_output_tokens",
                            "think_mode",
                            "temperature",
                            "request_timeout_seconds",
                        }
                    ):
                        self.config.resource_preset = "custom"
                        if "resource_preset" not in changed_keys:
                            changed_keys.append("resource_preset")

                if submitted_models and model_val_res is not None:
                    unverified = dict(getattr(self.config, "unverified_model_preferences", {}) or {})
                    if model_val_res.get("online"):
                        verified_map = dict(pre_applied)
                        for slot, val in submitted_models.items():
                            verified_map[slot] = str(cleaned.get(slot, val) or "")
                            unverified.pop(slot, None)
                        self.config.applied_verified_models = verified_map
                    else:
                        # Preserve the pre-existing verified/applied configuration when Ollama is offline
                        self.config.applied_verified_models = pre_applied
                        for slot, val in submitted_models.items():
                            clean_val = str(cleaned.get(slot, val) or "")
                            if not clean_val or clean_val == pre_applied.get(slot, ""):
                                unverified.pop(slot, None)
                            else:
                                unverified[slot] = clean_val
                    self.config.unverified_model_preferences = unverified
                    self.mm._last_health = None

                if not apply_only and changed_keys:
                    self.config.save_persisted_settings(self.db, keys=changed_keys, updated_by=updated_by)
                    if submitted_models:
                        self.config.save_model_verification_state(self.db, updated_by=updated_by)
                restart_required_keys = [
                    k
                    for k in changed_keys
                    if (PARAMETER_METADATA.get(k) or {}).get("requires_ollama_restart")
                    or (PARAMETER_METADATA.get(k) or {}).get("restart_required")
                ]
                with self.db.read() as conn:
                    active_jobs = int(
                        conn.execute(
                            "SELECT COUNT(*) AS c FROM processing_jobs WHERE status IN ('QUEUED', 'IN_PROGRESS')"
                        ).fetchone()["c"]
                        or 0
                    )
                env_over = self.config.env_overridden_keys()
                over_touched = [k for k in changed_keys if k in env_over]
                if over_touched:
                    warnings.append(
                        f"Explicit OS environment variables exist for {', '.join(over_touched)}; they will take precedence again after process restart unless unset."
                    )
                active_warn = (
                    f"{active_jobs} background job(s) currently running; new settings apply to subsequent requests."
                    if active_jobs > 0
                    else None
                )
                safe_cfg = self.config.to_safe_dict()
                if model_val_res is not None and model_val_res.get("online") and not self.config.unverified_model_preferences:
                    safe_cfg["model_verification_status"] = "VERIFIED_ONLINE"
                elif self.config.unverified_model_preferences:
                    safe_cfg["model_verification_status"] = "UNVERIFIED_OLLAMA_OFFLINE"
                return 200, {
                    "ok": True,
                    "data": safe_cfg,
                    "persisted": not apply_only,
                    "changed_keys": changed_keys,
                    "warnings": warnings,
                    "model_verification_status": safe_cfg.get("model_verification_status"),
                    "applied_models": safe_cfg.get("applied_models"),
                    "effective_configuration": safe_cfg.get("effective_configuration"),
                    "pending_configuration": safe_cfg.get("pending_configuration"),
                    "active_job_configuration": self.mm.active_job_configurations,
                    "unverified_preferences": safe_cfg.get("unverified_preferences"),
                    "restart_required_keys": restart_required_keys,
                    "active_jobs_warning": active_warn,
                    "env_overridden_keys": env_over,
                }, "application/json"

            if method == "POST" and path == "/api/settings/reset":
                preserve_models = _parse_strict_bool(body, "preserve_models", True)
                applied = self.config.reset_to_recommended(preserve_models=preserve_models)
                if not preserve_models:
                    self.config.applied_verified_models = self.config.model_slots_dict()
                    self.config.unverified_model_preferences = {}
                    self.config.save_model_verification_state(self.db, updated_by="reset")
                self.config.save_persisted_settings(self.db, keys=list(applied.keys()), updated_by="reset")
                return 200, {
                    "ok": True,
                    "data": self.config.to_safe_dict(),
                    "preserve_models": preserve_models,
                    "reset_keys": list(applied.keys()),
                    "env_overridden_keys": self.config.env_overridden_keys(),
                }, "application/json"

            if method == "POST" and path == "/api/settings/reset-db":
                if str(body.get("confirm", "")).strip() != "RESET_RELAY_DB":
                    return 400, {"ok": False, "error": "Explicit confirmation token 'RESET_RELAY_DB' is required.", "error_category": "INVALID_CONFIRMATION"}, "application/json"
                if not self._admin_op_lock.acquire(blocking=False):
                    return 409, {
                        "ok": False,
                        "error": f"Another operation ({self._admin_op_name or 'database operation'}) is already in progress. Wait for it to finish.",
                        "error_category": "CONFLICT",
                    }, "application/json"
                self._admin_op_name = "database_reset"
                try:
                    with self.db.read() as conn:
                        active_cnt = int(
                            conn.execute(
                                "SELECT COUNT(*) AS c FROM processing_jobs WHERE status IN ('QUEUED', 'IN_PROGRESS')"
                            ).fetchone()["c"]
                            or 0
                        )
                    if active_cnt > 0 or bool(getattr(self.mm, "_in_flight", None)):
                        return 409, {
                            "ok": False,
                            "error": f"Cannot reset database while {max(active_cnt, 1)} background job(s) are active. Wait for them to finish.",
                            "error_category": "ACTIVE_JOBS_CONFLICT",
                        }, "application/json"
                    bkp = self.db.reset_database()
                    # Keep configured model & runtime preferences synced cleanly in the fresh app_settings table
                    self.config.save_persisted_settings(self.db, updated_by="db_reset")
                    self.config.save_model_verification_state(self.db, updated_by="db_reset")
                    self.mm._last_health = None
                    self.mm._active_model = None
                    self.mm._model_digests.clear()
                    return 200, {
                        "ok": True,
                        "message": "Database reset cleanly and migrations re-applied.",
                        "backup_path": str(bkp) if bkp else None,
                    }, "application/json"
                finally:
                    self._admin_op_name = None
                    self._admin_op_lock.release()

            if method == "POST" and path == "/api/admin/backup":
                label = _parse_optional_str(body, "label", "manual", max_len=40) or "manual"
                label = re.sub(r"[^A-Za-z0-9_-]", "_", label)[:40] or "manual"
                bkp = self.db.backup(label=label)
                size_bytes = bkp.stat().st_size if (bkp and bkp.exists()) else 0
                return 200, {
                    "ok": True,
                    "data": {
                        "backup_path": str(bkp) if bkp else None,
                        "filename": bkp.name if bkp else None,
                        "size_bytes": size_bytes,
                        "created_at": utc_now_iso(),
                    },
                }, "application/json"

            if method == "GET" and path == "/api/admin/audit":
                return 200, {"ok": True, "data": self.orch.audit_database_integrity()}, "application/json"

            # --- Sample Pack & Vendors ---
            if method == "POST" and path == "/api/datasets/import-sample":
                if not self._admin_op_lock.acquire(blocking=False):
                    return 409, {
                        "ok": False,
                        "status": "FAILED",
                        "error": f"Another operation ({self._admin_op_name or 'sample import'}) is already in progress. Please wait.",
                        "error_category": "CONFLICT",
                    }, "application/json"
                self._admin_op_name = "sample_import"
                try:
                    res = self.orch.import_sample_pack()
                    if res.get("ok"):
                        return 200, res, "application/json"
                    err_cat = str(res.get("error_category") or "")
                    code = 409 if err_cat == "CONFLICT" else (500 if err_cat in {"INVALID_PLAN_RESPONSE", "SAMPLE_IMPORT_FAILED"} else 400)
                    return code, res, "application/json"
                finally:
                    self._admin_op_name = None
                    self._admin_op_lock.release()

            if method == "GET" and path == "/api/vendors":
                with self.db.read() as conn:
                    vendors = rows_to_dicts(conn.execute(
                        """
                        SELECT v.id, v.project_scope, v.vendor_code, v.vendor_name, v.city, v.mode, v.contact_email,
                               vs.skill, vs.fee_per_trainee_paise, vs.certification_offered, vs.certification_fee_paise, vs.seats_per_batch
                        FROM vendors v JOIN vendor_skills vs ON vs.vendor_id = v.id
                        ORDER BY v.vendor_code, vs.skill
                        """
                    ).fetchall())
                    batches = rows_to_dicts(conn.execute(
                        """
                        SELECT vb.*, v.vendor_code, v.vendor_name, v.city, v.mode,
                               COALESCE((SELECT SUM(cr.seats_reserved) FROM capacity_reservations cr WHERE cr.vendor_batch_id = vb.id AND cr.status = 'CONFIRMED'), 0) AS seats_reserved
                        FROM vendor_batches vb JOIN vendors v ON v.id = vb.vendor_id
                        ORDER BY vb.start_date, v.vendor_code, vb.batch_code
                        """
                    ).fetchall())
                return 200, {"ok": True, "data": {"vendors": vendors, "batches": batches}}, "application/json"

            if method == "POST" and path == "/api/vendors/import":
                scope = str(body.get("project_scope") or "GLOBAL")
                kind = str(body.get("kind") or "vendors")
                _, raw_b = _decode_file_payload(body)
                if kind == "batches":
                    res = self.orch.import_vendor_batches_csv(raw_b, project_scope=scope, custom_mapping=body.get("column_mapping"))
                else:
                    res = self.orch.import_vendors_csv(raw_b, project_scope=scope, custom_mapping=body.get("column_mapping"))
                return 200, {"ok": True, "data": res}, "application/json"

            # --- Projects ---
            if method == "GET" and path == "/api/projects":
                with self.db.read() as conn:
                    projs = rows_to_dicts(conn.execute(
                        """
                        SELECT p.*, c.name AS client_name, c.primary_contact_name, c.primary_contact_email,
                               (SELECT COUNT(*) FROM trainees t WHERE t.project_id = p.id) AS trainee_count,
                               (SELECT COUNT(*) FROM alerts a WHERE a.project_id = p.id AND a.status = 'OPEN') AS open_alerts,
                               (SELECT COUNT(*) FROM review_items ri WHERE ri.project_id = p.id AND ri.status = 'OPEN') AS open_reviews,
                               (SELECT version_number FROM plan_versions pv WHERE pv.id = p.active_plan_version_id) AS active_version_number
                        FROM projects p JOIN clients c ON c.id = p.client_id
                        ORDER BY p.id ASC
                        """
                    ).fetchall())
                return 200, {"ok": True, "data": projs}, "application/json"

            if method == "POST" and path == "/api/projects":
                cname = _parse_optional_str(body, "client_name", "", max_len=160)
                pcode = _parse_optional_str(body, "project_code", "", max_len=40)
                title = _parse_optional_str(body, "title", "", max_len=200)
                if not (cname and pcode and title):
                    return 400, {"ok": False, "error": "client_name, project_code, and title are required."}, "application/json"
                sim_date_raw = body.get("simulated_date")
                sim_date = (
                    _parse_iso_date(sim_date_raw, "simulated_date")
                    if sim_date_raw is not None and sim_date_raw != ""
                    else default_project_date(self.config.timezone)
                )
                proj = self.orch.create_project(
                    client_name=cname, project_code=pcode, title=title,
                    simulated_date=sim_date,
                    contact_name=_parse_optional_str(body, "contact_name", "", max_len=120),
                    contact_email=_parse_optional_str(body, "contact_email", "", max_len=160),
                    location=_parse_optional_str(body, "location", "", max_len=120),
                )
                return 201, {"ok": True, "data": proj}, "application/json"

            # Project-scoped routes
            m = re.match(r"^/api/projects/(\d+)(/.*)?$", path)
            if m:
                pid = int(m.group(1))
                sub = m.group(2) or ""

                if method == "GET" and sub == "/overview":
                    ov = self.orch.get_project_overview(pid)
                    if not ov:
                        return 404, {"ok": False, "error": "Project not found."}, "application/json"
                    return 200, {"ok": True, "data": ov}, "application/json"

                if method == "POST" and sub == "/roster":
                    _, raw_b = _decode_file_payload(body)
                    res = self.orch.import_roster_csv(pid, raw_b, custom_mapping=body.get("column_mapping"))
                    return 200, {"ok": True, "data": res}, "application/json"

                if method == "POST" and sub == "/brief":
                    fname, raw_b = _decode_file_payload(body)
                    is_clar = _parse_strict_bool(body, "is_clarification_reply", False)
                    force_new = _parse_strict_bool(body, "force_new_brief", False)
                    raw_base_pv = body.get("base_plan_version_id")
                    base_pv_id: Optional[int] = None
                    if raw_base_pv is not None and raw_base_pv != "":
                        try:
                            base_pv_id = int(raw_base_pv)
                        except (TypeError, ValueError):
                            return 400, {"ok": False, "error": "Invalid base_plan_version_id; must be an integer."}, "application/json"
                    use_cache = _parse_strict_bool(body, "use_cache", True)
                    model_ov = _parse_optional_str(body, "model_override", "", max_len=160) or None
                    if is_async:
                        p_hash = _compute_payload_hash({
                            "project_id": pid,
                            "filename": fname,
                            "sha256": hashlib.sha256(raw_b).hexdigest(),
                            "is_clarification_reply": is_clar,
                            "base_plan_version_id": base_pv_id,
                            "force_new_brief": force_new,
                            "use_cache": use_cache,
                            "model_override": model_ov,
                        })
                        code, payload = self._submit_async_job(
                            project_id=pid,
                            job_type="BRIEF_PLAN",
                            step_label=f"brief planning ({fname})",
                            idempotency_key=idem_key,
                            payload_hash=p_hash,
                            work_fn=lambda cb: self.orch.ingest_brief_and_plan(
                                project_id=pid,
                                filename=fname,
                                raw_bytes=raw_b,
                                is_clarification_reply=is_clar,
                                base_plan_version_id=base_pv_id,
                                force_new_brief=force_new,
                                use_cache=use_cache,
                                model_override=model_ov,
                                progress_callback=cb,
                            ),
                        )
                        return code, payload, "application/json"
                    res = self.orch.ingest_brief_and_plan(
                        project_id=pid,
                        filename=fname,
                        raw_bytes=raw_b,
                        is_clarification_reply=is_clar,
                        base_plan_version_id=base_pv_id,
                        force_new_brief=force_new,
                        use_cache=use_cache,
                        model_override=model_ov,
                    )
                    return (200 if res.get("ok") else 400), res, "application/json"

                if method == "GET" and sub == "/jobs":
                    with self.db.read() as conn:
                        jrows = conn.execute(
                            "SELECT * FROM processing_jobs WHERE project_id = ? ORDER BY created_at DESC LIMIT ?",
                            (pid, _int_param(query.get("limit"), 30, 1, 200)),
                        ).fetchall()
                    return 200, {"ok": True, "data": [self._serialize_job(r) for r in jrows]}, "application/json"

                if method == "GET" and sub == "/brief-plan":
                    cmp_data = compare_plan_versions(self.db, pid)
                    revisions = self.orch.list_requirement_revisions(pid)
                    with self.db.read() as conn:
                        reqs = rows_to_dicts(conn.execute("SELECT * FROM client_requirements WHERE project_id = ? ORDER BY plan_version_id DESC, id ASC", (pid,)).fetchall())
                        for r in reqs:
                            r["value"] = json.loads(r.pop("value_json") or "null")
                            raw_orig = r.pop("ai_original_value_json", None)
                            r["ai_original_value"] = json.loads(raw_orig) if raw_orig else None
                            raw_tmeta = r.pop("temporal_metadata_json", None)
                            r["temporal_metadata"] = json.loads(raw_tmeta) if raw_tmeta else None
                        clars = rows_to_dicts(conn.execute("SELECT * FROM clarification_requests WHERE project_id = ? ORDER BY round_number DESC, id ASC", (pid,)).fetchall())
                        for cl in clars:
                            fk = str(cl.get("field_key") or "")
                            raw_q = str(cl.get("question_text") or "")
                            raw_reason = str(cl.get("reason") or "")
                            clean_q, clean_reason = humanize_clarification_question(fk, raw_q, raw_reason)
                            cl["question_text"] = clean_q
                            cl["question"] = clean_q
                            cl["reason"] = clean_reason
                            cl["severity"] = cl.get("priority") or "IMPORTANT"
                            cl["is_not_applicable"] = bool(
                                str(cl.get("status") or "").upper() == "CLOSED"
                                and str(cl.get("answer_text") or "").upper().startswith("NOT_APPLICABLE")
                            )
                        docs = rows_to_dicts(conn.execute("SELECT id, filename, logical_name, doc_type, mime_type, byte_size, sha256_hash, effective_date, extraction_status, content_text, ingested_at FROM source_documents WHERE project_id = ? AND doc_type IN ('client_brief','clarification_reply','pdf_document','image_document') ORDER BY id DESC", (pid,)).fetchall())
                        pages = rows_to_dicts(conn.execute(
                            "SELECT ep.* FROM extracted_document_pages ep JOIN source_documents sd ON sd.id = ep.document_id WHERE sd.project_id = ? ORDER BY ep.document_id DESC, ep.page_number ASC",
                            (pid,),
                        ).fetchall())
                        for pg in pages:
                            pg["quality_indicators"] = json.loads(pg.pop("quality_indicators_json") or "{}")
                            pg["warnings"] = json.loads(pg.pop("warnings_json") or "[]")
                        proj_meta = conn.execute("SELECT * FROM projects WHERE id = ?", (pid,)).fetchone()
                        proj_dict = dict(proj_meta) if proj_meta else {}
                        cat_rows = rows_to_dicts(conn.execute(
                            """
                            SELECT vb.id AS vendor_batch_id, vb.batch_code, vb.skill, vb.start_date, vb.end_date,
                                   vb.sessions_schedule, vb.test_day, vb.cert_exam_date, vb.seats_total, vb.seats_left, vb.notes,
                                   v.id AS vendor_id, v.vendor_code, v.vendor_name, v.city, v.mode,
                                   vs.fee_per_trainee_paise, vs.certification_offered, vs.certification_fee_paise,
                                   COALESCE((SELECT SUM(cr.seats_reserved) FROM capacity_reservations cr WHERE cr.vendor_batch_id = vb.id AND cr.status = 'CONFIRMED'), 0) AS seats_reserved
                            FROM vendor_batches vb
                            JOIN vendors v ON v.id = vb.vendor_id
                            LEFT JOIN vendor_skills vs ON vs.vendor_id = v.id AND LOWER(vs.skill) = LOWER(vb.skill)
                            WHERE v.project_scope IN ('GLOBAL', ?)
                            ORDER BY vb.skill, vs.fee_per_trainee_paise ASC, vb.start_date ASC
                            """,
                            (str(proj_dict.get("project_code") or "GLOBAL"),),
                        ).fetchall())
                        latest_pv = (cmp_data.get("versions") or [None])[-1]
                        pv_tracks_map = {
                            str(t.get("skill") or "").casefold(): t
                            for t in ((latest_pv or {}).get("tracks") or [])
                        }
                        pv_allocs = [
                            a for a in ((latest_pv or {}).get("allocations") or [])
                            if a.get("allocation_status") in {"ACTIVE", "PROPOSED", "RESERVED"}
                        ]
                        policy_now = self.db.get_active_policy()
                        elig_rank = {"ELIGIBLE": 0, "CONDITIONAL": 1, "REQUIRES_CLARIFICATION": 2, "ELIGIBLE_WITH_SPLIT": 3, "INELIGIBLE": 4}
                        avail_by_skill: Dict[str, List[Dict[str, Any]]] = {}
                        for cb in cat_rows:
                            sk_k = str(cb.get("skill") or "Unknown")
                            cb["seats_remaining"] = max(0, int(cb.get("seats_left") or 0) - int(cb.get("seats_reserved") or 0))
                            tr_info = pv_tracks_map.get(sk_k.casefold()) or {}
                            other_al = [a for a in pv_allocs if str(a.get("skill") or "").casefold() != sk_k.casefold()]
                            elig = evaluate_single_batch_eligibility(
                                batch=cb,
                                skill=sk_k,
                                payer=str(tr_info.get("payer") or "UNKNOWN"),
                                certification_required=tr_info.get("certification_required"),
                                headcount=(int(latest_pv["headcount"]) if (latest_pv and latest_pv.get("headcount")) else None),
                                project_location=proj_dict.get("location"),
                                required_start=(latest_pv.get("start_date") if latest_pv else None),
                                interview_date=(latest_pv.get("interview_date") if latest_pv else None),
                                reserved_seats=int(cb.get("seats_reserved") or 0),
                                other_allocations=other_al,
                                training_mode_preference=proj_dict.get("training_mode_preference"),
                                trainee_fee_cap_paise=int(policy_now.get("trainee_fee_cap_paise", 300000)),
                            )
                            cb["eligibility_status"] = elig["eligibility_status"]
                            cb["eligible_for_single_switch"] = elig["eligible_for_single_switch"]
                            cb["eligibility_reasons"] = elig["reasons"]
                            cb["soft_warnings"] = elig["soft_warnings"]
                            avail_by_skill.setdefault(sk_k, []).append(cb)
                        for sk_k in avail_by_skill:
                            avail_by_skill[sk_k].sort(
                                key=lambda x: (
                                    elig_rank.get(str(x.get("eligibility_status") or "INELIGIBLE"), 5),
                                    int(x.get("fee_per_trainee_paise") or 0),
                                    str(x.get("start_date") or ""),
                                )
                            )
                    return 200, {
                        "ok": True,
                        "data": {
                            **cmp_data,
                            "requirements": reqs,
                            "clarifications": clars,
                            "revisions": revisions,
                            "available_batches_by_skill": avail_by_skill,
                            "brief_documents": docs,
                            "extracted_pages": pages,
                        },
                    }, "application/json"

                if method == "GET" and sub == "/diagnostics/export":
                    diag = self.orch.export_project_diagnostics(pid)
                    if not diag:
                        return 404, {"ok": False, "error": "Project not found."}, "application/json"
                    return 200, {"ok": True, "data": diag}, "application/json"

                if method == "GET" and sub == "/documents":
                    with self.db.read() as conn:
                        sd_cols = {r[1] for r in conn.execute("PRAGMA table_info(source_documents)").fetchall()}
                        diag_sel = ", processing_diagnostics_json, last_processed_at" if "processing_diagnostics_json" in sd_cols and "last_processed_at" in sd_cols else ""
                        docs = rows_to_dicts(conn.execute(
                            f"SELECT id, filename, logical_name, doc_type, mime_type, byte_size, sha256_hash, effective_date, batch_code, day_label, is_duplicate, duplicate_of_id, extraction_status, metadata_json, ingested_at{diag_sel} FROM source_documents WHERE project_id = ? ORDER BY id DESC LIMIT 200",
                            (pid,),
                        ).fetchall())
                        for d in docs:
                            meta = json.loads(d.pop("metadata_json") or "{}")
                            d["metadata"] = meta
                            raw_diag = d.pop("processing_diagnostics_json", None)
                            if raw_diag:
                                try:
                                    d["processing_diagnostics"] = json.loads(raw_diag)
                                except Exception:
                                    d["processing_diagnostics"] = {}
                            else:
                                d["processing_diagnostics"] = meta.get("processing_diagnostics") or {}
                            if "last_processed_at" not in d:
                                d["last_processed_at"] = meta.get("last_processed_at")
                    return 200, {"ok": True, "data": docs}, "application/json"

                if method == "GET" and sub == "/plans":
                    return 200, {"ok": True, "data": compare_plan_versions(self.db, pid)}, "application/json"

                mpv = re.match(r"^/plans/(\d+)/(approve|payer|requirements|reextract|select-vendor|revisions)$", sub)
                if mpv:
                    pvid = int(mpv.group(1))
                    action = mpv.group(2)
                    if method == "GET" and action == "revisions":
                        return 200, {"ok": True, "data": self.orch.list_requirement_revisions(pid, plan_version_id=pvid)}, "application/json"
                    if method == "POST" and action == "approve":
                        reviewer_name = _parse_optional_str(body, "reviewer_name", "", max_len=120)
                        reviewer_role = _parse_optional_str(body, "reviewer_role", "", max_len=40).upper()
                        expected_hash = _parse_optional_str(body, "content_hash", "", max_len=128)
                        comments = _parse_optional_str(body, "comments", "", max_len=2000)
                        confirm_enrol = _parse_strict_bool(body, "confirm_enrolment_on_activation", False)
                        auth_abc = _parse_strict_bool(body, "authorize_abc_threshold", False)
                        ok, msg, data = approve_and_activate_plan_version(
                            self.db,
                            project_id=pid,
                            plan_version_id=pvid,
                            reviewer_name=reviewer_name,
                            reviewer_role=reviewer_role,
                            expected_content_hash=expected_hash,
                            comments=comments,
                            confirm_enrolment_on_activation=confirm_enrol,
                            authorize_abc_threshold=auth_abc,
                        )
                        return (200 if ok else 400), {"ok": ok, "message": msg, "data": data}, "application/json"
                    if method == "POST" and action == "payer":
                        payer_val = _parse_optional_str(body, "payer", "", max_len=24).upper()
                        if payer_val not in VALID_PAYERS:
                            return 400, {"ok": False, "error": f"Field 'payer' must be one of {sorted(VALID_PAYERS)}."}, "application/json"
                        ok, msg, data = update_proposed_version_payer(self.db, pid, pvid, payer_val)
                        return (200 if ok else 400), {"ok": ok, "message": msg, "data": data}, "application/json"
                    if method == "POST" and action == "requirements":
                        corrections = body.get("corrections")
                        if corrections is None:
                            corrections = {}
                        if not isinstance(corrections, dict):
                            return 400, {"ok": False, "error": "Field 'corrections' must be a JSON object."}, "application/json"
                        tracks_in = body.get("tracks")
                        if tracks_in is not None and not isinstance(tracks_in, list):
                            return 400, {"ok": False, "error": "Field 'tracks' must be a JSON array."}, "application/json"
                        res = self.orch.apply_manual_requirement_corrections(
                            project_id=pid,
                            plan_version_id=pvid,
                            corrections=corrections,
                            tracks=tracks_in,
                            reviewer_name=_parse_optional_str(body, "reviewer_name", "", max_len=120),
                            reviewer_role=_parse_optional_str(body, "reviewer_role", "COORDINATOR", max_len=40).upper(),
                            evidence=_parse_optional_str(body, "evidence", "", max_len=2000),
                            reason=_parse_optional_str(body, "reason", "", max_len=1000),
                        )
                        return (200 if res.get("ok") else 400), res, "application/json"
                    if method == "POST" and action == "reextract":
                        model_ov = _parse_optional_str(body, "model_override", "", max_len=160) or None
                        if is_async:
                            p_hash = _compute_payload_hash({"project_id": pid, "plan_version_id": pvid, "model_override": model_ov, "op": "reextract"})
                            code, payload = self._submit_async_job(
                                project_id=pid,
                                job_type="BRIEF_REEXTRACT",
                                step_label=f"re-extract brief (plan #{pvid})",
                                idempotency_key=idem_key,
                                payload_hash=p_hash,
                                work_fn=lambda cb: self.orch.reextract_brief_plan(
                                    pid, pvid, model_override=model_ov, progress_callback=cb
                                ),
                            )
                            return code, payload, "application/json"
                        res = self.orch.reextract_brief_plan(pid, pvid, model_override=model_ov)
                        return (200 if res.get("ok") else 400), res, "application/json"
                    if method == "POST" and action == "select-vendor":
                        sk = _parse_optional_str(body, "skill", "", max_len=80)
                        if not sk:
                            return 400, {"ok": False, "error": "Field 'skill' is required."}, "application/json"
                        vb_id = _parse_strict_int(body.get("vendor_batch_id"), "vendor_batch_id", min_val=1)
                        ok, msg, data = select_alternative_vendor_batch(
                            self.db,
                            project_id=pid,
                            plan_version_id=pvid,
                            skill=sk,
                            vendor_batch_id=vb_id,
                            reviewer_name=_parse_optional_str(body, "reviewer_name", "Coordinator", max_len=120),
                            reviewer_role=_parse_optional_str(body, "reviewer_role", "COORDINATOR", max_len=40).upper(),
                            reason=_parse_optional_str(body, "reason", "", max_len=1000),
                        )
                        return (200 if ok else 400), {"ok": ok, "message": msg, "data": data}, "application/json"

                mcl = re.match(r"^/clarifications/(\d+)$", sub)
                if method == "POST" and mcl:
                    cid = int(mcl.group(1))
                    act = _parse_optional_str(body, "action", "", max_len=32).upper()
                    if act not in {"EDIT", "ANSWER", "MARK_NA", "REOPEN"}:
                        return 400, {"ok": False, "error": "Field 'action' must be one of EDIT, ANSWER, MARK_NA, REOPEN."}, "application/json"
                    res = self.orch.update_clarification_request(
                        project_id=pid,
                        clarification_id=cid,
                        action=act,
                        question_text=body.get("question_text") if isinstance(body.get("question_text"), str) else None,
                        answer_value=body.get("answer_value"),
                        evidence=_parse_optional_str(body, "evidence", "", max_len=2000),
                        reason=_parse_optional_str(body, "reason", "", max_len=1000),
                        reviewer_name=_parse_optional_str(body, "reviewer_name", "Coordinator", max_len=120) or "Coordinator",
                        reviewer_role=_parse_optional_str(body, "reviewer_role", "COORDINATOR", max_len=40).upper() or "COORDINATOR",
                    )
                    return (200 if res.get("ok") else 400), res, "application/json"

                if method == "POST" and sub == "/documents/recover":
                    use_cache = _parse_strict_bool(body, "use_cache", False)
                    model_ov = _parse_optional_str(body, "model_override", "", max_len=160) or None
                    if is_async:
                        p_hash = _compute_payload_hash({"project_id": pid, "op": "recover_docs", "use_cache": use_cache, "model_override": model_ov})
                        code, payload = self._submit_async_job(
                            project_id=pid,
                            job_type="DOC_RECOVERY",
                            step_label="recover unapplied documents",
                            idempotency_key=idem_key,
                            payload_hash=p_hash,
                            work_fn=lambda cb: recover_project_documents(
                                db=self.db,
                                config=self.config,
                                model_manager=self.mm,
                                project_id=pid,
                                use_cache=use_cache,
                                model_override=model_ov,
                                progress_callback=cb,
                            ),
                        )
                        return code, payload, "application/json"
                    res = recover_project_documents(
                        db=self.db,
                        config=self.config,
                        model_manager=self.mm,
                        project_id=pid,
                        use_cache=use_cache,
                        model_override=model_ov,
                    )
                    return (200 if res.get("ok") else 400), res, "application/json"

                mdoc = re.match(r"^/documents/(\d+)/reextract$", sub)
                if method == "POST" and mdoc:
                    doc_id = int(mdoc.group(1))
                    use_cache = _parse_strict_bool(body, "use_cache", False)
                    model_ov = _parse_optional_str(body, "model_override", "", max_len=160) or None
                    if is_async:
                        p_hash = _compute_payload_hash({"project_id": pid, "document_id": doc_id, "use_cache": use_cache, "model_override": model_ov})
                        code, payload = self._submit_async_job(
                            project_id=pid,
                            job_type="DOC_REEXTRACT",
                            step_label=f"re-extract document #{doc_id}",
                            idempotency_key=idem_key,
                            payload_hash=p_hash,
                            work_fn=lambda: reprocess_source_document(
                                db=self.db,
                                config=self.config,
                                model_manager=self.mm,
                                project_id=pid,
                                document_id=doc_id,
                                use_cache=use_cache,
                                model_override=model_ov,
                            ),
                        )
                        return code, payload, "application/json"
                    res = reprocess_source_document(
                        db=self.db,
                        config=self.config,
                        model_manager=self.mm,
                        project_id=pid,
                        document_id=doc_id,
                        use_cache=use_cache,
                        model_override=model_ov,
                    )
                    return (200 if res.get("ok") else 400), res, "application/json"

                if method == "POST" and sub == "/plans/propose-change":
                    sk = _parse_optional_str(body, "skill", "", max_len=80)
                    payer = _parse_optional_str(body, "payer", "UNKNOWN", max_len=24).upper()
                    if not sk:
                        return 400, {"ok": False, "error": "skill is required."}, "application/json"
                    if payer not in VALID_PAYERS:
                        return 400, {"ok": False, "error": f"Field 'payer' must be one of {sorted(VALID_PAYERS)}."}, "application/json"
                    cert_req = _parse_strict_bool(body, "certification_required", False)
                    eff_raw = body.get("effective_date")
                    eff_date = _parse_iso_date(eff_raw, "effective_date") if eff_raw is not None and eff_raw != "" else None
                    ok, msg, data = propose_add_track_version(
                        self.db,
                        project_id=pid,
                        new_skill=sk,
                        proposed_payer=payer,
                        certification_required=cert_req,
                        change_reason=_parse_optional_str(body, "change_reason", f"Add {sk} training", max_len=500),
                        effective_date=eff_date,
                    )
                    return (200 if ok else 400), {"ok": ok, "message": msg, "data": data}, "application/json"

                if method == "POST" and sub == "/daily-run":
                    p_date = _parse_iso_date(body.get("project_date"), "project_date")
                    raw_files = body.get("files")
                    if not isinstance(raw_files, list) or not raw_files:
                        return 400, {"ok": False, "error": "project_date and non-empty files[] are required."}, "application/json"
                    parsed_files = []
                    file_hashes = []
                    for rf in raw_files:
                        fn, rb = _decode_file_payload(rf)
                        f_doc_type = _parse_optional_str(rf, "doc_type", "", max_len=64) or None
                        f_logical = _parse_optional_str(rf, "logical_name", fn, max_len=240) or fn
                        col_map = rf.get("column_mapping")
                        st_map = rf.get("status_mapping")
                        if col_map is not None and not isinstance(col_map, dict):
                            raise ValueError(f"File '{fn}' column_mapping must be a JSON object.")
                        if st_map is not None and not isinstance(st_map, dict):
                            raise ValueError(f"File '{fn}' status_mapping must be a JSON object.")
                        parsed_files.append({
                            "filename": fn,
                            "logical_name": f_logical,
                            "bytes": rb,
                            "doc_type": f_doc_type,
                            "column_mapping": col_map,
                            "status_mapping": st_map,
                        })
                        file_hashes.append({
                            "filename": fn,
                            "logical_name": f_logical,
                            "doc_type": f_doc_type,
                            "sha256": hashlib.sha256(rb).hexdigest(),
                        })
                    day_lbl = _parse_optional_str(body, "day_label", f"Run {p_date}", max_len=120) or f"Run {p_date}"
                    if is_async:
                        p_hash = _compute_payload_hash({
                            "project_id": pid,
                            "project_date": p_date,
                            "day_label": day_lbl,
                            "files": file_hashes,
                        })
                        code, payload = self._submit_async_job(
                            project_id=pid,
                            job_type="DAILY_RUN",
                            step_label=f"daily batch {p_date} ({len(parsed_files)} files)",
                            idempotency_key=idem_key,
                            payload_hash=p_hash,
                            work_fn=lambda cb: run_daily_batch(
                                db=self.db, config=self.config, model_manager=self.mm,
                                project_id=pid, project_date=p_date, files=parsed_files,
                                day_label=day_lbl, progress_callback=cb,
                            ),
                        )
                        return code, payload, "application/json"
                    res = run_daily_batch(
                        db=self.db, config=self.config, model_manager=self.mm,
                        project_id=pid, project_date=p_date, files=parsed_files,
                        day_label=day_lbl,
                    )
                    return (200 if res.get("ok") else 400), res, "application/json"

                msd = re.match(r"^/sample-days/(\d+)$", sub)
                if method == "POST" and msd:
                    day_no = int(msd.group(1))
                    if day_no < 1 or day_no > 20:
                        return 400, {"ok": False, "error": "Sample day number must be between 1 and 20."}, "application/json"
                    if is_async:
                        p_hash = _compute_payload_hash({"project_id": pid, "day": day_no})
                        code, payload = self._submit_async_job(
                            project_id=pid,
                            job_type="SAMPLE_DAY_RUN",
                            step_label=f"sample day {day_no}",
                            idempotency_key=idem_key,
                            payload_hash=p_hash,
                            work_fn=lambda cb: self.orch.run_sample_day(pid, day_no, progress_callback=cb),
                        )
                        return code, payload, "application/json"
                    res = self.orch.run_sample_day(pid, day_no)
                    return (200 if res.get("ok") else 400), res, "application/json"

                if method == "GET" and sub == "/trainees":
                    res = self.orch.list_trainees_paginated(
                        pid,
                        search=query.get("search", ""),
                        stage=query.get("stage", ""),
                        limit=_int_param(query.get("limit"), 25, 1, 200),
                        offset=_int_param(query.get("offset"), 0, 0, 1000000),
                    )
                    return 200, {"ok": True, "data": res}, "application/json"

                mtr = re.match(r"^/trainees/(\d+)$", sub)
                if method == "GET" and mtr:
                    det = self.orch.get_trainee_detail(pid, int(mtr.group(1)))
                    if not det:
                        return 404, {"ok": False, "error": "Trainee not found."}, "application/json"
                    return 200, {"ok": True, "data": det}, "application/json"

                mtc = re.match(r"^/trainees/(\d+)/confirm-enrolment$", sub)
                if method == "POST" and mtc:
                    tid = int(mtc.group(1))
                    if "training_track_id" not in body or body["training_track_id"] is None:
                        return 400, {"ok": False, "error": "training_track_id is required."}, "application/json"
                    track_id_int = _parse_strict_int(body["training_track_id"], "training_track_id", min_val=1)
                    supp_ev = None
                    if "supporting_event_id" in body and body["supporting_event_id"] is not None:
                        supp_ev = _parse_strict_int(body["supporting_event_id"], "supporting_event_id", min_val=1)
                    eff_raw = body.get("effective_at")
                    eff_date = _parse_iso_date(eff_raw, "effective_at") if eff_raw is not None and eff_raw != "" else None
                    ok, msg = confirm_trainee_enrolment(
                        self.db,
                        project_id=pid,
                        trainee_id=tid,
                        training_track_id=track_id_int,
                        effective_at=eff_date,
                        supporting_event_id=supp_ev,
                        reviewer_name=_parse_optional_str(body, "reviewer_name", "", max_len=120),
                        reviewer_role=_parse_optional_str(body, "reviewer_role", "", max_len=40).upper(),
                        evidence_summary=_parse_optional_str(body, "evidence_summary", "", max_len=1000),
                        expected_content_hash=_parse_optional_str(body, "content_hash", "", max_len=128),
                        require_authorization=True,
                    )
                    return (200 if ok else 400), {"ok": ok, "message": msg}, "application/json"

                if method == "GET" and sub == "/alerts":
                    return 200, {"ok": True, "data": list_alerts(self.db, pid, status=query.get("status"))}, "application/json"

                if method == "GET" and sub == "/reviews":
                    return 200, {"ok": True, "data": list_review_items(self.db, pid, status=query.get("status"))}, "application/json"

                if method == "GET" and sub == "/events":
                    limit = _int_param(query.get("limit"), 100, 1, 500)
                    with self.db.read() as conn:
                        evs = rows_to_dicts(conn.execute(
                            """
                            SELECT ue.*, sd.logical_name AS source_filename,
                                   (SELECT supporting_quote FROM event_evidence ee WHERE ee.event_id = ue.id LIMIT 1) AS supporting_quote
                            FROM update_events ue LEFT JOIN source_documents sd ON sd.id = ue.source_document_id
                            WHERE ue.project_id = ?
                            ORDER BY ue.id DESC LIMIT ?
                            """,
                            (pid, limit),
                        ).fetchall())
                        for e in evs:
                            e["payload"] = json.loads(e.pop("payload_json") or "{}")
                    return 200, {"ok": True, "data": evs}, "application/json"

                if method == "GET" and sub == "/consents":
                    sk = query.get("skill", "Logic")
                    return 200, {"ok": True, "data": get_consent_summary(self.db, pid, sk)}, "application/json"

                if method == "GET" and sub == "/drafts":
                    return 200, {"ok": True, "data": list_drafts(self.db, pid)}, "application/json"

                if method == "GET" and sub == "/approvals":
                    return 200, {"ok": True, "data": list_approvals(self.db, pid)}, "application/json"

                if method == "GET" and sub == "/ledger":
                    policy = self.db.get_active_policy()
                    return 200, {"ok": True, "data": get_financial_summary(self.db, pid, int(policy.get("abc_approval_threshold_paise", 6000000)))}, "application/json"

                if method == "POST" and sub == "/ledger/adjustment":
                    payer_val = _parse_optional_str(body, "payer", "", max_len=24).upper()
                    if payer_val not in {"ABC", "CLIENT", "TRAINEE"}:
                        return 400, {"ok": False, "error": "Field 'payer' must be one of ABC, CLIENT, TRAINEE."}, "application/json"
                    raw_amt = body.get("amount_paise")
                    if isinstance(raw_amt, bool) or not isinstance(raw_amt, int) or raw_amt == 0:
                        return 400, {"ok": False, "error": "Field 'amount_paise' must be a non-zero integer."}, "application/json"
                    if abs(raw_amt) > 10_000_000_000:
                        return 400, {"ok": False, "error": "Field 'amount_paise' exceeds allowed adjustment bound."}, "application/json"
                    tt_id = _parse_strict_int(body["training_track_id"], "training_track_id", min_val=1) if body.get("training_track_id") is not None else None
                    tr_id = _parse_strict_int(body["trainee_id"], "trainee_id", min_val=1) if body.get("trainee_id") is not None else None
                    eff_raw = body.get("effective_at")
                    eff_date = _parse_iso_date(eff_raw, "effective_at") if eff_raw is not None and eff_raw != "" else None
                    ok, msg, data = record_financial_adjustment(
                        self.db,
                        project_id=pid,
                        payer=payer_val,
                        amount_paise=raw_amt,
                        reason=_parse_optional_str(body, "reason", "", max_len=1000),
                        evidence=_parse_optional_str(body, "evidence", "", max_len=2000),
                        reviewer_name=_parse_optional_str(body, "reviewer_name", "", max_len=120),
                        reviewer_role=_parse_optional_str(body, "reviewer_role", "", max_len=40).upper(),
                        training_track_id=tt_id,
                        trainee_id=tr_id,
                        effective_at=eff_date,
                    )
                    return (200 if ok else 400), {"ok": ok, "message": msg, "data": data}, "application/json"

                if method == "GET" and sub == "/traces":
                    return 200, {
                        "ok": True,
                        "data": list_traces(
                            self.db,
                            pid,
                            limit=_int_param(query.get("limit"), 100, 1, 500),
                            offset=_int_param(query.get("offset"), 0, 0, 100000),
                            agent_name=query.get("agent_name", ""),
                            model_id=query.get("model_id", ""),
                            status=query.get("status", ""),
                            search=query.get("search", ""),
                        ),
                    }, "application/json"

                if method == "GET" and sub == "/report":
                    rep = self.orch.get_final_report(pid)
                    if not rep:
                        return 404, {"ok": False, "error": "Project not found."}, "application/json"
                    return 200, {"ok": True, "data": rep}, "application/json"

            # Review resolution
            mrev = re.match(r"^/api/reviews/(\d+)/resolve$", path)
            if method == "POST" and mrev:
                rid = int(mrev.group(1))
                raw_payload = body.get("payload")
                if raw_payload is not None and not isinstance(raw_payload, dict):
                    return 400, {"ok": False, "error": "Field 'payload' must be a JSON object."}, "application/json"
                ok, msg, data = resolve_review_item(
                    self.db,
                    review_id=rid,
                    action=_parse_optional_str(body, "action", "DISMISS", max_len=64),
                    payload=raw_payload or {},
                    reviewer_name=_parse_optional_str(body, "reviewer_name", "", max_len=120),
                    reviewer_role=_parse_optional_str(body, "reviewer_role", "", max_len=40).upper(),
                    comments=_parse_optional_str(body, "comments", "", max_len=2000),
                )
                if ok:
                    with self.db.read() as conn:
                        rrow = conn.execute("SELECT project_id FROM review_items WHERE id = ?", (rid,)).fetchone()
                        if rrow:
                            proj = conn.execute("SELECT simulated_date FROM projects WHERE id = ?", (rrow["project_id"],)).fetchone()
                            if proj:
                                recalculate_project_states(self.db, int(rrow["project_id"]), proj["simulated_date"], self.db.get_active_policy())
                return (200 if ok else 400), {"ok": ok, "message": msg, "data": data}, "application/json"

            # Draft update, approval, dispatch, export
            mdr = re.match(r"^/api/drafts/(\d+)(?:/(decide|dispatch|export))?$", path)
            if mdr:
                did = int(mdr.group(1))
                sub_d = mdr.group(2)
                if method == "PATCH" and not sub_d:
                    ok, msg, upd = update_draft_content(
                        self.db,
                        did,
                        _parse_optional_str(body, "subject", "", max_len=500),
                        _parse_optional_str(body, "body", "", max_len=20000),
                    )
                    return (200 if ok else 400), {"ok": ok, "message": msg, "data": upd}, "application/json"
                if method == "POST" and sub_d == "decide":
                    dec = _parse_optional_str(body, "decision", "APPROVED", max_len=32).upper()
                    if dec not in VALID_DECISIONS:
                        return 400, {"ok": False, "error": f"Field 'decision' must be one of {sorted(VALID_DECISIONS)}."}, "application/json"
                    ok, msg, upd = decide_draft(
                        self.db, draft_id=did,
                        decision=dec,
                        reviewer_name=_parse_optional_str(body, "reviewer_name", "", max_len=120),
                        reviewer_role=_parse_optional_str(body, "reviewer_role", "", max_len=40).upper(),
                        expected_content_hash=_parse_optional_str(body, "content_hash", "", max_len=128),
                        comments=_parse_optional_str(body, "comments", "", max_len=2000),
                        require_content_hash=True,
                    )
                    return (200 if ok else 400), {"ok": ok, "message": msg, "data": upd}, "application/json"
                if method == "POST" and sub_d == "dispatch":
                    ok, msg, upd = dispatch_approved_draft(self.db, did, auto_send_enabled=self.config.auto_send_enabled)
                    return (200 if ok else 400), {"ok": ok, "message": msg, "data": upd}, "application/json"
                if method == "GET" and sub_d == "export":
                    with self.db.read() as conn:
                        row = conn.execute("SELECT * FROM message_drafts WHERE id = ?", (did,)).fetchone()
                    if not row:
                        return 404, {"ok": False, "error": "Draft not found."}, "application/json"
                    d = dict(row)
                    fmt = query.get("format", "eml").lower()
                    if fmt == "txt":
                        txt = f"To: {d.get('recipient_contact','')}\nSubject: {d.get('subject','')}\nStatus: {d.get('approval_status')}\n\n{d.get('body','')}"
                        return 200, txt, "text/plain; charset=utf-8"
                    return 200, export_draft_eml(d), "message/rfc822; charset=utf-8"

            # Global traces & evaluations
            if method == "GET" and path == "/api/traces":
                pid_q = int(query["project_id"]) if query.get("project_id", "").isdigit() else None
                return 200, {
                    "ok": True,
                    "data": list_traces(
                        self.db,
                        pid_q,
                        limit=_int_param(query.get("limit"), 100, 1, 500),
                        offset=_int_param(query.get("offset"), 0, 0, 100000),
                        agent_name=query.get("agent_name", ""),
                        model_id=query.get("model_id", ""),
                        status=query.get("status", ""),
                        search=query.get("search", ""),
                    ),
                }, "application/json"

            if method == "GET" and path == "/api/evaluation":
                if EVAL_RESULTS_PATH.exists():
                    return 200, {"ok": True, "data": json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))}, "application/json"
                return 200, {"ok": True, "data": None, "message": "No evaluation report generated yet. Run evaluation."}, "application/json"

            if method == "POST" and path == "/api/evaluation/run":
                from relay.evaluation.run_eval import run_evaluation_suite

                inc_scale = _parse_strict_bool(body, "include_scale", False)
                raw_models = body.get("models")
                models_list: Optional[List[str]] = None
                if raw_models is not None:
                    if not isinstance(raw_models, list) or not all(isinstance(x, str) for x in raw_models):
                        return 400, {"ok": False, "error": "Field 'models' must be a list of model name strings."}, "application/json"
                    cleaned_m = [x.strip()[:160] for x in raw_models if x.strip()]
                    models_list = cleaned_m[:6] if cleaned_m else None
                if is_async:
                    p_hash = _compute_payload_hash({"include_scale": inc_scale, "models": models_list})
                    code, payload = self._submit_async_job(
                        project_id=None,
                        job_type="EVALUATION_RUN",
                        step_label="evaluation suite (with scale)" if inc_scale else "evaluation suite",
                        idempotency_key=idem_key,
                        payload_hash=p_hash,
                        work_fn=lambda: {
                            "ok": True,
                            "data": run_evaluation_suite(
                                include_scale_bench=inc_scale,
                                save_path=EVAL_RESULTS_PATH,
                                model_manager=self.mm,
                                models=models_list,
                            ),
                        },
                    )
                    return code, payload, "application/json"
                res = run_evaluation_suite(
                    include_scale_bench=inc_scale,
                    save_path=EVAL_RESULTS_PATH,
                    model_manager=self.mm,
                    models=models_list,
                )
                return 200, {"ok": True, "data": res}, "application/json"

            # Standalone document OCR test route
            if method == "POST" and path == "/api/ocr/extract":
                fname, raw_b = _decode_file_payload(body)
                v = validate_upload_bytes(fname, raw_b, self.config)
                if not v.is_valid:
                    return 400, {"ok": False, "error": v.error_message}, "application/json"
                if v.mime_type == "application/pdf":
                    pages, meta, err = extract_pdf_pages(raw_b, self.config)
                    if err:
                        return 400, {"ok": False, "error": err, "meta": meta}, "application/json"
                    pages = enrich_pdf_pages_with_selective_ocr(raw_b, pages, config=self.config, model_manager=self.mm)
                    return 200, {"ok": True, "data": {"meta": meta, "pages": [p.to_db_dict(0, v.sha256_hash) for p in pages]}}, "application/json"
                if v.mime_type in {"image/png", "image/jpeg"}:
                    pg = ocr_single_image(raw_b, page_number=1, config=self.config, model_manager=self.mm, mode=str(body.get("mode") or "text"))
                    return 200, {"ok": True, "data": {"pages": [pg.to_db_dict(0, v.sha256_hash)]}}, "application/json"
                return 400, {"ok": False, "error": f"OCR endpoint supports PDF, PNG, JPEG (received {v.mime_type})."}, "application/json"

            return 404, {"ok": False, "error": f"Unknown endpoint: {method} {path}"}, "application/json"

        except ValueError as exc:
            return 400, {"ok": False, "error": str(exc)}, "application/json"
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            return 500, {"ok": False, "error": f"Internal error: {exc}"}, "application/json"


def _create_default_router() -> RelayRouter:
    cfg = RelayConfig()
    orch = RelayOrchestrator(config=cfg)
    return RelayRouter(orch)


# Expose genuine FastAPI app when FastAPI is installed
try:
    from fastapi import FastAPI, Request, Response  # type: ignore
    from fastapi.middleware.cors import CORSMiddleware  # type: ignore

    _router_instance = _create_default_router()
    app = FastAPI(title="Relay — Agentic Trainee Operations Coordinator", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:3000", "http://localhost:3000"],
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Requested-With", "Idempotency-Key"],
    )

    @app.api_route("/api/{full_path:path}", methods=["GET", "POST", "PATCH", "DELETE"])
    async def fastapi_catchall(full_path: str, request: Request) -> Response:
        if request.method in {"POST", "PATCH", "PUT", "DELETE"}:
            origin = request.headers.get("origin", "")
            host_hdr = request.headers.get("host", "")
            fwd_hdr = request.headers.get("x-forwarded-host", "")
            if not is_allowed_mutation_origin(origin, host_hdr, fwd_hdr):
                return Response(
                    content=json.dumps({"ok": False, "error": "Blocked cross-origin state-changing request."}),
                    status_code=403,
                    media_type="application/json",
                )
        raw_body = await request.body()
        body_obj: Any = {}
        if raw_body:
            try:
                body_obj = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError:
                return Response(content=json.dumps({"ok": False, "error": "Invalid JSON body."}), status_code=400, media_type="application/json")
            if not isinstance(body_obj, dict):
                return Response(content=json.dumps({"ok": False, "error": "Request body must be a JSON object."}), status_code=400, media_type="application/json")
        query = dict(request.query_params)
        hdrs = dict(request.headers)
        code, payload, ctype = await asyncio.to_thread(
            _router_instance.dispatch, request.method, f"/api/{full_path}", query, body_obj, hdrs
        )
        content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, default=str)
        resp = Response(content=content, status_code=code, media_type=ctype.split(";")[0])
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        if code == 429:
            resp.headers["Retry-After"] = "5"
        return resp

except ImportError:
    app = None  # FastAPI optional; stdlib ThreadingHTTPServer runs cleanly below


def serve_stdlib(host: str = "127.0.0.1", port: int = 8000, router: Optional[RelayRouter] = None) -> None:
    """Zero-dependency loopback HTTP server running the exact same authoritative RelayRouter."""
    active_router = router or _create_default_router()
    max_body = active_router.config.max_file_size_bytes * 2  # allow base64 overhead

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return  # Keep stdout clean; errors logged via stderr

        def _send(self, code: int, payload: Any, ctype: str) -> None:
            raw = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            origin = self.headers.get("Origin", "")
            if origin in {"http://127.0.0.1:3000", "http://localhost:3000"}:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PATCH, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Requested-With, Idempotency-Key")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            if code == 429:
                self.send_header("Retry-After", "5")
            self.end_headers()
            self.wfile.write(raw)

        def _handle(self, method: str) -> None:
            parsed = urllib.parse.urlparse(self.path)
            query = {k: v[-1] for k, v in urllib.parse.parse_qs(parsed.query).items()}
            body_obj: Any = {}
            if method in {"POST", "PATCH", "PUT", "DELETE"}:
                origin = self.headers.get("Origin", "")
                host_hdr = self.headers.get("Host", "")
                fwd_hdr = self.headers.get("X-Forwarded-Host", "")
                if not is_allowed_mutation_origin(origin, host_hdr, fwd_hdr):
                    self._send(403, {"ok": False, "error": "Blocked cross-origin state-changing request."}, "application/json")
                    return
                try:
                    clen = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    self._send(400, {"ok": False, "error": "Invalid Content-Length header."}, "application/json")
                    return
                if clen < 0 or clen > max_body:
                    self._send(413, {"ok": False, "error": "Request body exceeds configured upload limit."}, "application/json")
                    return
                if clen > 0:
                    raw_b = self.rfile.read(clen)
                    try:
                        body_obj = json.loads(raw_b.decode("utf-8"))
                    except json.JSONDecodeError:
                        self._send(400, {"ok": False, "error": "Invalid JSON request body."}, "application/json")
                        return
                    if not isinstance(body_obj, dict):
                        self._send(400, {"ok": False, "error": "Request body must be a JSON object."}, "application/json")
                        return
            hdrs = {k: v for k, v in self.headers.items()}
            code, payload, ctype = active_router.dispatch(method, parsed.path, query, body_obj, hdrs)
            self._send(code, payload, ctype)

        def do_OPTIONS(self) -> None:
            self._send(HTTPStatus.NO_CONTENT, "", "text/plain")

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def do_PATCH(self) -> None:
            self._handle("PATCH")

        def do_DELETE(self) -> None:
            self._handle("DELETE")

    class ReusableServer(ThreadingHTTPServer):
        allow_reuse_address = True

    try:
        server = ReusableServer((host, port), Handler)
    except OSError as exc:
        sys.stderr.write(f"[relay.api] Failed to bind {host}:{port} (port already in use?): {exc}\n")
        sys.exit(1)

    print(f"[relay.api] Listening on http://{host}:{port} (stdlib mode; db={active_router.db.db_path})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    cfg = RelayConfig()
    if app is not None and os.environ.get("RELAY_FORCE_STDLIB") != "1":
        try:
            import uvicorn  # type: ignore

            uvicorn.run(app, host=cfg.backend_host, port=cfg.backend_port, log_level="warning")
        except ImportError:
            serve_stdlib(cfg.backend_host, cfg.backend_port)
    else:
        serve_stdlib(cfg.backend_host, cfg.backend_port)
