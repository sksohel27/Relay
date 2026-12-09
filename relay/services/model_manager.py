"""Process-wide memory-aware local Ollama Model Manager.

Enforces:
- Single shared local Ollama endpoint (loopback-validated by default; cloud disabled).
- Bounded serial inference queue (max 1 active inference & max 1 loaded model by default).
- Automatic installed model discovery via GET /api/tags + POST /api/show with honest compatibility flags.
- Capability-aware `think: false` for reasoning models (with automatic retry if older Ollama rejects `think`).
- Explicit unload (keep_alive=0) ONLY when switching between different models (avoid redundant unload/reload).
- Bounded OOM recovery: reduce num_ctx on the same model first, then optional *installed* fallback model only.
- Safe SQLite-backed inference cache keyed by content, model, digest, prompt, schema, validation,
  context, requirement version, params (including think_mode), and policy version.
- Honest runtime status — NEVER represents offline/fallback responses as live model inference.
"""

from __future__ import annotations

import contextlib
import contextvars
from dataclasses import dataclass, field
import hashlib
import http.client
import io
import json
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from relay.config import RelayConfig, detect_hardware
from relay.database import Database, utc_now_iso


@dataclass
class JobInferenceBudget:
    """Coordinated per-job budget bounding total LLM calls, repair retries, chunking depth, and wall time."""

    max_calls: int = 12
    max_repairs: int = 4
    max_chunk_depth: int = 2
    max_duration_sec: float = 300.0
    calls_used: int = 0
    repairs_used: int = 0
    started_monotonic: float = field(default_factory=time.monotonic)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def elapsed_sec(self) -> float:
        return max(0.0, time.monotonic() - self.started_monotonic)

    def remaining_sec(self) -> float:
        return max(0.0, self.max_duration_sec - self.elapsed_sec())

    def can_call(self) -> Tuple[bool, str]:
        with self._lock:
            if self.calls_used >= self.max_calls:
                return False, f"Job inference call budget exhausted ({self.calls_used}/{self.max_calls} calls)."
            if self.elapsed_sec() >= self.max_duration_sec:
                return False, f"Job inference time budget exhausted ({self.elapsed_sec():.1f}s/{self.max_duration_sec:.0f}s)."
            return True, ""

    def consume_call(self) -> Tuple[bool, str]:
        with self._lock:
            if self.calls_used >= self.max_calls:
                return False, f"Job inference call budget exhausted ({self.calls_used}/{self.max_calls} calls)."
            if self.elapsed_sec() >= self.max_duration_sec:
                return False, f"Job inference time budget exhausted ({self.elapsed_sec():.1f}s/{self.max_duration_sec:.0f}s)."
            self.calls_used += 1
            return True, ""

    def consume_repair(self) -> Tuple[bool, str]:
        with self._lock:
            if self.repairs_used >= self.max_repairs:
                return False, f"Job repair retry budget exhausted ({self.repairs_used}/{self.max_repairs} repairs)."
            if self.calls_used >= self.max_calls:
                return False, f"Job inference call budget exhausted ({self.calls_used}/{self.max_calls} calls)."
            if self.elapsed_sec() >= self.max_duration_sec:
                return False, f"Job inference time budget exhausted ({self.elapsed_sec():.1f}s/{self.max_duration_sec:.0f}s)."
            self.repairs_used += 1
            return True, ""

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "max_calls": self.max_calls,
                "calls_used": self.calls_used,
                "max_repairs": self.max_repairs,
                "repairs_used": self.repairs_used,
                "max_chunk_depth": self.max_chunk_depth,
                "max_duration_sec": self.max_duration_sec,
                "elapsed_sec": round(self.elapsed_sec(), 2),
            }


_JOB_CONFIG_SNAPSHOT: contextvars.ContextVar[Optional[RelayConfig]] = contextvars.ContextVar(
    "_relay_job_config_snapshot",
    default=None,
)
_JOB_INFERENCE_BUDGET: contextvars.ContextVar[Optional[JobInferenceBudget]] = contextvars.ContextVar(
    "_relay_job_inference_budget",
    default=None,
)


_ALLOWED_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

_THINKING_NAME_HINTS = ("qwen3", "deepseek-r1", "qwq", "r1:", "thinking", "o1", "gpt-oss")
_EMBEDDING_NAME_HINTS = ("embed", "nomic-embed", "mxbai-embed", "bge-", "snowflake-arctic-embed", "all-minilm")
_OCR_VISION_NAME_HINTS = ("ocr", "glm-ocr", "deepseek-ocr", "vision", "llava", "minicpm-v", "qwen2-vl", "qwen2.5vl", "qwen3-vl", "moondream", "bakllava", "gemma3", "pixtral", "llama3.2-vision")
_OCR_ONLY_NAME_HINTS = ("glm-ocr", "deepseek-ocr", "got-ocr", "trocr", "nougat")


def _validate_local_ollama_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported Ollama URL scheme: {parsed.scheme}")
    host = (parsed.hostname or "").lower()
    if host not in _ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(f"Non-loopback Ollama host '{host}' blocked to preserve local-only privacy.")
    return url.rstrip("/")


def _sha256_str(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def estimate_tokens(text: str) -> int:
    """Conservative heuristic (~3.5 chars/token) to detect prompt truncation risk before Ollama call."""
    return max(1, int(len(text or "") / 3.5))


def estimate_gbnf_overhead_tokens(json_schema: Any) -> int:
    """Calibrated KV/token reserve for constrained JSON Schema GBNF decoding.

    GBNF grammars run on the CPU sampler state machine rather than occupying full prompt KV slots,
    so reserving raw schema text 1:1 starves num_ctx=2048 runs while still guarding headroom safely.
    """
    if not json_schema:
        return 0
    raw_txt = json_schema if isinstance(json_schema, str) else json.dumps(json_schema)
    raw_tok = estimate_tokens(raw_txt)
    return min(raw_tok, max(96, int(round(raw_tok * 0.25))))


def classify_model_capabilities(
    name: str,
    tag_entry: Optional[Dict[str, Any]] = None,
    show_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Derive factual capabilities and task compatibility strictly from Ollama metadata + model family hints.

    Never invents parameter size, quantization, or context length when absent from Ollama responses.
    """
    low = (name or "").strip().casefold()
    details = (tag_entry or {}).get("details") or {}
    show_details = (show_info or {}).get("details") or {}
    model_info = (show_info or {}).get("model_info") or {}
    raw_caps = (show_info or {}).get("capabilities") or []
    caps_lower = {str(c).strip().casefold() for c in raw_caps if c}

    family = show_details.get("family") or details.get("family")
    families_raw = show_details.get("families") or details.get("families") or []
    families = [str(f) for f in families_raw if f]
    families_low = {f.casefold() for f in families} | ({str(family).casefold()} if family else set())

    param_size = show_details.get("parameter_size") or details.get("parameter_size")
    quant = show_details.get("quantization_level") or details.get("quantization_level")

    # Extract native context length from model_info if Ollama returned it (e.g. `qwen3.context_length`)
    native_ctx: Optional[int] = None
    if isinstance(model_info, dict):
        for k, v in model_info.items():
            if str(k).endswith(".context_length") and isinstance(v, (int, float)) and v > 0:
                native_ctx = int(v)
                break

    is_embedding = (
        ("embedding" in caps_lower and "completion" not in caps_lower)
        or any(h in low for h in _EMBEDDING_NAME_HINTS)
        or any("bert" in f or "nomic" in f for f in families_low)
    )
    is_ocr_only = any(h in low for h in _OCR_ONLY_NAME_HINTS)
    has_vision = (
        "vision" in caps_lower
        or "ocr" in caps_lower
        or any(h in low for h in _OCR_VISION_NAME_HINTS)
        or any(f in {"clip", "mllama", "qwen2vl", "qwen25vl", "glmocr", "llava"} for f in families_low)
        or (isinstance(model_info, dict) and any("vision" in str(k).casefold() or "mmproj" in str(k).casefold() for k in model_info))
    )
    supports_thinking = (
        "thinking" in caps_lower
        or any(h in low for h in _THINKING_NAME_HINTS)
    )
    supports_tools = "tools" in caps_lower
    supports_completion = (not is_embedding) and (
        "completion" in caps_lower or not caps_lower or has_vision
    )

    compatible_text = supports_completion and (not is_embedding) and (not is_ocr_only)
    compatible_ocr = has_vision and (not is_embedding)

    text_reason: Optional[str] = None
    if is_embedding:
        text_reason = "Embedding-only model cannot perform structured chat/JSON generation."
    elif is_ocr_only:
        text_reason = "Dedicated OCR/vision transcription model — use for OCR/Vision selector, not structured brief/event text agents."

    ocr_reason: Optional[str] = None
    if is_embedding:
        ocr_reason = "Embedding-only model cannot process images."
    elif not has_vision:
        ocr_reason = "Text-only model without vision/image capability."

    derived_caps: List[str] = sorted(
        caps_lower
        | ({"vision"} if has_vision else set())
        | ({"ocr"} if is_ocr_only else set())
        | ({"thinking"} if supports_thinking else set())
        | ({"embedding"} if is_embedding else set())
        | ({"completion"} if supports_completion and not is_ocr_only else set())
    )

    return {
        "family": family,
        "families": families,
        "parameter_size": param_size,
        "quantization_level": quant,
        "native_context_length": native_ctx,
        "capabilities": derived_caps,
        "reported_capabilities": sorted(caps_lower),
        "supports_thinking": supports_thinking,
        "supports_vision": has_vision,
        "supports_tools": supports_tools,
        "is_embedding_only": is_embedding,
        "is_ocr_only": is_ocr_only,
        "compatible_text": compatible_text,
        "compatible_fallback": compatible_text,
        "compatible_ocr": compatible_ocr,
        "text_incompatibility_reason": text_reason,
        "ocr_incompatibility_reason": ocr_reason,
        "metadata_source": "ollama_show" if show_info else "ollama_tags",
    }


class OllamaModelManager:
    """Singleton-style coordinator for all local text and OCR inference calls."""

    def __init__(
        self,
        config: RelayConfig,
        db: Optional[Database] = None,
        transport_fn: Optional[Callable[[str, Optional[Dict[str, Any]], int], Dict[str, Any]]] = None,
    ):
        _validate_local_ollama_url(config.ollama_host)
        self.config = config
        self.db = db
        self._transport = transport_fn  # Injectable for deterministic failure-mode tests (OOM, timeout, bad JSON)
        self._serial_lock = threading.Lock()
        self._queue_sem = threading.BoundedSemaphore(max(1, config.max_queue_size))
        self._active_model: Optional[str] = None
        self._in_flight: Optional[Dict[str, Any]] = None
        self._job_snapshots_lock = threading.Lock()
        self._active_job_snapshots: Dict[str, Dict[str, Any]] = {}
        self._model_digests: Dict[str, str] = {}
        self._model_caps_cache: Dict[str, Dict[str, Any]] = {}
        self._think_unsupported_models: set[str] = set()
        self._oom_circuit_until: float = 0.0
        self._last_health: Optional[Dict[str, Any]] = None
        self._http_pool_lock = threading.Lock()
        self._http_pool: Dict[Tuple[str, str, int], http.client.HTTPConnection] = {}
        self._cache_writes_since_prune: int = 0
        self._max_cache_rows: int = 2000
        self._stats: Dict[str, Any] = {
            "total_calls": 0,
            "live_calls": 0,
            "cache_hits": 0,
            "model_switches": 0,
            "unloads_issued": 0,
            "oom_events": 0,
            "oom_recoveries": 0,
            "timeouts": 0,
            "offline_errors": 0,
            "budget_exhausted": 0,
            "http_pool_reuses": 0,
        }

    @property
    def active_config(self) -> RelayConfig:
        """Return the active job's immutable config snapshot if bound, else live config."""
        return _JOB_CONFIG_SNAPSHOT.get() or self.config

    @property
    def active_budget(self) -> Optional[JobInferenceBudget]:
        """Return the active job's coordinated inference budget if bound."""
        return _JOB_INFERENCE_BUDGET.get()

    @property
    def active_job_configurations(self) -> Dict[str, Dict[str, Any]]:
        with self._job_snapshots_lock:
            return {k: dict(v) for k, v in self._active_job_snapshots.items()}

    @contextlib.contextmanager
    def use_job_budget(self, budget: Optional[JobInferenceBudget] = None) -> Iterator[JobInferenceBudget]:
        """Bind a coordinated JobInferenceBudget to the current execution context."""
        b = budget or JobInferenceBudget()
        tok = _JOB_INFERENCE_BUDGET.set(b)
        try:
            yield b
        finally:
            _JOB_INFERENCE_BUDGET.reset(tok)

    @contextlib.contextmanager
    def use_job_config_snapshot(
        self,
        snapshot: Optional[RelayConfig] = None,
        *,
        job_id: Optional[str] = None,
        budget: Optional[JobInferenceBudget] = None,
    ) -> Iterator[RelayConfig]:
        """Bind an immutable RelayConfig snapshot (and optional JobInferenceBudget) to the current job context."""
        snap = snapshot or self.config.snapshot()
        key = job_id or f"ctx_{threading.get_ident()}"
        token = _JOB_CONFIG_SNAPSHOT.set(snap)
        budget_token = _JOB_INFERENCE_BUDGET.set(budget) if budget is not None else None
        with self._job_snapshots_lock:
            self._active_job_snapshots[key] = {
                "job_id": key,
                "effective_models": snap.effective_models_dict(),
                "text_context_length": snap.text_context_length,
                "low_memory_context_length": snap.low_memory_context_length,
                "hardware_mode": snap.hardware_mode,
                "resource_preset": snap.resource_preset,
                "started_at": utc_now_iso(),
            }
        try:
            yield snap
        finally:
            if budget_token is not None:
                _JOB_INFERENCE_BUDGET.reset(budget_token)
            _JOB_CONFIG_SNAPSHOT.reset(token)
            with self._job_snapshots_lock:
                self._active_job_snapshots.pop(key, None)

    @property
    def in_flight_status(self) -> Optional[Dict[str, Any]]:
        return dict(self._in_flight) if self._in_flight else None

    def close_connections(self) -> None:
        """Close any pooled persistent HTTP keep-alive connections cleanly."""
        with self._http_pool_lock:
            for conn in self._http_pool.values():
                try:
                    conn.close()
                except Exception:
                    pass
            self._http_pool.clear()

    def _http_json(self, path: str, payload: Optional[Dict[str, Any]] = None, timeout: int = 5) -> Dict[str, Any]:
        if self._transport is not None:
            return self._transport(path, payload, timeout)
        base = _validate_local_ollama_url(self.active_config.effective_ollama_url())
        parsed = urllib.parse.urlparse(base)
        scheme = parsed.scheme or "http"
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if scheme == "https" else 80)
        base_path = parsed.path.rstrip("/")
        full_path = f"{base_path}{path}"
        url = f"{base}{path}"
        method = "POST" if payload is not None else "GET"
        data_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Connection": "keep-alive",
        }
        pool_key = (scheme, host, port)

        last_exc: Optional[Exception] = None
        for attempt in range(2):
            conn: Optional[http.client.HTTPConnection] = None
            reused = False
            with self._http_pool_lock:
                conn = self._http_pool.pop(pool_key, None)
            if conn is not None:
                reused = True
                try:
                    conn.timeout = timeout
                    if conn.sock is not None:
                        conn.sock.settimeout(timeout)
                except Exception:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    conn = None
                    reused = False
            if conn is None:
                conn_cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
                conn = conn_cls(host, port, timeout=timeout)

            try:
                conn.request(method, full_path, body=data_bytes, headers=headers)
                resp = conn.getresponse()
                raw_bytes = resp.read()
                status = int(resp.status)
                reason = str(resp.reason or "")
                conn_hdr = str(resp.getheader("Connection") or "").lower()
                if conn_hdr == "close":
                    conn.close()
                else:
                    with self._http_pool_lock:
                        old = self._http_pool.get(pool_key)
                        self._http_pool[pool_key] = conn
                    if old is not None and old is not conn:
                        try:
                            old.close()
                        except Exception:
                            pass
                if reused:
                    self._stats["http_pool_reuses"] += 1

                if status >= 400:
                    raise urllib.error.HTTPError(
                        url=url,
                        code=status,
                        msg=reason,
                        hdrs=resp.headers,
                        fp=io.BytesIO(raw_bytes),
                    )
                raw_str = raw_bytes.decode("utf-8", errors="replace")
                return json.loads(raw_str) if raw_str.strip() else {}
            except urllib.error.HTTPError:
                raise
            except (http.client.RemoteDisconnected, http.client.BadStatusLine, http.client.CannotSendRequest, BrokenPipeError, ConnectionResetError) as exc:
                try:
                    conn.close()
                except Exception:
                    pass
                last_exc = exc
                if attempt == 0:
                    continue
                raise urllib.error.URLError(exc) from exc
            except (TimeoutError, socket.timeout):
                try:
                    conn.close()
                except Exception:
                    pass
                raise
            except OSError as exc:
                try:
                    conn.close()
                except Exception:
                    pass
                raise urllib.error.URLError(exc) from exc
        if last_exc is not None:
            raise urllib.error.URLError(last_exc) from last_exc
        return {}

    def _model_supports_thinking(self, model_name: str) -> bool:
        if model_name in self._think_unsupported_models:
            return False
        cached = self._model_caps_cache.get(model_name)
        if cached is not None:
            return bool(cached.get("supports_thinking"))
        low = (model_name or "").casefold()
        return any(h in low for h in _THINKING_NAME_HINTS)

    def inspect_model_show(self, model_name: str) -> Optional[Dict[str, Any]]:
        """Query POST /api/show for factual model metadata/capabilities (never fails hard)."""
        try:
            resp = self._http_json("/api/show", {"name": model_name}, timeout=3)
            if isinstance(resp, dict) and resp:
                return resp
        except Exception:
            pass
        return None

    def discover_models(self, *, include_show: bool = True) -> Dict[str, Any]:
        """Discover installed Ollama models via GET /api/tags, GET /api/ps, and optional POST /api/show."""
        t0 = time.monotonic()
        result: Dict[str, Any] = {
            "ollama_status": "offline",
            "ollama_url": self.config.effective_ollama_url(),
            "ollama_version": None,
            "models": [],
            "loaded_models": [],
            "gpu_offload_active": False,
            "gpu_vram_used_by_ollama_mb": 0.0,
            "configured": {
                "text_model": self.config.text_model,
                "ocr_model": self.config.ocr_model,
                "fallback_model": self.config.fallback_model,
                "planner_model": self.config.planner_model,
                "extractor_model": self.config.extractor_model,
                "drafter_model": self.config.drafter_model,
            },
            "checked_at": utc_now_iso(),
            "probe_ms": 0,
            "error": None,
            "in_flight": self.in_flight_status,
        }
        try:
            ver = self._http_json("/api/version", None, timeout=2)
            result["ollama_version"] = ver.get("version")
            tags = self._http_json("/api/tags", None, timeout=4)
            raw_models = tags.get("models") or []

            loaded_map: Dict[str, Dict[str, Any]] = {}
            loaded_list: List[Dict[str, Any]] = []
            try:
                ps = self._http_json("/api/ps", None, timeout=2)
                for x in (ps.get("models") or []):
                    lname = str(x.get("name", ""))
                    size_mb = round(int(x.get("size", 0)) / (1024 * 1024), 1)
                    vram_mb = round(int(x.get("size_vram", 0)) / (1024 * 1024), 1)
                    entry = {
                        "name": lname,
                        "size_mb": size_mb,
                        "size_vram_mb": vram_mb,
                        "gpu_offload_pct": round((vram_mb / size_mb) * 100.0, 1) if size_mb > 0 and vram_mb > 0 else 0.0,
                        "expires_at": x.get("expires_at"),
                    }
                    loaded_list.append(entry)
                    loaded_map[lname] = entry
                if loaded_list:
                    self._active_model = loaded_list[0]["name"]
            except Exception:
                pass

            result["loaded_models"] = loaded_list
            total_vram = sum(float(x.get("size_vram_mb") or 0.0) for x in loaded_list)
            result["gpu_vram_used_by_ollama_mb"] = round(total_vram, 1)
            result["gpu_offload_active"] = total_vram > 0.0

            discovered: List[Dict[str, Any]] = []
            for m in raw_models:
                name = str(m.get("name", ""))
                if not name:
                    continue
                digest = str(m.get("digest", ""))
                if digest:
                    self._model_digests[name] = digest
                size_bytes = int(m.get("size", 0) or 0)
                show_info = self.inspect_model_show(name) if include_show else None
                caps = classify_model_capabilities(name, m, show_info)
                self._model_caps_cache[name] = caps
                loaded_entry = loaded_map.get(name)
                discovered.append({
                    "name": name,
                    "size_bytes": size_bytes,
                    "size_mb": round(size_bytes / (1024 * 1024), 1),
                    "size_gb": round(size_bytes / (1024 * 1024 * 1024), 2),
                    "digest": digest[:16] if digest else "",
                    "full_digest": digest,
                    "modified_at": m.get("modified_at"),
                    "installed": True,
                    "loaded": loaded_entry is not None,
                    "loaded_info": loaded_entry,
                    "selected_as": [
                        role for role, val in (
                            ("primary_text", self.config.text_model),
                            ("ocr", self.config.ocr_model),
                            ("fallback", self.config.fallback_model),
                            ("planner_override", self.config.planner_model),
                            ("extractor_override", self.config.extractor_model),
                            ("drafter_override", self.config.drafter_model),
                        ) if val and self._match_installed(val, {name})
                    ],
                    **caps,
                })

            result["models"] = discovered
            result["ollama_status"] = "online"
        except Exception as exc:
            result["ollama_status"] = "offline"
            result["error"] = str(exc)[:220]
        result["probe_ms"] = int((time.monotonic() - t0) * 1000)
        return result

    def check_health(self, force: bool = True) -> Dict[str, Any]:
        """Inspect local Ollama runtime, version, installed models, digests, and currently loaded models."""
        if not force and self._last_health is not None:
            return self._last_health
        t0 = time.monotonic()
        hw = detect_hardware()
        info: Dict[str, Any] = {
            "ollama_status": "offline",
            "ollama_url": self.config.effective_ollama_url(),
            "ollama_version": None,
            "installed_models": [],
            "loaded_models": [],
            "gpu_offload_active": False,
            "gpu_vram_used_by_ollama_mb": 0.0,
            "configured": {
                "text_model": self.config.text_model,
                "ocr_model": self.config.ocr_model,
                "fallback_model": self.config.fallback_model,
                "alt_light_model": self.config.alt_light_model,
                "planner_model": self.config.planner_model,
                "extractor_model": self.config.extractor_model,
                "drafter_model": self.config.drafter_model,
            },
            "text_model_ready": False,
            "ocr_model_ready": False,
            "fallback_model_ready": False,
            "planner_model_ready": False,
            "extractor_model_ready": False,
            "drafter_model_ready": False,
            "fallback_model_configured": bool(self.config.fallback_model),
            "model_verification_status": "UNVERIFIED_OLLAMA_OFFLINE"
            if getattr(self.config, "unverified_model_preferences", None)
            else "OFFLINE_UNVERIFIED",
            "applied_models": self.config.applied_models_dict()
            if hasattr(self.config, "applied_models_dict")
            else {},
            "saved_preferences": self.config.model_slots_dict()
            if hasattr(self.config, "model_slots_dict")
            else {},
            "verified_configuration": self.config.applied_models_dict()
            if hasattr(self.config, "applied_models_dict")
            else {},
            "effective_configuration": self.config.effective_models_dict()
            if hasattr(self.config, "effective_models_dict")
            else {},
            "pending_configuration": dict(getattr(self.config, "unverified_model_preferences", {}) or {}),
            "active_job_configuration": self.active_job_configurations,
            "unverified_preferences": dict(getattr(self.config, "unverified_model_preferences", {}) or {}),
            "model_validation_errors": [],
            "cloud_enabled": self.config.cloud_enabled,
            "auto_send_enabled": self.config.auto_send_enabled,
            "allow_deterministic_fallback": self.config.allow_deterministic_fallback,
            "think_mode": self.config.think_mode,
            "hardware_mode": self.config.hardware_mode,
            "resource_preset": self.config.resource_preset,
            "in_flight": self.in_flight_status,
            "hardware": hw,
            "stats": dict(self._stats),
            "checked_at": utc_now_iso(),
            "probe_ms": 0,
            "error": None,
            "recovery_hint": None,
        }
        try:
            ver = self._http_json("/api/version", None, timeout=2)
            info["ollama_version"] = ver.get("version")
            tags = self._http_json("/api/tags", None, timeout=3)
            models = tags.get("models") or []
            installed = []
            for m in models:
                name = str(m.get("name", ""))
                digest = str(m.get("digest", ""))
                if name and digest:
                    self._model_digests[name] = digest
                caps = self._model_caps_cache.get(name) or classify_model_capabilities(name, m, None)
                installed.append({
                    "name": name,
                    "size_mb": round(int(m.get("size", 0) or 0) / (1024 * 1024), 1),
                    "size_gb": round(int(m.get("size", 0) or 0) / (1024 * 1024 * 1024), 2),
                    "digest": digest[:16],
                    "parameter_size": (m.get("details") or {}).get("parameter_size"),
                    "quantization_level": (m.get("details") or {}).get("quantization_level"),
                    "family": (m.get("details") or {}).get("family"),
                    "compatible_text": caps["compatible_text"],
                    "compatible_ocr": caps["compatible_ocr"],
                    "supports_thinking": caps["supports_thinking"],
                })
            info["installed_models"] = installed
            installed_by_name = {m["name"]: m for m in installed}
            names = set(installed_by_name.keys())

            def _resolve_installed(target: str) -> Optional[Dict[str, Any]]:
                if not target:
                    return None
                if target in installed_by_name:
                    return installed_by_name[target]
                if ":" not in target and f"{target}:latest" in installed_by_name:
                    return installed_by_name[f"{target}:latest"]
                return None

            tm_entry = _resolve_installed(self.config.text_model)
            om_entry = _resolve_installed(self.config.ocr_model)
            fm_entry = _resolve_installed(self.config.fallback_model) if self.config.fallback_model else None
            pm_entry = _resolve_installed(self.config.planner_model) if self.config.planner_model else tm_entry
            em_entry = _resolve_installed(self.config.extractor_model) if self.config.extractor_model else tm_entry
            dm_entry = _resolve_installed(self.config.drafter_model) if self.config.drafter_model else tm_entry

            info["text_model_ready"] = bool(tm_entry and tm_entry.get("compatible_text"))
            info["ocr_model_ready"] = bool(om_entry and om_entry.get("compatible_ocr"))
            info["fallback_model_ready"] = bool(fm_entry and fm_entry.get("compatible_text"))
            info["planner_model_ready"] = bool(pm_entry and pm_entry.get("compatible_text"))
            info["extractor_model_ready"] = bool(em_entry and em_entry.get("compatible_text"))
            info["drafter_model_ready"] = bool(dm_entry and dm_entry.get("compatible_text"))

            slot_issues: List[str] = []
            checks = [
                ("text_model", self.config.text_model, tm_entry, "compatible_text", True),
                ("ocr_model", self.config.ocr_model, om_entry, "compatible_ocr", True),
                ("fallback_model", self.config.fallback_model, fm_entry, "compatible_text", False),
                ("planner_model", self.config.planner_model, pm_entry, "compatible_text", False),
                ("extractor_model", self.config.extractor_model, em_entry, "compatible_text", False),
                ("drafter_model", self.config.drafter_model, dm_entry, "compatible_text", False),
            ]
            for sname, sval, sentry, cap_key, req in checks:
                if not sval and not req:
                    continue
                if not sval and req:
                    slot_issues.append(f"{sname}: not configured")
                elif not sentry:
                    slot_issues.append(f"{sname}='{sval}' is not installed in Ollama")
                elif not sentry.get(cap_key):
                    slot_issues.append(f"{sname}='{sval}' is incompatible for its assigned role")

            info["model_validation_errors"] = slot_issues
            info["model_verification_status"] = "VERIFIED_ONLINE" if not slot_issues else "UNAVAILABLE_ONLINE"

            try:
                ps = self._http_json("/api/ps", None, timeout=2)
                loaded = [
                    {
                        "name": str(x.get("name", "")),
                        "size_mb": round(int(x.get("size", 0) or 0) / (1024 * 1024), 1),
                        "size_vram_mb": round(int(x.get("size_vram", 0) or 0) / (1024 * 1024), 1),
                    }
                    for x in (ps.get("models") or [])
                ]
                info["loaded_models"] = loaded
                total_vram = sum(float(x.get("size_vram_mb") or 0.0) for x in loaded)
                info["gpu_vram_used_by_ollama_mb"] = round(total_vram, 1)
                info["gpu_offload_active"] = total_vram > 0.0
                if loaded:
                    self._active_model = loaded[0]["name"]
            except Exception:
                pass

            info["ollama_status"] = "online"
            if slot_issues:
                info["recovery_hint"] = (
                    "Missing or incompatible configured model(s) in Ollama: "
                    + "; ".join(slot_issues)
                    + ". Select a compatible installed model in Settings or install via `ollama pull <model>`."
                )
        except Exception as exc:
            info["ollama_status"] = "offline"
            info["error"] = str(exc)[:200]
            info["recovery_hint"] = (
                f"Start local Ollama on {self.config.effective_ollama_url()} with installed models "
                f"'{self.config.text_model}' and '{self.config.ocr_model}'. "
                "Deterministic CSV parsing, rule checks, ledger, and fallback templates remain operational."
            )
        info["probe_ms"] = int((time.monotonic() - t0) * 1000)
        self._last_health = info
        return info

    @staticmethod
    def _match_installed(target: str, installed: set[str]) -> bool:
        if not target:
            return False
        if target in installed:
            return True
        if ":" not in target and f"{target}:latest" in installed:
            return True
        return False

    def validate_model_selection(self, model_assignments: Dict[str, str]) -> Dict[str, Any]:
        """Validate selected models against live installed Ollama inventory and task compatibility.

        Returns:
          {
            "online": bool,
            "ok": bool,
            "errors": [...],
            "warnings": [...],
            "resolved": {slot: canonical_name},
            "discovery": <discover_models result>,
          }
        """
        non_empty = {k: str(v or "").strip() for k, v in model_assignments.items() if str(v or "").strip()}
        if not non_empty:
            return {"online": False, "ok": True, "errors": [], "warnings": [], "resolved": {}, "discovery": None}

        disc = self.discover_models(include_show=True)
        online = disc.get("ollama_status") == "online"
        errors: List[str] = []
        warnings: List[str] = []
        resolved: Dict[str, str] = {}

        if online:
            by_name = {str(m["name"]): m for m in (disc.get("models") or [])}
            for slot, raw_name in non_empty.items():
                matched = by_name.get(raw_name)
                if matched is None and ":" not in raw_name:
                    matched = by_name.get(f"{raw_name}:latest")
                if matched is None:
                    errors.append(
                        f"Selected {slot} '{raw_name}' is not installed in Ollama. "
                        "Choose an installed model or run `ollama pull` first."
                    )
                    continue
                canonical = str(matched["name"])
                if slot == "ocr_model":
                    if not matched.get("compatible_ocr"):
                        reason = matched.get("ocr_incompatibility_reason") or "Model does not support vision/OCR."
                        errors.append(f"Selected ocr_model '{canonical}' is incompatible with OCR tasks: {reason}")
                        continue
                else:
                    if not matched.get("compatible_text"):
                        reason = matched.get("text_incompatibility_reason") or "Model does not support structured text tasks."
                        errors.append(f"Selected {slot} '{canonical}' is incompatible with text agent tasks: {reason}")
                        continue
                resolved[slot] = canonical
        else:
            # Offline static heuristic guard against obviously wrong task categories / malformed model names
            for slot, raw_name in non_empty.items():
                if any(ch.isspace() for ch in raw_name):
                    errors.append(f"Selected {slot} '{raw_name}' is not a valid Ollama model identifier.")
                    continue
                caps = classify_model_capabilities(raw_name)
                if slot == "ocr_model":
                    if caps.get("is_embedding_only"):
                        errors.append(f"Selected ocr_model '{raw_name}' appears to be an embedding model, incompatible with OCR.")
                        continue
                else:
                    if caps.get("is_embedding_only") or caps.get("is_ocr_only"):
                        reason = caps.get("text_incompatibility_reason") or "Incompatible with structured text agents."
                        errors.append(f"Selected {slot} '{raw_name}' is incompatible with text tasks: {reason}")
                        continue
                resolved[slot] = raw_name
                warnings.append(
                    f"Ollama is offline: '{raw_name}' ({slot}) recorded as an unverified preference and is NOT installed or ready; previously applied model configuration remains preserved until verified online."
                )

        return {
            "online": online,
            "ok": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "resolved": resolved,
            "discovery": disc,
        }

    def unload_model(self, model_name: Optional[str] = None, *, force: bool = False) -> bool:
        if self._in_flight is not None and not force:
            return False
        target = model_name or self._active_model
        if not target:
            # Best-effort check of /api/ps to unload whatever is currently resident
            try:
                ps = self._http_json("/api/ps", None, timeout=2)
                models = ps.get("models") or []
                if not models:
                    return True
                all_ok = True
                for m in models:
                    nm = str(m.get("name", ""))
                    if nm:
                        all_ok = self.unload_model(nm, force=force) and all_ok
                return all_ok
            except Exception:
                return True
        try:
            self._http_json("/api/generate", {"model": target, "prompt": "", "keep_alive": 0}, timeout=10)
            self._stats["unloads_issued"] += 1
            if self._active_model == target:
                self._active_model = None
            return True
        except Exception:
            return False

    def _ensure_single_loaded_model(self, desired_model: str) -> None:
        """Unload the previous model ONLY when switching to a DIFFERENT model."""
        cfg = self.active_config
        if cfg.ollama_max_loaded_models <= 1 and self._active_model and self._active_model != desired_model:
            self.unload_model(self._active_model, force=True)
            self._stats["model_switches"] += 1

    def test_model_inference(self, model_name: str, task_type: str = "text") -> Dict[str, Any]:
        """Run a lightweight real verification call against an installed local Ollama model."""
        target = (model_name or "").strip()
        if not target:
            return {"ok": False, "error": "Model name is required."}
        t0 = time.monotonic()

        # Respect active-job and memory protections: never run test inference or evict loaded models mid-job
        active_jobs = self.active_job_configurations
        if self._in_flight is not None or active_jobs or getattr(self, "_active_inferences", 0) > 0:
            return {
                "ok": False,
                "status": "ACTIVE_JOB_IN_PROGRESS",
                "model": target,
                "requested_model": target,
                "task_type": task_type,
                "error": (
                    "Cannot run model inference test while an active job or inference is running. "
                    "Wait for completion to preserve memory limits and active-job configuration."
                ),
                "in_flight": self.in_flight_status,
                "active_jobs": list(active_jobs.keys()),
                "duration_ms": int((time.monotonic() - t0) * 1000),
            }

        disc = self.discover_models(include_show=True)
        if disc["ollama_status"] != "online":
            return {
                "ok": False,
                "status": "OLLAMA_OFFLINE",
                "model": target,
                "requested_model": target,
                "error": disc.get("error") or "Local Ollama server is offline.",
                "duration_ms": int((time.monotonic() - t0) * 1000),
            }
        found = next((m for m in disc["models"] if self._match_installed(target, {m["name"]})), None)
        if not found:
            return {
                "ok": False,
                "status": "MODEL_NOT_INSTALLED",
                "model": target,
                "requested_model": target,
                "error": f"Model '{target}' is not installed in Ollama.",
                "duration_ms": int((time.monotonic() - t0) * 1000),
            }
        if task_type == "ocr":
            if not found.get("compatible_ocr"):
                return {
                    "ok": False,
                    "status": "INCOMPATIBLE_MODEL",
                    "model": found["name"],
                    "requested_model": found["name"],
                    "error": found.get("ocr_incompatibility_reason") or "Model does not report vision/OCR capability.",
                    "duration_ms": int((time.monotonic() - t0) * 1000),
                }
            # Tiny 1x1 valid white PNG to verify image endpoint responds without mutating shared config
            tiny_png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/AAX+Av4N70a4AAAAAElFTkSuQmCC"
            res = self.generate_ocr(
                image_b64=tiny_png_b64,
                prompt="Reply OK if image received.",
                model_override=found["name"],
            )
            actual_model = str(res.get("model_id") or found["name"])
            return {
                "ok": bool(res.get("ok")),
                "status": "READY" if res.get("ok") else res.get("error_category", "FAILED"),
                "model": actual_model,
                "model_id": actual_model,
                "requested_model": found["name"],
                "task_type": "ocr",
                "response_preview": str(res.get("text") or "")[:120],
                "context_length": res.get("context_length"),
                "load_duration_ms": res.get("load_duration_ms"),
                "error": res.get("error_message"),
                "duration_ms": int((time.monotonic() - t0) * 1000),
                "metadata": found,
            }

        if not found.get("compatible_text"):
            return {
                "ok": False,
                "status": "INCOMPATIBLE_MODEL",
                "model": found["name"],
                "requested_model": found["name"],
                "error": found.get("text_incompatibility_reason") or "Model is incompatible with structured text tasks.",
                "duration_ms": int((time.monotonic() - t0) * 1000),
            }

        schema = {
            "type": "object",
            "properties": {"status": {"type": "string"}},
            "required": ["status"],
        }
        res = self.chat_structured(
            task_name="drafter",
            system_prompt="Return ONLY valid JSON: {\"status\": \"ok\"}.",
            user_prompt="Ping test.",
            json_schema=schema,
            prompt_version="ping.v1",
            schema_version="ping.v1",
            use_cache=False,
            model_override=found["name"],
        )
        actual_model = str(res.get("model_id") or found["name"])
        return {
            "ok": bool(res.get("ok")),
            "status": "READY" if res.get("ok") else res.get("error_category", "FAILED"),
            "model": actual_model,
            "model_id": actual_model,
            "requested_model": found["name"],
            "task_type": "text",
            "response_preview": str(res.get("content") or "")[:120],
            "think_mode_sent": res.get("think_mode_sent"),
            "context_length": res.get("context_length"),
            "load_duration_ms": res.get("load_duration_ms"),
            "duration_ms": int((time.monotonic() - t0) * 1000),
            "error": res.get("error_message"),
            "metadata": found,
        }

    def _build_cache_key(
        self,
        *,
        source_hash: str,
        model_id: str,
        model_digest: str,
        prompt_version: str,
        schema_version: str,
        validation_version: str,
        context_hash: str,
        requirement_version: str,
        params_hash: str,
        policy_version: str,
    ) -> str:
        raw = "|".join([
            source_hash,
            model_id,
            model_digest,
            prompt_version,
            schema_version,
            validation_version,
            context_hash,
            requirement_version,
            params_hash,
            policy_version,
        ])
        return _sha256_str(raw)

    def _cache_get(self, key: str) -> Optional[Dict[str, Any]]:
        if not self.db:
            return None
        try:
            with self.db.read() as conn:
                row = conn.execute("SELECT response_json FROM inference_cache WHERE cache_key = ?", (key,)).fetchone()
                if row:
                    return json.loads(row["response_json"])
        except Exception:
            return None
        return None

    def _cache_put(
        self,
        *,
        key: str,
        source_hash: str,
        model_id: str,
        model_digest: str,
        prompt_version: str,
        schema_version: str,
        context_hash: str,
        params_hash: str,
        policy_version: str,
        response: Dict[str, Any],
    ) -> None:
        if not self.db:
            return
        try:
            with self.db.write() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO inference_cache
                    (cache_key, source_hash, model_id, model_digest, prompt_version, schema_version, context_hash, params_hash, policy_version, response_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (key, source_hash, model_id, model_digest, prompt_version, schema_version, context_hash, params_hash, policy_version, json.dumps(response), utc_now_iso()),
                )
                self._cache_writes_since_prune += 1
                if self._cache_writes_since_prune >= 50:
                    self._cache_writes_since_prune = 0
                    conn.execute(
                        """
                        DELETE FROM inference_cache
                        WHERE cache_key NOT IN (
                            SELECT cache_key FROM inference_cache ORDER BY created_at DESC LIMIT ?
                        )
                        """,
                        (self._max_cache_rows,),
                    )
        except Exception:
            pass

    def commit_validated_cache(self, response: Dict[str, Any]) -> bool:
        """Persist an inference response to SQLite cache ONLY after downstream schema & evidence verification."""
        if not self.db or not isinstance(response, dict) or not response.get("ok"):
            return False
        if response.get("cache_hit") or response.get("output_truncated"):
            return False
        meta = response.get("_cache_entry")
        if not isinstance(meta, dict):
            return False
        clean_resp = {k: v for k, v in response.items() if k != "_cache_entry"}
        self._cache_put(
            key=str(meta["key"]),
            source_hash=str(meta["source_hash"]),
            model_id=str(meta["model_id"]),
            model_digest=str(meta["model_digest"]),
            prompt_version=str(meta["prompt_version"]),
            schema_version=str(meta["schema_version"]),
            context_hash=str(meta["context_hash"]),
            params_hash=str(meta["params_hash"]),
            policy_version=str(meta["policy_version"]),
            response=clean_resp,
        )
        return True

    def _build_ollama_options(self, *, num_ctx: int, num_predict: int, temperature: float) -> Dict[str, Any]:
        cfg = self.active_config
        opts: Dict[str, Any] = {
            "temperature": temperature,
            "num_ctx": int(num_ctx),
            "num_predict": int(num_predict),
        }
        if cfg.num_gpu is not None:
            opts["num_gpu"] = int(cfg.num_gpu)
        elif cfg.hardware_mode == "cpu":
            opts["num_gpu"] = 0
        if cfg.num_thread is not None:
            opts["num_thread"] = int(cfg.num_thread)
        if cfg.top_p is not None:
            opts["top_p"] = float(cfg.top_p)
        if cfg.top_k is not None:
            opts["top_k"] = int(cfg.top_k)
        if cfg.repeat_penalty is not None:
            opts["repeat_penalty"] = float(cfg.repeat_penalty)
        if cfg.seed is not None:
            opts["seed"] = int(cfg.seed)
        return opts

    @staticmethod
    def _is_think_unsupported_error(code: int, body: str) -> bool:
        if code != 400:
            return False
        low = (body or "").casefold()
        return "think" in low and ("unknown" in low or "invalid" in low or "unsupported" in low or "does not support" in low)

    @staticmethod
    def _is_oom_error(text: str, code: int = 0) -> bool:
        low = (text or "").casefold()
        return code == 507 or "out of memory" in low or "requires more system memory" in low or "not enough memory" in low or "cuda error" in low or "oom" in low or "memory" in low

    def _next_reduced_ctx(self, current_ctx: int) -> Optional[int]:
        """Step context length downward safely during bounded OOM recovery."""
        ladder = [4096, 3072, 2048, 1536, 1024]
        for step in ladder:
            if step < current_ctx:
                return step
        return None

    def chat_structured(
        self,
        *,
        task_name: str,
        system_prompt: str,
        user_prompt: str,
        json_schema: Dict[str, Any],
        prompt_version: str,
        schema_version: str,
        validation_version: str = "val.v2",
        requirement_version: str = "",
        source_hash: str = "",
        context_hash: str = "",
        policy_version: str = "",
        use_cache: bool = True,
        model_override: Optional[str] = None,
        max_output_tokens_override: Optional[int] = None,
        defer_cache_write: bool = False,
    ) -> Dict[str, Any]:
        """Execute a bounded, serialized structured JSON chat call against local Ollama."""
        self._stats["total_calls"] += 1
        cfg = self.active_config
        budget = cfg.budget_for(task_name)
        target_model = cfg.model_for_task(task_name, explicit_override=model_override)
        digest = self._model_digests.get(target_model, "")
        num_predict = int(max_output_tokens_override or budget.max_output_tokens)
        want_think_param = self._model_supports_thinking(target_model)
        think_val = bool(cfg.think_mode)

        params = {
            "temperature": cfg.temperature,
            "num_ctx": budget.context_length,
            "num_predict": num_predict,
            "hardware_mode": cfg.hardware_mode,
            "think_mode": think_val,
            "top_p": cfg.top_p,
            "top_k": cfg.top_k,
            "repeat_penalty": cfg.repeat_penalty,
            "seed": cfg.seed,
            "num_gpu": cfg.num_gpu if cfg.num_gpu is not None else (0 if cfg.hardware_mode == "cpu" else None),
            "num_thread": cfg.num_thread,
        }

        params_hash = _sha256_str(json.dumps(params, sort_keys=True))
        src_h = source_hash or _sha256_str(user_prompt)
        ctx_h = context_hash or _sha256_str(system_prompt)
        cache_key = self._build_cache_key(
            source_hash=src_h,
            model_id=target_model,
            model_digest=digest,
            prompt_version=prompt_version,
            schema_version=schema_version,
            validation_version=validation_version,
            context_hash=ctx_h,
            requirement_version=requirement_version,
            params_hash=params_hash,
            policy_version=policy_version,
        )

        # Pre-inference token-budget enforcement: NEVER submit requests exceeding configured context_length!
        est_in = estimate_tokens(system_prompt + user_prompt)
        raw_schema_toks = estimate_tokens(json.dumps(json_schema))
        schema_reserve = estimate_gbnf_overhead_tokens(json_schema)
        est_total = est_in + schema_reserve + num_predict
        if est_total > budget.context_length:
            return {
                "ok": False,
                "error_category": "CONTEXT_BUDGET_EXCEEDED",
                "error_message": (
                    f"Request exceeds configured context budget ({est_in} input + {schema_reserve} schema + "
                    f"{num_predict} reserved output = {est_total} tokens > num_ctx {budget.context_length}). "
                    "Restructure or chunk the document before calling inference."
                ),
                "estimated_input_tokens": est_in,
                "estimated_schema_tokens": schema_reserve,
                "estimated_raw_schema_tokens": raw_schema_toks,
                "estimated_total_tokens": est_total,
                "prompt_truncated_warning": True,
                "model_id": target_model,
                "model_digest": digest,
                "context_length": budget.context_length,
                "max_output_tokens": num_predict,
                "thinking_enabled": think_val if want_think_param else False,
                "cache_hit": False,
                "is_live_llm": False,
                "duration_ms": 0,
            }

        if use_cache:
            cached = self._cache_get(cache_key)
            if cached is not None:
                self._stats["cache_hits"] += 1
                return {
                    **{k: v for k, v in cached.items() if k != "_cache_entry"},
                    "cache_hit": True,
                    "is_live_llm": False,  # Distinguish cached output from fresh live inference!
                    "duration_ms": 0,
                }

        job_budget = self.active_budget
        if job_budget is not None:
            ok_budget, budget_reason = job_budget.can_call()
            if not ok_budget:
                self._stats["budget_exhausted"] += 1
                return {
                    "ok": False,
                    "error_category": "BUDGET_EXHAUSTED",
                    "error_message": budget_reason,
                    "budget_snapshot": job_budget.snapshot(),
                    "model_id": target_model,
                    "model_digest": digest,
                    "context_length": budget.context_length,
                    "max_output_tokens": num_predict,
                    "thinking_enabled": think_val if want_think_param else False,
                    "cache_hit": False,
                    "is_live_llm": False,
                    "duration_ms": 0,
                }

        if time.monotonic() < self._oom_circuit_until:
            return {
                "ok": False,
                "error_category": "OOM_BACKOFF",
                "error_message": "Inference temporarily paused after recent out-of-memory error.",
                "model_id": target_model,
                "model_digest": digest,
                "context_length": budget.context_length,
                "max_output_tokens": num_predict,
                "thinking_enabled": think_val if want_think_param else False,
                "cache_hit": False,
                "is_live_llm": False,
                "duration_ms": 0,
            }

        acquired_slot = self._queue_sem.acquire(blocking=True, timeout=5.0)
        if not acquired_slot:
            return {
                "ok": False,
                "error_category": "QUEUE_FULL",
                "error_message": "Inference queue saturated (backpressure applied). Retry shortly.",
                "model_id": target_model,
                "model_digest": digest,
                "context_length": budget.context_length,
                "max_output_tokens": num_predict,
                "thinking_enabled": think_val if want_think_param else False,
                "cache_hit": False,
                "is_live_llm": False,
                "duration_ms": 0,
            }

        try:
            with self._serial_lock:
                self._ensure_single_loaded_model(target_model)
                t0 = time.monotonic()
                models_to_try = [target_model]
                eff_fallback = cfg.effective_fallback_model()
                if eff_fallback and eff_fallback != target_model:
                    models_to_try.append(eff_fallback)

                last_err_cat = "OLLAMA_OFFLINE"
                last_err_msg = "Local Ollama server unreachable."
                had_oom_before_success = False

                for m_idx, model_name in enumerate(models_to_try):
                    if m_idx > 0:
                        # Only switch to optional fallback model after OOM if already installed (never auto-download!)
                        if self._transport is None and model_name not in self._model_digests:
                            break
                        self.unload_model(models_to_try[m_idx - 1], force=True)
                        self._stats["model_switches"] += 1

                    # Bounded OOM context-reduction attempts on the SAME model before trying optional fallback
                    ctx_attempts: List[int] = [budget.context_length]
                    if m_idx == 0:
                        reduced = self._next_reduced_ctx(budget.context_length)
                        if reduced is not None and (len(models_to_try) == 1 or budget.context_length > cfg.low_memory_context_length):
                            ctx_attempts.append(min(reduced, cfg.low_memory_context_length) if budget.context_length > cfg.low_memory_context_length else reduced)
                    else:
                        ctx_attempts = [min(budget.context_length, cfg.low_memory_context_length)]

                    oom_on_model = False
                    for attempt_ctx in ctx_attempts:
                        min_needed = est_in + schema_reserve + 128
                        if min_needed > attempt_ctx:
                            continue
                        attempt_predict = min(num_predict, max(128, attempt_ctx - est_in - schema_reserve))
                        include_think = self._model_supports_thinking(model_name)
                        for think_retry in (0, 1):
                            send_think = include_think and think_retry == 0
                            options = self._build_ollama_options(
                                num_ctx=attempt_ctx,
                                num_predict=attempt_predict,
                                temperature=cfg.temperature,
                            )
                            payload: Dict[str, Any] = {
                                "model": model_name,
                                "messages": [
                                    {"role": "system", "content": system_prompt},
                                    {"role": "user", "content": user_prompt},
                                ],
                                "stream": False,
                                "format": json_schema,
                                "keep_alive": f"{cfg.keep_alive_seconds}s" if cfg.keep_alive_seconds > 0 else 0,
                                "options": options,
                            }
                            if send_think:
                                payload["think"] = think_val

                            if job_budget is not None:
                                ok_call, call_err = job_budget.consume_call()
                                if not ok_call:
                                    self._stats["budget_exhausted"] += 1
                                    last_err_cat = "BUDGET_EXHAUSTED"
                                    last_err_msg = call_err
                                    oom_on_model = False
                                    break
                                rem_sec = job_budget.remaining_sec()
                                req_timeout = max(1, min(int(budget.timeout_seconds), int(rem_sec) if rem_sec >= 1.0 else 1))
                            else:
                                req_timeout = int(budget.timeout_seconds)

                            self._in_flight = {
                                "model": model_name,
                                "task": task_name,
                                "num_ctx": attempt_ctx,
                                "started_at": utc_now_iso(),
                            }
                            try:
                                resp = self._http_json("/api/chat", payload, timeout=req_timeout)
                                ms = int((time.monotonic() - t0) * 1000)
                                self._active_model = model_name if cfg.keep_alive_seconds > 0 else None
                                self._stats["live_calls"] += 1
                                if had_oom_before_success:
                                    self._stats["oom_recoveries"] += 1
                                msg_obj = resp.get("message") or {}
                                content = (msg_obj.get("content") or resp.get("response") or "").strip()
                                done_reason = str(resp.get("done_reason") or "")
                                out_truncated = done_reason == "length"
                                result = {
                                    "ok": True,
                                    "content": content,
                                    "model_id": model_name,
                                    "model_digest": self._model_digests.get(model_name, ""),
                                    "context_length": attempt_ctx,
                                    "max_output_tokens": attempt_predict,
                                    "think_mode_sent": think_val if send_think else None,
                                    "thinking_enabled": bool(think_val and send_think),
                                    "prompt_eval_count": resp.get("prompt_eval_count"),
                                    "eval_count": resp.get("eval_count"),
                                    "prompt_eval_duration_ms": int((resp.get("prompt_eval_duration") or 0) / 1_000_000),
                                    "eval_duration_ms": int((resp.get("eval_duration") or 0) / 1_000_000),
                                    "load_duration_ms": int((resp.get("load_duration") or 0) / 1_000_000),
                                    "total_duration_ms": int((resp.get("total_duration") or 0) / 1_000_000),
                                    "done_reason": done_reason,
                                    "prompt_truncated_warning": False,
                                    "output_truncated": out_truncated,
                                    "oom_recovered": had_oom_before_success,
                                    "duration_ms": ms,
                                    "cache_hit": False,
                                    "is_live_llm": True,
                                    "params_used": {k: v for k, v in options.items()},
                                }
                                if use_cache and content and not out_truncated and model_name == target_model and attempt_ctx == budget.context_length:
                                    cache_meta = {
                                        "key": cache_key,
                                        "source_hash": src_h,
                                        "model_id": model_name,
                                        "model_digest": result["model_digest"],
                                        "prompt_version": prompt_version,
                                        "schema_version": schema_version,
                                        "context_hash": ctx_h,
                                        "params_hash": params_hash,
                                        "policy_version": policy_version,
                                    }
                                    if defer_cache_write:
                                        result["_cache_entry"] = cache_meta
                                    else:
                                        self._cache_put(response=result, **cache_meta)
                                return result
                            except (TimeoutError, socket.timeout):
                                self._stats["timeouts"] += 1
                                last_err_cat = "MODEL_TIMEOUT"
                                last_err_msg = f"Local model '{model_name}' timed out after {budget.timeout_seconds}s."
                                oom_on_model = False
                                break
                            except urllib.error.HTTPError as exc:
                                body = ""
                                try:
                                    body = exc.read().decode("utf-8", errors="replace")[:350]
                                except Exception:
                                    pass
                                if send_think and self._is_think_unsupported_error(exc.code, body):
                                    self._think_unsupported_models.add(model_name)
                                    continue  # Transparent retry once without `think` field
                                if self._is_oom_error(body, exc.code):
                                    self._stats["oom_events"] += 1
                                    had_oom_before_success = True
                                    oom_on_model = True
                                    self.unload_model(model_name, force=True)
                                    last_err_cat = "OUT_OF_MEMORY"
                                    last_err_msg = f"Out-of-memory error loading '{model_name}' (num_ctx={attempt_ctx}): {body}"
                                    break
                                if exc.code == 404 or "not found" in body.casefold():
                                    last_err_cat = "MODEL_NOT_INSTALLED"
                                    last_err_msg = f"Model '{model_name}' is not installed in Ollama. Select an installed model in Settings or run: ollama pull {model_name}"
                                    oom_on_model = False
                                    break
                                last_err_cat = "OLLAMA_HTTP_ERROR"
                                last_err_msg = f"Ollama HTTP {exc.code}: {body or exc.reason}"
                                oom_on_model = False
                                break
                            except MemoryError as exc:
                                self._stats["oom_events"] += 1
                                had_oom_before_success = True
                                oom_on_model = True
                                self.unload_model(model_name, force=True)
                                last_err_cat = "OUT_OF_MEMORY"
                                last_err_msg = f"Host memory exhaustion ({model_name}, num_ctx={attempt_ctx}): {exc}"
                                break
                            except (urllib.error.URLError, ConnectionRefusedError, OSError) as exc:
                                self._stats["offline_errors"] += 1
                                last_err_cat = "OLLAMA_OFFLINE"
                                last_err_msg = f"Local Ollama offline at {cfg.effective_ollama_url()}: {exc}"
                                oom_on_model = False
                                break
                            except RuntimeError as exc:
                                msg_s = str(exc)
                                if send_think and self._is_think_unsupported_error(400, msg_s):
                                    self._think_unsupported_models.add(model_name)
                                    continue
                                if self._is_oom_error(msg_s):
                                    self._stats["oom_events"] += 1
                                    had_oom_before_success = True
                                    oom_on_model = True
                                    self.unload_model(model_name, force=True)
                                    last_err_cat = "OUT_OF_MEMORY"
                                    last_err_msg = msg_s
                                    break
                                last_err_cat = "MODEL_RUNTIME_ERROR"
                                last_err_msg = msg_s
                                oom_on_model = False
                                break
                            finally:
                                self._in_flight = None

                        if last_err_cat == "BUDGET_EXHAUSTED" or not oom_on_model:
                            break
                    if last_err_cat == "BUDGET_EXHAUSTED" or not oom_on_model:
                        break

                if last_err_cat == "OUT_OF_MEMORY":
                    self._oom_circuit_until = time.monotonic() + 2.0

                return {
                    "ok": False,
                    "error_category": last_err_cat,
                    "error_message": last_err_msg,
                    "model_id": target_model,
                    "model_digest": digest,
                    "context_length": budget.context_length,
                    "max_output_tokens": num_predict,
                    "thinking_enabled": bool(think_val and want_think_param),
                    "cache_hit": False,
                    "is_live_llm": False,
                    "duration_ms": int((time.monotonic() - t0) * 1000),
                }
        finally:
            self._queue_sem.release()

    def generate_ocr(
        self,
        *,
        image_b64: str,
        prompt: str,
        model_override: Optional[str] = None,
        retry_image_b64_fn: Optional[Callable[[], Optional[str]]] = None,
    ) -> Dict[str, Any]:
        """Run single-page local vision OCR via glm-ocr:q8_0 with dedicated OCR budget & bounded OOM retry."""
        self._stats["total_calls"] += 1
        cfg = self.active_config
        budget = cfg.budget_for("ocr")
        ocr_model = cfg.model_for_task("ocr", explicit_override=model_override)
        job_budget = self.active_budget
        if job_budget is not None:
            ok_budget, budget_reason = job_budget.can_call()
            if not ok_budget:
                self._stats["budget_exhausted"] += 1
                return {
                    "ok": False,
                    "model_id": ocr_model,
                    "error_category": "BUDGET_EXHAUSTED",
                    "error_message": budget_reason,
                    "budget_snapshot": job_budget.snapshot(),
                    "is_live_llm": False,
                    "duration_ms": 0,
                }
        acquired = self._queue_sem.acquire(blocking=True, timeout=5.0)
        if not acquired:
            return {
                "ok": False,
                "model_id": ocr_model,
                "error_category": "QUEUE_FULL",
                "error_message": "Inference queue saturated.",
            }
        try:
            with self._serial_lock:
                self._ensure_single_loaded_model(ocr_model)
                t0 = time.monotonic()
                attempts: List[Tuple[int, int, str]] = [
                    (budget.context_length, budget.max_output_tokens, image_b64),
                ]
                last_err_cat = "OCR_MODEL_UNAVAILABLE"
                last_err_msg = "OCR model unavailable."

                idx = 0
                while idx < len(attempts):
                    if job_budget is not None:
                        ok_call, call_err = job_budget.consume_call()
                        if not ok_call:
                            self._stats["budget_exhausted"] += 1
                            last_err_cat = "BUDGET_EXHAUSTED"
                            last_err_msg = call_err
                            break
                        rem_sec = job_budget.remaining_sec()
                        req_timeout = max(1, min(int(budget.timeout_seconds), int(rem_sec) if rem_sec >= 1.0 else 1))
                    else:
                        req_timeout = int(budget.timeout_seconds)

                    ctx_len, max_out, cur_b64 = attempts[idx]
                    idx += 1
                    options: Dict[str, Any] = {
                        "temperature": 0.0,
                        "num_ctx": ctx_len,
                        "num_predict": max_out,
                    }
                    if cfg.num_gpu is not None:
                        options["num_gpu"] = int(cfg.num_gpu)
                    elif cfg.hardware_mode == "cpu":
                        options["num_gpu"] = 0
                    if cfg.num_thread is not None:
                        options["num_thread"] = int(cfg.num_thread)
                    payload = {
                        "model": ocr_model,
                        "prompt": prompt,
                        "images": [cur_b64],
                        "stream": False,
                        "keep_alive": "30s" if cfg.keep_alive_seconds > 0 else 0,
                        "options": options,
                    }
                    self._in_flight = {
                        "model": ocr_model,
                        "task": "ocr",
                        "num_ctx": ctx_len,
                        "started_at": utc_now_iso(),
                    }
                    try:
                        resp = self._http_json("/api/generate", payload, timeout=req_timeout)
                        self._active_model = ocr_model if cfg.keep_alive_seconds > 0 else None
                        self._stats["live_calls"] += 1
                        return {
                            "ok": True,
                            "text": str(resp.get("response") or "").strip(),
                            "model_id": ocr_model,
                            "context_length": ctx_len,
                            "max_output_tokens": max_out,
                            "done_reason": str(resp.get("done_reason") or ""),
                            "load_duration_ms": int((resp.get("load_duration") or 0) / 1_000_000),
                            "eval_duration_ms": int((resp.get("eval_duration") or 0) / 1_000_000),
                            "total_duration_ms": int((resp.get("total_duration") or 0) / 1_000_000),
                            "duration_ms": int((time.monotonic() - t0) * 1000),
                            "is_live_llm": True,
                            "oom_recovered": idx > 1,
                        }
                    except (TimeoutError, socket.timeout):
                        self._stats["timeouts"] += 1
                        last_err_cat = "OCR_TIMEOUT"
                        last_err_msg = f"OCR model '{ocr_model}' timed out after {budget.timeout_seconds}s."
                        break
                    except Exception as exc:
                        msg_s = str(exc)
                        code = getattr(exc, "code", 0)
                        if self._is_oom_error(msg_s, code) and idx == 1:
                            self._stats["oom_events"] += 1
                            self.unload_model(ocr_model)
                            smaller_b64 = None
                            if retry_image_b64_fn is not None:
                                try:
                                    smaller_b64 = retry_image_b64_fn()
                                except Exception:
                                    smaller_b64 = None
                            smaller_ctx = max(1536, ctx_len // 2)
                            smaller_out = max(768, max_out // 2)
                            attempts.append((smaller_ctx, smaller_out, smaller_b64 or cur_b64))
                            last_err_cat = "OUT_OF_MEMORY"
                            last_err_msg = f"OCR out-of-memory error ({msg_s[:180]})."
                            continue
                        last_err_cat = "OCR_MODEL_NOT_INSTALLED" if (code == 404 or "not found" in msg_s.casefold()) else "OCR_MODEL_UNAVAILABLE"
                        last_err_msg = msg_s[:240]
                        break
                    finally:
                        self._in_flight = None

                return {
                    "ok": False,
                    "error_category": last_err_cat,
                    "error_message": last_err_msg,
                    "model_id": ocr_model,
                    "context_length": budget.context_length,
                    "duration_ms": int((time.monotonic() - t0) * 1000),
                    "is_live_llm": False,
                }
        finally:
            self._queue_sem.release()
