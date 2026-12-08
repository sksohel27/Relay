"""Runtime configuration, hardware detection, token budgets, presets, and safety limits."""

from __future__ import annotations

import copy
import json
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_PACK_DIR = ROOT_DIR / "public" / "assets" / "aistudio"
DEFAULT_DATA_DIR = ROOT_DIR / "relay" / "data"
DEFAULT_UPLOADS_DIR = DEFAULT_DATA_DIR / "uploads"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "relay.db"
DEFAULT_BACKUPS_DIR = DEFAULT_DATA_DIR / "backups"
MIGRATIONS_DIR = ROOT_DIR / "relay" / "migrations"
DEFAULT_ENV_FILE = ROOT_DIR / ".env"
_ENV_LOADED_PATH: str | None = None
_DOTENV_SET_KEYS: set[str] = set()
_DOTENV_VALUES: Dict[str, str] = {}
MODEL_SLOT_KEYS: Tuple[str, ...] = (
    "text_model",
    "ocr_model",
    "fallback_model",
    "planner_model",
    "extractor_model",
    "drafter_model",
)

# Canonical defaults tuned for local Windows/Linux 8 GB RAM laptops
DEFAULT_TEXT_MODEL = "qwen3:4b"
DEFAULT_OCR_MODEL = "glm-ocr:q8_0"
DEFAULT_FALLBACK_MODEL = ""
DEFAULT_HARDWARE_MODE = "low_memory"
DEFAULT_TEXT_CONTEXT_LENGTH = 2048
DEFAULT_LOW_MEMORY_CONTEXT_LENGTH = 2048
DEFAULT_OCR_CONTEXT_LENGTH = 4096
DEFAULT_OCR_MAX_OUTPUT_TOKENS = 2048


# Resource presets adjust inference budgets WITHOUT silently replacing user-selected models.
RESOURCE_PRESETS: Dict[str, Dict[str, Any]] = {
    "low_memory": {
        "label": "Low Memory (Recommended for 8 GB RAM)",
        "description": "Minimizes RAM usage with 2048 text context, serial execution, thinking disabled, and short keep-alive. Preserves your selected models.",
        "hardware_mode": "low_memory",
        "text_context_length": 2048,
        "low_memory_context_length": 2048,
        "max_output_tokens": 1024,
        "temperature": 0.0,
        "think_mode": False,
        "max_concurrent_inference": 1,
        "ollama_max_loaded_models": 1,
        "ollama_num_parallel": 1,
        "keep_alive_seconds": 60,
        "request_timeout_seconds": 120,
        "max_retries": 2,
        "ocr_context_length": 4096,
        "ocr_max_output_tokens": 2048,
        "ocr_initial_dpi": 180,
    },
    "balanced": {
        "label": "Balanced",
        "description": "Raises text context to 3072 tokens for longer client briefs while keeping serial single-model loading. Use when >= 4 GB RAM is free.",
        "hardware_mode": "auto",
        "text_context_length": 3072,
        "low_memory_context_length": 2048,
        "max_output_tokens": 1280,
        "temperature": 0.0,
        "think_mode": False,
        "max_concurrent_inference": 1,
        "ollama_max_loaded_models": 1,
        "ollama_num_parallel": 1,
        "keep_alive_seconds": 120,
        "request_timeout_seconds": 150,
        "max_retries": 2,
        "ocr_context_length": 4096,
        "ocr_max_output_tokens": 2048,
        "ocr_initial_dpi": 200,
    },
    "higher_accuracy": {
        "label": "Higher Accuracy (More RAM)",
        "description": "Expands text context to 4096 tokens and OCR DPI to 240 for dense multi-page briefs. May swap or slow down on 8 GB laptops.",
        "hardware_mode": "auto",
        "text_context_length": 4096,
        "low_memory_context_length": 3072,
        "max_output_tokens": 1536,
        "temperature": 0.0,
        "think_mode": False,
        "max_concurrent_inference": 1,
        "ollama_max_loaded_models": 1,
        "ollama_num_parallel": 1,
        "keep_alive_seconds": 180,
        "request_timeout_seconds": 180,
        "max_retries": 2,
        "ocr_context_length": 6144,
        "ocr_max_output_tokens": 3072,
        "ocr_initial_dpi": 240,
    },
}

# Mapping from RelayConfig attribute -> (env_var_name, type_kind, min, max, recommended, tier, restart_ollama, description)
PARAMETER_METADATA: Dict[str, Dict[str, Any]] = {
    "text_context_length": {
        "env": "TEXT_CONTEXT_LENGTH",
        "label": "Context Length (num_ctx)",
        "type": "int",
        "min": 512,
        "max": 32768,
        "recommended": 2048,
        "tier": "basic",
        "restart_required": False,
        "ram_warning_above": 3072,
        "description": "Maximum tokens (prompt + schema + output) processed per text inference call. Values above 3072 increase KV-cache RAM usage on 8 GB laptops.",
    },
    "low_memory_context_length": {
        "env": "LOW_MEMORY_CONTEXT_LENGTH",
        "label": "Low-Memory Context Cap",
        "type": "int",
        "min": 512,
        "max": 8192,
        "recommended": 2048,
        "tier": "basic",
        "restart_required": False,
        "ram_warning_above": 2560,
        "description": "Effective text context cap used when Hardware Mode is set to low_memory or during OOM recovery.",
    },
    "temperature": {
        "env": "TEMPERATURE",
        "label": "Temperature",
        "type": "float",
        "min": 0.0,
        "max": 1.5,
        "recommended": 0.0,
        "tier": "basic",
        "restart_required": False,
        "description": "Sampling randomness. Keep at 0.0 for deterministic, repeatable structured extraction.",
    },
    "max_output_tokens": {
        "env": "MAX_OUTPUT_TOKENS",
        "label": "Max Output Tokens (num_predict)",
        "type": "int",
        "min": 128,
        "max": 8192,
        "recommended": 1024,
        "tier": "basic",
        "restart_required": False,
        "ram_warning_above": 2048,
        "description": "Upper token cap for each structured JSON reply. Increase only if long briefs trigger OUTPUT_TRUNCATED.",
    },
    "think_mode": {
        "env": "OLLAMA_THINK_MODE",
        "label": "Reasoning / Thinking Mode (think)",
        "type": "bool",
        "recommended": False,
        "tier": "basic",
        "restart_required": False,
        "description": "Controls Ollama's `think` parameter for reasoning-capable models (e.g., Qwen3). Disabled by default so output tokens are reserved for clean JSON.",
    },
    "request_timeout_seconds": {
        "env": "REQUEST_TIMEOUT_SECONDS",
        "label": "Request Timeout (seconds)",
        "type": "int",
        "min": 15,
        "max": 600,
        "recommended": 120,
        "tier": "basic",
        "restart_required": False,
        "description": "Maximum wait time for a single local model call before aborting and recording MODEL_TIMEOUT.",
    },
    "max_retries": {
        "env": "MAX_RETRIES",
        "label": "Validation Repair Retries",
        "type": "int",
        "min": 0,
        "max": 4,
        "recommended": 2,
        "tier": "basic",
        "restart_required": False,
        "description": "Bounded retry attempts when the model returns malformed JSON, schema violations, or unsupported quotes.",
    },
    "top_p": {
        "env": "OLLAMA_TOP_P",
        "label": "Top-P (Nucleus Sampling)",
        "type": "optional_float",
        "min": 0.05,
        "max": 1.0,
        "recommended": None,
        "tier": "advanced",
        "restart_required": False,
        "description": "Optional cumulative probability cutoff. Leave blank for Ollama default when temperature is 0.",
    },
    "top_k": {
        "env": "OLLAMA_TOP_K",
        "label": "Top-K Sampling",
        "type": "optional_int",
        "min": 1,
        "max": 200,
        "recommended": None,
        "tier": "advanced",
        "restart_required": False,
        "description": "Optional token candidate pool size. Leave blank for Ollama default.",
    },
    "repeat_penalty": {
        "env": "OLLAMA_REPEAT_PENALTY",
        "label": "Repeat Penalty",
        "type": "optional_float",
        "min": 0.8,
        "max": 2.0,
        "recommended": None,
        "tier": "advanced",
        "restart_required": False,
        "description": "Penalizes repetitive generation loops (typical: 1.05–1.15). Leave blank for model default.",
    },
    "seed": {
        "env": "OLLAMA_SEED",
        "label": "Random Seed",
        "type": "optional_int",
        "min": 0,
        "max": 2147483647,
        "recommended": None,
        "tier": "advanced",
        "restart_required": False,
        "description": "Optional fixed integer seed for reproducible sampling runs.",
    },
    "num_gpu": {
        "env": "OLLAMA_NUM_GPU",
        "label": "GPU Layers (num_gpu)",
        "type": "optional_int",
        "min": 0,
        "max": 256,
        "recommended": None,
        "tier": "advanced",
        "restart_required": False,
        "description": "Set 0 to force CPU-only execution. Leave blank to let Ollama auto-offload when a compatible GPU is present.",
    },
    "num_thread": {
        "env": "OLLAMA_NUM_THREAD",
        "label": "CPU Threads (num_thread)",
        "type": "optional_int",
        "min": 1,
        "max": 64,
        "recommended": None,
        "tier": "advanced",
        "restart_required": False,
        "description": "Optional CPU thread count for local inference. Leave blank to let Ollama choose physical cores automatically.",
    },
    "keep_alive_seconds": {
        "env": "OLLAMA_KEEP_ALIVE_SECONDS",
        "label": "Model Keep-Alive (seconds)",
        "type": "int",
        "min": 0,
        "max": 3600,
        "recommended": 60,
        "tier": "advanced",
        "restart_required": False,
        "description": "How long Ollama keeps the active model loaded after a call. Set 0 to unload immediately after every call.",
    },
    "max_concurrent_inference": {
        "env": "MAX_CONCURRENT_INFERENCE",
        "label": "Max Concurrent Inference",
        "type": "int",
        "min": 1,
        "max": 2,
        "recommended": 1,
        "tier": "advanced",
        "restart_required": False,
        "ram_warning_above": 1,
        "description": "Maximum simultaneous calls dispatched by Relay. Keep at 1 on 8 GB laptops to avoid memory contention.",
    },
    "ollama_max_loaded_models": {
        "env": "OLLAMA_MAX_LOADED_MODELS",
        "label": "Ollama Max Loaded Models",
        "type": "int",
        "min": 1,
        "max": 4,
        "recommended": 1,
        "tier": "advanced",
        "restart_required": True,
        "ram_warning_above": 1,
        "description": "Limits concurrent resident models inside the Ollama server. Relay enforces unloading when <= 1; changing the Ollama daemon itself requires restarting Ollama.",
    },
    "ollama_num_parallel": {
        "env": "OLLAMA_NUM_PARALLEL",
        "label": "Ollama Parallel Requests",
        "type": "int",
        "min": 1,
        "max": 4,
        "recommended": 1,
        "tier": "advanced",
        "restart_required": True,
        "ram_warning_above": 1,
        "description": "Server-side Ollama parallel request slots. Requires restarting the Ollama service to change daemon memory reservation.",
    },
    "ocr_context_length": {
        "env": "OCR_CONTEXT_LENGTH",
        "label": "OCR Context Length",
        "type": "int",
        "min": 1024,
        "max": 16384,
        "recommended": 4096,
        "tier": "advanced",
        "restart_required": False,
        "ram_warning_above": 6144,
        "description": "Dedicated context window for vision OCR (independent of text low-memory cap so dense scans are not truncated).",
    },
    "ocr_max_output_tokens": {
        "env": "OCR_MAX_OUTPUT_TOKENS",
        "label": "OCR Max Output Tokens",
        "type": "int",
        "min": 256,
        "max": 8192,
        "recommended": 2048,
        "tier": "advanced",
        "restart_required": False,
        "ram_warning_above": 4096,
        "description": "Maximum transcribed tokens per scanned document page.",
    },
    "ocr_initial_dpi": {
        "env": "OCR_INITIAL_DPI",
        "label": "OCR Raster DPI",
        "type": "int",
        "min": 120,
        "max": 350,
        "recommended": 180,
        "tier": "advanced",
        "restart_required": False,
        "ram_warning_above": 250,
        "description": "Resolution for rendering scanned PDF pages to PNG before OCR. Lower DPI reduces memory and latency.",
    },
    "confidence_threshold": {
        "env": "CONFIDENCE_THRESHOLD",
        "label": "Review Confidence Threshold",
        "type": "float",
        "min": 0.1,
        "max": 0.99,
        "recommended": 0.72,
        "tier": "advanced",
        "restart_required": False,
        "description": "Calibrated extractions below this score are flagged for human verification.",
    },
}

PERSISTABLE_SETTING_KEYS: Tuple[str, ...] = (
    "text_model",
    "ocr_model",
    "fallback_model",
    "planner_model",
    "extractor_model",
    "drafter_model",
    "hardware_mode",
    "resource_preset",
    "allow_deterministic_fallback",
    "enable_tesseract_fallback",
    "text_context_length",
    "low_memory_context_length",
    "temperature",
    "max_output_tokens",
    "think_mode",
    "request_timeout_seconds",
    "max_retries",
    "top_p",
    "top_k",
    "repeat_penalty",
    "seed",
    "num_gpu",
    "num_thread",
    "keep_alive_seconds",
    "max_concurrent_inference",
    "ollama_max_loaded_models",
    "ollama_num_parallel",
    "ocr_context_length",
    "ocr_max_output_tokens",
    "ocr_initial_dpi",
    "confidence_threshold",
)

_SETTING_ENV_MAP: Dict[str, str] = {
    "text_model": "TEXT_MODEL",
    "ocr_model": "OCR_MODEL",
    "fallback_model": "FALLBACK_MODEL",
    "planner_model": "PLANNER_MODEL",
    "extractor_model": "EXTRACTOR_MODEL",
    "drafter_model": "DRAFTER_MODEL",
    "hardware_mode": "HARDWARE_MODE",
    "resource_preset": "RESOURCE_PRESET",
    "allow_deterministic_fallback": "ALLOW_DETERMINISTIC_FALLBACK",
    "enable_tesseract_fallback": "ENABLE_TESSERACT_FALLBACK",
    **{k: v["env"] for k, v in PARAMETER_METADATA.items()},
}


def load_dotenv_file(env_path: Path | None = None, *, override: bool = False) -> Path | None:
    """Load simple KEY=VALUE lines from .env without overriding explicit process environment variables."""
    global _ENV_LOADED_PATH
    target = env_path or DEFAULT_ENV_FILE
    if not target.exists() or not target.is_file():
        return None
    try:
        for raw_line in target.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if not key or not key.replace("_", "").isalnum():
                continue
            if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
                val = val[1:-1]
            # Skip blank KEY= placeholders (e.g., copied from .env.example) so code defaults stay intact
            if val == "" and not override:
                continue
            if override or key not in os.environ or not is_explicit_os_env(key):
                os.environ[key] = val
                _DOTENV_SET_KEYS.add(key)
                _DOTENV_VALUES[key] = val
        _ENV_LOADED_PATH = str(target)
        return target
    except OSError:
        return None


def is_explicit_os_env(env_key: str) -> bool:
    """True when `env_key` was supplied explicitly via process environment (not merely seeded from .env)."""
    if env_key not in os.environ:
        return False
    if env_key in _DOTENV_SET_KEYS and env_key in _DOTENV_VALUES and os.environ.get(env_key) == _DOTENV_VALUES[env_key]:
        return False
    return True


def normalize_hardware_mode(raw: str | None) -> str:
    """Normalize hardware mode to canonical supported values: auto | cpu | low_memory | gpu."""
    val = (raw or DEFAULT_HARDWARE_MODE).strip().lower()
    if val in {"cpu_only", "cpu-only", "cpuonly"}:
        return "cpu"
    if val in {"low-memory", "lowmem", "low_mem"}:
        return "low_memory"
    if val in {"auto", "cpu", "low_memory", "gpu"}:
        return val
    return DEFAULT_HARDWARE_MODE


def default_project_date(tz_name: str = "Asia/Kolkata") -> str:
    """Return today's ISO date in the configured project timezone (zero hardcoded sample dates)."""
    from datetime import datetime, timezone
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo(tz_name)).strftime("%Y-%m-%d")
    except Exception:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")


# Load repo .env on module import (explicit environment variables always take precedence)
load_dotenv_file()


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(key: str, default: int) -> int:
    raw = os.environ.get(key)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_opt_int(key: str) -> Optional[int]:
    raw = os.environ.get(key)
    if raw is None or not raw.strip():
        return None
    try:
        return int(raw.strip())
    except ValueError:
        return None


def _env_float(key: str, default: float) -> float:
    raw = os.environ.get(key)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _env_opt_float(key: str) -> Optional[float]:
    raw = os.environ.get(key)
    if raw is None or not raw.strip():
        return None
    try:
        return float(raw.strip())
    except ValueError:
        return None


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def detect_hardware() -> Dict[str, Any]:
    """Detect available RAM, CPU cores, and optional GPU/VRAM/Tesseract/Ollama binaries safely."""
    cpu_count = os.cpu_count() or 1
    total_ram_mb: int | None = None
    available_ram_mb: int | None = None

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            text = meminfo.read_text(encoding="utf-8", errors="ignore")
            for line in text.splitlines():
                if line.startswith("MemTotal:"):
                    total_ram_mb = int(line.split()[1]) // 1024
                elif line.startswith("MemAvailable:"):
                    available_ram_mb = int(line.split()[1]) // 1024
        except OSError:
            pass
    elif platform.system() == "Windows":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))  # type: ignore[attr-defined]
            total_ram_mb = int(stat.ullTotalPhys // (1024 * 1024))
            available_ram_mb = int(stat.ullAvailPhys // (1024 * 1024))
        except Exception:
            pass

    gpu_info: Dict[str, Any] = {
        "detected": False,
        "name": None,
        "vram_mb": None,
        "vram_free_mb": None,
        "vram_used_mb": None,
        "probe_source": None,
    }
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total,memory.free,memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first.split(",")]
                def _num(idx: int) -> Optional[int]:
                    if len(parts) > idx and parts[idx].replace(".", "", 1).isdigit():
                        return int(float(parts[idx]))
                    return None
                gpu_info = {
                    "detected": True,
                    "name": parts[0],
                    "vram_mb": _num(1),
                    "vram_free_mb": _num(2),
                    "vram_used_mb": _num(3),
                    "probe_source": "nvidia-smi",
                }
        except Exception:
            pass

    recommended_mode = "low_memory"
    if total_ram_mb is not None and total_ram_mb <= 8500:
        recommended_mode = "low_memory"
    elif gpu_info["detected"] and (gpu_info["vram_mb"] or 0) >= 4000:
        recommended_mode = "gpu"
    elif total_ram_mb is not None and total_ram_mb > 12000:
        recommended_mode = "auto"

    total_ram_gb = round(total_ram_mb / 1024.0, 2) if total_ram_mb is not None else None
    avail_ram_gb = round(available_ram_mb / 1024.0, 2) if available_ram_mb is not None else None
    low_ram_warning: Optional[str] = None
    if total_ram_mb is not None and total_ram_mb <= 8600:
        if available_ram_mb is not None and available_ram_mb < 2500:
            low_ram_warning = f"Only {avail_ram_gb} GB RAM available out of {total_ram_gb} GB. Keep context <= 2048 and close unused apps before running local inference."
        else:
            low_ram_warning = f"8 GB class system detected ({total_ram_gb} GB total). Low-memory serial profile (2048 context, 1 loaded model) is recommended."

    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "arch": platform.machine(),
        "processor": platform.processor() or None,
        "python_version": platform.python_version(),
        "cpu_cores": cpu_count,
        "cpu_count": cpu_count,
        "total_ram_mb": total_ram_mb,
        "available_ram_mb": available_ram_mb,
        "total_ram_gb": total_ram_gb,
        "available_ram_gb": avail_ram_gb,
        "gpu": gpu_info,
        "gpu_detected": bool(gpu_info["detected"]),
        "gpu_name": gpu_info["name"],
        "gpu_vram_mb": gpu_info["vram_mb"],
        "gpu_vram_free_mb": gpu_info["vram_free_mb"],
        "ollama_binary": shutil.which("ollama") is not None,
        "ollama_installed": shutil.which("ollama") is not None,
        "tesseract_binary": shutil.which("tesseract") is not None,
        "tesseract_installed": shutil.which("tesseract") is not None,
        "pymupdf_installed": _has_module("pymupdf"),
        "fastapi_installed": _has_module("fastapi"),
        "pydantic_installed": _has_module("pydantic"),
        "psutil_installed": _has_module("psutil"),
        "recommended_mode": recommended_mode,
        "low_ram_warning": low_ram_warning,
    }


def validate_setting_patch(patch: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Validate incoming user settings patch strictly against documented ranges and types."""
    cleaned: Dict[str, Any] = {}
    warnings: List[str] = []

    if "resource_preset" in patch and patch["resource_preset"] is not None:
        rp = str(patch["resource_preset"]).strip().lower()
        if rp not in {"low_memory", "balanced", "higher_accuracy", "custom"}:
            raise ValueError("Field 'resource_preset' must be one of: low_memory, balanced, higher_accuracy, custom.")
        cleaned["resource_preset"] = rp

    if "hardware_mode" in patch and patch["hardware_mode"] is not None:
        hm = normalize_hardware_mode(str(patch["hardware_mode"]))
        if str(patch["hardware_mode"]).strip().lower() not in {"auto", "cpu", "cpu_only", "cpu-only", "low_memory", "low-memory", "gpu"}:
            raise ValueError("Field 'hardware_mode' must be one of: auto, cpu, low_memory, gpu.")
        cleaned["hardware_mode"] = hm

    for model_key in ("text_model", "ocr_model"):
        if model_key in patch and patch[model_key] is not None:
            if not isinstance(patch[model_key], str):
                raise ValueError(f"Field '{model_key}' must be a string.")
            mv = patch[model_key].strip()[:120]
            if not mv:
                raise ValueError(f"Field '{model_key}' must be a non-empty model name.")
            cleaned[model_key] = mv

    for opt_model_key in ("fallback_model", "planner_model", "extractor_model", "drafter_model"):
        if opt_model_key in patch:
            raw = patch[opt_model_key]
            if raw is None:
                cleaned[opt_model_key] = ""
            elif isinstance(raw, str):
                cleaned[opt_model_key] = raw.strip()[:120]
            else:
                raise ValueError(f"Field '{opt_model_key}' must be a string or null.")

    for bool_key in ("allow_deterministic_fallback", "enable_tesseract_fallback"):
        if bool_key in patch and patch[bool_key] is not None:
            val = patch[bool_key]
            if not isinstance(val, bool):
                raise ValueError(f"Field '{bool_key}' must be a boolean.")
            cleaned[bool_key] = val

    for key, meta in PARAMETER_METADATA.items():
        if key not in patch:
            continue
        raw = patch[key]
        kind = meta["type"]
        if kind == "bool":
            if raw is None:
                continue
            if not isinstance(raw, bool):
                raise ValueError(f"Field '{key}' must be a boolean.")
            cleaned[key] = raw
            if key == "think_mode" and raw:
                warnings.append("Enabling reasoning/thinking mode increases output token usage and latency; increase max_output_tokens if JSON truncates.")
        elif kind == "int":
            if raw is None:
                continue
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise ValueError(f"Field '{key}' must be an integer between {meta['min']} and {meta['max']}.")
            if not (meta["min"] <= raw <= meta["max"]):
                raise ValueError(f"Field '{key}' must be between {meta['min']} and {meta['max']}.")
            cleaned[key] = raw
            if meta.get("ram_warning_above") is not None and raw > meta["ram_warning_above"]:
                warnings.append(f"{meta['label']}={raw} exceeds recommended 8 GB RAM level ({meta['recommended']}).")
        elif kind == "float":
            if raw is None:
                continue
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"Field '{key}' must be a number between {meta['min']} and {meta['max']}.")
            fv = float(raw)
            if not (meta["min"] <= fv <= meta["max"]):
                raise ValueError(f"Field '{key}' must be between {meta['min']} and {meta['max']}.")
            cleaned[key] = round(fv, 4)
        elif kind == "optional_int":
            if raw is None or raw == "":
                cleaned[key] = None
            elif isinstance(raw, bool) or not isinstance(raw, int):
                raise ValueError(f"Field '{key}' must be an integer between {meta['min']} and {meta['max']} or null.")
            elif not (meta["min"] <= raw <= meta["max"]):
                raise ValueError(f"Field '{key}' must be between {meta['min']} and {meta['max']}.")
            else:
                cleaned[key] = raw
        elif kind == "optional_float":
            if raw is None or raw == "":
                cleaned[key] = None
            elif isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"Field '{key}' must be a number between {meta['min']} and {meta['max']} or null.")
            else:
                fv = float(raw)
                if not (meta["min"] <= fv <= meta["max"]):
                    raise ValueError(f"Field '{key}' must be between {meta['min']} and {meta['max']}.")
                cleaned[key] = round(fv, 4)

    return cleaned, warnings


@dataclass
class TaskBudget:
    context_length: int
    max_output_tokens: int
    timeout_seconds: int


@dataclass
class RelayConfig:
    ollama_host: str = field(default_factory=lambda: os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    ollama_max_loaded_models: int = field(default_factory=lambda: _env_int("OLLAMA_MAX_LOADED_MODELS", 1))
    ollama_num_parallel: int = field(default_factory=lambda: _env_int("OLLAMA_NUM_PARALLEL", 1))
    ollama_no_cloud: bool = field(default_factory=lambda: _env_bool("OLLAMA_NO_CLOUD", True))

    # Exact pre-installed laptop models by default; fallback model is strictly optional (empty by default).
    text_model: str = field(default_factory=lambda: os.environ.get("TEXT_MODEL", DEFAULT_TEXT_MODEL))
    ocr_model: str = field(default_factory=lambda: os.environ.get("OCR_MODEL", DEFAULT_OCR_MODEL))
    fallback_model: str = field(default_factory=lambda: os.environ.get("FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL))
    alt_light_model: str = field(default_factory=lambda: os.environ.get("ALT_LIGHT_MODEL", ""))

    # Optional per-agent overrides (empty = share primary text_model so only 1 model stays loaded)
    planner_model: str = field(default_factory=lambda: os.environ.get("PLANNER_MODEL", ""))
    extractor_model: str = field(default_factory=lambda: os.environ.get("EXTRACTOR_MODEL", ""))
    drafter_model: str = field(default_factory=lambda: os.environ.get("DRAFTER_MODEL", ""))

    text_context_length: int = field(default_factory=lambda: _env_int("TEXT_CONTEXT_LENGTH", _env_int("OLLAMA_CONTEXT_LENGTH", DEFAULT_TEXT_CONTEXT_LENGTH)))
    low_memory_context_length: int = field(default_factory=lambda: _env_int("LOW_MEMORY_CONTEXT_LENGTH", DEFAULT_LOW_MEMORY_CONTEXT_LENGTH))
    temperature: float = field(default_factory=lambda: _env_float("TEMPERATURE", 0.0))
    max_output_tokens: int = field(default_factory=lambda: _env_int("MAX_OUTPUT_TOKENS", 1024))
    think_mode: bool = field(default_factory=lambda: _env_bool("OLLAMA_THINK_MODE", False))
    max_retries: int = field(default_factory=lambda: _env_int("MAX_RETRIES", 2))
    request_timeout_seconds: int = field(default_factory=lambda: _env_int("REQUEST_TIMEOUT_SECONDS", 120))
    max_concurrent_inference: int = field(default_factory=lambda: _env_int("MAX_CONCURRENT_INFERENCE", 1))
    max_queue_size: int = field(default_factory=lambda: _env_int("MAX_INFERENCE_QUEUE_SIZE", 16))
    keep_alive_seconds: int = field(default_factory=lambda: _env_int("OLLAMA_KEEP_ALIVE_SECONDS", 60))

    # Advanced optional sampling / runtime knobs (None = let Ollama use model/hardware defaults)
    top_p: Optional[float] = field(default_factory=lambda: _env_opt_float("OLLAMA_TOP_P"))
    top_k: Optional[int] = field(default_factory=lambda: _env_opt_int("OLLAMA_TOP_K"))
    repeat_penalty: Optional[float] = field(default_factory=lambda: _env_opt_float("OLLAMA_REPEAT_PENALTY"))
    seed: Optional[int] = field(default_factory=lambda: _env_opt_int("OLLAMA_SEED"))
    num_gpu: Optional[int] = field(default_factory=lambda: _env_opt_int("OLLAMA_NUM_GPU"))
    num_thread: Optional[int] = field(default_factory=lambda: _env_opt_int("OLLAMA_NUM_THREAD"))

    # Dedicated OCR budgets (NOT capped by text low-memory context length!)
    ocr_context_length: int = field(default_factory=lambda: _env_int("OCR_CONTEXT_LENGTH", DEFAULT_OCR_CONTEXT_LENGTH))
    ocr_max_output_tokens: int = field(default_factory=lambda: _env_int("OCR_MAX_OUTPUT_TOKENS", DEFAULT_OCR_MAX_OUTPUT_TOKENS))
    ocr_initial_dpi: int = field(default_factory=lambda: _env_int("OCR_INITIAL_DPI", 180))
    ocr_retry_dpi: int = field(default_factory=lambda: _env_int("OCR_RETRY_DPI", 260))
    ocr_page_concurrency: int = field(default_factory=lambda: _env_int("OCR_PAGE_CONCURRENCY", 1))
    ocr_timeout_seconds: int = field(default_factory=lambda: _env_int("OCR_TIMEOUT_SECONDS", 120))
    enable_tesseract_fallback: bool = field(default_factory=lambda: _env_bool("ENABLE_TESSERACT_FALLBACK", True))

    hardware_mode: str = field(default_factory=lambda: normalize_hardware_mode(os.environ.get("HARDWARE_MODE", DEFAULT_HARDWARE_MODE)))
    resource_preset: str = field(default_factory=lambda: (os.environ.get("RESOURCE_PRESET", "low_memory").strip().lower() or "low_memory"))
    cloud_enabled: bool = field(default_factory=lambda: _env_bool("CLOUD_ENABLED", False))
    auto_send_enabled: bool = field(default_factory=lambda: _env_bool("AUTO_SEND_ENABLED", False))
    allow_deterministic_fallback: bool = field(default_factory=lambda: _env_bool("ALLOW_DETERMINISTIC_FALLBACK", True))
    store_raw_prompts: bool = field(default_factory=lambda: _env_bool("STORE_RAW_PROMPTS", False))
    confidence_threshold: float = field(default_factory=lambda: _env_float("CONFIDENCE_THRESHOLD", 0.72))

    # Ingestion safety limits
    max_file_size_bytes: int = field(default_factory=lambda: _env_int("MAX_FILE_SIZE_BYTES", 15 * 1024 * 1024))
    max_pdf_pages: int = field(default_factory=lambda: _env_int("MAX_PDF_PAGES", 50))
    max_image_dimension: int = field(default_factory=lambda: _env_int("MAX_IMAGE_DIMENSION", 6000))
    max_decoded_pixels: int = field(default_factory=lambda: _env_int("MAX_DECODED_PIXELS", 25_000_000))
    max_archive_uncompressed_bytes: int = field(default_factory=lambda: _env_int("MAX_ARCHIVE_BYTES", 50 * 1024 * 1024))
    max_archive_ratio: int = field(default_factory=lambda: _env_int("MAX_ARCHIVE_RATIO", 40))
    max_parse_seconds: int = field(default_factory=lambda: _env_int("MAX_PARSE_SECONDS", 30))

    db_path: Path = field(default_factory=lambda: Path(os.environ.get("RELAY_DB_PATH", str(DEFAULT_DB_PATH))))
    uploads_dir: Path = field(default_factory=lambda: Path(os.environ.get("RELAY_UPLOADS_DIR", str(DEFAULT_UPLOADS_DIR))))
    backups_dir: Path = field(default_factory=lambda: Path(os.environ.get("RELAY_BACKUPS_DIR", str(DEFAULT_BACKUPS_DIR))))
    backend_host: str = field(default_factory=lambda: os.environ.get("RELAY_BACKEND_HOST", "127.0.0.1"))
    backend_port: int = field(default_factory=lambda: _env_int("RELAY_BACKEND_PORT", 8000))
    timezone: str = field(default_factory=lambda: os.environ.get("RELAY_TIMEZONE", "Asia/Kolkata"))
    applied_verified_models: Dict[str, str] = field(default_factory=dict)
    unverified_model_preferences: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.hardware_mode = normalize_hardware_mode(self.hardware_mode)
        self.ollama_max_loaded_models = max(1, int(self.ollama_max_loaded_models))
        self.ollama_num_parallel = max(1, int(self.ollama_num_parallel))
        self.max_concurrent_inference = max(1, int(self.max_concurrent_inference))
        self.text_context_length = max(512, int(self.text_context_length))
        self.low_memory_context_length = max(512, int(self.low_memory_context_length))
        self.ocr_context_length = max(1024, int(self.ocr_context_length))
        self.ocr_max_output_tokens = max(256, int(self.ocr_max_output_tokens))
        # Safety locks — never enable cloud calls or automatic external sending implicitly
        self.cloud_enabled = False if not _env_bool("CLOUD_ENABLED", False) else self.cloud_enabled
        if self.resource_preset not in {"low_memory", "balanced", "higher_accuracy", "custom"}:
            self.resource_preset = "custom"
        if not self.applied_verified_models:
            self.applied_verified_models = self.model_slots_dict()

    def snapshot(self) -> "RelayConfig":
        """Return an immutable deep copy of this configuration for pinning to an active job."""
        return copy.deepcopy(self)

    def model_slots_dict(self) -> Dict[str, str]:
        return {k: str(getattr(self, k, "") or "") for k in MODEL_SLOT_KEYS}

    def applied_models_dict(self) -> Dict[str, str]:
        base = self.model_slots_dict()
        if isinstance(self.applied_verified_models, dict) and self.applied_verified_models:
            return {k: str(self.applied_verified_models.get(k, base[k]) or "") for k in MODEL_SLOT_KEYS}
        return base

    def effective_models_dict(self) -> Dict[str, str]:
        """Effective models actually used for inference: never substitutes unverified offline preferences."""
        saved = self.model_slots_dict()
        verified = self.applied_models_dict()
        unverified = self.unverified_model_preferences or {}
        return {
            k: (verified.get(k, "") if k in unverified else saved.get(k, ""))
            for k in MODEL_SLOT_KEYS
        }

    def effective_fallback_model(self) -> str:
        """Return the effective verified fallback text model (empty when disabled or unverified)."""
        return self.effective_models_dict().get("fallback_model", "")

    def model_for_task(self, task_name: str, explicit_override: Optional[str] = None) -> str:
        """Resolve the effective verified model for a given agent task, honoring optional overrides."""
        if explicit_override:
            return explicit_override.strip()
        eff = self.effective_models_dict()
        if task_name == "ocr":
            return eff.get("ocr_model") or self.ocr_model
        if task_name == "planner" and eff.get("planner_model"):
            return eff["planner_model"]
        if task_name == "extractor" and eff.get("extractor_model"):
            return eff["extractor_model"]
        if task_name == "drafter" and eff.get("drafter_model"):
            return eff["drafter_model"]
        return eff.get("text_model") or self.text_model

    def apply_preset(self, preset_name: str) -> Dict[str, Any]:
        """Apply a named resource preset WITHOUT altering user-selected models."""
        key = (preset_name or "").strip().lower()
        if key not in RESOURCE_PRESETS:
            raise ValueError(f"Unknown resource preset '{preset_name}'. Choose from: {sorted(RESOURCE_PRESETS)}.")
        preset = RESOURCE_PRESETS[key]
        applied: Dict[str, Any] = {"resource_preset": key}
        self.resource_preset = key
        for k, v in preset.items():
            if k in {"label", "description"}:
                continue
            setattr(self, k, v)
            applied[k] = v
        return applied

    def reset_to_recommended(self, *, preserve_models: bool = False) -> Dict[str, Any]:
        """Reset runtime configuration to safe 8 GB laptop defaults."""
        if not preserve_models:
            self.text_model = DEFAULT_TEXT_MODEL
            self.ocr_model = DEFAULT_OCR_MODEL
            self.fallback_model = DEFAULT_FALLBACK_MODEL
            self.planner_model = ""
            self.extractor_model = ""
            self.drafter_model = ""
        self.top_p = None
        self.top_k = None
        self.repeat_penalty = None
        self.seed = None
        self.num_gpu = None
        self.num_thread = None
        self.confidence_threshold = 0.72
        self.allow_deterministic_fallback = True
        self.enable_tesseract_fallback = True
        self.apply_preset("low_memory")
        return self.export_persisted_dict()

    def export_persisted_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in PERSISTABLE_SETTING_KEYS}

    def apply_persisted_settings(self, db: Any) -> Dict[str, Any]:
        """Load saved settings from SQLite `app_settings` obeying precedence:
        explicit OS env vars > saved app_settings > .env > code defaults.
        """
        loaded: Dict[str, Any] = {}
        try:
            with db.read() as conn:
                exists = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='app_settings'"
                ).fetchone()
                if not exists:
                    return loaded
                rows = conn.execute("SELECT key, value_json FROM app_settings").fetchall()
        except Exception:
            return loaded

        raw_patch: Dict[str, Any] = {}
        stored_applied: Optional[Dict[str, str]] = None
        stored_unverified: Optional[Dict[str, str]] = None
        for r in rows:
            k = str(r["key"])
            if k == "_applied_verified_models":
                try:
                    parsed = json.loads(r["value_json"])
                    if isinstance(parsed, dict):
                        stored_applied = {str(mk): str(mv or "") for mk, mv in parsed.items() if mk in MODEL_SLOT_KEYS}
                except Exception:
                    pass
                continue
            if k == "_unverified_model_preferences":
                try:
                    parsed = json.loads(r["value_json"])
                    if isinstance(parsed, dict):
                        stored_unverified = {str(mk): str(mv or "") for mk, mv in parsed.items() if mk in MODEL_SLOT_KEYS and str(mv or "").strip()}
                except Exception:
                    pass
                continue
            if k not in PERSISTABLE_SETTING_KEYS:
                continue
            env_name = _SETTING_ENV_MAP.get(k)
            if env_name and is_explicit_os_env(env_name):
                continue  # Explicit process env var retains highest precedence!
            try:
                raw_patch[k] = json.loads(r["value_json"])
            except Exception:
                continue

        if raw_patch:
            try:
                cleaned, _ = validate_setting_patch(raw_patch)
                for k, v in cleaned.items():
                    setattr(self, k, v)
                    loaded[k] = v
            except ValueError:
                # Apply individually so one invalid historical key cannot block other valid settings
                for k, v in raw_patch.items():
                    try:
                        one, _ = validate_setting_patch({k: v})
                        if k in one:
                            setattr(self, k, one[k])
                            loaded[k] = one[k]
                    except ValueError:
                        continue
        if stored_applied is not None:
            self.applied_verified_models = {k: stored_applied.get(k, str(getattr(self, k, "") or "")) for k in MODEL_SLOT_KEYS}
        else:
            self.applied_verified_models = self.model_slots_dict()
        self.unverified_model_preferences = stored_unverified or {}
        return loaded

    def save_persisted_settings(self, db: Any, keys: Optional[List[str]] = None, updated_by: str = "user") -> None:
        """Persist specified (or all) runtime settings into SQLite `app_settings`."""
        from relay.database import utc_now_iso

        target_keys = [k for k in (keys or list(PERSISTABLE_SETTING_KEYS)) if k in PERSISTABLE_SETTING_KEYS]
        if not target_keys:
            return
        now = utc_now_iso()
        with db.write() as conn:
            exists = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='app_settings'"
            ).fetchone()
            if not exists:
                return
            for k in target_keys:
                conn.execute(
                    "INSERT OR REPLACE INTO app_settings (key, value_json, updated_at, updated_by) VALUES (?, ?, ?, ?)",
                    (k, json.dumps(getattr(self, k)), now, updated_by[:80]),
                )

    def save_model_verification_state(self, db: Any, updated_by: str = "user") -> None:
        """Persist applied_verified_models and unverified_model_preferences metadata in SQLite `app_settings`."""
        from relay.database import utc_now_iso

        now = utc_now_iso()
        with db.write() as conn:
            exists = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='app_settings'"
            ).fetchone()
            if not exists:
                return
            conn.execute(
                "INSERT OR REPLACE INTO app_settings (key, value_json, updated_at, updated_by) VALUES (?, ?, ?, ?)",
                ("_applied_verified_models", json.dumps(self.applied_models_dict()), now, updated_by[:80]),
            )
            conn.execute(
                "INSERT OR REPLACE INTO app_settings (key, value_json, updated_at, updated_by) VALUES (?, ?, ?, ?)",
                ("_unverified_model_preferences", json.dumps(self.unverified_model_preferences or {}), now, updated_by[:80]),
            )

    def env_overridden_keys(self) -> List[str]:
        return [k for k, env_name in _SETTING_ENV_MAP.items() if is_explicit_os_env(env_name)]

    @property
    def env_file_loaded(self) -> str | None:
        return _ENV_LOADED_PATH

    def effective_ollama_url(self) -> str:
        host = self.ollama_host.strip().rstrip("/")
        if not host.startswith(("http://", "https://")):
            host = f"http://{host}"
        return host

    def budget_for(self, task_name: str) -> TaskBudget:
        if task_name == "ocr":
            return TaskBudget(
                context_length=max(1024, int(self.ocr_context_length)),
                max_output_tokens=max(256, int(self.ocr_max_output_tokens)),
                timeout_seconds=max(30, int(self.ocr_timeout_seconds)),
            )
        low_mem = self.hardware_mode == "low_memory"
        base_ctx = min(self.low_memory_context_length, self.text_context_length) if low_mem else self.text_context_length
        # Allow user-configured context up to configured cap (do not silently shrink when user asks for 4096+ in balanced/higher_accuracy)
        budgets = {
            "planner": TaskBudget(
                context_length=base_ctx,
                max_output_tokens=self.max_output_tokens,
                timeout_seconds=self.request_timeout_seconds,
            ),
            "extractor": TaskBudget(
                context_length=base_ctx,
                max_output_tokens=min(self.max_output_tokens, max(896, self.max_output_tokens)),
                timeout_seconds=self.request_timeout_seconds,
            ),
            "drafter": TaskBudget(
                context_length=base_ctx,
                max_output_tokens=min(self.max_output_tokens, 1024),
                timeout_seconds=self.request_timeout_seconds,
            ),
        }
        return budgets.get(task_name, TaskBudget(base_ctx, self.max_output_tokens, self.request_timeout_seconds))

    def to_safe_dict(self) -> Dict[str, Any]:
        return {
            "ollama_host": self.effective_ollama_url(),
            "ollama_max_loaded_models": self.ollama_max_loaded_models,
            "ollama_num_parallel": self.ollama_num_parallel,
            "ollama_no_cloud": self.ollama_no_cloud,
            "text_model": self.text_model,
            "ocr_model": self.ocr_model,
            "fallback_model": self.fallback_model,
            "alt_light_model": self.alt_light_model,
            "planner_model": self.planner_model,
            "extractor_model": self.extractor_model,
            "drafter_model": self.drafter_model,
            "applied_models": self.applied_models_dict(),
            "saved_preferences": self.model_slots_dict(),
            "verified_configuration": self.applied_models_dict(),
            "effective_configuration": self.effective_models_dict(),
            "pending_configuration": dict(self.unverified_model_preferences or {}),
            "unverified_preferences": dict(self.unverified_model_preferences or {}),
            "has_unverified_models": bool(self.unverified_model_preferences),
            "model_verification_status": (
                "UNVERIFIED_OLLAMA_OFFLINE" if self.unverified_model_preferences else "CONFIGURED"
            ),
            "text_context_length": self.text_context_length,
            "low_memory_context_length": self.low_memory_context_length,
            "effective_text_context_length": self.budget_for("planner").context_length,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
            "think_mode": self.think_mode,
            "max_retries": self.max_retries,
            "request_timeout_seconds": self.request_timeout_seconds,
            "max_concurrent_inference": self.max_concurrent_inference,
            "max_queue_size": self.max_queue_size,
            "keep_alive_seconds": self.keep_alive_seconds,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repeat_penalty": self.repeat_penalty,
            "seed": self.seed,
            "num_gpu": self.num_gpu,
            "num_thread": self.num_thread,
            "ocr_context_length": self.ocr_context_length,
            "ocr_max_output_tokens": self.ocr_max_output_tokens,
            "ocr_initial_dpi": self.ocr_initial_dpi,
            "ocr_page_concurrency": self.ocr_page_concurrency,
            "ocr_timeout_seconds": self.ocr_timeout_seconds,
            "enable_tesseract_fallback": self.enable_tesseract_fallback,
            "hardware_mode": self.hardware_mode,
            "resource_preset": self.resource_preset,
            "cloud_enabled": self.cloud_enabled,
            "auto_send_enabled": self.auto_send_enabled,
            "allow_deterministic_fallback": self.allow_deterministic_fallback,
            "store_raw_prompts": self.store_raw_prompts,
            "confidence_threshold": self.confidence_threshold,
            "env_overridden_keys": self.env_overridden_keys(),
            "precedence_order": [
                "1. Explicit OS environment variables",
                "2. Saved local application settings (SQLite app_settings)",
                "3. Repository .env file",
                "4. Code defaults (8 GB RAM low_memory profile)",
            ],
            "limits": {
                "max_file_size_mb": round(self.max_file_size_bytes / (1024 * 1024), 2),
                "max_pdf_pages": self.max_pdf_pages,
                "max_image_dimension": self.max_image_dimension,
                "max_decoded_pixels": self.max_decoded_pixels,
                "max_parse_seconds": self.max_parse_seconds,
            },
            "timezone": self.timezone,
            "db_path": str(self.db_path),
            "env_file_loaded": _ENV_LOADED_PATH,
            "task_budgets": {
                k: vars(self.budget_for(k)) for k in ("planner", "extractor", "drafter", "ocr")
            },
        }
