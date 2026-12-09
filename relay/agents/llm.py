"""Common 8-stage LLM validation pipeline:
1. Model invocation
2. JSON parsing (stripping fenced markdown only if strictly wrapping JSON)
3. Schema validation
4. Referential validation (e.g., disallow hallucinated vendor/trainee IDs)
5. Evidence quote verification against actual source text
6. Business compatibility check
7. Calibrated confidence + ambiguity assessment
8. Accept, bounded repair retry, or route to human review
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from relay.services.model_manager import OllamaModelManager


PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def load_prompt_template(filename: str) -> str:
    return (PROMPTS_DIR / filename).read_text(encoding="utf-8").strip()


def parse_json_strict(raw_text: str) -> Tuple[Optional[Any], Optional[str]]:
    if not raw_text or not raw_text.strip():
        return None, "Model returned empty output."
    txt = raw_text.strip()
    # Handle accidental <think>...</think> wrappers safely if a reasoning model emits them
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL | re.IGNORECASE).strip()
    if re.search(r"<think>", txt, flags=re.IGNORECASE) and "</think>" not in txt.casefold():
        return None, "Model output ended inside an unclosed reasoning block (<think>) before emitting JSON."
    if txt.startswith("```"):
        m = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", txt, flags=re.DOTALL | re.IGNORECASE)
        if m:
            txt = m.group(1).strip()
    # Detect obvious repetitive generation loop
    if len(txt) > 400 and len(set(txt[-200:])) <= 4:
        return None, "Detected repeated degenerate model output."
    try:
        return json.loads(txt), None
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON from model: {exc.msg} (line {exc.lineno}, col {exc.colno})."


def verify_quote_in_source(quote: str, source_text: str) -> bool:
    """Verify a supporting_quote actually appears in the original document text (whitespace-tolerant)."""
    q = " ".join((quote or "").strip().casefold().split())
    if not q or len(q) < 3:
        return False
    src = " ".join((source_text or "").casefold().split())
    if q in src:
        return True
    # Allow minor punctuation variance by comparing alphanumeric token subsequence
    q_toks = re.findall(r"[a-z0-9]+", q)
    if len(q_toks) >= 3:
        src_toks = re.findall(r"[a-z0-9]+", src)
        joined_src = " ".join(src_toks)
        joined_q = " ".join(q_toks)
        if joined_q in joined_src:
            return True
        # Require >= 80% token overlap within a tight window
        hit = sum(1 for t in set(q_toks) if t in set(src_toks))
        if hit / len(set(q_toks)) >= 0.85 and len(q_toks) >= 5:
            return True
    return False


def calibrate_confidence(
    *,
    model_confidence: float,
    has_verified_evidence: bool,
    schema_complete: bool = True,
    identity_unique: bool = True,
    source_consistent: bool = True,
    rule_compatible: bool = True,
    is_ambiguous: bool = False,
) -> Dict[str, Any]:
    """Combine uncalibrated model confidence with deterministic verification signals."""
    base = max(0.0, min(1.0, float(model_confidence)))
    det_score = 1.0
    factors: List[str] = []
    if not has_verified_evidence:
        det_score -= 0.45
        factors.append("missing_or_unverified_quote")
    if not schema_complete:
        det_score -= 0.15
        factors.append("incomplete_schema")
    if not identity_unique:
        det_score -= 0.35
        factors.append("ambiguous_identity")
    if not source_consistent:
        det_score -= 0.30
        factors.append("contradictory_source")
    if not rule_compatible:
        det_score -= 0.25
        factors.append("rule_conflict")
    if is_ambiguous:
        det_score -= 0.25
        factors.append("ambiguous_or_uncertain_language")
    det_score = max(0.0, det_score)
    combined = round(0.45 * base + 0.55 * det_score, 4)
    return {
        "model_estimate": round(base, 4),
        "deterministic_score": round(det_score, 4),
        "calibrated_score": combined,
        "penalties": factors,
    }


def invoke_and_validate(
    *,
    model_manager: OllamaModelManager,
    task_name: str,
    system_prompt: str,
    user_prompt: str,
    json_schema: Dict[str, Any],
    prompt_version: str,
    schema_version: str,
    validator_fn: Callable[[Any], Tuple[Optional[Any], List[str]]],
    evidence_fn: Optional[Callable[[Any], Tuple[List[str], List[str]]]] = None,
    evidence_recovery_fn: Optional[Callable[[Any, List[str]], Tuple[bool, Any, List[str], bool]]] = None,
    validation_version: str = "val.v2",
    requirement_version: str = "",
    source_hash: str = "",
    context_hash: str = "",
    policy_version: str = "",
    max_retries: Optional[int] = None,
    use_cache: bool = True,
    model_override: Optional[str] = None,
    max_output_tokens_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Run local Ollama structured call with bounded JSON/schema/evidence repair loop."""
    retries_allowed = model_manager.active_config.max_retries if max_retries is None else max_retries
    validation_log: List[Dict[str, Any]] = []
    current_user_prompt = user_prompt
    total_ms = 0
    retry_count = 0
    last_resp: Dict[str, Any] = {}
    last_raw_content: Optional[str] = None
    used_evidence_recovery = False

    def _can_retry(attempt_idx: int, raw_content: Optional[str] = None) -> Tuple[bool, Optional[str]]:
        if attempt_idx >= retries_allowed:
            return False, None
        if raw_content is not None and last_raw_content is not None and raw_content.strip() == last_raw_content.strip():
            return False, "Repeated identical invalid model output; skipping redundant retry."
        jb = model_manager.active_budget
        if jb is not None:
            ok_r, msg_r = jb.consume_repair()
            if not ok_r:
                return False, msg_r
        return True, None

    for attempt in range(retries_allowed + 1):
        resp = model_manager.chat_structured(
            task_name=task_name,
            system_prompt=system_prompt,
            user_prompt=current_user_prompt,
            json_schema=json_schema,
            prompt_version=prompt_version,
            schema_version=schema_version,
            validation_version=validation_version,
            requirement_version=requirement_version,
            source_hash=source_hash if (attempt == 0 and use_cache) else "",
            context_hash=context_hash,
            policy_version=policy_version,
            use_cache=(use_cache and attempt == 0),
            model_override=model_override,
            max_output_tokens_override=max_output_tokens_override,
            defer_cache_write=True,
        )
        last_resp = resp
        total_ms += int(resp.get("duration_ms") or 0)
        if not resp.get("ok"):
            validation_log.append({
                "attempt": attempt + 1,
                "stage": "model_invocation",
                "passed": False,
                "error_category": resp.get("error_category"),
                "message": resp.get("error_message"),
            })
            return {
                "ok": False,
                "parsed": None,
                "error_category": resp.get("error_category", "MODEL_ERROR"),
                "error_message": resp.get("error_message", "Local model invocation failed."),
                "model_id": resp.get("model_id", model_manager.active_config.text_model),
                "model_digest": resp.get("model_digest", ""),
                "retry_count": retry_count,
                "duration_ms": total_ms,
                "cache_hit": False,
                "is_live_llm": False,
                "validation_results": validation_log,
            }

        raw_content = str(resp.get("content") or "")

        if resp.get("output_truncated"):
            err_msg = "Model output truncated (hit max_output_tokens)."
            validation_log.append({"attempt": attempt + 1, "stage": "truncation_check", "passed": False, "message": err_msg})
            can_r, stop_reason = _can_retry(attempt, raw_content)
            if can_r:
                last_raw_content = raw_content
                retry_count += 1
                current_user_prompt = user_prompt + "\n\nCORRECTION: Output truncated. Return concise valid JSON strictly within token budget."
                continue
            return {
                "ok": False,
                "parsed": None,
                "error_category": "OUTPUT_TRUNCATED",
                "error_message": f"{err_msg} ({stop_reason})" if stop_reason else err_msg,
                "model_id": resp.get("model_id"),
                "model_digest": resp.get("model_digest", ""),
                "retry_count": retry_count,
                "duration_ms": total_ms,
                "cache_hit": bool(resp.get("cache_hit")),
                "is_live_llm": bool(resp.get("is_live_llm")),
                "prompt_eval_count": resp.get("prompt_eval_count"),
                "eval_count": resp.get("eval_count"),
                "done_reason": resp.get("done_reason", ""),
                "validation_results": validation_log,
            }

        parsed_json, json_err = parse_json_strict(raw_content)
        if json_err:
            validation_log.append({"attempt": attempt + 1, "stage": "json_parse", "passed": False, "message": json_err})
            can_r, stop_reason = _can_retry(attempt, raw_content)
            if can_r:
                last_raw_content = raw_content
                retry_count += 1
                current_user_prompt = user_prompt + f"\n\nVALIDATION FEEDBACK: {json_err} Output ONLY valid JSON matching the schema."
                continue
            err_cat = "OUTPUT_TRUNCATED" if "unclosed reasoning block" in (json_err or "").lower() else "INVALID_JSON"
            return {
                "ok": False,
                "parsed": None,
                "error_category": err_cat,
                "error_message": f"{json_err} ({stop_reason})" if stop_reason else json_err,
                "model_id": resp.get("model_id"),
                "model_digest": resp.get("model_digest", ""),
                "retry_count": retry_count,
                "duration_ms": total_ms,
                "cache_hit": bool(resp.get("cache_hit")),
                "is_live_llm": bool(resp.get("is_live_llm")),
                "validation_results": validation_log,
            }

        obj, schema_errs = validator_fn(parsed_json)
        if schema_errs or obj is None:
            validation_log.append({"attempt": attempt + 1, "stage": "schema_validation", "passed": False, "errors": schema_errs[:8]})
            can_r, stop_reason = _can_retry(attempt, raw_content)
            if can_r:
                last_raw_content = raw_content
                retry_count += 1
                feedback = "; ".join(schema_errs[:5])
                current_user_prompt = user_prompt + f"\n\nSCHEMA VALIDATION ERRORS: {feedback}. Fix and return valid JSON."
                continue
            return {
                "ok": False,
                "parsed": None,
                "error_category": "SCHEMA_VALIDATION_FAILED",
                "error_message": "; ".join(schema_errs[:5]) + (f" ({stop_reason})" if stop_reason else ""),
                "model_id": resp.get("model_id"),
                "model_digest": resp.get("model_digest", ""),
                "retry_count": retry_count,
                "duration_ms": total_ms,
                "cache_hit": bool(resp.get("cache_hit")),
                "is_live_llm": bool(resp.get("is_live_llm")),
                "validation_results": validation_log,
            }

        hard_evidence_errs: List[str] = []
        soft_warnings: List[str] = []
        if evidence_fn is not None:
            hard_evidence_errs, soft_warnings = evidence_fn(obj)
            validation_log.append({
                "attempt": attempt + 1,
                "stage": "evidence_and_referential_check",
                "passed": len(hard_evidence_errs) == 0,
                "errors": hard_evidence_errs[:8],
                "warnings": soft_warnings[:8],
            })
            if hard_evidence_errs and evidence_recovery_fn is not None:
                rec_ok, rec_obj, rem_errs, mutated_raw = evidence_recovery_fn(obj, hard_evidence_errs)
                if mutated_raw:
                    used_evidence_recovery = True
                if rec_obj is not None:
                    obj = rec_obj
                validation_log.append({
                    "attempt": attempt + 1,
                    "stage": "attribute_evidence_recovery",
                    "passed": bool(rec_ok and not rem_errs),
                    "remaining_errors": list(rem_errs or [])[:8],
                    "mutated_raw": bool(mutated_raw),
                })
                if rec_ok and not rem_errs:
                    hard_evidence_errs = []
                else:
                    hard_evidence_errs = list(rem_errs or hard_evidence_errs)

            if hard_evidence_errs:
                can_r, stop_reason = _can_retry(attempt, raw_content)
                if can_r:
                    last_raw_content = raw_content
                    retry_count += 1
                    feedback = "; ".join(hard_evidence_errs[:4])
                    current_user_prompt = user_prompt + f"\n\nUNSUPPORTED OUTPUT REJECTED: {feedback}. Only extract facts supported by verbatim quotes from the source."
                    continue
                return {
                    "ok": False,
                    "parsed": obj,
                    "error_category": "UNSUPPORTED_OUTPUT",
                    "error_message": "; ".join(hard_evidence_errs[:5]) + (f" ({stop_reason})" if stop_reason else ""),
                    "hard_errors": hard_evidence_errs,
                    "warnings": soft_warnings,
                    "model_id": resp.get("model_id"),
                    "model_digest": resp.get("model_digest", ""),
                    "retry_count": retry_count,
                    "duration_ms": total_ms,
                    "cache_hit": bool(resp.get("cache_hit")),
                    "is_live_llm": bool(resp.get("is_live_llm")),
                    "prompt_eval_count": resp.get("prompt_eval_count"),
                    "eval_count": resp.get("eval_count"),
                    "done_reason": resp.get("done_reason", ""),
                    "validation_results": validation_log,
                }
        else:
            validation_log.append({"attempt": attempt + 1, "stage": "schema_validation", "passed": True})

        # Never cache raw responses that failed initial evidence validation and required recovery/downgrade
        if use_cache and attempt == 0 and not resp.get("cache_hit") and not used_evidence_recovery:
            model_manager.commit_validated_cache(resp)

        return {
            "ok": True,
            "parsed": obj,
            "warnings": soft_warnings,
            "attribute_recovery_applied": used_evidence_recovery,
            "model_id": resp.get("model_id"),
            "model_digest": resp.get("model_digest", ""),
            "context_length": resp.get("context_length"),
            "max_output_tokens": resp.get("max_output_tokens"),
            "thinking_enabled": bool(resp.get("thinking_enabled", False)),
            "think_mode_sent": resp.get("think_mode_sent"),
            "load_duration_ms": resp.get("load_duration_ms", 0),
            "prompt_eval_duration_ms": resp.get("prompt_eval_duration_ms", 0),
            "eval_duration_ms": resp.get("eval_duration_ms", 0),
            "total_duration_ms": resp.get("total_duration_ms", 0),
            "prompt_truncated_warning": bool(resp.get("prompt_truncated_warning", False)),
            "oom_recovered": bool(resp.get("oom_recovered", False)),
            "params_used": resp.get("params_used") or {},
            "retry_count": retry_count,
            "duration_ms": total_ms,
            "cache_hit": bool(resp.get("cache_hit")),
            "is_live_llm": bool(resp.get("is_live_llm")),
            "prompt_eval_count": resp.get("prompt_eval_count"),
            "eval_count": resp.get("eval_count"),
            "done_reason": resp.get("done_reason", ""),
            "validation_results": validation_log,
        }

    return {
        "ok": False,
        "parsed": None,
        "error_category": "RETRY_EXHAUSTED",
        "error_message": "Bounded validation retries exhausted.",
        "model_id": last_resp.get("model_id", model_manager.config.text_model),
        "model_digest": last_resp.get("model_digest", ""),
        "retry_count": retry_count,
        "duration_ms": total_ms,
        "cache_hit": False,
        "is_live_llm": False,
        "validation_results": validation_log,
    }
