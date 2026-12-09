"""Deterministic Orchestrator coordinating planning, clarifications, Scenario B sample pack import, daily runs, reports, and jobs."""

from __future__ import annotations

import hashlib
import json
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from relay.agents.drafter import run_drafter_agent
from relay.agents.planner import compute_plan_readiness, extract_shift_policy_answer, run_planner_agent
from relay.approvals import compute_content_hash
from relay.config import RelayConfig, SAMPLE_PACK_DIR, default_project_date
from relay.database import Database, rows_to_dicts, safe_storage_copy, utc_now_iso
from relay.ingestion.classifier import validate_upload_bytes
from relay.ingestion.csv_parser import stream_csv_rows
from relay.ingestion.email_parser import scan_prompt_injection
from relay.ingestion.ocr import enrich_pdf_pages_with_selective_ocr, ocr_single_image
from relay.ingestion.pdf_parser import extract_pdf_pages
from relay.ledger import append_ledger_entry, get_financial_summary
from relay.runner import recalculate_project_states, run_daily_batch
from relay.sample_manifest import SAMPLE_PACK_MANIFEST, SAMPLE_PROJECTS_META
from relay.services.communication_service import create_draft
from relay.services.model_manager import OllamaModelManager
from relay.services.review_service import open_review_item
from relay.tools.cost_calculator import format_inr, inr_to_paise
from relay.tools.identity_resolver import normalize_name
from relay.tools.schedule_checker import extract_dates_from_notes
from relay.tracing import record_agent_trace, record_rule_evaluations
from relay.versioning import _load_catalog_batches, _load_confirmed_reservations, compare_plan_versions


class RelayOrchestrator:
    """Single authoritative application service wired to SQLite and shared Ollama ModelManager."""

    def __init__(self, config: Optional[RelayConfig] = None, db: Optional[Database] = None, model_manager: Optional[OllamaModelManager] = None):
        self.config = config or RelayConfig()
        self.db = db or Database.from_config(self.config)
        self.db.migrate()
        self.config.apply_persisted_settings(self.db)
        self.model_manager = model_manager or OllamaModelManager(self.config, db=self.db)
        self._sample_import_lock = threading.RLock()

    @staticmethod
    def _plan_error_response(
        *,
        project_id: Optional[int],
        error: str,
        error_category: str = "PLANNING_FAILED",
        plan_version_id: Optional[int] = None,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return {
            "ok": False,
            "status": "FAILED",
            "project_id": project_id,
            "plan_version_id": plan_version_id,
            "version_number": None,
            "run_id": run_id,
            "error": error,
            "error_category": error_category,
        }

    # --- Job helpers ---
    def create_job(self, job_type: str, project_id: Optional[int] = None, idempotency_key: Optional[str] = None) -> Tuple[bool, str, Dict[str, Any]]:
        if idempotency_key:
            with self.db.read() as conn:
                ex = conn.execute("SELECT * FROM processing_jobs WHERE request_idempotency_key = ?", (idempotency_key,)).fetchone()
                if ex:
                    d = dict(ex)
                    d["result"] = json.loads(d.pop("result_json") or "null")
                    return False, d["id"], d
        jid = f"job_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self.db.write() as conn:
            conn.execute(
                "INSERT INTO processing_jobs (id, project_id, job_type, status, progress_pct, current_step, request_idempotency_key, created_at, updated_at) VALUES (?, ?, ?, 'IN_PROGRESS', 10, 'Initializing', ?, ?, ?)",
                (jid, project_id, job_type, idempotency_key, now, now),
            )
        return True, jid, {"id": jid, "status": "IN_PROGRESS"}

    def finish_job(self, job_id: str, status: str, result: Any = None, next_action: str = "", error_cat: Optional[str] = None, error_msg: Optional[str] = None) -> None:
        with self.db.write() as conn:
            conn.execute(
                """
                UPDATE processing_jobs
                SET status = ?, progress_pct = ?, current_step = ?, next_required_action = ?,
                    result_json = ?, error_category = ?, error_message = ?, updated_at = ?
                WHERE id = ?
                """,
                (status, 100 if status in {"COMPLETED", "AWAITING_APPROVAL", "NEEDS_CLARIFICATION", "NEEDS_REVIEW", "BLOCKED"} else 0, status.replace("_", " ").title(), next_action, json.dumps(result, default=str)[:16000] if result is not None else None, error_cat, error_msg, utc_now_iso(), job_id),
            )

    # --- Reference Vendor & Batch Catalog ---
    def import_vendors_csv(self, raw_bytes: bytes, project_scope: str = "GLOBAL", custom_mapping: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        _, _, row_iter = stream_csv_rows(raw_bytes, custom_mapping=custom_mapping)
        vendors_upserted = 0
        skills_upserted = 0
        rejected: List[str] = []
        now = utc_now_iso()
        with self.db.write() as conn:
            for r_no, c, _ in row_iter:
                vcode = c.get("vendor_code", "").strip()
                vname = c.get("vendor_name", "").strip()
                skill = c.get("skill", "").strip()
                if not (vcode and vname and skill):
                    rejected.append(f"Row {r_no}: missing vendor_id, vendor_name, or skill.")
                    continue
                try:
                    fee_p = inr_to_paise(c.get("fee_inr", "0"))
                except ValueError as exc:
                    rejected.append(f"Row {r_no}: {exc}")
                    continue
                if fee_p < 0:
                    rejected.append(f"Row {r_no} ({vcode} {skill}): rejected negative fee ({c.get('fee_inr')}).")
                    continue
                cert_off = c.get("cert_offered", "").strip().casefold() in {"yes", "true", "1", "y"}
                raw_cf = c.get("cert_fee_inr", "").strip()
                cert_fee_p: Optional[int] = None
                if cert_off and raw_cf:
                    cert_fee_p = inr_to_paise(raw_cf)
                    if cert_fee_p < 0:
                        rejected.append(f"Row {r_no} ({vcode}): rejected negative certification fee.")
                        continue
                seats = max(1, int(float(c.get("seats_per_batch") or "1")))
                mode = (c.get("mode") or "classroom").strip().casefold()
                if mode not in {"classroom", "online", "hybrid"}:
                    mode = "classroom"
                conn.execute(
                    """
                    INSERT INTO vendors (project_scope, vendor_code, vendor_name, city, mode, contact_email, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(project_scope, vendor_code)
                    DO UPDATE SET vendor_name = excluded.vendor_name, city = excluded.city, mode = excluded.mode, contact_email = excluded.contact_email
                    """,
                    (project_scope, vcode, vname, c.get("city", ""), mode, c.get("contact_email", ""), now),
                )
                vid = int(conn.execute("SELECT id FROM vendors WHERE project_scope = ? AND vendor_code = ?", (project_scope, vcode)).fetchone()["id"])
                vendors_upserted += 1
                conn.execute(
                    """
                    INSERT INTO vendor_skills (vendor_id, skill, fee_per_trainee_paise, certification_offered, certification_fee_paise, seats_per_batch)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(vendor_id, skill)
                    DO UPDATE SET fee_per_trainee_paise = excluded.fee_per_trainee_paise,
                                  certification_offered = excluded.certification_offered,
                                  certification_fee_paise = excluded.certification_fee_paise,
                                  seats_per_batch = excluded.seats_per_batch
                    """,
                    (vid, skill, fee_p, 1 if cert_off else 0, cert_fee_p, seats),
                )
                skills_upserted += 1
        return {"vendors_upserted": vendors_upserted, "skills_upserted": skills_upserted, "rejected": rejected}

    def import_vendor_batches_csv(self, raw_bytes: bytes, project_scope: str = "GLOBAL", custom_mapping: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        _, _, row_iter = stream_csv_rows(raw_bytes, custom_mapping=custom_mapping)
        batches_upserted = 0
        rejected: List[str] = []
        with self.db.write() as conn:
            for r_no, c, _ in row_iter:
                vcode = c.get("vendor_code", "").strip()
                bcode = c.get("batch_code", "").strip()
                skill = c.get("skill", "").strip()
                if not (vcode and bcode and skill):
                    rejected.append(f"Row {r_no}: missing vendor_id, batch_code, or skill.")
                    continue
                vrow = conn.execute("SELECT id FROM vendors WHERE project_scope = ? AND vendor_code = ?", (project_scope, vcode)).fetchone()
                if not vrow and project_scope != "GLOBAL":
                    vrow = conn.execute("SELECT id FROM vendors WHERE project_scope = 'GLOBAL' AND vendor_code = ?", (vcode,)).fetchone()
                if not vrow:
                    rejected.append(f"Row {r_no}: unknown vendor_code '{vcode}'.")
                    continue
                vid = int(vrow["id"])
                seats_left = int(float(c.get("seats_left") or "0"))
                if seats_left < 0:
                    rejected.append(f"Row {r_no}: negative seats_left rejected.")
                    continue
                vs = conn.execute("SELECT seats_per_batch FROM vendor_skills WHERE vendor_id = ? AND LOWER(skill) = LOWER(?)", (vid, skill)).fetchone()
                seats_total = max(seats_left, int(vs["seats_per_batch"]) if vs else seats_left, 1)
                notes = c.get("notes", "")
                cert_d, retest_d = extract_dates_from_notes(notes)
                conn.execute(
                    """
                    INSERT INTO vendor_batches (vendor_id, skill, batch_code, start_date, end_date, sessions_schedule, test_day, cert_exam_date, retest_day, seats_total, seats_left, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(vendor_id, batch_code)
                    DO UPDATE SET start_date = excluded.start_date, end_date = excluded.end_date,
                                  sessions_schedule = excluded.sessions_schedule, test_day = excluded.test_day,
                                  cert_exam_date = excluded.cert_exam_date, retest_day = excluded.retest_day,
                                  seats_left = excluded.seats_left, notes = excluded.notes
                    """,
                    (vid, skill, bcode, c.get("start_date", ""), c.get("end_date", ""), c.get("sessions", ""), c.get("test_day") or None, cert_d, retest_d, seats_total, seats_left, notes),
                )
                batches_upserted += 1
        return {"batches_upserted": batches_upserted, "rejected": rejected}

    # --- Projects & Roster ---
    def create_project(
        self,
        *,
        client_name: str,
        project_code: str,
        title: str,
        simulated_date: Optional[str] = None,
        contact_name: str = "",
        contact_email: str = "",
        location: str = "",
    ) -> Dict[str, Any]:
        simulated_date = (simulated_date or "").strip() or default_project_date(self.config.timezone)
        now = utc_now_iso()
        with self.db.write() as conn:
            crow = conn.execute("SELECT id FROM clients WHERE name = ?", (client_name.strip(),)).fetchone()
            if crow:
                cid = int(crow["id"])
                if contact_email:
                    conn.execute("UPDATE clients SET primary_contact_name = COALESCE(NULLIF(?, ''), primary_contact_name), primary_contact_email = ? WHERE id = ?", (contact_name, contact_email, cid))
            else:
                cur_c = conn.execute(
                    "INSERT INTO clients (name, primary_contact_name, primary_contact_email, created_at) VALUES (?, ?, ?, ?)",
                    (client_name.strip(), contact_name, contact_email, now),
                )
                cid = int(cur_c.lastrowid)
            existing = conn.execute("SELECT * FROM projects WHERE client_id = ? AND project_code = ?", (cid, project_code.strip())).fetchone()
            if existing:
                return dict(existing)
            cur_p = conn.execute(
                """
                INSERT INTO projects (client_id, project_code, title, location, status, simulated_date, timezone, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'DRAFT', ?, ?, ?, ?)
                """,
                (cid, project_code.strip(), title.strip(), location.strip(), simulated_date, self.config.timezone, now, now),
            )
            return dict(conn.execute("SELECT * FROM projects WHERE id = ?", (cur_p.lastrowid,)).fetchone())

    def import_roster_csv(self, project_id: int, raw_bytes: bytes, custom_mapping: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        _, _, row_iter = stream_csv_rows(raw_bytes, custom_mapping=custom_mapping)
        imported = 0
        skipped = 0
        now = utc_now_iso()
        rows_batch: List[Tuple[int, str, str, str, str, str, str, str, str]] = []
        for _, c, _ in row_iter:
            tcode = c.get("trainee_code", "").strip()
            fname = c.get("full_name", "").strip()
            if not (tcode and fname):
                skipped += 1
                continue
            rows_batch.append((
                project_id, tcode, fname, normalize_name(fname),
                c.get("phone", ""), c.get("email", ""), c.get("city", ""), c.get("sourced_from", ""), now,
            ))

        with self.db.write() as conn:
            for chunk_start in range(0, len(rows_batch), 500):
                chunk = rows_batch[chunk_start : chunk_start + 500]
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO trainees (project_id, trainee_code, full_name, normalized_name, phone, email, city, sourced_from, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    chunk,
                )
            trows = conn.execute("SELECT id FROM trainees WHERE project_id = ?", (project_id,)).fetchall()
            mem_rows = [(project_id, int(r["id"]), now) for r in trows]
            for chunk_start in range(0, len(mem_rows), 500):
                conn.executemany(
                    "INSERT OR IGNORE INTO project_memberships (project_id, trainee_id, overall_stage, stage_updated_at) VALUES (?, ?, 'ENROLLED', ?)",
                    mem_rows[chunk_start : chunk_start + 500],
                )
            imported = len(trows)
        return {"trainees_total": imported, "rows_in_file": len(rows_batch), "skipped": skipped}

    # --- Brief Ingestion & Agent 1 Planning + Clarification ---
    @staticmethod
    def _canon_clar_key(key: str) -> str:
        kl = str(key or "").strip().casefold()
        if ":" in kl:
            p, s = kl.split(":", 1)
            p_c = p.strip()
            s_c = s.strip()
            if p_c in {"track", "track_required", "required"}:
                return f"track_required:{s_c}"
            if p_c in {"certification", "certification_required", "cert"}:
                return f"certification:{s_c}"
            if p_c in {"payer", "track_payer"}:
                return f"payer:{s_c}"
        return kl

    @staticmethod
    def _build_verified_clarification_answers(
        p_out: Any,
        *,
        source_text: str = "",
        headcount_qualification: str = "",
    ) -> Dict[str, Tuple[bool, str, str]]:
        """Map canonical field_keys to (is_verified_resolved, answer_text, evidence_text)
        strictly from persisted post-merge PlannerOutput status and explicit source text."""
        out: Dict[str, Tuple[bool, str, str]] = {}
        scalar_keys = (
            "client_name", "contact_name", "contact_email", "role_title", "location",
            "headcount", "work_mode", "training_mode_preference", "preferred_vendor",
            "start_date", "interview_date", "offer_date", "joining_date",
        )
        for fk in scalar_keys:
            ef = getattr(p_out, fk, None)
            if ef is None:
                out[fk] = (False, "", "")
                continue
            st = str(getattr(ef, "extraction_status", "UNKNOWN") or "UNKNOWN").upper()
            val = getattr(ef, "value", None)
            quote = str(getattr(ef, "supporting_quote", "") or "").strip()
            if fk == "headcount":
                hq = str(headcount_qualification or "").upper()
                resolved = (
                    st in {"KNOWN", "HUMAN_VERIFIED"}
                    and val is not None
                    and str(val).isdigit()
                    and hq not in {"APPROXIMATE", "RANGE", "UNKNOWN", "UNCONFIRMED"}
                )
                ans = f"{val} trainees" if resolved else ""
            else:
                resolved = st in {"KNOWN", "HUMAN_VERIFIED"} and val not in {None, "", "unknown"}
                ans = str(val) if resolved else ""
            out[fk] = (resolved, ans, quote)

        for tr in getattr(p_out, "tracks", []) or []:
            sk = str(getattr(tr, "skill", "") or "").strip()
            if not sk:
                continue
            sk_l = sk.casefold()
            quote = str(getattr(tr, "supporting_quote", "") or "").strip()
            req = getattr(tr, "required", None)
            if req is False:
                excl_ans = f"{sk} training not required"
                out[f"track:{sk_l}"] = (True, excl_ans, quote)
                out[f"track_required:{sk_l}"] = (True, excl_ans, quote)
                out[f"payer:{sk_l}"] = (True, excl_ans, quote)
                out[f"certification:{sk_l}"] = (True, excl_ans, quote)
                continue

            r_scope = str(getattr(tr, "requirement_scope", "") or "").upper()
            track_entry = (
                req is True and r_scope in {"", "REQUIRED"},
                f"{sk} confirmed mandatory" if (req is True and r_scope in {"", "REQUIRED"}) else "",
                quote,
            )
            out[f"track:{sk_l}"] = track_entry
            out[f"track_required:{sk_l}"] = track_entry
            payer = str(getattr(tr, "payer", "UNKNOWN") or "UNKNOWN").upper()
            payer_st = str(getattr(tr, "payer_status", "") or "").upper()
            payer_ok = payer in {"ABC", "CLIENT", "TRAINEE"} and payer_st not in {"UNKNOWN", "UNCONFIRMED", "CONFLICTED"}
            out[f"payer:{sk_l}"] = (payer_ok, f"{payer} pays for {sk}" if payer_ok else "", quote)

            cert_req = getattr(tr, "certification_required", None)
            cert_st = str(getattr(tr, "certification_status", "") or "").upper()
            cert_ok = cert_req is not None and cert_st in {"KNOWN", "HUMAN_VERIFIED"}
            out[f"certification:{sk_l}"] = (
                cert_ok,
                ("Certification required" if cert_req else "Certification not required") if cert_ok else "",
                quote,
            )

        shift_ans = extract_shift_policy_answer(source_text or "")
        if shift_ans:
            out["client_query_shift"] = (True, shift_ans, shift_ans)
        else:
            out["client_query_shift"] = (False, "", "")
        return out

    def ingest_brief_and_plan(
        self,
        *,
        project_id: int,
        filename: str,
        raw_bytes: bytes,
        is_clarification_reply: bool = False,
        base_plan_version_id: Optional[int] = None,
        force_new_brief: bool = False,
        job_id: Optional[str] = None,
        use_cache: bool = True,
        model_override: Optional[str] = None,
        progress_callback: Optional[Callable[[str, int, str], None]] = None,
        use_llm: bool = True,
        exclude_plan_version_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        def _emit(stage: str, pct: int, msg: str) -> None:
            if progress_callback is not None:
                try:
                    progress_callback(stage, pct, msg)
                except Exception:
                    pass

        run_id = f"plan_{uuid.uuid4().hex[:10]}"
        with self.db.read() as conn:
            proj_exists = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
            latest_existing_pv = conn.execute(
                "SELECT id, version_number, status FROM plan_versions WHERE project_id = ? ORDER BY version_number DESC LIMIT 1",
                (project_id,),
            ).fetchone()
            open_clar_cnt = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM clarification_requests WHERE project_id = ? AND status IN ('OPEN','SENT')",
                    (project_id,),
                ).fetchone()["c"]
            )
        if not proj_exists:
            return self._plan_error_response(
                project_id=project_id,
                error=f"Project #{project_id} not found.",
                error_category="NOT_FOUND",
                run_id=run_id,
            )

        if (
            exclude_plan_version_id is None
            and not is_clarification_reply
            and not force_new_brief
            and latest_existing_pv is not None
            and (latest_existing_pv["status"] == "NEEDS_CLARIFICATION" or open_clar_cnt > 0)
        ):
            return self._plan_error_response(
                project_id=project_id,
                plan_version_id=int(latest_existing_pv["id"]),
                error=(
                    f"Plan v{latest_existing_pv['version_number']} has active open clarifications. "
                    "Submit this document as a clarification reply (is_clarification_reply=true) or explicitly set force_new_brief=true."
                ),
                error_category="ACTIVE_CLARIFICATION_REQUIRES_MERGE_OR_FORCE",
                run_id=run_id,
            )

        _emit("format_validation", 12, f"Validating uploaded {'clarification reply' if is_clarification_reply else 'brief'} '{filename}'")
        v = validate_upload_bytes(filename, raw_bytes, self.config, override_doc_type="clarification_reply" if is_clarification_reply else "client_brief")
        if not v.is_valid:
            return self._plan_error_response(
                project_id=project_id,
                error=v.error_message or "Invalid upload payload.",
                error_category="INVALID_UPLOAD",
                run_id=run_id,
            )

        _emit("text_extraction", 20, f"Extracting text and metadata from '{filename}'")
        text_content = ""
        pages_meta: List[Dict[str, Any]] = []
        if v.mime_type == "application/pdf":
            pages, meta, err = extract_pdf_pages(raw_bytes, self.config)
            if err:
                return self._plan_error_response(
                    project_id=project_id,
                    error=err,
                    error_category="PDF_EXTRACTION_FAILED",
                    run_id=run_id,
                )
            pages = enrich_pdf_pages_with_selective_ocr(raw_bytes, pages, config=self.config, model_manager=self.model_manager)
            text_content = "\n\n".join(p.extracted_text for p in pages if p.extracted_text)
            pages_meta = [{"page_number": p.page_number, "method": p.extraction_method, "review_status": p.review_status, "warnings": p.warnings} for p in pages]
        elif v.mime_type in {"image/png", "image/jpeg"}:
            pg = ocr_single_image(raw_bytes, page_number=1, config=self.config, model_manager=self.model_manager)
            text_content = pg.extracted_text
            pages_meta = [{"page_number": 1, "method": pg.extraction_method, "review_status": pg.review_status, "warnings": pg.warnings}]
        else:
            from relay.ingestion.email_parser import parse_text_or_email
            text_content = parse_text_or_email(raw_bytes, ext=v.extension).text

        inj_flags = scan_prompt_injection(text_content)
        storage_p = safe_storage_copy(raw_bytes, self.config.uploads_dir, project_id, v.sha256_hash, v.safe_filename)
        now = utc_now_iso()
        with self.db.write() as conn:
            cur = conn.execute(
                """
                INSERT INTO source_documents (project_id, filename, logical_name, doc_type, mime_type, byte_size, sha256_hash, storage_path, extraction_status, content_text, metadata_json, ingested_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PARSED', ?, ?, ?)
                """,
                (project_id, v.safe_filename, filename, v.doc_type, v.mime_type, v.byte_size, v.sha256_hash, storage_p, text_content[:12000], json.dumps({"injection_flags": inj_flags, "pages": pages_meta}), now),
            )
            doc_id = int(cur.lastrowid)

        if inj_flags:
            open_review_item(
                self.db, project_id=project_id, category="PROMPT_INJECTION", severity="CRITICAL",
                title=f"Suspicious instruction text in brief '{filename}'",
                description=f"Detected {len(inj_flags)} prompt-injection pattern(s); isolated inside <UNTRUSTED_BRIEF>.",
                source_document_id=doc_id, evidence_quote=inj_flags[0]["snippet"],
                idempotency_key=f"inj_brief:{project_id}:{v.sha256_hash}",
            )

        policy = self.db.get_active_policy()
        with self.db.read() as conn:
            proj = dict(conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
            client = dict(conn.execute("SELECT * FROM clients WHERE id = ?", (proj["client_id"],)).fetchone())
            existing_reqs: Dict[str, Any] = {}
            if is_clarification_reply:
                if exclude_plan_version_id is not None:
                    latest_pv = conn.execute(
                        """
                        SELECT id, summary_json, source_document_id FROM plan_versions
                        WHERE project_id = ? AND id != ?
                          AND version_number < COALESCE((SELECT version_number FROM plan_versions WHERE id = ?), 999999)
                        ORDER BY version_number DESC LIMIT 1
                        """,
                        (project_id, exclude_plan_version_id, exclude_plan_version_id),
                    ).fetchone()
                elif base_plan_version_id is not None:
                    latest_pv = conn.execute(
                        "SELECT id, summary_json, source_document_id FROM plan_versions WHERE project_id = ? AND id = ?",
                        (project_id, base_plan_version_id),
                    ).fetchone() or conn.execute(
                        "SELECT id, summary_json, source_document_id FROM plan_versions WHERE project_id = ? ORDER BY version_number DESC LIMIT 1",
                        (project_id,),
                    ).fetchone()
                else:
                    latest_pv = conn.execute(
                        "SELECT id, summary_json, source_document_id FROM plan_versions WHERE project_id = ? ORDER BY version_number DESC LIMIT 1",
                        (project_id,),
                    ).fetchone()
                if latest_pv:
                    prev_rows = conn.execute(
                        "SELECT * FROM client_requirements WHERE project_id = ? AND plan_version_id = ? AND extraction_status IN ('KNOWN','HUMAN_VERIFIED','INFERRED','UNCONFIRMED','CONFLICTED') ORDER BY id ASC",
                        (project_id, latest_pv["id"]),
                    ).fetchall()
                elif exclude_plan_version_id is None:
                    prev_rows = conn.execute(
                        "SELECT * FROM client_requirements WHERE project_id = ? AND extraction_status IN ('KNOWN','HUMAN_VERIFIED','UNCONFIRMED') ORDER BY id ASC",
                        (project_id,),
                    ).fetchall()
                else:
                    prev_rows = []
                prior_doc_ids: set[int] = set()
                for pr in prev_rows:
                    if pr["source_document_id"] is not None:
                        prior_doc_ids.add(int(pr["source_document_id"]))
                    existing_reqs[pr["field_key"]] = {
                        "value": json.loads(pr["value_json"]) if pr["value_json"] else None,
                        "extraction_status": pr["extraction_status"],
                        "source_document_id": pr["source_document_id"],
                        "source_location": pr["source_location"] or "",
                        "supporting_quote": pr["supporting_quote"] or "",
                        "confidence_estimate": pr["confidence_estimate"],
                        "temporal_metadata": json.loads(pr["temporal_metadata_json"]) if ("temporal_metadata_json" in pr.keys() and pr["temporal_metadata_json"]) else None,
                    }
                # Also load prior tracks (preserving tri-state cert/requirement_scope from DB columns + summary)
                prior_tracks: List[Dict[str, Any]] = []
                if latest_pv:
                    prev_sum = json.loads(latest_pv["summary_json"] or "{}")
                    prev_po_tracks = (prev_sum.get("planner_output") or {}).get("tracks") or []
                    pvt_cols_p = {r[1] for r in conn.execute("PRAGMA table_info(plan_version_tracks)").fetchall()}
                    has_pvt_m5_p = {"certification_status", "certification_scope", "requirement_scope"}.issubset(pvt_cols_p)
                    pvt_rows = rows_to_dicts(conn.execute(
                        f"""
                        SELECT tt.skill, pvt.payer, pvt.certification_required
                               {", pvt.certification_status, pvt.certification_scope, pvt.requirement_scope" if has_pvt_m5_p else ""}
                        FROM plan_version_tracks pvt JOIN training_tracks tt ON tt.id = pvt.training_track_id
                        WHERE pvt.plan_version_id = ?
                        """,
                        (latest_pv["id"],),
                    ).fetchall())
                    by_sk = {str(t.get("skill", "")).casefold(): t for t in prev_po_tracks if t.get("skill")}
                    for pt in pvt_rows:
                        sk_l = str(pt["skill"]).casefold()
                        meta_t = by_sk.get(sk_l, {})
                        if meta_t.get("source_document_id") is not None:
                            prior_doc_ids.add(int(meta_t["source_document_id"]))
                        c_stat = str(meta_t.get("certification_status") or pt.get("certification_status") or "UNKNOWN").upper()
                        c_scope = str(meta_t.get("certification_scope") or pt.get("certification_scope") or "UNKNOWN").upper()
                        r_scope = str(meta_t.get("requirement_scope") or pt.get("requirement_scope") or "REQUIRED").upper()
                        c_req = meta_t.get("certification_required")
                        if c_stat in {"UNKNOWN", "UNCONFIRMED"}:
                            c_req = None if c_req is not True else True
                        elif c_req is None and c_stat in {"KNOWN", "HUMAN_VERIFIED"}:
                            c_req = bool(pt["certification_required"])
                        req_val = meta_t.get("required") if "required" in meta_t else (False if r_scope == "EXCLUDED" else True)
                        prior_tracks.append({
                            "skill": pt["skill"],
                            "required": req_val,
                            "requirement_scope": r_scope,
                            "payer": pt["payer"],
                            "payer_status": meta_t.get("payer_status", "KNOWN" if str(pt["payer"]).upper() != "UNKNOWN" else "UNKNOWN"),
                            "certification_required": c_req,
                            "certification_status": c_stat,
                            "certification_scope": c_scope,
                            "certification_count": meta_t.get("certification_count"),
                            "certification_payer": meta_t.get("certification_payer", "UNKNOWN"),
                            "supporting_quote": meta_t.get("supporting_quote", ""),
                            "source_location": meta_t.get("source_location", ""),
                            "source_document_id": meta_t.get("source_document_id") or latest_pv["source_document_id"],
                            "evidence_records": meta_t.get("evidence_records", []),
                            "evidence_by_attribute": meta_t.get("evidence_by_attribute", {}),
                        })
                    for sk_l, mt in by_sk.items():
                        if not any(str(x["skill"]).casefold() == sk_l for x in prior_tracks):
                            prior_tracks.append(mt)
                if prior_tracks:
                    existing_reqs["_tracks"] = prior_tracks

        # Load prior source document texts so multi-source evidence validation validates each quote against its real source document!
        source_texts_by_doc_id: Dict[int, str] = {doc_id: text_content}
        if is_clarification_reply:
            with self.db.read() as conn:
                sdocs = conn.execute(
                    "SELECT id, content_text FROM source_documents WHERE project_id = ? AND doc_type IN ('client_brief','clarification_reply') AND content_text != ''",
                    (project_id,),
                ).fetchall()
                for sd in sdocs:
                    source_texts_by_doc_id[int(sd["id"])] = str(sd["content_text"] or "")

        catalog = _load_catalog_batches(self.db, project_scope=proj["project_code"])
        reserved = _load_confirmed_reservations(self.db)
        default_year = int(str(proj.get("simulated_date", "2026"))[:4])

        plan_res = run_planner_agent(
            brief_text=text_content,
            catalog_batches=catalog,
            reserved_by_batch=reserved,
            policy=policy,
            model_manager=self.model_manager,
            doc_id=doc_id,
            existing_requirements=existing_reqs if is_clarification_reply else None,
            allow_fallback=self.config.allow_deterministic_fallback,
            default_year=default_year,
            use_cache=use_cache,
            model_override=model_override,
            source_texts_by_doc_id=source_texts_by_doc_id,
            progress_callback=progress_callback,
            use_llm=use_llm,
        )

        record_agent_trace(
            self.db, run_id=run_id, project_id=project_id, job_id=job_id,
            processing_stage="brief_extraction_and_planning",
            agent_name=plan_res["agent_name"], agent_version=plan_res["agent_version"],
            model_id=str(plan_res["model_id"]), model_digest=str(plan_res.get("model_digest", "")),
            prompt_version=plan_res["prompt_version"], schema_version=plan_res["schema_version"],
            input_reference=f"doc:{doc_id}:{filename}",
            input_summary=f"{'Clarification reply' if is_clarification_reply else 'Client brief'} ({len(text_content)} chars)",
            output_payload=(plan_res["planner_output"].to_dict() if plan_res.get("ok") else None),
            tool_calls=plan_res.get("tool_calls", []),
            validation_results=plan_res.get("validation_results", []),
            confidence_indicators=plan_res.get("confidence_indicators", {}),
            retry_count=int(plan_res.get("retry_count", 0)),
            processing_status=plan_res["inference_mode"].upper(),
            human_review_required=bool(plan_res.get("human_review_required")),
            cache_hit=bool(plan_res.get("cache_hit")),
            is_live_llm=bool(plan_res.get("is_live_llm")),
            execution_duration_ms=int(plan_res.get("duration_ms", 0)),
            error_category=plan_res.get("error_category"),
            error_message=plan_res.get("error_message"),
            thinking_enabled=bool(plan_res.get("thinking_enabled", False)),
            context_length=plan_res.get("context_length"),
            max_output_tokens=plan_res.get("max_output_tokens"),
            params_used=plan_res.get("params_used"),
        )

        if not plan_res["ok"]:
            open_review_item(
                self.db, project_id=project_id, category="PENDING_INFERENCE", severity="HIGH",
                title=f"Brief planning pending inference: {filename}",
                description=f"{plan_res.get('error_category')}: {plan_res.get('error_message')}",
                source_document_id=doc_id, evidence_quote=text_content[:240],
                idempotency_key=f"plan_fail:{doc_id}",
            )
            return self._plan_error_response(
                project_id=project_id,
                error=str(plan_res.get("error_message") or "Planner extraction failed."),
                error_category=str(plan_res.get("error_category") or "PLANNING_FAILED"),
                run_id=run_id,
            )

        p_out = plan_res["planner_output"]
        alloc = plan_res["allocation"]
        rules = plan_res["rule_results"]
        forecast = plan_res["forecast"]
        readiness = plan_res.get("readiness") or {}
        hc_qual = str(plan_res.get("headcount_qualification") or "UNKNOWN")

        hard_fail = any(r.outcome == "FAILED" and r.rule_id != "PR-05" for r in rules)
        any_unknown = any(r.outcome == "UNKNOWN" for r in rules)
        needs_al = any(r.rule_id == "PR-05" and r.outcome == "FAILED" for r in rules)
        has_blocking_clar = any(
            getattr(q, "priority", "HIGH") in {"HIGH", "CRITICAL"} for q in p_out.clarification_questions
        ) or bool(p_out.contradictions) or bool(plan_res.get("needs_clarification"))
        if has_blocking_clar or any_unknown:
            pv_status = "NEEDS_CLARIFICATION"
            proj_status = "NEEDS_CLARIFICATION"
        elif hard_fail or alloc["feasibility_status"] != "FEASIBLE":
            pv_status = "BLOCKED"
            proj_status = "BLOCKED"
        else:
            pv_status = "AWAITING_APPROVAL"
            proj_status = "AWAITING_APPROVAL"

        # Never persist bare FEASIBLE when clarification is still required!
        db_feasibility = alloc["feasibility_status"]
        if pv_status == "NEEDS_CLARIFICATION" and db_feasibility == "FEASIBLE":
            db_feasibility = "INSUFFICIENT_INFORMATION"
        if db_feasibility not in {"FEASIBLE", "PARTIALLY_FEASIBLE", "INFEASIBLE", "INSUFFICIENT_INFORMATION", "SEARCH_TIMED_OUT"}:
            db_feasibility = "INSUFFICIENT_INFORMATION"

        hc_val = int(p_out.headcount.value) if (p_out.headcount.value and str(p_out.headcount.value).isdigit()) else None
        start_val = str(p_out.start_date.value) if (p_out.start_date.extraction_status in {"KNOWN", "HUMAN_VERIFIED"} and p_out.start_date.value) else None
        iv_val = str(p_out.interview_date.value) if (p_out.interview_date.extraction_status in {"KNOWN", "HUMAN_VERIFIED"} and p_out.interview_date.value) else None
        off_val = str(p_out.offer_date.value) if (p_out.offer_date.extraction_status in {"KNOWN", "HUMAN_VERIFIED"} and p_out.offer_date.value) else None
        join_val = str(p_out.joining_date.value) if (p_out.joining_date.extraction_status in {"KNOWN", "HUMAN_VERIFIED"} and p_out.joining_date.value) else None

        summary = {
            "inference_mode": plan_res["inference_mode"],
            "model_id": plan_res["model_id"],
            "is_live_llm": plan_res["is_live_llm"],
            "planner_output": p_out.to_dict(),
            "allocation": alloc,
            "forecast": forecast,
            "headcount_qualification": hc_qual,
            "readiness": readiness,
            "requires_account_lead_approval": needs_al,
            "tool_calls": plan_res["tool_calls"],
            "missing_fields": p_out.missing_fields,
            "contradictions": p_out.contradictions,
            "client_questions": p_out.client_questions,
            "attribute_recovery_applied": bool(plan_res.get("attribute_recovery_applied")),
            "attribute_recovery_failures": plan_res.get("attribute_recovery_failures", []),
        }
        chash = compute_content_hash({
            "project_id": project_id,
            "hc": hc_val,
            "start": start_val,
            "iv": iv_val,
            "tracks": [(t.skill, t.payer, t.certification_required, t.certification_status, t.required) for t in p_out.tracks if t.required is not False],
            "batches": [a["batch_code"] for a in alloc["selected_allocations"]],
            "forecast": forecast["grand_total_paise"],
        })

        _emit("persisting_plan", 93, "Persisting plan version, requirements, allocations, and forecasts")
        with self.db.write() as conn:
            # Update client contact & project metadata from verified brief fields
            if p_out.contact_email.value or p_out.contact_name.value:
                conn.execute(
                    "UPDATE clients SET primary_contact_name = COALESCE(?, primary_contact_name), primary_contact_email = COALESCE(?, primary_contact_email) WHERE id = ?",
                    (p_out.contact_name.value, p_out.contact_email.value, proj["client_id"]),
                )
            wm = str(p_out.work_mode.value or "unknown")
            if wm not in {"on_site", "off_site", "hybrid", "unknown"}:
                wm = "unknown"
            tmode_clean = str(p_out.training_mode_preference.value or "").strip()
            if not tmode_clean or tmode_clean.casefold() == "unknown":
                tmode_clean = None
            loc_clean = str(p_out.location.value or "").strip() or None
            conn.execute(
                """
                UPDATE projects
                SET location = COALESCE(?, location),
                    work_mode = CASE WHEN ? != 'unknown' THEN ? ELSE work_mode END,
                    training_mode_preference = COALESCE(?, training_mode_preference),
                    status = CASE WHEN active_plan_version_id IS NULL THEN ? ELSE status END,
                    updated_at = ?
                WHERE id = ?
                """,
                (loc_clean, wm, wm, tmode_clean, proj_status, now, project_id),
            )

            pv_cols = {r[1] for r in conn.execute("PRAGMA table_info(plan_versions)").fetchall()}
            has_pv_m5 = "headcount_qualification" in pv_cols and "readiness_json" in pv_cols
            has_pv_diag = "diagnostics_json" in pv_cols
            diag_payload = {
                "prompt_version": plan_res.get("prompt_version"),
                "schema_version": plan_res.get("schema_version"),
                "token_telemetry": (plan_res.get("confidence_indicators") or {}).get("token_telemetry", {}),
                "completeness_diagnostics": plan_res.get("completeness_diagnostics", {}),
                "merge_decisions": plan_res.get("merge_decisions", []),
                "temporal_conflicts": plan_res.get("temporal_conflicts", []),
                "attribute_recovery_applied": bool(plan_res.get("attribute_recovery_applied")),
                "attribute_recovery_failures": plan_res.get("attribute_recovery_failures", []),
            }
            summary["diagnostics"] = diag_payload

            # Preserve historical Plan v1 immutability! Only update a plan version in place when
            # explicit reextract_brief_plan() (`exclude_plan_version_id == target_pv["id"]`) was requested.
            in_place_target = None
            if exclude_plan_version_id is not None:
                in_place_target = conn.execute(
                    "SELECT id, version_number, status FROM plan_versions WHERE project_id = ? AND id = ?",
                    (project_id, exclude_plan_version_id),
                ).fetchone()
            if (
                in_place_target is not None
                and in_place_target["status"] in {"DRAFT", "NEEDS_CLARIFICATION", "BLOCKED", "AWAITING_APPROVAL"}
            ):
                pv_id = int(in_place_target["id"])
                v_num = int(in_place_target["version_number"])
                if has_pv_m5:
                    conn.execute(
                        """
                        UPDATE plan_versions SET status = ?, content_hash = ?, headcount = ?, headcount_status = ?,
                            headcount_qualification = ?, start_date = ?, interview_date = ?, offer_date = ?, joining_date = ?,
                            feasibility_status = ?, readiness_json = ?, summary_json = ?, source_document_id = ?
                        WHERE id = ?
                        """,
                        (pv_status, chash, hc_val, p_out.headcount.extraction_status, hc_qual, start_val, iv_val, off_val, join_val, db_feasibility, json.dumps(readiness, default=str), json.dumps(summary, default=str), doc_id, pv_id),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE plan_versions SET status = ?, content_hash = ?, headcount = ?, headcount_status = ?,
                            start_date = ?, interview_date = ?, offer_date = ?, joining_date = ?,
                            feasibility_status = ?, summary_json = ?, source_document_id = ?
                        WHERE id = ?
                        """,
                        (pv_status, chash, hc_val, p_out.headcount.extraction_status, start_val, iv_val, off_val, join_val, db_feasibility, json.dumps(summary, default=str), doc_id, pv_id),
                    )
                if has_pv_diag:
                    conn.execute(
                        "UPDATE plan_versions SET diagnostics_json = ? WHERE id = ?",
                        (json.dumps(diag_payload, default=str), pv_id),
                    )
                conn.execute("DELETE FROM plan_version_tracks WHERE plan_version_id = ?", (pv_id,))
                conn.execute("DELETE FROM vendor_allocations WHERE plan_version_id = ?", (pv_id,))
                conn.execute("DELETE FROM client_requirements WHERE plan_version_id = ?", (pv_id,))
            else:
                max_v = int(conn.execute("SELECT COALESCE(MAX(version_number), 0) AS m FROM plan_versions WHERE project_id = ?", (project_id,)).fetchone()["m"])
                v_num = max_v + 1
                ch_reason = (
                    "Clarification round merge"
                    if is_clarification_reply
                    else ("New standalone brief (forced override)" if (max_v > 0 and force_new_brief) else "Initial client brief")
                )
                if has_pv_m5:
                    cur_pv = conn.execute(
                        """
                        INSERT INTO plan_versions (
                            project_id, version_number, status, policy_version_id, content_hash,
                            headcount, headcount_status, headcount_qualification, start_date, interview_date, offer_date, joining_date,
                            feasibility_status, readiness_json, summary_json, change_reason, source_document_id, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (project_id, v_num, pv_status, policy["policy_version_id"], chash, hc_val, p_out.headcount.extraction_status, hc_qual, start_val, iv_val, off_val, join_val, db_feasibility, json.dumps(readiness, default=str), json.dumps(summary, default=str), ch_reason, doc_id, now),
                    )
                else:
                    cur_pv = conn.execute(
                        """
                        INSERT INTO plan_versions (
                            project_id, version_number, status, policy_version_id, content_hash,
                            headcount, headcount_status, start_date, interview_date, offer_date, joining_date,
                            feasibility_status, summary_json, change_reason, source_document_id, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (project_id, v_num, pv_status, policy["policy_version_id"], chash, hc_val, p_out.headcount.extraction_status, start_val, iv_val, off_val, join_val, db_feasibility, json.dumps(summary, default=str), ch_reason, doc_id, now),
                    )
                pv_id = int(cur_pv.lastrowid)
                if has_pv_diag:
                    conn.execute(
                        "UPDATE plan_versions SET diagnostics_json = ? WHERE id = ?",
                        (json.dumps(diag_payload, default=str), pv_id),
                    )

            # Save structured extracted requirements with evidence quotes, temporal metadata & reconciliation action
            cr_cols = {r[1] for r in conn.execute("PRAGMA table_info(client_requirements)").fetchall()}
            has_ai_orig = "ai_original_value_json" in cr_cols
            has_tmeta_col = "temporal_metadata_json" in cr_cols and "reconciliation_action" in cr_cols
            field_specs = [
                ("client_name", "mandatory"), ("contact_name", "mandatory"), ("contact_email", "mandatory"),
                ("role_title", "mandatory"), ("location", "mandatory"), ("headcount", "mandatory"),
                ("work_mode", "mandatory"), ("training_mode_preference", "preference"), ("preferred_vendor", "preference"),
                ("start_date", "mandatory"), ("interview_date", "mandatory"), ("offer_date", "preference"), ("joining_date", "preference"),
            ]
            for fkey, rtype in field_specs:
                ef = getattr(p_out, fkey)
                src_doc = ef.source_document_id if getattr(ef, "source_document_id", None) is not None else doc_id
                val_json = json.dumps(ef.value)
                tmeta_json = json.dumps(ef.temporal_metadata, default=str) if getattr(ef, "temporal_metadata", None) else None
                rec_act = str(getattr(ef, "reconciliation_action", "") or "")
                if has_ai_orig:
                    cur_cr = conn.execute(
                        """
                        INSERT INTO client_requirements (
                            project_id, plan_version_id, field_key, value_json, ai_original_value_json, requirement_type,
                            extraction_status, source_document_id, source_location, supporting_quote,
                            confidence_estimate, validation_status, review_required, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (project_id, pv_id, fkey, val_json, val_json, rtype, ef.extraction_status, src_doc, ef.source_location, ef.supporting_quote, ef.confidence_estimate, ef.validation_status, 1 if ef.review_required else 0, now, now),
                    )
                else:
                    cur_cr = conn.execute(
                        """
                        INSERT INTO client_requirements (
                            project_id, plan_version_id, field_key, value_json, requirement_type,
                            extraction_status, source_document_id, source_location, supporting_quote,
                            confidence_estimate, validation_status, review_required, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (project_id, pv_id, fkey, val_json, rtype, ef.extraction_status, src_doc, ef.source_location, ef.supporting_quote, ef.confidence_estimate, ef.validation_status, 1 if ef.review_required else 0, now),
                    )
                if has_tmeta_col and (tmeta_json or rec_act):
                    conn.execute(
                        "UPDATE client_requirements SET temporal_metadata_json = ?, reconciliation_action = ? WHERE id = ?",
                        (tmeta_json, rec_act, int(cur_cr.lastrowid)),
                    )

            # Persist requirement revision history entries from clarification merge (if migration 004 applied)
            rev_tbl = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='requirement_revisions'").fetchone()
            if rev_tbl and plan_res.get("revision_entries"):
                for rev in plan_res["revision_entries"]:
                    conn.execute(
                        """
                        INSERT INTO requirement_revisions (
                            project_id, plan_version_id, field_key, previous_value_json, new_value_json,
                            previous_status, new_status, source_type, merge_decision, source_document_id,
                            supporting_evidence, reason, reviewer_name, reviewer_role, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            project_id, pv_id,
                            str(rev.get("field_key") or ""),
                            json.dumps(rev.get("previous_value") if "previous_value" in rev else rev.get("prior_value")),
                            json.dumps(rev.get("new_value")),
                            str(rev.get("previous_status") or rev.get("prior_status") or ""),
                            str(rev.get("new_status") or ""),
                            str(rev.get("source_type") or "CLARIFICATION_MERGE"),
                            str(rev.get("merge_decision") or rev.get("action") or "MERGED"),
                            rev.get("source_document_id") or doc_id,
                            str(rev.get("evidence_quote") or rev.get("supporting_evidence") or "")[:400],
                            str(rev.get("reason") or "")[:400],
                            "planner_agent",
                            "SYSTEM",
                            now,
                        ),
                    )

            # Save training tracks & allocations (preserve tri-state certification & requirement scope!)
            has_active_plan = bool(proj.get("active_plan_version_id"))
            pvt_cols = {r[1] for r in conn.execute("PRAGMA table_info(plan_version_tracks)").fetchall()}
            tt_cols = {r[1] for r in conn.execute("PRAGMA table_info(training_tracks)").fetchall()}
            has_tr_m5 = "certification_status" in pvt_cols and "certification_scope" in pvt_cols and "requirement_scope" in pvt_cols
            has_tt_m5 = "certification_status" in tt_cols and "certification_scope" in tt_cols and "requirement_scope" in tt_cols
            track_id_by_skill: Dict[str, int] = {}
            for t in p_out.tracks:
                if t.required is False:
                    continue
                skey = f"track_{t.skill.strip().lower().replace(' ', '_')}"
                c_stat = str(t.certification_status or ("KNOWN" if t.certification_required is not None else "UNKNOWN")).upper()
                c_scope = str(getattr(t, "certification_scope", None) or ("ALL_TRAINEES" if t.certification_required is True else ("NONE" if t.certification_required is False else "UNKNOWN"))).upper()
                r_scope = str(getattr(t, "requirement_scope", None) or ("REQUIRED" if t.required is True else "PROPOSED")).upper()
                trow = conn.execute("SELECT id FROM training_tracks WHERE project_id = ? AND stable_track_key = ?", (project_id, skey)).fetchone()
                if trow:
                    tid_tr = int(trow["id"])
                    if not has_active_plan:
                        if has_tt_m5:
                            conn.execute(
                                "UPDATE training_tracks SET payer = ?, certification_required = ?, certification_status = ?, certification_scope = ?, requirement_scope = ? WHERE id = ?",
                                (t.payer, 1 if t.certification_required is True else 0, c_stat, c_scope, r_scope, tid_tr),
                            )
                        else:
                            conn.execute("UPDATE training_tracks SET payer = ?, certification_required = ? WHERE id = ?", (t.payer, 1 if t.certification_required is True else 0, tid_tr))
                else:
                    if has_tt_m5:
                        cur_tr = conn.execute(
                            "INSERT INTO training_tracks (project_id, stable_track_key, skill, is_required, payer, certification_required, certification_status, certification_scope, requirement_scope, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (project_id, skey, t.skill.strip().title(), 0 if has_active_plan else (1 if t.required is True else 0), t.payer, 1 if t.certification_required is True else 0, c_stat, c_scope, r_scope, now),
                        )
                    else:
                        cur_tr = conn.execute(
                            "INSERT INTO training_tracks (project_id, stable_track_key, skill, is_required, payer, certification_required, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (project_id, skey, t.skill.strip().title(), 0 if has_active_plan else 1, t.payer, 1 if t.certification_required is True else 0, now),
                        )
                    tid_tr = int(cur_tr.lastrowid)
                track_id_by_skill[t.skill.casefold()] = tid_tr
                if has_tr_m5:
                    conn.execute(
                        "INSERT OR REPLACE INTO plan_version_tracks (plan_version_id, training_track_id, payer, certification_required, certification_status, certification_scope, requirement_scope, status) VALUES (?, ?, ?, ?, ?, ?, ?, 'PROPOSED')",
                        (pv_id, tid_tr, t.payer, 1 if t.certification_required is True else 0, c_stat, c_scope, r_scope),
                    )
                else:
                    conn.execute(
                        "INSERT OR REPLACE INTO plan_version_tracks (plan_version_id, training_track_id, payer, certification_required, status) VALUES (?, ?, ?, ?, 'PROPOSED')",
                        (pv_id, tid_tr, t.payer, 1 if t.certification_required is True else 0),
                    )

            for sa in alloc["selected_allocations"]:
                tid_tr = track_id_by_skill.get(str(sa["skill"]).casefold())
                if tid_tr:
                    conn.execute(
                        "INSERT INTO vendor_allocations (plan_version_id, training_track_id, vendor_id, vendor_batch_id, allocated_seats, allocation_status, score_metadata_json, created_at) VALUES (?, ?, ?, ?, ?, 'PROPOSED', ?, ?)",
                        (pv_id, tid_tr, sa["vendor_id"], sa["vendor_batch_id"], sa["allocated_seats"], json.dumps({"soft_warnings": sa.get("soft_warnings", [])}), now),
                    )
            for rj in alloc["rejected_options"]:
                tid_tr = track_id_by_skill.get(str(rj.get("skill", "")).casefold())
                if tid_tr and rj.get("vendor_id") and rj.get("vendor_batch_id"):
                    conn.execute(
                        "INSERT INTO vendor_allocations (plan_version_id, training_track_id, vendor_id, vendor_batch_id, allocated_seats, allocation_status, rejection_reason, created_at) VALUES (?, ?, ?, ?, 0, 'REJECTED', ?, ?)",
                        (pv_id, tid_tr, rj["vendor_id"], rj["vendor_batch_id"], "; ".join(rj.get("rejection_reasons", [])), now),
                    )

            # Clarification requests (multi-round with canonical deduplication & excluded-track N/A sync)
            cq_cols = {r[1] for r in conn.execute("PRAGMA table_info(clarification_requests)").fetchall()}
            has_cq_ext = "reason" in cq_cols
            has_cq_ans = {"answer_text", "evidence_text", "answered_by", "updated_at"}.issubset(cq_cols)
            round_no = int(conn.execute("SELECT COALESCE(MAX(round_number), 0) AS m FROM clarification_requests WHERE project_id = ?", (project_id,)).fetchone()["m"]) + (1 if is_clarification_reply else 0)
            round_no = max(1, round_no)
            verified_answers = self._build_verified_clarification_answers(
                p_out,
                source_text=text_content,
                headcount_qualification=hc_qual,
            )
            excluded_by_skill = {
                str(t.skill).casefold(): t
                for t in p_out.tracks
                if getattr(t, "required", None) is False and str(getattr(t, "skill", "") or "").strip()
            }
            excluded_skills = set(excluded_by_skill.keys())
            still_missing_raw = {str(k).casefold() for k in p_out.missing_fields} | {str(q.field_key).casefold() for q in p_out.clarification_questions}
            still_missing_canon = {self._canon_clar_key(k) for k in still_missing_raw}
            closed_na_keys: List[str] = []

            if is_clarification_reply:
                open_qs = conn.execute("SELECT id, field_key FROM clarification_requests WHERE project_id = ? AND status IN ('OPEN','SENT')", (project_id,)).fetchall()
                for oq in open_qs:
                    fk_raw = str(oq["field_key"] or "")
                    fk_l = fk_raw.casefold()
                    fk_canon = self._canon_clar_key(fk_l)
                    if ":" in fk_canon:
                        pref_c, sk_c = fk_canon.split(":", 1)
                        sk_c = sk_c.strip()
                        if sk_c in excluded_skills and pref_c in {"payer", "certification"}:
                            ex_tr = excluded_by_skill[sk_c]
                            na_ans = f"NOT_APPLICABLE: {ex_tr.skill} training is not required."
                            na_ev = str(getattr(ex_tr, "supporting_quote", "") or "")[:300]
                            if has_cq_ans:
                                conn.execute(
                                    "UPDATE clarification_requests SET status = 'CLOSED', answer_text = ?, evidence_text = ?, answered_by = ?, updated_at = ? WHERE id = ?",
                                    (na_ans, na_ev, f"clarification_reply:{filename}", now, oq["id"]),
                                )
                            else:
                                conn.execute("UPDATE clarification_requests SET status = 'CLOSED' WHERE id = ?", (oq["id"],))
                            conn.execute(
                                "INSERT INTO clarification_responses (clarification_request_id, source_document_id, response_text, received_at, recorded_by) VALUES (?, ?, ?, ?, 'orchestrator')",
                                (oq["id"], doc_id, na_ans, now),
                            )
                            closed_na_keys.append(fk_raw)
                            continue
                    ans_info = verified_answers.get(fk_l) or verified_answers.get(fk_canon)
                    is_resolved = bool(ans_info and ans_info[0]) and fk_canon not in still_missing_canon
                    if not is_resolved:
                        continue
                    ans_txt, ev_txt = ans_info[1], ans_info[2]
                    if has_cq_ans:
                        conn.execute(
                            "UPDATE clarification_requests SET status = 'ANSWERED', answer_text = ?, evidence_text = ?, answered_by = ?, updated_at = ? WHERE id = ?",
                            (ans_txt or f"Resolved via {filename}", ev_txt[:300], f"clarification_reply:{filename}", now, oq["id"]),
                        )
                    else:
                        conn.execute("UPDATE clarification_requests SET status = 'ANSWERED' WHERE id = ?", (oq["id"],))
                    conn.execute(
                        "INSERT INTO clarification_responses (clarification_request_id, source_document_id, response_text, received_at, recorded_by) VALUES (?, ?, ?, ?, 'orchestrator')",
                        (oq["id"], doc_id, ans_txt or f"Resolved via {filename}", now),
                    )
                # Never allow stale ANSWERED clarifications when merged state still flags that field unresolved/conflicted
                answered_qs = conn.execute("SELECT id, field_key FROM clarification_requests WHERE project_id = ? AND status = 'ANSWERED'", (project_id,)).fetchall()
                for aq in answered_qs:
                    fk_canon = self._canon_clar_key(str(aq["field_key"] or ""))
                    if fk_canon in still_missing_canon:
                        if has_cq_ans:
                            conn.execute(
                                "UPDATE clarification_requests SET status = 'OPEN', answer_text = '', evidence_text = '', answered_by = '', updated_at = ? WHERE id = ?",
                                (now, aq["id"]),
                            )
                        else:
                            conn.execute("UPDATE clarification_requests SET status = 'OPEN' WHERE id = ?", (aq["id"],))
            else:
                conn.execute("DELETE FROM clarification_requests WHERE project_id = ? AND status = 'OPEN'", (project_id,))
            existing_open_rows = conn.execute("SELECT field_key FROM clarification_requests WHERE project_id = ? AND status IN ('OPEN','SENT')", (project_id,)).fetchall()
            existing_open_keys = {str(r["field_key"]).casefold() for r in existing_open_rows}
            existing_open_canon = {self._canon_clar_key(str(r["field_key"])) for r in existing_open_rows}
            for q in p_out.clarification_questions:
                fk_q_l = str(q.field_key).casefold()
                fk_q_canon = self._canon_clar_key(fk_q_l)
                if ":" in fk_q_canon and fk_q_canon.split(":", 1)[1].strip() in excluded_skills:
                    continue
                if fk_q_l in existing_open_keys or fk_q_canon in existing_open_canon:
                    continue
                existing_open_keys.add(fk_q_l)
                existing_open_canon.add(fk_q_canon)
                t_skill = q.field_key.split(":", 1)[1] if ":" in str(q.field_key) else ""
                if has_cq_ext:
                    conn.execute(
                        "INSERT INTO clarification_requests (project_id, round_number, field_key, question_text, priority, status, reason, track_skill, created_at, updated_at) VALUES (?, ?, ?, ?, ?, 'OPEN', ?, ?, ?, ?)",
                        (project_id, round_no, q.field_key, q.question, q.priority, getattr(q, "reason", "") or "", t_skill, now, now),
                    )
                else:
                    conn.execute(
                        "INSERT INTO clarification_requests (project_id, round_number, field_key, question_text, priority, status, created_at) VALUES (?, ?, ?, ?, ?, 'OPEN', ?)",
                        (project_id, round_no, q.field_key, q.question, q.priority, now),
                    )
            open_clar_rows = rows_to_dicts(conn.execute(
                "SELECT id, field_key, question_text, priority, status FROM clarification_requests WHERE project_id = ? AND status IN ('OPEN','SENT') ORDER BY round_number DESC, id ASC",
                (project_id,),
            ).fetchall())

        for idx_rf, rf in enumerate(plan_res.get("attribute_recovery_failures") or []):
            rf_sk = str(rf.get("skill") or "track")
            rf_at = str(rf.get("attribute") or "attribute")
            open_review_item(
                self.db,
                project_id=project_id,
                category="UNCERTAIN_EVENT",
                severity="HIGH",
                title=f"Unverified {rf_sk} {rf_at} evidence in Plan v{v_num}",
                description=str(rf.get("reason") or f"Attribute {rf_at} for {rf_sk} could not be grounded in source text."),
                entity_type="plan_version",
                entity_id=str(pv_id),
                source_document_id=doc_id,
                idempotency_key=f"attr_rec:{doc_id}:{pv_id}:{idx_rf}",
            )
        for idx_ct, c_msg in enumerate(p_out.contradictions or []):
            low_cm = str(c_msg).lower()
            if "conflict" in low_cm or "contradict" in low_cm:
                open_review_item(
                    self.db,
                    project_id=project_id,
                    category="CONFLICTING_RECORD",
                    severity="HIGH",
                    title=f"Conflicting evidence detected in Plan v{v_num}",
                    description=str(c_msg),
                    entity_type="plan_version",
                    entity_id=str(pv_id),
                    source_document_id=doc_id,
                    idempotency_key=f"plan_conflict:{doc_id}:{pv_id}:{idx_ct}",
                )

        record_rule_evaluations(self.db, run_id=run_id, project_id=project_id, plan_version_id=pv_id, results=rules)

        # Record FORECAST ledger lines (NOT incurred! Enrolment fees are charged ONLY on approval & activation!)
        for tb in forecast["tracks"]:
            tid_tr = track_id_by_skill.get(str(tb["skill"]).casefold())
            if not tid_tr:
                continue
            append_ledger_entry(
                self.db, project_id=project_id, training_track_id=tid_tr, plan_version_id=pv_id,
                payer=tb["payer"], amount_paise=int(tb["training_total_paise"]),
                charge_type="TRAINING_FEE", charge_status="FORECAST",
                effective_at=start_val or proj["simulated_date"],
                notes=f"Forecast training fee ({tb['seats']} seats × {format_inr(tb['fee_per_trainee_paise'])}) — charged at enrolment.",
                idempotency_key=f"forecast:{project_id}:pv{v_num}:{tb['skill'].lower()}:train",
            )
            if tb["certification_required"] and tb["certification_total_paise"] > 0:
                append_ledger_entry(
                    self.db, project_id=project_id, training_track_id=tid_tr, plan_version_id=pv_id,
                    payer=tb["payer"], amount_paise=int(tb["certification_total_paise"]),
                    charge_type="CERTIFICATION_FEE", charge_status="FORECAST",
                    effective_at=start_val or proj["simulated_date"],
                    notes=f"Forecast certification fee ({tb['seats']} × {format_inr(tb['certification_fee_per_trainee_paise'])}) — charged ONLY on exam sit.",
                    idempotency_key=f"forecast:{project_id}:pv{v_num}:{tb['skill'].lower()}:cert",
                )

        # Invalidate any prior unapproved CLIENT_CLARIFICATION drafts so stale clarification prompts cannot be sent
        with self.db.write() as conn:
            conn.execute(
                """
                UPDATE message_drafts
                SET approval_status = 'REJECTED',
                    updated_at = ?
                WHERE project_id = ?
                  AND purpose = 'CLIENT_CLARIFICATION'
                  AND approval_status IN ('DRAFTED', 'NEEDS_REAPPROVAL')
                """,
                (now, project_id),
            )

        # Deduplicate remaining open clarification requests; generate draft ONLY when >=1 open question remains!
        remaining_open_clars: List[Dict[str, Any]] = []
        seen_rem_canon: set[str] = set()
        for oc in open_clar_rows:
            oc_canon = self._canon_clar_key(str(oc.get("field_key") or ""))
            if ":" in oc_canon and oc_canon.split(":", 1)[1].strip() in excluded_skills:
                continue
            if oc_canon and oc_canon in seen_rem_canon:
                continue
            if oc_canon:
                seen_rem_canon.add(oc_canon)
            remaining_open_clars.append(oc)

        draft_id = None
        if remaining_open_clars and (bool(p_out.clarification_questions) or pv_status == "NEEDS_CLARIFICATION"):
            c_name = str(p_out.contact_name.value or client.get("primary_contact_name") or client["name"])
            c_email = str(p_out.contact_email.value or client.get("primary_contact_email") or "")
            confirmed_summary: Dict[str, Any] = {}
            for c_fk in ("headcount", "work_mode", "training_mode_preference", "start_date", "interview_date", "offer_date", "joining_date"):
                ef_c = getattr(p_out, c_fk, None)
                if ef_c and ef_c.extraction_status in {"KNOWN", "HUMAN_VERIFIED"} and ef_c.value not in (None, "", "unknown"):
                    confirmed_summary[c_fk] = ef_c.value
            excluded_or_na = [t.skill for t in p_out.tracks if getattr(t, "required", None) is False] + closed_na_keys
            dr = run_drafter_agent(
                purpose="CLIENT_CLARIFICATION",
                recipient_role="CLIENT",
                recipient_name=c_name,
                project_code=proj["project_code"],
                project_title=proj["title"],
                verified_facts={
                    "questions": [oc["question_text"] for oc in remaining_open_clars],
                    "confirmed_summary": confirmed_summary,
                    "excluded_tracks": [t.skill for t in p_out.tracks if getattr(t, "required", None) is False],
                },
                unresolved_items=[oc["field_key"] for oc in remaining_open_clars],
                fact_ids=[f"doc:{doc_id}", f"plan:v{v_num}"],
                model_manager=self.model_manager,
                policy_version=str(policy.get("version_tag")),
                allow_fallback=self.config.allow_deterministic_fallback,
                use_llm=use_llm,
                open_questions=remaining_open_clars,
                excluded_or_na_fields=excluded_or_na,
            )
            if dr["ok"] and dr.get("draft"):
                _, draft_id = create_draft(
                    self.db, project_id=project_id, purpose="CLIENT_CLARIFICATION", recipient_role="CLIENT",
                    recipient_ref=f"client:{proj['client_id']}", recipient_name=c_name, recipient_contact=c_email,
                    subject=dr["draft"].subject, body=dr["draft"].body,
                    supporting_fact_ids=dr["draft"].supporting_fact_ids,
                    idempotency_key=f"draft_clarify:{project_id}:v{v_num}",
                    inference_mode=dr["inference_mode"],
                )

        # If ABC spend exceeds ₹60,000, draft an Account Lead approval request!
        if needs_al:
            dr_al = run_drafter_agent(
                purpose="FINANCIAL_APPROVAL",
                recipient_role="ACCOUNT_LEAD",
                recipient_name="Account Lead",
                project_code=proj["project_code"],
                project_title=proj["title"],
                verified_facts={
                    "abc_spend_display": format_inr(forecast["by_payer"]["ABC"]["total_paise"]),
                    "threshold_display": format_inr(int(policy.get("abc_approval_threshold_paise", 6000000))),
                    "summary": f"Plan v{v_num} for {proj['title']} requires Account Lead sign-off under Rule PR-05.",
                },
                unresolved_items=["Account Lead approval required before activation."],
                fact_ids=[f"plan:v{v_num}"],
                model_manager=self.model_manager,
                policy_version=str(policy.get("version_tag")),
                allow_fallback=self.config.allow_deterministic_fallback,
                use_llm=use_llm,
            )
            if dr_al["ok"] and dr_al.get("draft"):
                create_draft(
                    self.db, project_id=project_id, purpose="FINANCIAL_APPROVAL", recipient_role="ACCOUNT_LEAD",
                    recipient_ref="role:ACCOUNT_LEAD", recipient_name="Account Lead",
                    recipient_contact="account-lead@abccorp.example.com",
                    subject=dr_al["draft"].subject, body=dr_al["draft"].body,
                    supporting_fact_ids=dr_al["draft"].supporting_fact_ids,
                    idempotency_key=f"draft_al:{project_id}:v{v_num}",
                    inference_mode=dr_al["inference_mode"],
                )

        return {
            "ok": True,
            "run_id": run_id,
            "project_id": project_id,
            "plan_version_id": pv_id,
            "version_number": v_num,
            "status": pv_status,
            "content_hash": chash,
            "inference_mode": plan_res["inference_mode"],
            "model_id": plan_res["model_id"],
            "is_live_llm": plan_res["is_live_llm"],
            "feasibility_status": db_feasibility,
            "readiness": readiness,
            "headcount_qualification": hc_qual,
            "clarification_draft_id": draft_id,
            "missing_fields": p_out.missing_fields,
            "contradictions": p_out.contradictions,
            "clarification_questions": [q.to_dict() for q in p_out.clarification_questions],
            "tool_calls": plan_res["tool_calls"],
            "rule_results": [r.to_dict() for r in rules],
            "forecast": forecast,
            "revision_entries": plan_res.get("revision_entries", []),
            "completeness_diagnostics": plan_res.get("completeness_diagnostics", {}),
            "merge_decisions": plan_res.get("merge_decisions", []),
            "temporal_conflicts": plan_res.get("temporal_conflicts", []),
            "token_telemetry": plan_res.get("token_telemetry") or (plan_res.get("confidence_indicators") or {}).get("token_telemetry", {}),
            "input_overflow_warning": plan_res.get("input_overflow_warning"),
            "cache_hit": bool(plan_res.get("cache_hit", False)),
            "attribute_recovery_applied": bool(plan_res.get("attribute_recovery_applied")),
            "attribute_recovery_failures": plan_res.get("attribute_recovery_failures", []),
        }

    def reextract_brief_plan(
        self,
        project_id: int,
        plan_version_id: int,
        *,
        model_override: Optional[str] = None,
        progress_callback: Optional[Callable[[str, int, str], None]] = None,
    ) -> Dict[str, Any]:
        """Re-run brief extraction for an unapproved plan version strictly bypassing cached LLM output."""
        with self.db.read() as conn:
            pv = conn.execute("SELECT * FROM plan_versions WHERE id = ? AND project_id = ?", (plan_version_id, project_id)).fetchone()
            if not pv:
                return self._plan_error_response(
                    project_id=project_id,
                    plan_version_id=plan_version_id,
                    error="Plan version not found.",
                    error_category="NOT_FOUND",
                )
            if pv["status"] in {"ACTIVE", "APPROVED", "SUPERSEDED"}:
                return self._plan_error_response(
                    project_id=project_id,
                    plan_version_id=plan_version_id,
                    error="Cannot re-extract an immutable approved/active plan version in place.",
                    error_category="IMMUTABLE_PLAN",
                )
            doc_id = pv["source_document_id"]
            doc = conn.execute("SELECT * FROM source_documents WHERE id = ?", (doc_id,)).fetchone() if doc_id else None
            if not doc:
                return self._plan_error_response(
                    project_id=project_id,
                    plan_version_id=plan_version_id,
                    error="Original source brief document not found for this plan version.",
                    error_category="MISSING_SOURCE_DOCUMENT",
                )
            doc_d = dict(doc)
        sp = Path(str(doc_d.get("storage_path") or ""))
        if sp.exists():
            raw_bytes = sp.read_bytes()
        else:
            raw_bytes = str(doc_d.get("content_text") or "").encode("utf-8")
        return self.ingest_brief_and_plan(
            project_id=project_id,
            filename=str(doc_d.get("logical_name") or doc_d.get("filename") or "brief.txt"),
            raw_bytes=raw_bytes,
            is_clarification_reply=(doc_d.get("doc_type") == "clarification_reply"),
            use_cache=False,
            model_override=model_override,
            progress_callback=progress_callback,
            exclude_plan_version_id=plan_version_id,
        )

    def apply_manual_requirement_corrections(
        self,
        *,
        project_id: int,
        plan_version_id: int,
        corrections: Dict[str, Any],
        tracks: Optional[List[Dict[str, Any]]] = None,
        reviewer_name: str,
        reviewer_role: str,
        evidence: str,
        reason: str,
    ) -> Dict[str, Any]:
        """Apply human-verified requirement & track edits with full revision history,
        preserving ai_original_value_json and creating a new proposed v(N+1) if the target plan is active/approved.
        """
        from relay.agents.planner import humanize_clarification_question
        from relay.rules import evaluate_plan_rules
        from relay.tools.cost_calculator import calculate_plan_forecast
        from relay.tools.vendor_optimizer import optimize_vendor_allocations
        from relay.versioning import get_consent_summary

        r_name = (reviewer_name or "").strip()
        r_role = (reviewer_role or "").strip().upper() or "COORDINATOR"
        ev_txt = (evidence or "").strip()
        rs_txt = (reason or "").strip()
        if not r_name:
            return {"ok": False, "error": "Reviewer name is required for manual requirement corrections."}
        if not ev_txt:
            return {"ok": False, "error": "Supporting evidence is required before saving manual requirement edits."}
        if not rs_txt:
            return {"ok": False, "error": "Correction reason is required before saving manual requirement edits."}

        policy = self.db.get_active_policy()
        now = utc_now_iso()
        with self.db.read() as conn:
            proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            pv = conn.execute("SELECT * FROM plan_versions WHERE id = ? AND project_id = ?", (plan_version_id, project_id)).fetchone()
            if not proj or not pv:
                return {"ok": False, "error": "Project or plan version not found."}
            proj_d, pv_d = dict(proj), dict(pv)
            req_rows = rows_to_dicts(conn.execute(
                "SELECT * FROM client_requirements WHERE project_id = ? AND plan_version_id = ? ORDER BY id ASC",
                (project_id, plan_version_id),
            ).fetchall())
            pvt_rows = rows_to_dicts(conn.execute(
                "SELECT tt.id AS track_id, tt.skill, pvt.payer, pvt.certification_required, pvt.status AS link_status FROM plan_version_tracks pvt JOIN training_tracks tt ON tt.id = pvt.training_track_id WHERE pvt.plan_version_id = ?",
                (plan_version_id,),
            ).fetchall())
            abc_incurred = int(conn.execute(
                "SELECT COALESCE(SUM(amount_paise), 0) AS s FROM financial_ledger_entries WHERE project_id = ? AND payer = 'ABC' AND charge_status IN ('COMMITTED','INCURRED','ADJUSTED')",
                (project_id,),
            ).fetchone()["s"] or 0)

        created_new_version = pv_d["status"] in {"ACTIVE", "APPROVED", "SUPERSEDED"}
        req_map: Dict[str, Dict[str, Any]] = {}
        for rr in req_rows:
            req_map[rr["field_key"]] = {
                **rr,
                "value": json.loads(rr["value_json"]) if rr.get("value_json") else None,
            }

        revisions_to_log: List[Dict[str, Any]] = []
        allowed_fields = {
            "client_name", "contact_name", "contact_email", "role_title", "location",
            "headcount", "work_mode", "training_mode_preference", "preferred_vendor",
            "start_date", "interview_date", "offer_date", "joining_date",
        }
        for fk, raw_val in (corrections or {}).items():
            if fk not in allowed_fields:
                continue
            val = raw_val
            if fk == "headcount" and val is not None and str(val).strip() != "":
                try:
                    val = int(str(val).strip())
                except ValueError:
                    return {"ok": False, "error": f"Invalid headcount value '{raw_val}'; must be a positive integer."}
                if val <= 0:
                    return {"ok": False, "error": "Headcount must be a positive integer."}
            elif isinstance(val, str):
                val = val.strip() or None
            prev = req_map.get(fk, {})
            prev_val = prev.get("value")
            prev_status = prev.get("extraction_status", "MISSING")
            new_status = "HUMAN_VERIFIED" if val is not None else "MISSING"
            if prev_val != val or prev_status != new_status:
                revisions_to_log.append({
                    "field_key": fk,
                    "prior_value": prev_val,
                    "new_value": val,
                    "prior_status": prev_status,
                    "new_status": new_status,
                })
                req_map[fk] = {
                    **prev,
                    "field_key": fk,
                    "value": val,
                    "ai_original_value_json": prev.get("ai_original_value_json") if prev.get("ai_original_value_json") is not None else prev.get("value_json"),
                    "extraction_status": new_status,
                    "supporting_quote": ev_txt[:400],
                    "validation_status": "VALID" if val is not None else "NEEDS_CLARIFICATION",
                    "review_required": 0 if val is not None else 1,
                    "corrected_by": f"{r_name} ({r_role})",
                    "correction_reason": rs_txt[:400],
                }

        # Build updated track list (tri-state required & certification_required supported: True / False / None)
        final_tracks: List[Dict[str, Any]] = []
        excluded_manual_skills: Dict[str, str] = {}
        if tracks is not None:
            old_t_map = {str(t["skill"]).casefold(): t for t in pvt_rows}
            seen_skills: set[str] = set()
            for t in tracks:
                sk = str(t.get("skill") or "").strip()
                if not sk:
                    continue
                req_flag = t.get("required", True)
                if req_flag is False:
                    excluded_manual_skills[sk.casefold()] = sk
                    if sk.casefold() in old_t_map:
                        revisions_to_log.append({
                            "field_key": f"track:{sk}",
                            "prior_value": old_t_map[sk.casefold()],
                            "new_value": {"skill": sk, "required": False},
                            "prior_status": "KNOWN",
                            "new_status": "HUMAN_VERIFIED",
                        })
                    continue
                payer_u = str(t.get("payer") or "UNKNOWN").strip().upper()
                if payer_u not in {"ABC", "CLIENT", "TRAINEE", "UNKNOWN"}:
                    payer_u = "UNKNOWN"
                cert_raw = t.get("certification_required")
                if cert_raw in (True, "true", "yes", "Yes", 1, "1"):
                    cert_val: Optional[bool] = True
                elif cert_raw in (False, "false", "no", "No", 0, "0"):
                    cert_val = False
                else:
                    cert_val = None
                entry = {
                    "skill": sk.title(),
                    "required": None if req_flag in (None, "unknown", "UNKNOWN", "") else True,
                    "is_required": req_flag not in (False, None, "unknown", "UNKNOWN", ""),
                    "payer": payer_u,
                    "certification_required": cert_val,
                    "certification_status": "KNOWN" if cert_val is not None else "MISSING",
                    "preferred_vendor": (str(t.get("preferred_vendor") or "").strip() or None),
                }
                final_tracks.append(entry)
                seen_skills.add(sk.casefold())
                prev_t = old_t_map.get(sk.casefold())
                if not prev_t or prev_t["payer"] != payer_u or bool(prev_t["certification_required"]) != bool(cert_val):
                    revisions_to_log.append({
                        "field_key": f"track:{sk.title()}",
                        "prior_value": {"payer": prev_t["payer"], "cert": bool(prev_t["certification_required"])} if prev_t else None,
                        "new_value": {"payer": payer_u, "cert": cert_val, "required": entry["required"]},
                        "prior_status": "KNOWN" if prev_t else "MISSING",
                        "new_status": "HUMAN_VERIFIED",
                    })
            for sk_l, pt in old_t_map.items():
                if sk_l not in seen_skills and not any(str(t.get("skill", "")).casefold() == sk_l for t in tracks):
                    revisions_to_log.append({
                        "field_key": f"track:{pt['skill']}",
                        "prior_value": {"payer": pt["payer"], "cert": bool(pt["certification_required"])},
                        "new_value": None,
                        "prior_status": "KNOWN",
                        "new_status": "REMOVED",
                    })
        else:
            for pt in pvt_rows:
                final_tracks.append({
                    "skill": pt["skill"],
                    "required": True,
                    "is_required": True,
                    "payer": pt["payer"],
                    "certification_required": bool(pt["certification_required"]),
                    "certification_status": "KNOWN",
                })

        def _fval(k: str, fallback: Any = None) -> Any:
            return req_map[k]["value"] if k in req_map and req_map[k].get("value") is not None else fallback

        hc_val = _fval("headcount", pv_d.get("headcount"))
        hc_int = int(hc_val) if (hc_val is not None and str(hc_val).isdigit()) else None
        hc_status = req_map.get("headcount", {}).get("extraction_status") or ("KNOWN" if hc_int else "MISSING")
        start_val = _fval("start_date", pv_d.get("start_date"))
        iv_val = _fval("interview_date", pv_d.get("interview_date"))
        off_val = _fval("offer_date", pv_d.get("offer_date"))
        join_val = _fval("joining_date", pv_d.get("joining_date"))
        loc_val = _fval("location", proj_d.get("location"))
        mode_pref = _fval("training_mode_preference", proj_d.get("training_mode_preference"))
        pref_vendor = _fval("preferred_vendor")
        work_mode = str(_fval("work_mode", proj_d.get("work_mode") or "unknown"))
        if work_mode not in {"on_site", "off_site", "hybrid", "unknown"}:
            work_mode = "unknown"

        catalog = _load_catalog_batches(self.db, project_scope=proj_d["project_code"])
        reserved = _load_confirmed_reservations(self.db, exclude_plan_version_id=None if created_new_version else plan_version_id)
        opt_tracks = [
            {
                "skill": t["skill"],
                "is_required": True,
                "payer": t["payer"],
                "certification_required": bool(t["certification_required"]),
                "certification_status": t["certification_status"],
                "preferred_vendor": t.get("preferred_vendor") or pref_vendor,
            }
            for t in final_tracks
            if t.get("is_required", True)
        ]
        alloc = optimize_vendor_allocations(
            tracks=opt_tracks,
            catalog_batches=catalog,
            headcount=hc_int or 0,
            project_location=loc_val,
            required_start=start_val,
            interview_date=iv_val,
            training_mode_preference=mode_pref,
            preferred_vendor=pref_vendor,
            reserved_by_batch=reserved,
            trainee_fee_cap_paise=int(policy.get("trainee_fee_cap_paise", 300000)),
        ) if (opt_tracks and hc_int) else {
            "selected_allocations": [],
            "rejected_options": [],
            "feasibility_status": "INSUFFICIENT_INFORMATION",
            "warnings": [],
        }

        consent_map: Dict[str, Dict[str, int]] = {}
        for t in opt_tracks:
            if t["payer"] == "TRAINEE":
                consent_map[t["skill"].casefold()] = get_consent_summary(self.db, project_id, t["skill"])["counts"]

        rules = evaluate_plan_rules(
            policy=policy,
            headcount=hc_int,
            headcount_status=hc_status,
            start_date=start_val,
            interview_date=iv_val,
            tracks=opt_tracks,
            allocations=alloc["selected_allocations"],
            existing_abc_committed_paise=abc_incurred if created_new_version else 0,
            consent_summary_by_track=consent_map,
        )
        forecast = calculate_plan_forecast(
            alloc["selected_allocations"],
            {t["skill"].casefold(): t for t in opt_tracks},
            existing_abc_paise=0,
            abc_threshold_paise=int(policy.get("abc_approval_threshold_paise", 6000000)),
        )

        # Recompute remaining missing fields & humanized clarification questions
        still_missing: List[str] = []
        for req_k in ("client_name", "location", "headcount", "work_mode", "start_date", "interview_date"):
            if _fval(req_k) is None or (req_k == "work_mode" and work_mode == "unknown"):
                still_missing.append(req_k)
        for t in final_tracks:
            if t.get("required") is None:
                still_missing.append(f"track_required:{t['skill']}")
            if t.get("payer") in {"UNKNOWN", "", None}:
                still_missing.append(f"payer:{t['skill']}")
            if t.get("certification_required") is None:
                still_missing.append(f"certification:{t['skill']}")
        if not final_tracks:
            still_missing.append("tracks")

        hard_fail = any(r.outcome == "FAILED" and r.rule_id != "PR-05" for r in rules)
        any_unknown = any(r.outcome == "UNKNOWN" for r in rules)
        needs_al = any(r.rule_id == "PR-05" and r.outcome == "FAILED" for r in rules)
        if still_missing or any_unknown:
            new_status = "NEEDS_CLARIFICATION"
        elif hard_fail or alloc["feasibility_status"] != "FEASIBLE":
            new_status = "BLOCKED"
        else:
            new_status = "AWAITING_APPROVAL"

        db_feas_m = alloc["feasibility_status"]
        if new_status == "NEEDS_CLARIFICATION" and db_feas_m == "FEASIBLE":
            db_feas_m = "INSUFFICIENT_INFORMATION"
        if db_feas_m not in {"FEASIBLE", "PARTIALLY_FEASIBLE", "INFEASIBLE", "INSUFFICIENT_INFORMATION", "SEARCH_TIMED_OUT"}:
            db_feas_m = "INSUFFICIENT_INFORMATION"
        hc_qual_m = "EXACT" if (hc_status in {"KNOWN", "HUMAN_VERIFIED"} and hc_int and hc_int > 0) else ("APPROXIMATE" if hc_int else "UNKNOWN")
        readiness_m = compute_plan_readiness(
            missing_fields=still_missing,
            contradictions=[],
            tracks=final_tracks,
            alloc_result=alloc,
            rule_results=rules,
            headcount_status=hc_status,
            start_date=start_val,
            interview_date=iv_val,
            catalog_batches=catalog,
            project_location=loc_val,
            forecast=forecast,
        )

        old_summary = json.loads(pv_d.get("summary_json") or "{}")
        old_summary.update({
            "allocation": alloc,
            "forecast": forecast,
            "headcount_qualification": hc_qual_m,
            "readiness": readiness_m,
            "missing_fields": still_missing,
            "requires_account_lead_approval": needs_al,
            "last_manual_correction": {
                "by": r_name,
                "role": r_role,
                "reason": rs_txt,
                "evidence": ev_txt,
                "at": now,
                "fields_changed": [r["field_key"] for r in revisions_to_log],
            },
        })
        chash = compute_content_hash({
            "project_id": project_id,
            "hc": hc_int,
            "start": start_val,
            "iv": iv_val,
            "tracks": [(t["skill"], t["payer"], t["certification_required"]) for t in final_tracks],
            "batches": [a["batch_code"] for a in alloc["selected_allocations"]],
            "forecast": forecast["grand_total_paise"],
            "rev_count": len(revisions_to_log),
        })

        with self.db.write() as conn:
            pv_cols = {r[1] for r in conn.execute("PRAGMA table_info(plan_versions)").fetchall()}
            has_pv_m5 = "headcount_qualification" in pv_cols and "readiness_json" in pv_cols
            if created_new_version:
                max_v = int(conn.execute("SELECT COALESCE(MAX(version_number), 0) AS m FROM plan_versions WHERE project_id = ?", (project_id,)).fetchone()["m"])
                target_v_num = max_v + 1
                if has_pv_m5:
                    cur_pv = conn.execute(
                        """
                        INSERT INTO plan_versions (
                            project_id, version_number, status, policy_version_id, content_hash,
                            headcount, headcount_status, headcount_qualification, start_date, interview_date, offer_date, joining_date,
                            feasibility_status, readiness_json, summary_json, change_reason, source_document_id, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            project_id, target_v_num, new_status, policy["policy_version_id"], chash,
                            hc_int, hc_status, hc_qual_m, start_val, iv_val, off_val, join_val,
                            db_feas_m, json.dumps(readiness_m, default=str), json.dumps(old_summary, default=str),
                            f"Manual revision by {r_name} ({r_role}): {rs_txt}", pv_d.get("source_document_id"), now,
                        ),
                    )
                else:
                    cur_pv = conn.execute(
                        """
                        INSERT INTO plan_versions (
                            project_id, version_number, status, policy_version_id, content_hash,
                            headcount, headcount_status, start_date, interview_date, offer_date, joining_date,
                            feasibility_status, summary_json, change_reason, source_document_id, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            project_id, target_v_num, new_status, policy["policy_version_id"], chash,
                            hc_int, hc_status, start_val, iv_val, off_val, join_val,
                            db_feas_m, json.dumps(old_summary, default=str),
                            f"Manual revision by {r_name} ({r_role}): {rs_txt}", pv_d.get("source_document_id"), now,
                        ),
                    )
                target_pv_id = int(cur_pv.lastrowid)
            else:
                target_pv_id = plan_version_id
                target_v_num = int(pv_d["version_number"])
                if has_pv_m5:
                    conn.execute(
                        """
                        UPDATE plan_versions SET status = ?, content_hash = ?, headcount = ?, headcount_status = ?,
                            headcount_qualification = ?, start_date = ?, interview_date = ?, offer_date = ?, joining_date = ?,
                            feasibility_status = ?, readiness_json = ?, summary_json = ?
                        WHERE id = ?
                        """,
                        (new_status, chash, hc_int, hc_status, hc_qual_m, start_val, iv_val, off_val, join_val, db_feas_m, json.dumps(readiness_m, default=str), json.dumps(old_summary, default=str), target_pv_id),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE plan_versions SET status = ?, content_hash = ?, headcount = ?, headcount_status = ?,
                            start_date = ?, interview_date = ?, offer_date = ?, joining_date = ?,
                            feasibility_status = ?, summary_json = ?
                        WHERE id = ?
                        """,
                        (new_status, chash, hc_int, hc_status, start_val, iv_val, off_val, join_val, db_feas_m, json.dumps(old_summary, default=str), target_pv_id),
                    )
                conn.execute("DELETE FROM client_requirements WHERE plan_version_id = ?", (target_pv_id,))
                conn.execute("DELETE FROM plan_version_tracks WHERE plan_version_id = ?", (target_pv_id,))
                conn.execute("DELETE FROM vendor_allocations WHERE plan_version_id = ?", (target_pv_id,))
                conn.execute("DELETE FROM financial_ledger_entries WHERE project_id = ? AND plan_version_id = ? AND charge_status IN ('FORECAST','PROPOSED')", (project_id, target_pv_id))

                # Safe to update unapproved project metadata (never overwrite active project status!)
                conn.execute(
                    """
                    UPDATE projects SET location = COALESCE(?, location), work_mode = ?,
                        training_mode_preference = COALESCE(?, training_mode_preference),
                        status = CASE WHEN active_plan_version_id IS NULL THEN ? ELSE status END,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (loc_val, work_mode, mode_pref, new_status, now, project_id),
                )
                if _fval("client_name"):
                    conn.execute("UPDATE clients SET name = ? WHERE id = ? AND NOT EXISTS (SELECT 1 FROM clients c2 WHERE c2.name = ? AND c2.id != ?)", (_fval("client_name"), proj_d["client_id"], _fval("client_name"), proj_d["client_id"]))
                if _fval("contact_name") or _fval("contact_email"):
                    conn.execute("UPDATE clients SET primary_contact_name = COALESCE(?, primary_contact_name), primary_contact_email = COALESCE(?, primary_contact_email) WHERE id = ?", (_fval("contact_name"), _fval("contact_email"), proj_d["client_id"]))

            # Save client_requirements with preserved ai_original_value_json
            cr_cols = {r[1] for r in conn.execute("PRAGMA table_info(client_requirements)").fetchall()}
            has_ai_orig = "ai_original_value_json" in cr_cols
            for fk, rd in req_map.items():
                val_j = json.dumps(rd.get("value"))
                ai_j = rd.get("ai_original_value_json") if rd.get("ai_original_value_json") is not None else val_j
                if has_ai_orig:
                    conn.execute(
                        """
                        INSERT INTO client_requirements (
                            project_id, plan_version_id, field_key, value_json, ai_original_value_json,
                            requirement_type, extraction_status, source_document_id, source_location,
                            supporting_quote, confidence_estimate, validation_status, review_required,
                            corrected_by, correction_reason, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            project_id, target_pv_id, fk, val_j, ai_j,
                            rd.get("requirement_type", "mandatory"),
                            rd.get("extraction_status", "HUMAN_VERIFIED"),
                            rd.get("source_document_id"),
                            rd.get("source_location", "manual_edit"),
                            rd.get("supporting_quote", ev_txt[:400]),
                            1.0 if rd.get("extraction_status") == "HUMAN_VERIFIED" else rd.get("confidence_estimate"),
                            rd.get("validation_status", "VALID"),
                            int(rd.get("review_required") or 0),
                            rd.get("corrected_by"),
                            rd.get("correction_reason"),
                            rd.get("created_at") or now,
                            now,
                        ),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO client_requirements (
                            project_id, plan_version_id, field_key, value_json, requirement_type,
                            extraction_status, source_document_id, source_location, supporting_quote,
                            confidence_estimate, validation_status, review_required, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (project_id, target_pv_id, fk, val_j, rd.get("requirement_type", "mandatory"), rd.get("extraction_status", "HUMAN_VERIFIED"), rd.get("source_document_id"), rd.get("source_location", "manual_edit"), rd.get("supporting_quote", ev_txt[:400]), 1.0, rd.get("validation_status", "VALID"), int(rd.get("review_required") or 0), now),
                    )

            # Save tracks (NEVER mutate active training_tracks.payer if project already has an active plan!)
            has_active = bool(proj_d.get("active_plan_version_id"))
            pvt_cols = {r[1] for r in conn.execute("PRAGMA table_info(plan_version_tracks)").fetchall()}
            tt_cols = {r[1] for r in conn.execute("PRAGMA table_info(training_tracks)").fetchall()}
            has_tr_m5 = "certification_status" in pvt_cols and "certification_scope" in pvt_cols and "requirement_scope" in pvt_cols
            has_tt_m5 = "certification_status" in tt_cols and "certification_scope" in tt_cols and "requirement_scope" in tt_cols
            track_id_by_skill: Dict[str, int] = {}
            for t in final_tracks:
                skey = f"track_{t['skill'].strip().lower().replace(' ', '_')}"
                c_stat = "KNOWN" if t.get("certification_required") is not None else "UNCONFIRMED"
                c_scope = "ALL_TRAINEES" if t.get("certification_required") is True else ("NONE" if t.get("certification_required") is False else "UNKNOWN")
                r_scope = "REQUIRED" if t.get("required") is True else "PROPOSED"
                trow = conn.execute("SELECT id FROM training_tracks WHERE project_id = ? AND stable_track_key = ?", (project_id, skey)).fetchone()
                if trow:
                    tid_tr = int(trow["id"])
                    if not has_active and not created_new_version:
                        if has_tt_m5:
                            conn.execute("UPDATE training_tracks SET payer = ?, certification_required = ?, certification_status = ?, certification_scope = ?, requirement_scope = ? WHERE id = ?", (t["payer"], 1 if t["certification_required"] is True else 0, c_stat, c_scope, r_scope, tid_tr))
                        else:
                            conn.execute("UPDATE training_tracks SET payer = ?, certification_required = ? WHERE id = ?", (t["payer"], 1 if t["certification_required"] is True else 0, tid_tr))
                else:
                    if has_tt_m5:
                        cur_tr = conn.execute(
                            "INSERT INTO training_tracks (project_id, stable_track_key, skill, is_required, payer, certification_required, certification_status, certification_scope, requirement_scope, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (project_id, skey, t["skill"], 0 if (has_active or created_new_version) else (1 if t.get("required") is True else 0), t["payer"], 1 if t["certification_required"] is True else 0, c_stat, c_scope, r_scope, now),
                        )
                    else:
                        cur_tr = conn.execute(
                            "INSERT INTO training_tracks (project_id, stable_track_key, skill, is_required, payer, certification_required, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (project_id, skey, t["skill"], 0 if (has_active or created_new_version) else 1, t["payer"], 1 if t["certification_required"] is True else 0, now),
                        )
                    tid_tr = int(cur_tr.lastrowid)
                track_id_by_skill[t["skill"].casefold()] = tid_tr
                if has_tr_m5:
                    conn.execute(
                        "INSERT OR REPLACE INTO plan_version_tracks (plan_version_id, training_track_id, payer, certification_required, certification_status, certification_scope, requirement_scope, status) VALUES (?, ?, ?, ?, ?, ?, ?, 'PROPOSED')",
                        (target_pv_id, tid_tr, t["payer"], 1 if t["certification_required"] is True else 0, c_stat, c_scope, r_scope),
                    )
                else:
                    conn.execute(
                        "INSERT OR REPLACE INTO plan_version_tracks (plan_version_id, training_track_id, payer, certification_required, status) VALUES (?, ?, ?, ?, 'PROPOSED')",
                        (target_pv_id, tid_tr, t["payer"], 1 if t["certification_required"] is True else 0),
                    )

            for sa in alloc["selected_allocations"]:
                tid_tr = track_id_by_skill.get(str(sa["skill"]).casefold())
                if tid_tr:
                    conn.execute(
                        "INSERT INTO vendor_allocations (plan_version_id, training_track_id, vendor_id, vendor_batch_id, allocated_seats, allocation_status, score_metadata_json, created_at) VALUES (?, ?, ?, ?, ?, 'PROPOSED', ?, ?)",
                        (target_pv_id, tid_tr, sa["vendor_id"], sa["vendor_batch_id"], sa["allocated_seats"], json.dumps({"soft_warnings": sa.get("soft_warnings", [])}), now),
                    )
            for rj in alloc["rejected_options"]:
                tid_tr = track_id_by_skill.get(str(rj.get("skill", "")).casefold())
                if tid_tr and rj.get("vendor_id") and rj.get("vendor_batch_id"):
                    conn.execute(
                        "INSERT INTO vendor_allocations (plan_version_id, training_track_id, vendor_id, vendor_batch_id, allocated_seats, allocation_status, rejection_reason, created_at) VALUES (?, ?, ?, ?, 0, 'REJECTED', ?, ?)",
                        (target_pv_id, tid_tr, rj["vendor_id"], rj["vendor_batch_id"], "; ".join(rj.get("rejection_reasons", [])), now),
                    )

            # Log every revision to requirement_revisions
            rev_tbl = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='requirement_revisions'").fetchone()
            if rev_tbl:
                for rev in revisions_to_log:
                    conn.execute(
                        """
                        INSERT INTO requirement_revisions (
                            project_id, plan_version_id, field_key, ai_original_value_json,
                            previous_value_json, new_value_json,
                            previous_status, new_status, source_type, merge_decision,
                            supporting_evidence, reason, reviewer_name, reviewer_role, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'MANUAL_CORRECTION', 'HUMAN_OVERRIDE', ?, ?, ?, ?, ?)
                        """,
                        (
                            project_id, target_pv_id, rev["field_key"],
                            json.dumps(rev.get("ai_original_value")) if "ai_original_value" in rev else None,
                            json.dumps(rev.get("prior_value")), json.dumps(rev.get("new_value")),
                            str(rev.get("prior_status") or ""), str(rev.get("new_status") or ""),
                            ev_txt[:400], rs_txt[:400], r_name, r_role, now,
                        ),
                    )

            # Reconcile open clarification questions against remaining still_missing fields
            # (preserve client_query_* questions unless explicitly answered in Clarifications)
            still_canon_set = {self._canon_clar_key(k) for k in still_missing}
            cq_cols = {r[1] for r in conn.execute("PRAGMA table_info(clarification_requests)").fetchall()}
            for oq in conn.execute("SELECT id, field_key FROM clarification_requests WHERE project_id = ? AND status IN ('OPEN','SENT')", (project_id,)).fetchall():
                fk_l = str(oq["field_key"]).casefold()
                if fk_l.startswith("client_query_"):
                    continue
                fk_canon = self._canon_clar_key(fk_l)
                if ":" in fk_canon:
                    pref_c, sk_c = fk_canon.split(":", 1)
                    if sk_c.strip() in excluded_manual_skills and pref_c in {"payer", "certification"}:
                        na_msg = f"NOT_APPLICABLE: {excluded_manual_skills[sk_c.strip()]} training is not required."
                        if "answer_text" in cq_cols:
                            conn.execute(
                                "UPDATE clarification_requests SET status = 'CLOSED', answer_text = ?, evidence_text = ?, answered_by = ?, updated_at = ? WHERE id = ?",
                                (na_msg, ev_txt[:300], f"{r_name} ({r_role})", now, oq["id"]),
                            )
                        else:
                            conn.execute("UPDATE clarification_requests SET status = 'CLOSED' WHERE id = ?", (oq["id"],))
                        continue
                if fk_canon not in still_canon_set:
                    if "answer_text" in cq_cols:
                        conn.execute(
                            "UPDATE clarification_requests SET status = 'ANSWERED', answer_text = ?, evidence_text = ?, answered_by = ?, updated_at = ? WHERE id = ?",
                            (f"Resolved via manual correction: {rs_txt[:200]}", ev_txt[:300], f"{r_name} ({r_role})", now, oq["id"]),
                        )
                    else:
                        conn.execute("UPDATE clarification_requests SET status = 'ANSWERED' WHERE id = ?", (oq["id"],))
            open_rows_m = conn.execute("SELECT field_key FROM clarification_requests WHERE project_id = ? AND status IN ('OPEN','SENT')", (project_id,)).fetchall()
            open_keys = {str(r["field_key"]).casefold() for r in open_rows_m}
            open_canon = {self._canon_clar_key(str(r["field_key"])) for r in open_rows_m}
            for mk in still_missing:
                mk_canon = self._canon_clar_key(mk)
                if mk.casefold() not in open_keys and mk_canon not in open_canon:
                    open_keys.add(mk.casefold())
                    open_canon.add(mk_canon)
                    q_txt, q_rsn = humanize_clarification_question(mk)
                    t_sk = mk.split(":", 1)[1] if ":" in mk else ""
                    if "reason" in cq_cols:
                        conn.execute(
                            "INSERT INTO clarification_requests (project_id, round_number, field_key, question_text, priority, status, reason, track_skill, created_at, updated_at) VALUES (?, 1, ?, ?, 'HIGH', 'OPEN', ?, ?, ?, ?)",
                            (project_id, mk, q_txt, q_rsn, t_sk, now, now),
                        )
                    else:
                        conn.execute(
                            "INSERT INTO clarification_requests (project_id, round_number, field_key, question_text, priority, status, created_at) VALUES (?, 1, ?, ?, 'HIGH', 'OPEN', ?)",
                            (project_id, mk, q_txt, now),
                        )

        record_rule_evaluations(self.db, run_id=None, project_id=project_id, plan_version_id=target_pv_id, results=rules)
        l_status = "PROPOSED" if created_new_version else "FORECAST"
        for tb in forecast["tracks"]:
            tid_tr = track_id_by_skill.get(str(tb["skill"]).casefold())
            if not tid_tr:
                continue
            append_ledger_entry(
                self.db, project_id=project_id, training_track_id=tid_tr, plan_version_id=target_pv_id,
                payer=tb["payer"], amount_paise=int(tb["training_total_paise"]),
                charge_type="TRAINING_FEE", charge_status=l_status,
                effective_at=start_val or proj_d["simulated_date"],
                notes=f"{l_status.title()} training fee after manual edit ({tb['seats']} × {format_inr(tb['fee_per_trainee_paise'])}).",
                idempotency_key=f"{l_status.lower()}:{project_id}:pv{target_v_num}:{tb['skill'].lower()}:train:{chash[:8]}",
            )
            if tb["certification_required"] and tb["certification_total_paise"] > 0:
                append_ledger_entry(
                    self.db, project_id=project_id, training_track_id=tid_tr, plan_version_id=target_pv_id,
                    payer=tb["payer"], amount_paise=int(tb["certification_total_paise"]),
                    charge_type="CERTIFICATION_FEE", charge_status=l_status,
                    effective_at=start_val or proj_d["simulated_date"],
                    notes=f"{l_status.title()} certification fee after manual edit ({tb['seats']} × {format_inr(tb['certification_fee_per_trainee_paise'])}).",
                    idempotency_key=f"{l_status.lower()}:{project_id}:pv{target_v_num}:{tb['skill'].lower()}:cert:{chash[:8]}",
                )

        return {
            "ok": True,
            "plan_version_id": target_pv_id,
            "version_number": target_v_num,
            "created_new_version": created_new_version,
            "status": new_status,
            "content_hash": chash,
            "revisions_recorded": len(revisions_to_log),
            "missing_fields": still_missing,
            "forecast": forecast,
            "rule_results": [r.to_dict() for r in rules],
            "message": (
                f"Created new proposed Plan v{target_v_num} ({new_status}) with {len(revisions_to_log)} manual revision(s); active plan unchanged."
                if created_new_version
                else f"Updated Plan v{target_v_num} ({new_status}) with {len(revisions_to_log)} manual revision(s)."
            ),
        }

    def list_requirement_revisions(self, project_id: int, plan_version_id: Optional[int] = None) -> List[Dict[str, Any]]:
        with self.db.read() as conn:
            tbl = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='requirement_revisions'").fetchone()
            if not tbl:
                return []
            if plan_version_id:
                rows = conn.execute(
                    "SELECT * FROM requirement_revisions WHERE project_id = ? AND plan_version_id = ? ORDER BY id DESC LIMIT 200",
                    (project_id, plan_version_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM requirement_revisions WHERE project_id = ? ORDER BY id DESC LIMIT 200",
                    (project_id,),
                ).fetchall()
        out = []
        for r in rows_to_dicts(rows):
            prev_raw = r.get("previous_value_json") or r.get("prior_value_json")
            r["previous_value"] = json.loads(prev_raw) if prev_raw else None
            r["prior_value"] = r["previous_value"]
            r["new_value"] = json.loads(r["new_value_json"]) if r.get("new_value_json") else None
            r["ai_original_value"] = json.loads(r["ai_original_value_json"]) if r.get("ai_original_value_json") else None
            r["prior_status"] = r.get("previous_status")
            r["changed_by"] = r.get("reviewer_name")
            r["changed_role"] = r.get("reviewer_role")
            r["evidence_quote"] = r.get("supporting_evidence")
            out.append(r)
        return out

    def update_clarification_request(
        self,
        *,
        project_id: int,
        clarification_id: int,
        action: str,
        question_text: Optional[str] = None,
        answer_value: Any = None,
        evidence: str = "",
        reason: str = "",
        reviewer_name: str = "Coordinator",
        reviewer_role: str = "COORDINATOR",
    ) -> Dict[str, Any]:
        """Manage a clarification question: EDIT text, ANSWER manually with evidence (updating requirement), MARK_NA (non-critical), or REOPEN."""
        act = (action or "").strip().upper()
        now = utc_now_iso()
        with self.db.read() as conn:
            cq = conn.execute("SELECT * FROM clarification_requests WHERE id = ? AND project_id = ?", (clarification_id, project_id)).fetchone()
            if not cq:
                return {"ok": False, "error": f"Clarification #{clarification_id} not found."}
            cq_d = dict(cq)
            latest_pv = conn.execute("SELECT id, status FROM plan_versions WHERE project_id = ? ORDER BY version_number DESC LIMIT 1", (project_id,)).fetchone()
            cq_cols = {r[1] for r in conn.execute("PRAGMA table_info(clarification_requests)").fetchall()}

        if act == "EDIT":
            qt = (question_text or "").strip()
            if not qt:
                return {"ok": False, "error": "Updated question text cannot be empty."}
            with self.db.write() as conn:
                if "updated_at" in cq_cols:
                    conn.execute("UPDATE clarification_requests SET question_text = ?, updated_at = ? WHERE id = ?", (qt, now, clarification_id))
                else:
                    conn.execute("UPDATE clarification_requests SET question_text = ? WHERE id = ?", (qt, clarification_id))
            return {"ok": True, "message": "Clarification question updated.", "clarification_id": clarification_id}

        if act == "MARK_NA":
            critical_keys = {"headcount", "start_date", "interview_date", "location", "work_mode", "tracks"}
            fk = str(cq_d["field_key"] or "")
            if fk in critical_keys or fk.startswith("payer:") or fk.startswith("certification:"):
                return {"ok": False, "error": f"Mandatory planning field '{fk}' cannot be marked Not Applicable; provide a verified answer with evidence instead."}
            if not (reason or evidence).strip():
                return {"ok": False, "error": "Justification is required when marking a clarification question Not Applicable."}
            with self.db.write() as conn:
                if "answer_text" in cq_cols:
                    conn.execute(
                        "UPDATE clarification_requests SET status = 'CLOSED', answer_text = ?, evidence_text = ?, answered_by = ?, updated_at = ? WHERE id = ?",
                        (f"Marked N/A: {(reason or evidence).strip()[:240]}", evidence.strip()[:300], f"{reviewer_name} ({reviewer_role})", now, clarification_id),
                    )
                else:
                    conn.execute("UPDATE clarification_requests SET status = 'CLOSED' WHERE id = ?", (clarification_id,))
            return {"ok": True, "message": f"Marked clarification #{clarification_id} Not Applicable / Closed."}

        if act == "REOPEN":
            with self.db.write() as conn:
                conn.execute("UPDATE clarification_requests SET status = 'OPEN' WHERE id = ?", (clarification_id,))
            return {"ok": True, "message": f"Reopened clarification #{clarification_id}."}

        if act == "ANSWER":
            if not (evidence or "").strip():
                return {"ok": False, "error": "Supporting evidence is required when answering a clarification question."}
            fk = str(cq_d["field_key"] or "")
            plan_update = None
            if latest_pv and answer_value is not None and str(answer_value).strip() != "":
                pvid = int(latest_pv["id"])
                if ":" in fk:
                    prefix, sk = fk.split(":", 1)
                    with self.db.read() as conn:
                        cur_tracks = rows_to_dicts(conn.execute(
                            "SELECT tt.skill, pvt.payer, pvt.certification_required FROM plan_version_tracks pvt JOIN training_tracks tt ON tt.id = pvt.training_track_id WHERE pvt.plan_version_id = ?",
                            (pvid,),
                        ).fetchall())
                    mod_tracks = [{"skill": t["skill"], "required": True, "payer": t["payer"], "certification_required": bool(t["certification_required"])} for t in cur_tracks]
                    match_t = next((t for t in mod_tracks if t["skill"].casefold() == sk.strip().casefold()), None)
                    if not match_t:
                        match_t = {"skill": sk.strip().title(), "required": True, "payer": "UNKNOWN", "certification_required": None}
                        mod_tracks.append(match_t)
                    ans_s = str(answer_value).strip()
                    if prefix == "payer":
                        match_t["payer"] = ans_s.upper()
                    elif prefix in {"certification", "certification_required"}:
                        match_t["certification_required"] = ans_s.casefold() in {"yes", "true", "1", "required"}
                    elif prefix in {"track_required", "track"}:
                        match_t["required"] = ans_s.casefold() in {"yes", "true", "1", "required"}
                    plan_update = self.apply_manual_requirement_corrections(
                        project_id=project_id,
                        plan_version_id=pvid,
                        corrections={},
                        tracks=mod_tracks,
                        reviewer_name=reviewer_name,
                        reviewer_role=reviewer_role,
                        evidence=evidence,
                        reason=reason or f"Answered clarification #{clarification_id} ({fk})",
                    )
                elif fk in {"client_name", "contact_name", "contact_email", "role_title", "location", "headcount", "work_mode", "training_mode_preference", "preferred_vendor", "start_date", "interview_date", "offer_date", "joining_date"}:
                    plan_update = self.apply_manual_requirement_corrections(
                        project_id=project_id,
                        plan_version_id=pvid,
                        corrections={fk: answer_value},
                        reviewer_name=reviewer_name,
                        reviewer_role=reviewer_role,
                        evidence=evidence,
                        reason=reason or f"Answered clarification #{clarification_id} ({fk})",
                    )
                if plan_update and not plan_update.get("ok"):
                    return plan_update
            with self.db.write() as conn:
                if "answer_text" in cq_cols:
                    conn.execute(
                        "UPDATE clarification_requests SET status = 'ANSWERED', answer_text = ?, evidence_text = ?, answered_by = ?, updated_at = ? WHERE id = ?",
                        (str(answer_value if answer_value is not None else reason)[:300], evidence.strip()[:300], f"{reviewer_name} ({reviewer_role})", now, clarification_id),
                    )
                else:
                    conn.execute("UPDATE clarification_requests SET status = 'ANSWERED' WHERE id = ?", (clarification_id,))
                conn.execute(
                    "INSERT INTO clarification_responses (clarification_request_id, response_text, received_at, recorded_by) VALUES (?, ?, ?, ?)",
                    (clarification_id, f"{answer_value} | Evidence: {evidence.strip()[:240]}", now, f"{reviewer_name} ({reviewer_role})"),
                )
            return {"ok": True, "message": f"Answered clarification #{clarification_id} and updated plan.", "plan_update": plan_update}

        return {"ok": False, "error": f"Unknown clarification action '{action}'. Expected EDIT, ANSWER, MARK_NA, or REOPEN."}

    def audit_database_integrity(self) -> Dict[str, Any]:
        """Read-only database & domain state consistency audit."""
        findings: List[Dict[str, Any]] = []
        with self.db.read() as conn:
            integ = [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall()]
            fk_errs = rows_to_dicts(conn.execute("PRAGMA foreign_key_check").fetchall())
            migrations = [r["version"] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version ASC").fetchall()]

            # 1. Check NOT_CLEARED while attempt #2 is PENDING_REVIEW without explicit resolution
            premature_nc = rows_to_dicts(conn.execute(
                """
                SELECT tts.project_id, t.trainee_code, t.full_name, tt.skill, tts.assessment_state, aa.outcome AS retest_outcome
                FROM trainee_track_states tts
                JOIN trainees t ON t.id = tts.trainee_id
                JOIN training_tracks tt ON tt.id = tts.training_track_id
                JOIN assessment_attempts aa ON aa.project_id = tts.project_id AND aa.trainee_id = tts.trainee_id AND aa.training_track_id = tts.training_track_id AND aa.attempt_number = 2
                WHERE tts.assessment_state = 'NOT_CLEARED' AND aa.outcome IN ('PENDING_REVIEW','ABSENT','EXCUSED_ABSENCE')
                  AND NOT EXISTS (
                      SELECT 1 FROM review_items ri
                      WHERE ri.project_id = tts.project_id AND ri.entity_type = 'trainee' AND ri.entity_id = CAST(tts.trainee_id AS TEXT)
                        AND ri.status = 'RESOLVED' AND (ri.resolution_json LIKE '%"MARK_NOT_CLEARED"%' OR ri.resolution_json LIKE '%"REJECT_EXPLANATION"%')
                  )
                """
            ).fetchall())
            for r in premature_nc:
                findings.append({"severity": "HIGH", "code": "PREMATURE_NOT_CLEARED", "detail": f"Project #{r['project_id']} {r['trainee_code']} ({r['skill']}): NOT_CLEARED while retest is {r['retest_outcome']}."})

            # 2. Check training_tracks.payer drift vs active plan_version_tracks.payer
            payer_drift = rows_to_dicts(conn.execute(
                """
                SELECT p.id AS project_id, p.project_code, tt.skill, tt.payer AS track_table_payer, pvt.payer AS active_plan_payer
                FROM projects p
                JOIN plan_version_tracks pvt ON pvt.plan_version_id = p.active_plan_version_id
                JOIN training_tracks tt ON tt.id = pvt.training_track_id
                WHERE tt.payer != pvt.payer
                """
            ).fetchall())
            for r in payer_drift:
                findings.append({"severity": "MEDIUM", "code": "PAYER_TABLE_DRIFT", "detail": f"{r['project_code']} {r['skill']}: training_tracks.payer={r['track_table_payer']} vs active plan={r['active_plan_payer']}."})

            # 3. Check raw field-key-only clarification questions
            raw_qs = rows_to_dicts(conn.execute(
                "SELECT id, project_id, field_key, question_text FROM clarification_requests WHERE status IN ('OPEN','SENT') AND (question_text IS NULL OR TRIM(question_text) = '' OR LOWER(TRIM(question_text)) = LOWER(TRIM(field_key)))"
            ).fetchall())
            for r in raw_qs:
                findings.append({"severity": "LOW", "code": "RAW_CLARIFICATION_KEY", "detail": f"Project #{r['project_id']} clarification #{r['id']} has empty/raw question for '{r['field_key']}'."})

            # 4. Check failed / truncated / unapplied documents still awaiting recovery or retry
            failed_docs = rows_to_dicts(conn.execute(
                "SELECT id, project_id, logical_name, extraction_status FROM source_documents WHERE extraction_status IN ('PENDING_INFERENCE','OUTPUT_TRUNCATED','FAILED','VALIDATION_FAILED','PLAN_REVISION_FAILED','NO_ACTIONABLE_EVENTS','OLLAMA_OFFLINE','MODEL_NOT_INSTALLED','MODEL_TIMEOUT','OUT_OF_MEMORY','BUDGET_EXHAUSTED')"
            ).fetchall())
            for r in failed_docs:
                findings.append({"severity": "MEDIUM", "code": "UNEXTRACTED_DOCUMENT", "detail": f"Project #{r['project_id']} doc #{r['id']} '{r['logical_name']}' status={r['extraction_status']}."})

            # 5. Table counts snapshot
            counts = {}
            for tbl in ("projects", "plan_versions", "trainees", "source_documents", "update_events", "consent_records", "financial_ledger_entries", "review_items", "agent_traces"):
                counts[tbl] = int(conn.execute(f"SELECT COUNT(*) AS c FROM {tbl}").fetchone()["c"])

        ok_sqlite = (integ == ["ok"]) and (len(fk_errs) == 0)
        return {
            "ok": ok_sqlite and not any(f["severity"] == "HIGH" for f in findings),
            "sqlite_integrity": integ,
            "foreign_key_errors": fk_errs,
            "applied_migrations": migrations,
            "table_counts": counts,
            "findings_count": len(findings),
            "findings": findings,
            "audited_at": utc_now_iso(),
        }

    # --- Sample Pack Read-Only Seeding & Day Simulation ---
    def _find_existing_sample_plan(self, project_id: int, brief_sha256: str) -> Optional[Dict[str, Any]]:
        """Return existing valid plan_version row if the project already has an active or matching seeded plan."""
        with self.db.read() as conn:
            proj = conn.execute("SELECT active_plan_version_id FROM projects WHERE id = ?", (project_id,)).fetchone()
            if proj and proj["active_plan_version_id"]:
                pv = conn.execute(
                    "SELECT id, status, version_number FROM plan_versions WHERE id = ? AND project_id = ?",
                    (proj["active_plan_version_id"], project_id),
                ).fetchone()
                if pv and str(pv["status"] or "").strip() and pv["status"] != "FAILED":
                    return dict(pv)
            pv_match = conn.execute(
                """
                SELECT pv.id, pv.status, pv.version_number
                FROM plan_versions pv
                JOIN source_documents sd ON sd.id = pv.source_document_id
                WHERE pv.project_id = ? AND sd.sha256_hash = ? AND pv.status != 'FAILED'
                ORDER BY pv.version_number DESC LIMIT 1
                """,
                (project_id, brief_sha256),
            ).fetchone()
            return dict(pv_match) if pv_match else None

    @staticmethod
    def _validate_sample_plan_contract(project_label: str, plan_res: Any) -> Tuple[str, Optional[int]]:
        """Explicitly validate plan result contract without suppressing missing/malformed status fields."""
        if not isinstance(plan_res, dict):
            raise ValueError(f"{project_label} planning returned invalid response type: {type(plan_res).__name__}")
        if not plan_res.get("ok"):
            err = str(plan_res.get("error") or f"{project_label} planning failed.")
            cat = str(plan_res.get("error_category") or "PLANNING_FAILED")
            raise RuntimeError(f"{cat}: {err}")
        raw_status = plan_res.get("status")
        if not isinstance(raw_status, str) or not raw_status.strip() or raw_status.strip().upper() == "FAILED":
            raise ValueError(
                f"{project_label} planner response violated contract: missing or invalid 'status' ({raw_status!r})."
            )
        return raw_status.strip(), (int(plan_res["plan_version_id"]) if plan_res.get("plan_version_id") is not None else None)

    def import_sample_pack(self) -> Dict[str, Any]:
        """Import the unmodified reference sample pack defined in relay.sample_manifest atomically and idempotently."""
        with self._sample_import_lock:
            if not SAMPLE_PACK_DIR.exists():
                return {
                    "ok": False,
                    "status": "FAILED",
                    "rolled_back": False,
                    "error": f"Sample pack directory not found at {SAMPLE_PACK_DIR}",
                    "error_category": "MISSING_SAMPLE_DATA",
                }

            required_keys = ("vendors", "vendor_batches", "roster_NL01", "brief_A", "brief_B")
            for mk in required_keys:
                rel_path = SAMPLE_PACK_MANIFEST[mk][1]
                if not (SAMPLE_PACK_DIR / rel_path).exists():
                    return {
                        "ok": False,
                        "status": "FAILED",
                        "rolled_back": False,
                        "error": f"Required sample pack file missing: {rel_path}",
                        "error_category": "MISSING_SAMPLE_DATA",
                    }

            v_bytes = (SAMPLE_PACK_DIR / SAMPLE_PACK_MANIFEST["vendors"][1]).read_bytes()
            vb_bytes = (SAMPLE_PACK_DIR / SAMPLE_PACK_MANIFEST["vendor_batches"][1]).read_bytes()
            roster_bytes = (SAMPLE_PACK_DIR / SAMPLE_PACK_MANIFEST["roster_NL01"][1]).read_bytes()
            ba_logical, ba_actual = SAMPLE_PACK_MANIFEST["brief_A"]
            ba_bytes = (SAMPLE_PACK_DIR / ba_actual).read_bytes()
            bb_logical, bb_actual = SAMPLE_PACK_MANIFEST["brief_B"]
            bb_bytes = (SAMPLE_PACK_DIR / bb_actual).read_bytes()

            ba_sha = hashlib.sha256(ba_bytes).hexdigest()
            bb_sha = hashlib.sha256(bb_bytes).hexdigest()

            before_uploads: set[Path] = set()
            if self.config.uploads_dir.exists():
                before_uploads = {p for p in self.config.uploads_dir.rglob("*") if p.is_file()}

            with tempfile.TemporaryDirectory(prefix="relay_sample_snap_") as snap_td:
                snapshot_path = Path(snap_td) / "pre_import.db"
                had_db = self.db.db_path.exists() and self.db.db_path.stat().st_size > 0
                if had_db:
                    self.db.snapshot_to(snapshot_path)

                try:
                    vr = self.import_vendors_csv(v_bytes, project_scope="GLOBAL")
                    vbr = self.import_vendor_batches_csv(vb_bytes, project_scope="GLOBAL")

                    meta_a = SAMPLE_PROJECTS_META["project_A"]
                    proj_a = self.create_project(**meta_a)
                    rr = self.import_roster_csv(int(proj_a["id"]), roster_bytes)

                    existing_a = self._find_existing_sample_plan(int(proj_a["id"]), ba_sha)
                    if existing_a is not None:
                        plan_a_status = str(existing_a["status"])
                        plan_a_pv_id: Optional[int] = int(existing_a["id"])
                        a_reused = True
                    else:
                        plan_a = self.ingest_brief_and_plan(
                            project_id=int(proj_a["id"]),
                            filename=ba_logical,
                            raw_bytes=ba_bytes,
                            use_llm=False,
                        )
                        plan_a_status, plan_a_pv_id = self._validate_sample_plan_contract(meta_a["project_code"], plan_a)
                        a_reused = False

                    meta_b = SAMPLE_PROJECTS_META["project_B"]
                    proj_b = self.create_project(**meta_b)
                    existing_b = self._find_existing_sample_plan(int(proj_b["id"]), bb_sha)
                    if existing_b is not None:
                        plan_b_status = str(existing_b["status"])
                        plan_b_pv_id: Optional[int] = int(existing_b["id"])
                        b_reused = True
                    else:
                        plan_b = self.ingest_brief_and_plan(
                            project_id=int(proj_b["id"]),
                            filename=bb_logical,
                            raw_bytes=bb_bytes,
                            use_llm=False,
                        )
                        plan_b_status, plan_b_pv_id = self._validate_sample_plan_contract(meta_b["project_code"], plan_b)
                        b_reused = False

                    return {
                        "ok": True,
                        "status": "COMPLETED",
                        "vendors": vr,
                        "batches": vbr,
                        "northstar": {
                            "project_id": proj_a["id"],
                            "roster": rr,
                            "plan_status": plan_a_status,
                            "plan_version_id": plan_a_pv_id,
                            "already_imported": a_reused,
                        },
                        "lumen": {
                            "project_id": proj_b["id"],
                            "plan_status": plan_b_status,
                            "plan_version_id": plan_b_pv_id,
                            "already_imported": b_reused,
                        },
                    }
                except Exception as exc:
                    rolled_back = False
                    if had_db and snapshot_path.exists():
                        try:
                            self.db.restore_from(snapshot_path)
                            rolled_back = True
                        except Exception:
                            rolled_back = False
                    if self.config.uploads_dir.exists():
                        for fpath in list(self.config.uploads_dir.rglob("*")):
                            if fpath.is_file() and fpath not in before_uploads:
                                try:
                                    fpath.unlink()
                                except OSError:
                                    pass
                    err_msg = str(exc)
                    err_cat = "INVALID_PLAN_RESPONSE" if isinstance(exc, ValueError) else "SAMPLE_IMPORT_FAILED"
                    if ":" in err_msg and err_msg.split(":", 1)[0].replace("_", "").isalnum() and err_msg.split(":", 1)[0].isupper():
                        err_cat, err_msg = [s.strip() for s in err_msg.split(":", 1)]
                    return {
                        "ok": False,
                        "status": "FAILED",
                        "rolled_back": rolled_back,
                        "error": err_msg,
                        "error_category": err_cat,
                    }

    def run_sample_day(
        self,
        project_id: int,
        day_number: int,
        *,
        progress_callback: Optional[Callable[[str, int, str], None]] = None,
    ) -> Dict[str, Any]:
        spec = next((d for d in SAMPLE_PACK_MANIFEST["days"] if d["day"] == int(day_number)), None)
        if not spec:
            return {"ok": False, "error": f"Invalid sample day {day_number} (expected 1..5)."}
        files = []
        for logical, actual in spec["files"]:
            p = SAMPLE_PACK_DIR / actual
            if not p.exists():
                return {"ok": False, "error": f"Sample attachment missing: {actual}"}
            files.append({"filename": logical, "logical_name": logical, "bytes": p.read_bytes()})
        _, jid, _ = self.create_job(f"SAMPLE_DAY_{day_number}", project_id=project_id)
        res = run_daily_batch(
            db=self.db,
            config=self.config,
            model_manager=self.model_manager,
            project_id=project_id,
            project_date=spec["date"],
            files=files,
            day_label=spec["label"],
            job_id=jid,
            progress_callback=progress_callback,
        )
        if res.get("ok"):
            self.finish_job(jid, "COMPLETED", result={"run_id": res["run_id"], "status": res["status"]})
        else:
            self.finish_job(jid, "BLOCKED", error_cat="PRECONDITION", error_msg=res.get("error"))
        return res

    # --- Query Views ---
    def get_project_overview(self, project_id: int) -> Optional[Dict[str, Any]]:
        policy = self.db.get_active_policy()
        with self.db.read() as conn:
            proj = conn.execute(
                "SELECT p.*, c.name AS client_name, c.primary_contact_name, c.primary_contact_email FROM projects p JOIN clients c ON c.id = p.client_id WHERE p.id = ?",
                (project_id,),
            ).fetchone()
            if not proj:
                return None
            pd = dict(proj)
            active_pv = None
            if pd.get("active_plan_version_id"):
                active_pv = dict(conn.execute("SELECT * FROM plan_versions WHERE id = ?", (pd["active_plan_version_id"],)).fetchone())
                active_pv["summary"] = json.loads(active_pv.pop("summary_json") or "{}")
            latest_pv_row = conn.execute("SELECT id, version_number, status, feasibility_status, content_hash, headcount, start_date, interview_date, offer_date, joining_date FROM plan_versions WHERE project_id = ? ORDER BY version_number DESC LIMIT 1", (project_id,)).fetchone()
            trainee_count = int(conn.execute("SELECT COUNT(*) AS c FROM trainees WHERE project_id = ?", (project_id,)).fetchone()["c"])
            stage_rows = conn.execute("SELECT overall_stage, COUNT(*) AS c FROM project_memberships WHERE project_id = ? GROUP BY overall_stage", (project_id,)).fetchall()
            open_alerts = int(conn.execute("SELECT COUNT(*) AS c FROM alerts WHERE project_id = ? AND status = 'OPEN'", (project_id,)).fetchone()["c"])
            open_reviews = int(conn.execute("SELECT COUNT(*) AS c FROM review_items WHERE project_id = ? AND status = 'OPEN'", (project_id,)).fetchone()["c"])
            pending_drafts = int(conn.execute("SELECT COUNT(*) AS c FROM message_drafts WHERE project_id = ? AND approval_status IN ('DRAFTED','NEEDS_REAPPROVAL')", (project_id,)).fetchone()["c"])
            pending_plans = int(conn.execute("SELECT COUNT(*) AS c FROM plan_versions WHERE project_id = ? AND status IN ('AWAITING_APPROVAL','BLOCKED','NEEDS_CLARIFICATION')", (project_id,)).fetchone()["c"])
            if pd.get("active_plan_version_id"):
                track_progress = rows_to_dicts(conn.execute(
                    """
                    SELECT tt.id, tt.skill, pvt.payer AS payer, pvt.certification_required AS certification_required,
                           COUNT(tts.id) AS enrolled_count,
                           SUM(CASE WHEN tts.assessment_state IN ('PASSED','RETEST_PASSED') THEN 1 ELSE 0 END) AS passed_count,
                           SUM(CASE WHEN tts.assessment_state IN ('FAILED_AWAITING_RETEST','RETEST_ABSENT_REVIEW') THEN 1 ELSE 0 END) AS retest_count,
                           SUM(CASE WHEN tts.certification_state = 'PASSED' THEN 1 ELSE 0 END) AS certified_count,
                           SUM(CASE WHEN tts.eligibility_status = 'INELIGIBLE' THEN 1 ELSE 0 END) AS ineligible_count,
                           (SELECT COUNT(*) FROM training_sessions ts WHERE ts.training_track_id = tt.id) AS sessions_held
                    FROM plan_version_tracks pvt
                    JOIN training_tracks tt ON tt.id = pvt.training_track_id
                    LEFT JOIN trainee_track_states tts ON tts.training_track_id = tt.id AND tts.project_id = ?
                    WHERE pvt.plan_version_id = ?
                    GROUP BY tt.id
                    ORDER BY tt.id ASC
                    """,
                    (project_id, pd["active_plan_version_id"]),
                ).fetchall())
                proposed_tracks = rows_to_dicts(conn.execute(
                    """
                    SELECT tt.id, tt.skill, pvt.payer, pvt.certification_required, pv.version_number, pv.status AS plan_status
                    FROM plan_versions pv
                    JOIN plan_version_tracks pvt ON pvt.plan_version_id = pv.id
                    JOIN training_tracks tt ON tt.id = pvt.training_track_id
                    WHERE pv.project_id = ? AND pv.status IN ('DRAFT','AWAITING_APPROVAL','BLOCKED','NEEDS_CLARIFICATION')
                      AND pv.id = (
                          SELECT id FROM plan_versions
                          WHERE project_id = ? AND status IN ('DRAFT','AWAITING_APPROVAL','BLOCKED','NEEDS_CLARIFICATION')
                          ORDER BY version_number DESC LIMIT 1
                      )
                      AND pvt.status = 'ADDED'
                    ORDER BY tt.id ASC
                    """,
                    (project_id, project_id),
                ).fetchall())
            else:
                latest_id = int(latest_pv_row["id"]) if latest_pv_row else None
                if latest_id:
                    track_progress = rows_to_dicts(conn.execute(
                        """
                        SELECT tt.id, tt.skill, pvt.payer AS payer, pvt.certification_required AS certification_required,
                               0 AS enrolled_count, 0 AS passed_count, 0 AS retest_count, 0 AS certified_count, 0 AS ineligible_count, 0 AS sessions_held
                        FROM plan_version_tracks pvt
                        JOIN training_tracks tt ON tt.id = pvt.training_track_id
                        WHERE pvt.plan_version_id = ?
                        ORDER BY tt.id ASC
                        """,
                        (latest_id,),
                    ).fetchall())
                else:
                    track_progress = []
                proposed_tracks = []
            runs = rows_to_dicts(conn.execute("SELECT id, project_date, status, documents_processed, documents_duplicate, documents_quarantined, events_created, reviews_opened, alerts_opened, drafts_created, started_at, completed_at, summary_json FROM run_logs WHERE project_id = ? ORDER BY started_at DESC LIMIT 20", (project_id,)).fetchall())
            for r in runs:
                r["summary"] = json.loads(r.pop("summary_json") or "{}")
            sample_days_done = sorted({r["project_date"] for r in runs if r["status"] in {"COMPLETED", "PARTIAL_SUCCESS"}})

        fin = get_financial_summary(self.db, project_id, int(policy.get("abc_approval_threshold_paise", 6000000)))
        return {
            "project": pd,
            "active_plan": active_pv,
            "latest_plan": dict(latest_pv_row) if latest_pv_row else None,
            "trainee_count": trainee_count,
            "stage_counts": {r["overall_stage"]: int(r["c"]) for r in stage_rows},
            "track_progress": track_progress,
            "proposed_tracks": proposed_tracks,
            "open_alerts": open_alerts,
            "open_reviews": open_reviews,
            "pending_drafts": pending_drafts,
            "pending_approvals": pending_drafts + pending_plans + open_reviews,
            "financial": {
                "total_incurred_paise": fin["total_incurred_paise"],
                "total_incurred_display": fin["total_incurred_display"],
                "total_committed_paise": fin["total_committed_paise"],
                "total_committed_display": fin["total_committed_display"],
                "total_forecast_paise": fin["total_forecast_paise"],
                "total_forecast_display": fin["total_forecast_display"],
                "total_proposed_paise": fin["total_proposed_paise"],
                "total_proposed_display": fin["total_proposed_display"],
                "abc_exceeds_threshold": fin["abc_exceeds_threshold"],
                "reconciled": fin["reconciled"],
                "arithmetic_reconciled": fin["arithmetic_reconciled"],
                "budget_aligned": fin["budget_aligned"],
                "incurred_exceeds_forecast": fin["incurred_exceeds_forecast"],
                "budget_discrepancy_notes": fin["budget_discrepancy_notes"],
                "by_payer": fin["by_payer"],
            },
            "recent_runs": runs,
            "completed_dates": sample_days_done,
        }

    def list_trainees_paginated(
        self,
        project_id: int,
        *,
        search: str = "",
        stage: str = "",
        limit: int = 25,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """Indexed, paginated trainee tracker avoiding N+1 queries (scales to 10,000+ trainees)."""
        where = ["t.project_id = ?"]
        params: List[Any] = [project_id]
        if stage and stage != "ALL":
            where.append("pm.overall_stage = ?")
            params.append(stage.upper())
        if search.strip():
            like = f"%{search.strip().casefold()}%"
            where.append("(LOWER(t.trainee_code) LIKE ? OR LOWER(t.full_name) LIKE ? OR LOWER(COALESCE(t.email,'')) LIKE ?)")
            params.extend([like, like, like])
        where_sql = " AND ".join(where)

        with self.db.read() as conn:
            total = int(conn.execute(
                f"SELECT COUNT(*) AS c FROM trainees t JOIN project_memberships pm ON pm.trainee_id = t.id AND pm.project_id = t.project_id WHERE {where_sql}",
                params,
            ).fetchone()["c"])
            t_rows = rows_to_dicts(conn.execute(
                f"""
                SELECT t.id, t.trainee_code, t.full_name, t.phone, t.email, t.city, t.sourced_from,
                       pm.overall_stage, pm.stage_updated_at, pm.dropout_reason, pm.dropout_confirmed_by
                FROM trainees t
                JOIN project_memberships pm ON pm.trainee_id = t.id AND pm.project_id = t.project_id
                WHERE {where_sql}
                ORDER BY t.trainee_code ASC, t.id ASC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall())
            if not t_rows:
                return {"total": total, "items": [], "limit": limit, "offset": offset}

            tids = [int(r["id"]) for r in t_rows]
            ph = ",".join("?" for _ in tids)
            tts_rows = rows_to_dicts(conn.execute(
                f"""
                SELECT tts.*, tt.skill, tt.payer, tt.certification_required
                FROM trainee_track_states tts JOIN training_tracks tt ON tt.id = tts.training_track_id
                WHERE tts.project_id = ? AND tts.trainee_id IN ({ph})
                ORDER BY tt.id ASC
                """,
                [project_id, *tids],
            ).fetchall())
            attm_rows = rows_to_dicts(conn.execute(
                f"""
                SELECT aa.*, tt.skill
                FROM assessment_attempts aa JOIN training_tracks tt ON tt.id = aa.training_track_id
                WHERE aa.project_id = ? AND aa.trainee_id IN ({ph})
                ORDER BY aa.training_track_id ASC, aa.attempt_number ASC
                """,
                [project_id, *tids],
            ).fetchall())
            alert_rows = rows_to_dicts(conn.execute(
                f"SELECT id, trainee_id, rule_id, severity, title FROM alerts WHERE project_id = ? AND status = 'OPEN' AND trainee_id IN ({ph})",
                [project_id, *tids],
            ).fetchall())
            consent_rows = rows_to_dicts(conn.execute(
                f"SELECT cr.trainee_id, tt.skill, cr.status, cr.quote FROM consent_records cr JOIN training_tracks tt ON tt.id = cr.training_track_id WHERE cr.project_id = ? AND cr.trainee_id IN ({ph}) ORDER BY cr.id ASC",
                [project_id, *tids],
            ).fetchall())

        tts_map: Dict[int, List[Dict[str, Any]]] = {}
        for x in tts_rows:
            tts_map.setdefault(int(x["trainee_id"]), []).append(x)
        attm_map: Dict[int, List[Dict[str, Any]]] = {}
        for x in attm_rows:
            attm_map.setdefault(int(x["trainee_id"]), []).append(x)
        alert_map: Dict[int, List[Dict[str, Any]]] = {}
        for x in alert_rows:
            alert_map.setdefault(int(x["trainee_id"]), []).append(x)
        cons_map: Dict[int, Dict[str, Any]] = {}
        for x in consent_rows:
            cons_map.setdefault(int(x["trainee_id"]), {})[x["skill"]] = {"status": x["status"], "quote": x["quote"]}

        for r in t_rows:
            tid = int(r["id"])
            r["tracks"] = tts_map.get(tid, [])
            r["assessments"] = attm_map.get(tid, [])
            r["open_alerts"] = alert_map.get(tid, [])
            r["consents"] = cons_map.get(tid, {})
        return {"total": total, "items": t_rows, "limit": limit, "offset": offset}

    def get_trainee_detail(self, project_id: int, trainee_id: int) -> Optional[Dict[str, Any]]:
        with self.db.read() as conn:
            row = conn.execute(
                """
                SELECT t.*, pm.overall_stage, pm.stage_updated_at, pm.dropout_reason, pm.dropout_confirmed_by, pm.dropout_confirmed_at,
                       p.active_plan_version_id, p.simulated_date
                FROM trainees t
                JOIN project_memberships pm ON pm.trainee_id = t.id AND pm.project_id = t.project_id
                JOIN projects p ON p.id = t.project_id
                WHERE t.project_id = ? AND t.id = ?
                """,
                (project_id, trainee_id),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            active_pvid = d.get("active_plan_version_id")
            tracks_list = rows_to_dicts(conn.execute(
                """
                SELECT tts.*, tt.skill,
                       COALESCE(pvt.payer, tt.payer) AS payer,
                       COALESCE(pvt.certification_required, tt.certification_required) AS certification_required,
                       vb.batch_code, v.vendor_name,
                       COALESCE(tts.assigned_fee_paise, vs.fee_per_trainee_paise, 0) AS exact_fee_paise
                FROM trainee_track_states tts
                JOIN training_tracks tt ON tt.id = tts.training_track_id
                LEFT JOIN plan_version_tracks pvt ON pvt.plan_version_id = ? AND pvt.training_track_id = tt.id
                LEFT JOIN vendor_batches vb ON vb.id = tts.vendor_batch_id
                LEFT JOIN vendors v ON v.id = vb.vendor_id
                LEFT JOIN vendor_skills vs ON vs.vendor_id = vb.vendor_id AND LOWER(vs.skill) = LOWER(tt.skill)
                WHERE tts.project_id = ? AND tts.trainee_id = ?
                ORDER BY tt.id ASC
                """,
                (active_pvid or -1, project_id, trainee_id),
            ).fetchall())
            from relay.ledger import compute_enrolment_state_hash
            for trk in tracks_list:
                trk["enrolment_state_hash"] = compute_enrolment_state_hash(
                    project_id=project_id,
                    trainee_id=trainee_id,
                    training_track_id=int(trk["training_track_id"]),
                    vendor_batch_id=trk.get("vendor_batch_id"),
                    exact_fee_paise=int(trk.get("exact_fee_paise") or 0),
                    payer=str(trk.get("payer") or ""),
                    enrolment_status=str(trk.get("enrolment_status") or "PENDING"),
                )
            d["tracks"] = tracks_list or []
            attendance = rows_to_dicts(conn.execute(
                "SELECT ar.*, tt.skill, sd.logical_name AS source_filename FROM attendance_records ar JOIN training_tracks tt ON tt.id = ar.training_track_id LEFT JOIN source_documents sd ON sd.id = ar.source_document_id WHERE ar.project_id = ? AND ar.trainee_id = ? ORDER BY ar.session_date ASC, tt.skill ASC",
                (project_id, trainee_id),
            ).fetchall())
            assessments = rows_to_dicts(conn.execute(
                "SELECT aa.*, tt.skill, sd.logical_name AS source_filename FROM assessment_attempts aa JOIN training_tracks tt ON tt.id = aa.training_track_id LEFT JOIN source_documents sd ON sd.id = aa.source_document_id WHERE aa.project_id = ? AND aa.trainee_id = ? ORDER BY aa.exam_date ASC, aa.attempt_number ASC",
                (project_id, trainee_id),
            ).fetchall())
            contacts = rows_to_dicts(conn.execute(
                "SELECT ce.*, sd.logical_name AS source_filename FROM contact_events ce LEFT JOIN source_documents sd ON sd.id = ce.source_document_id WHERE ce.project_id = ? AND ce.trainee_id = ? ORDER BY ce.effective_at ASC",
                (project_id, trainee_id),
            ).fetchall())
            stage_history = rows_to_dicts(conn.execute(
                "SELECT * FROM trainee_stage_history WHERE project_id = ? AND trainee_id = ? ORDER BY id ASC",
                (project_id, trainee_id),
            ).fetchall())
            for sh in stage_history:
                if not sh.get("created_at"):
                    sh["created_at"] = sh.get("recorded_at") or sh.get("effective_at") or ""
            consents = rows_to_dicts(conn.execute(
                "SELECT cr.*, tt.skill, sd.logical_name AS source_filename FROM consent_records cr JOIN training_tracks tt ON tt.id = cr.training_track_id LEFT JOIN source_documents sd ON sd.id = cr.source_document_id WHERE cr.project_id = ? AND cr.trainee_id = ? ORDER BY cr.id ASC",
                (project_id, trainee_id),
            ).fetchall())
            aliases = rows_to_dicts(conn.execute(
                "SELECT * FROM trainee_aliases WHERE project_id = ? AND trainee_id = ?",
                (project_id, trainee_id),
            ).fetchall())
            open_alerts = rows_to_dicts(conn.execute(
                "SELECT id, rule_id, severity, title, facts_json, suggested_action, created_at FROM alerts WHERE project_id = ? AND trainee_id = ? AND status = 'OPEN' ORDER BY id DESC",
                (project_id, trainee_id),
            ).fetchall())
            for al in open_alerts:
                facts = json.loads(al.pop("facts_json", None) or "{}")
                al["facts"] = facts
                al["description"] = str(facts.get("reason") or facts.get("summary") or al.get("title") or "")
            open_reviews = rows_to_dicts(conn.execute(
                "SELECT id, category, severity, title, description, evidence_quote, created_at FROM review_items WHERE project_id = ? AND entity_type = 'trainee' AND entity_id = ? AND status = 'OPEN' ORDER BY id DESC",
                (project_id, str(trainee_id)),
            ).fetchall())
            ledger_rows = rows_to_dicts(conn.execute(
                "SELECT fle.id, tt.skill, fle.payer, fle.amount_paise, fle.charge_type, fle.charge_status, fle.effective_at, fle.notes FROM financial_ledger_entries fle JOIN training_tracks tt ON tt.id = fle.training_track_id WHERE fle.project_id = ? AND fle.trainee_id = ? AND fle.charge_status != 'REVERSED' ORDER BY fle.id ASC",
                (project_id, trainee_id),
            ).fetchall())

            # Build unified chronological activity timeline
            timeline: List[Dict[str, Any]] = []
            for a in attendance:
                if a.get("record_state") == "SUPERSEDED":
                    continue
                timeline.append({
                    "date": str(a.get("session_date") or a.get("effective_at") or ""),
                    "type": "ATTENDANCE",
                    "skill": a.get("skill"),
                    "status": a.get("status"),
                    "title": f"{a.get('skill')} attendance: {a.get('status')}",
                    "detail": f"Raw: {a.get('raw_status') or a.get('status')} ({a.get('record_state')})",
                    "source": a.get("source_filename"),
                })
            for at in assessments:
                sc = f"{at['score']}/100" if at.get("score") is not None else str(at.get("raw_score") or "N/A")
                timeline.append({
                    "date": str(at.get("exam_date") or ""),
                    "type": "ASSESSMENT",
                    "skill": at.get("skill"),
                    "status": at.get("outcome"),
                    "title": f"{at.get('skill')} Attempt #{at.get('attempt_number')} ({at.get('attempt_type')}): {at.get('outcome')}",
                    "detail": f"Score: {sc}",
                    "source": at.get("source_filename"),
                })
            for c in contacts:
                timeline.append({
                    "date": str(c.get("effective_at") or ""),
                    "type": "CONTACT",
                    "skill": None,
                    "status": c.get("delivery_status") or c.get("direction"),
                    "title": f"{c.get('direction')} via {c.get('channel')} ({c.get('delivery_status')})",
                    "detail": str(c.get("summary") or ""),
                    "source": c.get("source_filename"),
                })
            for cn in consents:
                timeline.append({
                    "date": str(cn.get("effective_at") or "")[:10],
                    "type": "CONSENT",
                    "skill": cn.get("skill"),
                    "status": cn.get("status"),
                    "title": f"{cn.get('skill')} written consent: {cn.get('status')}",
                    "detail": str(cn.get("quote") or ""),
                    "source": cn.get("source_filename"),
                })
            for sh in stage_history:
                timeline.append({
                    "date": str(sh.get("effective_at") or sh.get("recorded_at") or "")[:10],
                    "type": "STAGE",
                    "skill": None,
                    "status": sh.get("to_stage"),
                    "title": f"Stage: {sh.get('from_stage')} → {sh.get('to_stage')}",
                    "detail": str(sh.get("reason") or "") + (f" (by {sh['approved_by']})" if sh.get("approved_by") else ""),
                    "source": "state_machine",
                })
            timeline.sort(key=lambda x: str(x.get("date") or ""), reverse=True)

            total_held = sum(int(t.get("sessions_held") or 0) for t in tracks_list)
            total_present = sum(int(t.get("sessions_present") or 0) for t in tracks_list)
            total_absent = sum(int(t.get("sessions_absent") or 0) for t in tracks_list)
            total_missing = sum(int(t.get("sessions_missing") or 0) for t in tracks_list)
            total_conflicted = sum(int(t.get("sessions_conflicted") or 0) for t in tracks_list)
            graded_scores = [float(a["score"]) for a in assessments if a.get("score") is not None]
            overall_att_pct = round((total_present / total_held) * 100.0, 1) if total_held > 0 else 0.0
            incurred_paise = sum(int(l["amount_paise"]) for l in ledger_rows if l["charge_status"] in {"INCURRED", "ADJUSTED"})
            committed_paise = sum(int(l["amount_paise"]) for l in ledger_rows if l["charge_status"] == "COMMITTED")
            completed_tracks = sum(1 for t in tracks_list if t.get("track_state") in {"COMPLETED", "CERTIFIED"})

            d["attendance"] = attendance or []
            d["assessments"] = assessments or []
            d["contacts"] = contacts or []
            d["stage_history"] = stage_history or []
            d["consents"] = consents or []
            d["aliases"] = aliases or []
            d["open_alerts"] = open_alerts or []
            d["open_reviews"] = open_reviews or []
            d["ledger"] = ledger_rows or []
            d["timeline"] = timeline
            d["summary"] = {
                "overall_attendance_pct": overall_att_pct,
                "sessions_held": total_held,
                "sessions_present": total_present,
                "sessions_absent": total_absent,
                "sessions_missing": total_missing,
                "sessions_conflicted": total_conflicted,
                "tracks_total": len(tracks_list),
                "tracks_completed": completed_tracks,
                "assessments_total": len(assessments),
                "average_score": round(sum(graded_scores) / len(graded_scores), 1) if graded_scores else None,
                "latest_score": graded_scores[-1] if graded_scores else None,
                "outbound_nudges": sum(1 for c in contacts if str(c.get("direction") or "").upper() == "OUTBOUND"),
                "inbound_replies": sum(1 for c in contacts if str(c.get("direction") or "").upper() == "INBOUND"),
                "open_alerts_count": len(open_alerts),
                "open_reviews_count": len(open_reviews),
                "incurred_paise": incurred_paise,
                "committed_paise": committed_paise,
            }
            return d

    def get_final_report(self, project_id: int) -> Optional[Dict[str, Any]]:
        ov = self.get_project_overview(project_id)
        if not ov:
            return None
        with self.db.read() as conn:
            stuck = rows_to_dicts(conn.execute(
                """
                SELECT a.severity, a.rule_id, a.title, a.suggested_action, t.trainee_code, t.full_name
                FROM alerts a LEFT JOIN trainees t ON t.id = a.trainee_id
                WHERE a.project_id = ? AND a.status = 'OPEN' AND a.severity IN ('CRITICAL','HIGH','MEDIUM')
                ORDER BY CASE a.severity WHEN 'CRITICAL' THEN 1 WHEN 'HIGH' THEN 2 ELSE 3 END, t.trainee_code
                """,
                (project_id,),
            ).fetchall())
            open_reviews = rows_to_dicts(conn.execute(
                "SELECT id, category, severity, title, description FROM review_items WHERE project_id = ? AND status = 'OPEN' ORDER BY id ASC",
                (project_id,),
            ).fetchall())
            future_certs = rows_to_dicts(conn.execute(
                """
                SELECT tt.skill, cr.exam_date, COUNT(*) AS eligible_or_scheduled
                FROM certification_records cr JOIN training_tracks tt ON tt.id = cr.training_track_id
                WHERE cr.project_id = ? AND cr.status IN ('ELIGIBLE','SCHEDULED')
                GROUP BY tt.skill, cr.exam_date
                """,
                (project_id,),
            ).fetchall())
        ap = ov.get("active_plan") or {}
        future_milestones = []
        for fc in future_certs:
            future_milestones.append({"type": "CERTIFICATION_EXAM", "skill": fc["skill"], "date": fc["exam_date"], "count": fc["eligible_or_scheduled"], "status": "UPCOMING_NOT_SAT"})
        if ap.get("interview_date"):
            future_milestones.append({"type": "INTERVIEW", "date": ap["interview_date"], "status": "FUTURE_UNCOMPLETED"})
        if ap.get("offer_date"):
            future_milestones.append({"type": "OFFERS", "date": ap["offer_date"], "status": "FUTURE_UNCOMPLETED"})
        if ap.get("joining_date"):
            future_milestones.append({"type": "JOINING", "date": ap["joining_date"], "status": "FUTURE_UNCOMPLETED"})

        return {
            "generated_at": utc_now_iso(),
            "as_of_project_date": ov["project"]["simulated_date"],
            "project_code": ov["project"]["project_code"],
            "project_title": ov["project"]["title"],
            "client_name": ov["project"]["client_name"],
            "active_plan_version": ap.get("version_number"),
            "trainee_count": ov["trainee_count"],
            "stage_counts": ov["stage_counts"],
            "track_progress": ov["track_progress"],
            "stuck_and_at_risk": stuck,
            "unresolved_reviews": open_reviews,
            "future_milestones": future_milestones,
            "cost_by_payer": ov["financial"]["by_payer"],
            "total_incurred_display": ov["financial"]["total_incurred_display"],
            "ledger_reconciled": ov["financial"]["reconciled"],
        }

    def export_project_diagnostics(self, project_id: int) -> Optional[Dict[str, Any]]:
        """Export bounded diagnostic snapshot of plan versions, clarifications, revisions, drafts, and sanitized traces."""
        with self.db.read() as conn:
            proj = conn.execute(
                """
                SELECT p.id, p.project_code, p.title, p.location, p.work_mode, p.training_mode_preference,
                       p.status, p.active_plan_version_id, p.simulated_date, p.timezone,
                       c.name AS client_name
                FROM projects p JOIN clients c ON c.id = p.client_id
                WHERE p.id = ?
                """,
                (project_id,),
            ).fetchone()
            if not proj:
                return None
            proj_d = dict(proj)

            cr_diag_cols = {r[1] for r in conn.execute("PRAGMA table_info(client_requirements)").fetchall()}
            opt_cr = ", temporal_metadata_json, reconciliation_action" if {"temporal_metadata_json", "reconciliation_action"}.issubset(cr_diag_cols) else ""
            req_rows = rows_to_dicts(conn.execute(
                f"""
                SELECT id, plan_version_id, field_key, value_json, extraction_status,
                       source_document_id, source_location, supporting_quote, confidence_estimate,
                       validation_status, review_required, corrected_by, correction_reason{opt_cr}
                FROM client_requirements
                WHERE project_id = ?
                ORDER BY plan_version_id ASC, id ASC
                """,
                (project_id,),
            ).fetchall())
            for r in req_rows:
                raw_tm = r.pop("temporal_metadata_json", None)
                r["temporal_metadata"] = json.loads(raw_tm) if raw_tm else None

            clar_rows = rows_to_dicts(conn.execute(
                "SELECT * FROM clarification_requests WHERE project_id = ? ORDER BY round_number DESC, id ASC",
                (project_id,),
            ).fetchall())

            draft_rows = rows_to_dicts(conn.execute(
                """
                SELECT id, purpose, recipient_role, approval_status, dispatch_status, inference_mode, subject, created_at
                FROM message_drafts
                WHERE project_id = ?
                ORDER BY id DESC LIMIT 20
                """,
                (project_id,),
            ).fetchall())

            trace_cols = {r[1] for r in conn.execute("PRAGMA table_info(agent_traces)").fetchall()}
            opt_trace_cols = [c for c in ("thinking_enabled", "context_length", "max_output_tokens", "params_json") if c in trace_cols]
            extra_sel = (", " + ", ".join(opt_trace_cols)) if opt_trace_cols else ""
            trace_rows = rows_to_dicts(conn.execute(
                f"""
                SELECT id, run_id, job_id, processing_stage, agent_name, agent_version,
                       model_id, prompt_version, schema_version, input_reference, input_summary,
                       validation_results_json, confidence_indicators_json, retry_count,
                       processing_status, human_review_required, cache_hit, is_live_llm,
                       execution_duration_ms, error_category, error_message, timestamp{extra_sel}
                FROM agent_traces
                WHERE project_id = ?
                ORDER BY id DESC LIMIT 50
                """,
                (project_id,),
            ).fetchall())

        cmp_data = compare_plan_versions(self.db, project_id)
        reqs_by_pv: Dict[int, List[Dict[str, Any]]] = {}
        for r in req_rows:
            pv_k = int(r["plan_version_id"]) if r.get("plan_version_id") is not None else 0
            r["value"] = json.loads(r.pop("value_json") or "null")
            reqs_by_pv.setdefault(pv_k, []).append(r)

        plan_versions_out: List[Dict[str, Any]] = []
        for pv in cmp_data.get("versions") or []:
            sum_obj = pv.get("summary") or {}
            po_tracks = {
                str(pt.get("skill") or "").casefold(): pt
                for pt in ((sum_obj.get("planner_output") or {}).get("tracks") or [])
                if isinstance(pt, dict) and pt.get("skill")
            }
            tracks_diag: List[Dict[str, Any]] = []
            for tr in pv.get("tracks") or []:
                pt = po_tracks.get(str(tr.get("skill") or "").casefold()) or {}
                tracks_diag.append({
                    "skill": tr.get("skill"),
                    "required": pt.get("required", True),
                    "requirement_scope": tr.get("requirement_scope"),
                    "payer": tr.get("payer"),
                    "payer_status": pt.get("payer_status"),
                    "certification_required": tr.get("certification_required"),
                    "certification_status": tr.get("certification_status"),
                    "certification_scope": tr.get("certification_scope"),
                    "supporting_quote": pt.get("supporting_quote", ""),
                    "evidence_by_attribute": pt.get("evidence_by_attribute", {}),
                    "evidence_records": pt.get("evidence_records", []),
                    "vendor_name": tr.get("vendor_name"),
                    "batch_code": tr.get("batch_code"),
                    "seats_allocated": tr.get("seats_allocated", 0),
                })
            # Also include any excluded tracks recorded in planner_output
            present_sk = {str(t.get("skill") or "").casefold() for t in tracks_diag}
            for sk_l, pt in po_tracks.items():
                if sk_l not in present_sk:
                    tracks_diag.append({
                        "skill": pt.get("skill"),
                        "required": pt.get("required"),
                        "requirement_scope": pt.get("requirement_scope", "EXCLUDED"),
                        "payer": pt.get("payer", "UNKNOWN"),
                        "payer_status": pt.get("payer_status", "KNOWN"),
                        "certification_required": pt.get("certification_required"),
                        "certification_status": pt.get("certification_status", "KNOWN"),
                        "certification_scope": pt.get("certification_scope", "NONE"),
                        "supporting_quote": pt.get("supporting_quote", ""),
                        "evidence_by_attribute": pt.get("evidence_by_attribute", {}),
                        "evidence_records": pt.get("evidence_records", []),
                        "vendor_name": None,
                        "batch_code": None,
                        "seats_allocated": 0,
                    })
            plan_versions_out.append({
                "id": pv.get("id"),
                "version_number": pv.get("version_number"),
                "status": pv.get("status"),
                "inference_mode": sum_obj.get("inference_mode"),
                "model_id": sum_obj.get("model_id"),
                "is_live_llm": sum_obj.get("is_live_llm"),
                "headcount": pv.get("headcount"),
                "headcount_status": pv.get("headcount_status"),
                "headcount_qualification": pv.get("headcount_qualification"),
                "start_date": pv.get("start_date"),
                "interview_date": pv.get("interview_date"),
                "offer_date": pv.get("offer_date"),
                "joining_date": pv.get("joining_date"),
                "feasibility_status": pv.get("feasibility_status"),
                "readiness": pv.get("readiness") or {},
                "change_reason": pv.get("change_reason"),
                "source_document_id": pv.get("source_document_id"),
                "created_at": pv.get("created_at"),
                "missing_fields": sum_obj.get("missing_fields", []),
                "contradictions": sum_obj.get("contradictions", []),
                "diagnostics": sum_obj.get("diagnostics", {}),
                "forecast": sum_obj.get("forecast", {}),
                "tracks": tracks_diag,
                "allocations": pv.get("allocations") or [],
                "rules": pv.get("rules") or [],
                "requirements": reqs_by_pv.get(int(pv.get("id") or 0), []),
            })

        clar_items: List[Dict[str, Any]] = []
        open_count = 0
        answered_count = 0
        closed_na_count = 0
        for cl in clar_rows:
            st = str(cl.get("status") or "OPEN").upper()
            ans_t = str(cl.get("answer_text") or "")
            is_na = st == "CLOSED" and ans_t.upper().startswith("NOT_APPLICABLE")
            if st in {"OPEN", "SENT"}:
                open_count += 1
            elif st == "ANSWERED":
                answered_count += 1
            elif is_na:
                closed_na_count += 1
            clar_items.append({
                "id": cl.get("id"),
                "round_number": cl.get("round_number"),
                "field_key": cl.get("field_key"),
                "question_text": cl.get("question_text"),
                "priority": cl.get("priority"),
                "status": st,
                "is_not_applicable": is_na,
                "reason": cl.get("reason", ""),
                "track_skill": cl.get("track_skill", ""),
                "answer_text": ans_t,
                "evidence_text": cl.get("evidence_text", ""),
                "answered_by": cl.get("answered_by", ""),
                "created_at": cl.get("created_at"),
                "updated_at": cl.get("updated_at"),
            })

        traces_out: List[Dict[str, Any]] = []
        for tr in trace_rows:
            conf_ind = json.loads(tr.get("confidence_indicators_json") or "{}")
            traces_out.append({
                "id": tr.get("id"),
                "run_id": tr.get("run_id"),
                "job_id": tr.get("job_id"),
                "processing_stage": tr.get("processing_stage"),
                "agent_name": tr.get("agent_name"),
                "agent_version": tr.get("agent_version"),
                "model_id": tr.get("model_id"),
                "prompt_version": tr.get("prompt_version"),
                "schema_version": tr.get("schema_version"),
                "input_reference": tr.get("input_reference"),
                "input_summary": tr.get("input_summary"),
                "inference_mode": tr.get("processing_status"),
                "processing_status": tr.get("processing_status"),
                "execution_duration_ms": tr.get("execution_duration_ms", 0),
                "retry_count": tr.get("retry_count", 0),
                "cache_hit": bool(tr.get("cache_hit")),
                "is_live_llm": bool(tr.get("is_live_llm")),
                "human_review_required": bool(tr.get("human_review_required")),
                "thinking_enabled": bool(tr.get("thinking_enabled", 0)),
                "context_length": tr.get("context_length"),
                "max_output_tokens": tr.get("max_output_tokens"),
                "params_used": json.loads(tr.get("params_json") or "{}") if tr.get("params_json") else {},
                "validation_results": json.loads(tr.get("validation_results_json") or "[]"),
                "confidence_indicators": conf_ind,
                "token_telemetry": conf_ind.get("token_telemetry", {}),
                "error_category": tr.get("error_category"),
                "error_message": tr.get("error_message"),
                "timestamp": tr.get("timestamp"),
            })

        revisions_out = self.list_requirement_revisions(project_id)[:100]
        return {
            "exported_at": utc_now_iso(),
            "project": proj_d,
            "plan_versions": plan_versions_out,
            "clarifications": {
                "open_count": open_count,
                "answered_count": answered_count,
                "closed_na_count": closed_na_count,
                "total_count": len(clar_items),
                "items": clar_items,
            },
            "requirement_revisions": revisions_out,
            "drafts": draft_rows,
            "traces": traces_out,
        }

