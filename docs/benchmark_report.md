# Relay — Measured Evaluation & Benchmark Report

> **Honesty Rule**: Every number in this document was **measured directly** from executable runs in this environment (`python3 relay/run_tests.py` and `python3 relay/evaluation/run_eval.py --scale`, saved to `/relay/evaluation/latest_eval.json`). Live local Ollama LLM and GLM-OCR inference were **not executed** because Ollama is not installed in the sandbox container, and are explicitly marked `NOT_EXECUTED_OLLAMA_OFFLINE` (`EV-16` probe: `SKIPPED_OLLAMA_OFFLINE`). Windows `resource`-free evaluation import was tested via mocked module blocking on Linux, not on native Windows.

---

## 1. Execution Environment

| Property | Measured Value |
|---|---|
| Operating System | Linux container (sandbox verification environment) |
| CPU / RAM | 2 vCPU cores, 4.0 GiB system RAM |
| Python / SQLite | Python 3.11.2 / SQLite 3.40.1 (WAL mode, `foreign_keys=ON`) |
| Node.js / npm | Node v22.23.5 / npm (`package-lock.json`, `bun.lock` removed) |
| Ollama Service (`127.0.0.1:11434`) | **Offline / not installed in sandbox** |
| Memory Measurement Method | `proc_status+posix_rusage` (`psutil` / Win32 `psapi` supported on Windows) |
| Report Timestamp | `2026-12-08T18:56:02Z` |

---

## 2. Automated Test Suite (`python3 relay/run_tests.py`)

| Metric | Measured Result |
|---|---|
| Total Tests Run | **93** (baseline, audit regression, final integration, comprehensive optimization, defect fixes, and `test_opt1`–`test_opt10` optimization recovery) |
| Passed | **93** |
| Failed | **0** |
| Errors | **0** |
| Skipped | **0** |
| Total Elapsed Time | **17,896 ms** |

### Coverage Highlights
- **Rules & State Machines (7 tests)**: Exact INR paise `Decimal` arithmetic, basis-point attendance boundary (`80.00%` vs `79.99%`), assessment score boundaries (`0`, `59`, `60`, `100`, `AB`) & retest eligibility, working-day calculation skipping weekends, overall stage jump blocking, certification/trainee-paid gates, timetable overlap detection.
- **Generic Identity Resolver (4 tests)**: Exact ID vs email conflict guard, generic fuzzy spelling & initial resolution without hardcoded aliases, ambiguous close-pair escalation, approved alias tier override.
- **Vendor Optimizer & Property Invariants (2 tests)**: Multi-batch split allocation with rejection reasons, rename-invariance under arbitrary vendor renaming.
- **Security, PDF/OCR & Mocked Ollama (6 tests)**: Upload magic-byte & DOCX/ZIP path-traversal guard, prompt-injection scanner, synthetic native PDF text extraction & CER/WER metrics, WhatsApp 4-way consent classification, mocked Ollama malformed-JSON retry / quote verification / non-loopback host rejection, draft edit SHA-256 invalidation (`NEEDS_REAPPROVAL`) & unapproved/duplicate send blocking.
- **Scenario B Full 5-Day E2E & Idempotency (1 test)**: Brief B clarification block, Brief A v1 `ACCOUNT_LEAD` approval (with `COORDINATOR` explicitly rejected) & ₹1,20,000 ledger, Days 1–5 replay, `DQ-06` exact 5 SkillCraft sessions, Day 4 `RESEND` skip, consent matrix (`6` given / `1` refused / `1` question / `1` undecided), v2 TRAINEE activation block, full 5-day re-run snapshot equality, `PR-05` Account Lead + `FINANCIAL_COMMITMENT` enforcement at ₹1,00,000 ABC spend with zero double-charging.
- **Unseen Dataset & Expanded Anti-Hardcoding (2 tests)**: Completely renamed unseen project (`MF-99`), plus tightened static audit across core `/relay/` modules (exempting only `relay/sample_manifest.py`) checking sample names, staff emails, client codes, and `2026-11-XX` hardcoded dates.
- **Audit Regression Suite — Fixes 1–9 (9 tests)**:
  1. `test_fix1`: Import `relay.evaluation.run_eval` with `sys.modules["resource"] = None`; distinct `current_rss_mb` vs `peak_working_set_mb` (never fabricated when kernel lacks `VmHWM`).
  2. `test_fix2`: `.env` loading without overriding explicit env vars, `cpu_only` → `cpu` normalization, `/api/health` canonical config fields.
  3. `test_fix3`: Generic relative-date resolution shifted to year `2028` (`RESOLVED_RELATIVE`, `RESOLVED_EXPLICIT`, `AMBIGUOUS` multi-week escalation).
  4. `test_fix4`: All 8 multi-batch allocation scenarios (single batch, 10+10 split with batch-scoped attendance & zero false `MISSING_FROM_REGISTER`, 12@₹2,000 + 8@₹3,000 = ₹48,000 mixed fees, insufficient combined seats, overlapping schedules, concurrent reservation exhaustion, plan versioning preserving unchanged track assignments, per-batch certification fees).
  5. `test_fix5`: Offline `NOT_EXECUTED_OLLAMA_OFFLINE` status + mocked 2-model uncached (`use_cache=False`, `0` cache rows) evaluation with explicit `--models` list, malformed JSON retry, and explicit unload between models.
  6. `test_fix6`: 8 binary PNG/PDF OCR fixtures (`1/1` native PDF verified, `NOT_EXECUTED_OLLAMA_OFFLINE` for live OCR), verified image OCR text routed into semantic extractor queue, duplicate image deduplicated *before* OCR call.
  7. `test_fix7`: Atomic SQLite `BEGIN IMMEDIATE` rollback on simulated mid-activation failure (`0` partial reservations/approvals/track states/`COMMITTED`/`INCURRED` rows), plus deferred enrolment (`COMMITTED` → `INCURRED` via `confirm_trainee_enrolment`).
  8. `test_fix8`: Empty or stale SHA-256 `content_hash` rejected at API for plans and drafts; `COORDINATOR` blocked on plan activations.
  9. `test_fix9`: Cross-origin mutation rejection, non-object JSON body rejection, async `processing_jobs` queue with `Idempotency-Key` deduplication.
- **Final Integration & Validation Suite (`test_final1`–`test_final6`, 6 tests)**:
  1. `test_final1`: Default `confirm_enrolment_on_activation=False` on initial and revised plans (`PENDING`/`COMMITTED`, `INCURRED=0`), `PR-05` check against cumulative commitments, zero double-charging across `v1 → v2` revisions.
  2. `test_final2`: Enrolment confirmation authorization (`reviewer_name`, `reviewer_role`), required supporting evidence (`evidence_summary` or valid project-scoped `supporting_event_id`), simulated project clock default (`effective_at`), stale `content_hash` rejection, `DROPPED` trainee guard, and immutable `ENROLMENT_CONFIRMATION` approval linkage.
  3. `test_final3`: Vendor-caused delayed enrolment (`MISSING_FROM_REGISTER`) remains unconfirmed (`DELAYED_ISSUE`) without silent auto-confirmation or premature `INCURRED` charges during daily runner execution.
  4. `test_final4`: Strict boolean validation rejecting `"false"`, `"true"`, integers (`0`/`1`), arrays, and dicts across state-changing/financial endpoints; malformed role, payer, decision, integer, and ISO date rejections.
  5. `test_final5`: Scoped `Idempotency-Key` deduplication (`200 deduplicated` on exact match, `409 Conflict` on cross-project/operation/payload reuse), concurrent duplicate race safety, and bounded pending-job queue (`429` + `Retry-After: 5`).
  6. `test_final6`: Interrupted `QUEUED`/`IN_PROGRESS` job recovery to `FAILED_RETRYABLE` (`INTERRUPTED_ON_RESTART`) on router startup and `GET /api/jobs` queue telemetry.
- **Comprehensive Correction & Ollama Optimization Suite (`TestComprehensiveCorrectionsAndOptimization`, 13 tests)**:
  - Verified `qwen3:4b` primary / `glm-ocr:q8_0` OCR / optional empty `FALLBACK_MODEL` defaults, `low_memory` `2048` text context vs dedicated `4096`/`2048` OCR budgets, `think_mode=false`, `<think>` stripping & unclosed-`<think>` `OUTPUT_TRUNCATED` classification, capability-aware `think` HTTP 400 retry, bounded OOM `num_ctx` reduction, settings precedence (`explicit OS env > app_settings > .env > defaults`), and preset updates preserving selected models.
  - Verified `merge_planner_with_existing()` preservation of confirmed requirements across re-extraction, manual requirement correction with `requirement_revisions` audit trail, RFC-822 / WhatsApp timestamped consent parsing (`[DD/MM/YY, HH:MM]` & `[YYYY-MM-DD HH:MM]`), strict post-LLM unsupported-output rejection, preserved `history_count` in consent summaries, isolated proposed-track payer & `FORECAST`/`PROPOSED` ledger rows (`included_in_summary`, `arithmetic_reconciled`, `budget_aligned`, `incurred_exceeds_forecast`), append-only financial adjustments, strict `PR-07` blocking of 2nd graded retests, unmatched WhatsApp sender `AMBIGUOUS_IDENTITY` escalation, filtered `{total, items}` traces envelope, database integrity audit, and multi-model evaluation parameter wiring.
- **Performance, Reliability & Regression Recovery Suite (`test_opt1`–`test_opt10`)**:
  - `test_opt1` / `test_opt10`: Verified Lumen Health vague brief + repeated-field clarification email (`client_name`, `contact_email`, `location`), incremental merging without synthetic pipe quotes, `ES-C-02` & `ES-B-02` vendor allocation, async stage-by-stage progress (`persisting_plan` emitted inside `ingest_brief_and_plan()`), and zero unnecessary retries.
  - `test_opt2`: Field-level recovery preserving confirmed/valid fields when only a recoverable missing-quote field fails, while preserving hard semantic contradiction detection.
  - `test_opt3` / `test_opt8` / `test_opt9`: Coordinated `JobInferenceBudget` counting every real HTTP call (think retries, OOM reductions, fallbacks), remaining-deadline timeout capping, partial validated preservation on budget exhaustion, and deferred SQLite `inference_cache` commits only after schema and evidence validation.
  - `test_opt4` / `test_opt5` / `test_opt6` / `test_opt7`: Generic provisional vendor ranking on unseen cohorts, SQLite `006_performance_indexes.sql` query plans & `RosterIndex(roster)` N=500 resolution, email reply-chain/signature isolation, pure ASCII `setup.ps1`/`start.ps1`, and legacy withdrawal verification guards.

---

## 3. Deterministic Evaluation Harness (`python3 relay/evaluation/run_eval.py --scale`)

- **Deterministic Cases Executed**: **19 / 19 PASSED** (`0` failed — **100.0%**)
- **Availability Probe (`EV-16`)**: **`SKIPPED_OLLAMA_OFFLINE`** (excluded from extraction accuracy counts)

| ID | Category | Case | Mode | Status | Duration (ms) | Verified Result |
|---|---|---|---|---|---:|---|
| EV-01 | Brief Extraction | Clear brief extraction & allocation | `deterministic_fallback` | **PASSED** | 92 | Extracted headcount=18, mode=on-site, Computer (CLIENT, cert=True), allocated NV-1 |
| EV-02 | Missing Fields | Vague brief emits clarifications & blocks activation | `deterministic_fallback` | **PASSED** | 83 | Flagged 8 missing fields and generated 9 clarification questions |
| EV-03 | Clarification | Multi-round clarification merges into v2 | `deterministic_fallback` | **PASSED** | 108 | Merged clarification round v1 → v2 (`NEEDS_CLARIFICATION`) |
| EV-04 | Identity | Generic fuzzy spelling resolution | `deterministic` | **PASSED** | 1 | Resolved spelling variant via `FUZZY_FUZZY_TOKENS` (confidence `0.917`) |
| EV-05 | Identity | Ambiguous close-pair escalates to review | `deterministic` | **PASSED** | 0 | Escalated close pair cleanly to `AMBIGUOUS` (2 candidates) |
| EV-06 | Identity | Exact ID vs email conflict guard | `deterministic` | **PASSED** | 0 | Blocked silent ID overwrite on email conflict (`CONFLICTING_ID`) |
| EV-07 | Modality | WhatsApp consent YES/NO/QUESTION/UNDECIDED split | `deterministic` | **PASSED** | 0 | 4/4 consent modalities separated strictly |
| EV-08 | Vendor Optimizer | Trainee fee cap rejection (>₹3,000) | `deterministic` | **PASSED** | 0 | Rejected ₹3,500 trainee-paid batch (> ₹3,000 cap) |
| EV-09 | Vendor Optimizer | Overlapping timetable rejection | `deterministic` | **PASSED** | 0 | Rejected overlapping Mon-Fri 10:00-13:00 vs 11:00-14:00 (`PARTIALLY_FEASIBLE`, 1 conflict) |
| EV-10 | Business Rules | Exact 80% attendance BP & 60/59 score boundaries | `deterministic` | **PASSED** | 0 | Verified 80.0% / 75.0% BP attendance and 60 / 59 score thresholds |
| EV-11 | State Machines | Forbidden jump transition & cert gating | `deterministic` | **PASSED** | 0 | Blocked illegal stage jump and unpassed certification attempt |
| EV-12 | Approvals | Unapproved send block & edit hash invalidation | `deterministic` | **PASSED** | 64 | Blocked unapproved dispatch and invalidated approval on body edit |
| EV-13 | Plan Versioning | Account Lead + PR-05 & no double charge (deferred default) | `deterministic` | **PASSED** | 129 | Blocked Coordinator on v1 & v2; enforced Account Lead + PR-05 at ₹1,00,000 ABC committed spend (`INCURRED=0` until confirmed) |
| EV-14 | Security | Prompt injection scanner & PDF magic-byte check | `deterministic` | **PASSED** | 0 | Detected 1 injection pattern and blocked spoofed PDF magic bytes |
| EV-15 | Document OCR | Synthetic native PDF page extraction | `deterministic` | **PASSED** | 1 | Extracted 41 chars natively from synthetic PDF (1 page) |
| EV-17 | Evidence Integrity | Multi-source clarification merge without synthetic quotes | `deterministic_fallback` | **PASSED** | 101 | Merged v1→v2 across 13 fields with 0 synthetic pipe concatenations and preserved `source_document_id` lineage |
| EV-18 | Vendor Optimizer | Generic provisional ranking on unseen city & tentative dates | `deterministic` | **PASSED** | 2 | Provisional optimizer ranked timeline-aligned cert-capable local batch `JT-MAR-02` #1 on unseen Jaipur cohort |
| EV-19 | Performance | SQLite 006 index query plans & indexed N=500 identity resolution | `deterministic` | **PASSED** | 686 | Verified 006 index query plans (0 table scans/temp sorts) and N=500 `RosterIndex` (200 exact + 50 fuzzy in 617.9 ms) |
| EV-20 | Inference Budget | Coordinated per-job LLM call & repair budget enforcement | `deterministic` | **PASSED** | 0 | `JobInferenceBudget` enforced hard cap (2/2 calls; blocked 3rd call & excess repair) |
| EV-16 | Availability Probe | Ollama live model reachability (`qwen3:4b`) | `availability_probe` | **SKIPPED_OLLAMA_OFFLINE** | 8 | Probe only (not accuracy); Ollama unreachable at `127.0.0.1:11434` |

---

## 4. Uncached Live Local LLM Evaluation (`run_live_llm_evaluation`)

- **Configured Primary Model**: `qwen3:4b` (`THINK_MODE=false`, `TEXT_CONTEXT_LENGTH=2048` in `low_memory` mode)
- **Configured Optional Fallback**: *(empty by default — `FALLBACK_MODEL=""`; supports `--models` / UI multi-model comparison across installed Ollama models)*
- **Configured OCR / Vision Model**: `glm-ocr:q8_0` (`OCR_CONTEXT_LENGTH=4096`, `OCR_MAX_OUTPUT_TOKENS=2048`)
- **Cache / Fallback Policy**: `use_cache=False`, `allow_fallback=False`, explicit `keep_alive=0` unload between models
- **Live Execution Status**: **`NOT_EXECUTED_OLLAMA_OFFLINE`** (`Ollama unreachable at http://127.0.0.1:11434`)
- **Automated Mocked Transport Verification (`test_fix5`)**: Passed `8/8` tasks across explicit model comparisons (`0` cache writes, retry recovery verified on `LLM-07`).

---

## 5. Binary OCR Fixtures & Metric Unit Checks (`relay/evaluation/fixtures/`)

Eight real binary PNG/PDF fixtures with ground truth (`ground_truth.json`) are committed under `/relay/evaluation/fixtures/`:

| ID | Fixture | Condition | Bytes | Native PDF Check | `glm-ocr:q8_0` Status | CER / WER |
|---|---|---|---:|---|---|---|
| OCR-01 | `attendance_clean.png` | Clean printed attendance table | 2,395 | n/a | `NOT_EXECUTED_OLLAMA_OFFLINE` | — |
| OCR-02 | `scores_clean.png` | Clean printed score sheet | 2,948 | n/a | `NOT_EXECUTED_OLLAMA_OFFLINE` | — |
| OCR-03 | `fee_note.png` | Clean financial memo | 2,963 | n/a | `NOT_EXECUTED_OLLAMA_OFFLINE` | — |
| OCR-04 | `attendance_rotated_90.png` | Rotated 90° clockwise scan | 2,619 | n/a | `NOT_EXECUTED_OLLAMA_OFFLINE` | — |
| OCR-05 | `scores_low_quality.png` | Low-contrast noisy scan | 10,664 | n/a | `NOT_EXECUTED_OLLAMA_OFFLINE` | — |
| OCR-06 | `uncertain_digits.png` | Smudged uncertain digits | 6,329 | n/a | `NOT_EXECUTED_OLLAMA_OFFLINE` | — |
| OCR-07 | `mixed_native_and_scan.pdf` | Page 1 native text + Page 2 scanned | 4,183 | **Page 1 PASSED (`1/1`, CER `0.0000`, WER `0.0000`, CFA `1.0`)** | Page 2 `needs_ocr=True`, `NOT_EXECUTED_OLLAMA_OFFLINE` | Page 1 native only |
| OCR-08 | `scanned_only.pdf` | Scanned-only financial PDF | 3,901 | Page 1 `needs_ocr=True` | `NOT_EXECUTED_OLLAMA_OFFLINE` | — |

### Levenshtein Formula Unit Checks (*Not* Measured OCR Accuracy)
| Check | Method | CER | WER | Status |
|---|---|---:|---:|---|
| `exact_match_formula` | `levenshtein_formula_unit_check` | `0.0000` | `0.0000` | PASSED |
| `single_char_sub_0_O` | `levenshtein_formula_unit_check` | `0.0455` | `0.2500` | PASSED |
| `single_char_sub_1_I` | `levenshtein_formula_unit_check` | `0.0476` | `0.2500` | PASSED |

---

## 6. Deterministic SQLite Bulk Scale Benchmarks

Measures deterministic SQLite throughput across `20`, `100`, `1,000`, and `10,000` trainees (**no LLM invoked per row**), separately tracking `current_rss_mb` and `peak_working_set_mb` (`proc_status+posix_rusage`):

| Trainees (`N`) | Seed + Roster (ms) | Attendance Ingest (ms) | Full State Recalc (ms) | Paginated Query `25 rows` (ms) | Ledger Reconcile (ms) | SQLite DB Size (KB) | Current RSS (MB) | Peak Working Set (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **20** | 12 | 2 | 3 | 2 | 2 | 464 | 35.5 | 35.76 |
| **100** | 46 | 3 | 5 | 2 | 3 | 520 | 35.59 | 35.84 |
| **1,000** | 79 | 16 | 26 | 2 | 20 | 1,184 | 38.59 | 39.28 |
| **10,000** | 748 | 133 | 238 | 9 | 171 | 7,608 | 63.76 | 72.18 |

---

## 7. Frontend Dependencies & Audit
- Removed unused packages from `package.json`: `@google/genai`, `motion`, `autoprefixer`, and unused `esbuild` (`^0.25.0`, which caused an `ERESOLVE` optional-peer conflict against `vite@8.4.1`).
- Generated and retained clean **`package-lock.json`** via standard `npm install` (no `--force` or `--legacy-peer-deps`); **`npm audit --omit=dev` reports `0` vulnerabilities**.
- TypeScript type check (`npm run lint`) and Vite production build (`npm run build`) verified with zero errors; `dist/assets/aistudio/` is excluded from the build while all **34** original sample files remain untouched in `/public/assets/aistudio/`.
