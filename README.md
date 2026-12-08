# Relay — Agentic Trainee Operations Coordinator

Relay is a local-first, resource-efficient agentic workflow system built for the **Team 2COMS Junior Agentic Developer Assessment (Scenario B)**. It coordinates end-to-end trainee deployment projects across two core phases:

1. **Brief-to-Plan**: Parses messy, incomplete client briefs into structured project requirements, identifies missing or contradictory fields, generates clarification questions, evaluates vendor capabilities/capacity/fees/schedules via deterministic code tools, validates payer and business rules, and enforces SHA-256 content-hash human approval before activating a plan version.
2. **Idempotent Day-by-Day Execution**: Ingests daily CSV attendance sheets, test/retest results, emails, WhatsApp fee-consent replies, coordinator notes, and scanned PDFs/images; tracks individual trainee overall and per-track states across explicit state machines; separates uncertain/rumour signals from confirmed state; detects stuck/at-risk trainees; manages mid-flight plan version changes; maintains an exact integer-paise financial ledger by payer; and drafts grounded outbound communications that **cannot** be dispatched without human approval.

---

## Architecture Overview

Designed as a lightweight modular monolith for a consumer **Windows laptop with 8 GB system RAM** (CPU-only, automatic GPU, or low-memory mode — no Kubernetes, Redis, Kafka, vector DB, or cloud inference required):

- **Authoritative Python Backend (`/relay/`)**: SQLite (`WAL`, `foreign_keys=ON`, 40+ normalized tables across additive migrations `001`–`006` including `app_settings`, `requirement_revisions`, and hot-table performance indexes), 3 strict JSON-schema agents (`ProjectPlannerAgent`, `UpdateExtractorAgent`, `CommunicationDrafterAgent`), deterministic rule engine (`PR-01`..`PR-07`, `TR-01`..`TR-05`, `DR-01`..`DR-02`, `CM-01`..`CM-02`, `PV-01`, `VA-01`), bounded exact vendor optimizer with alternative batch selection, 7-tier generic identity resolver, hybrid PDF + selective local Ollama OCR pipeline, immutable plan versioning, integer-paise financial ledger with append-only adjustments, content-hash approvals, and 18-step idempotent daily runner. Supports **FastAPI + Uvicorn** when installed and gracefully falls back to Python 3.11 stdlib `ThreadingHTTPServer`.
- **Shared Local Ollama Runtime**: Pre-configured for pre-installed **`qwen3:4b`** (primary text model, `THINK_MODE=false`, `TEXT_CONTEXT_LENGTH=2048` in `low_memory` mode) and **`glm-ocr:q8_0`** (selective OCR/vision model with dedicated `OCR_CONTEXT_LENGTH=4096`, `OCR_MAX_OUTPUT_TOKENS=2048`). `FALLBACK_MODEL` is optional and empty by default (no automatic downloads or silent model swaps). Sequential single-model residency (`OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_NUM_PARALLEL=1`, `MAX_CONCURRENT_INFERENCE=1`, `CLOUD_ENABLED=false`, loopback-only `http://127.0.0.1:11434`).
- **Lightweight Express Proxy (`/server.ts`, port `3000`)**: Spawns `python -m relay.api` on `127.0.0.1:8000` (if not already running), transparently proxies `/api/*` with zero duplicated business rules, and serves the Vite dev middleware or built `dist/` bundle.
- **React + TypeScript + Tailwind v4 Workbench (`/src/`)**: 2COMS corporate theme across 9 operational views (`Overview`, `Brief & Plan`, `Daily Execution`, `Plan Changes`, `Human Review`, `Drafts & Approvals`, `Financial Ledger`, `Trace & Evaluation`, `Settings`) plus an analytical per-trainee detail drawer with `Prev`/`Next` navigation, manual requirement editing & revision history, uncached re-extraction, document reprocessing, live Ollama model discovery/testing, database backup/audit, and append-only ledger adjustments.

---

## Quick Start on Windows (≤ 3 Commands)

**Prerequisites**: Python 3.11+, Node.js 20+, and [Ollama](https://ollama.com/) (for live local LLM & OCR inference).

```powershell
# 1. Install Python + Node dependencies, run additive SQLite migrations (preserving relay.db),
#    and verify pre-installed Ollama models (qwen3:4b, glm-ocr:q8_0) without forcing swaps.
#    Use -SkipModels when models are already installed locally.
.\setup.ps1 -LowMemory -SkipModels

# 2. Start Relay (Ollama memory guards + Python API on :8000 + UI/proxy on :3000)
#    (Defaults to low_memory; supports -Mode auto|cpu|low_memory|gpu, -RestartOllama, and -Prod)
.\start.ps1 -Mode low_memory -RestartOllama
```

> **Configuration precedence & Ollama restart requirement**: Canonical settings (`TEXT_MODEL=qwen3:4b`, `OCR_MODEL=glm-ocr:q8_0`, optional `FALLBACK_MODEL=`, `HARDWARE_MODE=low_memory`, `TEXT_CONTEXT_LENGTH=2048`, `LOW_MEMORY_CONTEXT_LENGTH=2048`, `OCR_CONTEXT_LENGTH=4096`, `OCR_MAX_OUTPUT_TOKENS=2048`, `THINK_MODE=false`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_NUM_PARALLEL=1`, `CLOUD_ENABLED=false`, `AUTO_SEND_ENABLED=false`) follow strict precedence: **`explicit OS env > saved app_settings (SQLite) > .env > defaults`**. Because Ollama reads `OLLAMA_MAX_LOADED_MODELS`, `OLLAMA_NUM_PARALLEL`, and `OLLAMA_NO_CLOUD` only when the daemon starts, **restart the Ollama service** whenever you change those settings (or pass `.\start.ps1 -RestartOllama`). Verify active configuration anytime via `GET /api/health` or the **Settings** page.

Then open **`http://127.0.0.1:3000`** in your browser and click **Import Sample Pack** (if not already seeded).

### Manual Setup (Linux / macOS / Windows)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r relay/requirements.txt
npm install
ollama pull qwen3:4b
ollama pull glm-ocr:q8_0
npm run dev
```

To build and serve production assets:

```bash
npm run build
npm start
```

---

## Verification & Evaluation Commands

```bash
# Run the full 93-test unit, integration, security, generalization, audit, final-integration,
# extraction/UI-correction, Ollama optimization & regression-recovery, and Scenario B E2E suite
python3 relay/run_tests.py

# Run the cross-platform evaluation harness (Windows/macOS/Linux; no Unix resource dependency),
# uncached 8-task live LLM eval (supports --models for multi-model comparison when Ollama is online),
# 8 real binary OCR fixtures, and deterministic SQLite scale benchmarks (20 to 10,000 trainees)
python3 relay/evaluation/run_eval.py --scale

# Type-check & lint the frontend + Express proxy
npm run lint
npm run build
```

### Verified Environment Note (Honesty Disclosure)

In the build container (Linux sandbox, Python 3.11.2, Node 22.23.5, 4 GiB RAM, 2 CPU cores), **Ollama was not installed or running**, **native Windows was not available**, and **no headless browser** was installed, so:
- All **93/93** unit, integration, mocked-Ollama, security, unseen-dataset (`MF-99`), audit-regression (Fixes 1–9), final integration/validation (`test_final1`–`test_final6`), comprehensive correction & Ollama optimization (`TestComprehensiveCorrectionsAndOptimization`, 13 tests), performance/reliability optimization & recovery (`test_opt1`–`test_opt10`), and full 5-day Scenario B E2E tests **passed** (`17,896 ms`).
- **19/19** executed deterministic evaluation cases **passed** (`100.0%`), while `EV-16` (strictly an availability probe for `qwen3:4b`, excluded from accuracy) is recorded as **`SKIPPED_OLLAMA_OFFLINE`** (`8 ms`).
- The **8-task uncached live Ollama LLM evaluation** (`qwen3:4b`, optional fallback empty by default, with explicit model unload) and **8-fixture real binary OCR evaluation** (`glm-ocr:q8_0`) are honestly recorded as **`NOT_EXECUTED_OLLAMA_OFFLINE`** (with `1/1` native PDF page verified at `CER=0.0000`, `WER=0.0000`). Both paths were exercised end-to-end with mocked transport in automated tests.
- Windows compatibility of `relay/evaluation/run_eval.py` was verified on Linux by blocking the Unix `resource` module during import; native Windows execution of `setup.ps1` and `start.ps1` was **not** run in this Linux sandbox and should be confirmed on Windows.
- Deterministic SQLite bulk scale benchmarks (`20`, `100`, `1,000`, `10,000` trainees) were **measured directly** with distinct current RSS and peak working-set memory (`63.76 MB` current RSS / `72.18 MB` peak working set at `N=10,000`).
- Run `python relay/evaluation/run_eval.py --scale` on your local Ollama-equipped Windows laptop to record live `qwen3:4b` and `glm-ocr:q8_0` metrics into `relay/evaluation/latest_eval.json`.

---

## Key Safety & Generalisability Guarantees

- **Zero Hard-Coded Dataset Answers**: Production modules under `/relay/` contain no dataset-specific client names, staff names, trainee names, November 2026 delayed-enrolment branches, alias lookup tables, or expected outputs (`SAMPLE_PACK_MANIFEST` is isolated in `relay/sample_manifest.py`). Delayed enrolments use generic relative-date resolution (`resolve_relative_enrolment_date`) with human review on ambiguity. Verified by expanded static audit and unseen project test (`MF-99`).
- **Original Dataset Untouched & Blocked Over HTTP**: All 34 uploaded source files in `/public/assets/aistudio/` remain unmodified on disk for backend sample-pack import only; Express rejects direct HTTP access to `/assets/aistudio/*` with `403`, and production builds exclude `dist/assets/aistudio/`.
- **Strict Human Approval & Role Enforcement**: Per `how_we_run_projects.md`, initial and revised plan versions (`INITIAL_PLAN`, `REVISED_PLAN`) require `ACCOUNT_LEAD` (or `ADMIN`) approval; ABC spend above `₹60,000` (`PR-05`) additionally requires explicit `FINANCIAL_COMMITMENT` authorization (`authorize_abc_threshold=true`). Outgoing drafts (`AUTO_SEND_ENABLED=false`) and dropout confirmations remain under `COORDINATOR` authority. Empty or stale SHA-256 `content_hash` values are rejected.
- **Uncertainty Preserved**: Missing register rows are scoped per assigned vendor batch and never auto-marked absent; rumours/hearsay (`"dropped? confirm"`) never auto-drop a trainee; WhatsApp questions and non-replies never count as written consent (`PR-02B`); unverified OCR outputs hold in `OCR_REVIEW`.
- **Atomic Transactions, Deferred Enrolment Default & Exact Money Math**: Plan activation (approval, `PR-05` cumulative commitment check, seat reservation, per-trainee batch assignment, and ledger creation) executes inside a single atomic SQLite `BEGIN IMMEDIATE` transaction. By default (`confirm_enrolment_on_activation=false`) across both initial and revised plans, activation reserves seats (`PENDING` enrolment, `COMMITTED` ledger entries) without incurring premature fees; delayed vendor enrolments stay unconfirmed until explicitly confirmed with reviewer authorization, supporting evidence (`evidence_summary` or `supporting_event_id`), stale-state `content_hash`, and the project's simulated date (`COMMITTED` → `INCURRED`). All currency amounts use integer paise (`Decimal`, zero floating-point drift).
- **Local Runtime Protections & Async Job Queue**: Loopback-only (`127.0.0.1`) Express, Python API, and Ollama binding; cross-origin browser mutation checks; strict JSON object body and strict boolean/field validation (rejecting string booleans such as `"false"`); non-blocking async frontend polling for brief extraction, daily runs, and evaluation backed by a bounded pending-job queue (`429` + `Retry-After: 5`), scoped `Idempotency-Key` deduplication (`409` on cross-project/operation/payload reuse), concurrent duplicate coalescing, and restart recovery (`FAILED_RETRYABLE`); parameterized SQL (`?`) throughout; upload magic-byte + ZIP path-traversal/bomb checks; prompt-injection scanning (including OCR text); and clean frontend dependencies (unused `@google/genai`, `motion`, `autoprefixer`, and `esbuild` removed; `package-lock.json` generated and retained; `npm audit --omit=dev` reports `0` vulnerabilities).

---

## Documentation & Submission Artifacts

- [`/docs/system_design.pdf`](./docs/system_design.pdf) — 1-page entity sketch, trainee state machine, 3-agent boundary, and approval gates
- [`/docs/evaluation_report.pdf`](./docs/evaluation_report.pdf) — Measured test, evaluation, OCR metric, and scale benchmark report
- [`/docs/honesty_report.pdf`](./docs/honesty_report.pdf) — Honest limitations, small-model failure modes, OCR/RAM limits, and next-week plan
- [`/docs/architecture.md`](./docs/architecture.md) — Detailed technical architecture and model-vs-code boundary
- [`/docs/benchmark_report.md`](./docs/benchmark_report.md) — Verbatim measured benchmark tables from `latest_eval.json`
- [`/docs/demo_script.md`](./docs/demo_script.md) — Step-by-step 5–10 minute narrated walkthrough
- [`/docs/dataset_analysis.md`](./docs/dataset_analysis.md), [`/docs/data_dictionary.md`](./docs/data_dictionary.md), [`/docs/business_rules.md`](./docs/business_rules.md), [`/docs/assumptions.md`](./docs/assumptions.md), [`/docs/requirements_traceability.md`](./docs/requirements_traceability.md)
