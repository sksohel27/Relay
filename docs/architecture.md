# Relay — System Architecture

## 1. Design Philosophy: Single-Authority Modular Monolith

Relay targets a consumer **8 GB RAM Windows laptop** with optional limited-VRAM GPU and zero cloud dependency. Instead of heavyweight microservices or multi-framework agent wrappers, Relay runs:

```
┌──────────────────────────────────────────────────────────────────────┐
│ Browser UI (React 19 + TypeScript + Tailwind v4, 9 Operations Pages) │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ HTTP (127.0.0.1:3000)
┌───────────────────────────────▼──────────────────────────────────────┐
│ server.ts — Lightweight Express Proxy (zero duplicated domain logic) │
│ • Serves Vite dev middleware (dev) or dist/ (prod)                   │
│ • Spawns Python backend & proxies /api/* (32 MB upload guard)        │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ Loopback HTTP (127.0.0.1:8000)
┌───────────────────────────────▼──────────────────────────────────────┐
│ /relay/ — Authoritative Python Backend (FastAPI or stdlib HTTP)      │
│                                                                      │
│  Agents (JSON-schema outputs)      Deterministic Core (Truth)        │
│  • ProjectPlannerAgent             • Rule Engine (18 explicit rules) │
│  • UpdateExtractorAgent            • 8 Explicit State Machines       │
│  • CommunicationDrafterAgent       • Bounded Exact Vendor Optimizer  │
│        │                           • 7-Tier Identity Resolver        │
│        ▼                           • Integer-Paise Financial Ledger  │
│  OllamaModelManager                • SHA-256 Content-Hash Approvals  │
│  (127.0.0.1:11434, sequential,     • 18-Step Idempotent Day Runner   │
│   max 1 loaded model, no cloud)    • Evidence & Trace Logger         │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ WAL + FK=ON
┌───────────────────────────────▼──────────────────────────────────────┐
│ SQLite Database (40+ normalized tables, immutable append logs)       │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 2. Model vs. Code Boundary

A core Scenario B requirement is showing clearly **what the LLM does** versus **what deterministic Python code controls**:

| Responsibility | Owner | Rationale |
|---|---|---|
| Extract candidate requirements from messy client brief emails/notes | **Local LLM** (`ProjectPlannerAgent`, `qwen3:4b-instruct-2507-q4_K_M`) + quote verifier | Natural language variation, informal phrasing, implied exclusions |
| Classify unstructured email / coordinator note / WhatsApp modality | **Local LLM** (`UpdateExtractorAgent`) + verbatim quote check | Distinguishes tentative speech (`"not well, may skip"`) and questions (`"Is there EMI?"`) from facts |
| Draft polite, clear emails / WhatsApp nudges / client summaries | **Local LLM** (`CommunicationDrafterAgent`) grounded only on passed fact packets | Tone and readability without touching authoritative data |
| Selective OCR of scanned images or low-text PDF pages | **Local VLM/OCR** (`glm-ocr:q8_0`) | Handles handwritten marks, tables, and scans while skipping clean native-text PDF pages |
| Business rules (`PR-01`..`PR-07`, `TR-01`..`TR-05`, etc.) | **Deterministic Python** (`relay/rules.py`) | Auditable, exact, zero hallucinated exceptions, repeatable |
| Vendor seat allocation, city/mode/fee/date filtering, schedule overlap | **Deterministic Python** (`relay/tools/vendor_optimizer.py`) | Bounded exact combinatorial search (supports multi-batch splitting) |
| Currency & ledger math | **Deterministic Python** (`Decimal` → integer paise) | Zero floating-point drift; reconciled SQLite totals |
| Attendance `%`, pass/fail score thresholds, retest window | **Deterministic Python** (basis points `8000 = 80.00%`) | Exact boundary handling (`79.99%` ≠ `80.00%`, `59` ≠ `60`, `0` ≠ unreported) |
| State machine transitions | **Deterministic Python** (`relay/states.py`) | Prevents illegal jumps (e.g., `ENROLLED` → `ONBOARDED`) or hearsay auto-drops |
| Identity resolution | **Deterministic Python** (`relay/tools/identity_resolver.py`) | 7-tier generic matcher with ambiguity escalation & conflict blocking |
| Approval gating & outbound dispatch | **Deterministic Python** (`relay/approvals.py`) | SHA-256 `content_hash` verified on every approval; edit resets to `NEEDS_REAPPROVAL` |

---

## 3. Three-Agent Strict Contracts

All three agents share a single JSON-mode client (`relay/agents/llm.py`) routed through `OllamaModelManager`:
- Strict versioned prompt templates under `/relay/agents/prompts/{planner_v1,extractor_v1,drafter_v1}.txt`.
- Every extracted claim must include a `supporting_quote` verified directly against the raw source document (`verified_in_source = 1/0`).
- Retry up to 2 times on malformed JSON or schema violations before escalating to `NEEDS_REVIEW` or (only when explicitly enabled and transparently flagged with `is_live_llm = false`) deterministic fallback parsing.
- Every call records latency, prompt/completion tokens, cache hit flag, inference mode, model ID, raw/parsed hashes, and quote-verification status in `execution_traces`.

---

## 4. Eight Explicit Orthogonal State Machines (`relay/states.py`)

Keeping orthogonal dimensions separate prevents collapsing `"maybe"` or `"pending retest"` into an inaccurate single label:

1. **Plan Version**: `DRAFT → NEEDS_CLARIFICATION → PENDING_APPROVAL → APPROVED → ACTIVE → SUPERSEDED` (plus `REJECTED` / `BLOCKED`).
2. **Trainee Overall Stage**: `SHORTLISTED → ENROLLED → IN_TRAINING → TRAINING_COMPLETE → CERTIFICATION → INTERVIEW_READY → INTERVIEWED → OFFERED → ONBOARDED` (plus guarded `ON_HOLD`, `AT_RISK`, `DROPPED`, `NOT_CLEARED`).
3. **Per-Track Training State**: `NOT_ENROLLED → ENROLLED → IN_TRAINING → COMPLETED` (plus `BLOCKED_CONSENT`, `INELIGIBLE`, `NOT_CLEARED`, `WITHDRAWN`).
4. **Enrolment Status**: `PENDING`, `CONFIRMED`, `DELAYED_ISSUE`, `BLOCKED_CONSENT`, `WITHDRAWN`.
5. **Attendance Eligibility**: `UNKNOWN`, `ELIGIBLE`, `INELIGIBLE`, `BLOCKED`.
6. **Assessment Attempt State**: `NOT_STARTED → PASSED | FAILED_AWAITING_RETEST | ABSENT_AWAITING_REVIEW → RETEST_PASSED | RETEST_FAILED | RETEST_ABSENT_REVIEW | NOT_CLEARED`.
7. **Certification State**: `NOT_REQUIRED`, `NOT_ELIGIBLE`, `ELIGIBLE`, `SCHEDULED`, `SAT_PENDING_RESULT`, `PASSED`, `FAILED`, `ABSENT`.
8. **Trainee-Paid Consent**: `PENDING`, `CONSENT_GIVEN`, `CONSENT_REFUSED`, `CONSENT_WITHDRAWN`, `UNCONFIRMED_QUESTION`, `UNDECIDED`, `CONDITIONAL`.

### Holding "Maybe" (Uncertain Updates)
Uncertain updates (`"not well, may skip"`, `"dropped? confirm"`, `"Is there EMI?"`) are stored in `update_events` with explicit `certainty` (`UNCONFIRMED`, `HYPOTHETICAL`, `FUTURE`, `RUMOUR`, `CONFLICTED`) and `event_state = 'NEEDS_REVIEW'`. They open a `human_review_items` ticket and (when relevant) a verification `message_draft`, **without mutating** `attendance_records`, `trainee_track_states`, or `overall_stage` until a coordinator confirms them with evidence.

---

## 5. Memory Across Days (Without Prompt Stuffing)

Rather than feeding all previous days' raw emails and CSVs into the LLM context window:
- Authoritative longitudinal state lives in **normalized SQLite tables** (`trainees`, `trainee_track_states`, `attendance_records`, `assessment_results`, `certification_records`, `trainee_consents`, `financial_ledger_entries`, `open alerts`, `human_review_items`).
- Daily CSV sheets (`attendance`, `test results`) are parsed deterministically without LLM calls per row.
- When an agent processes a new unstructured document (email, note, WhatsApp thread), it receives a **compact structured summary packet** containing only the active plan tracks, relevant trainee state deltas, open pending questions, and the current document text — keeping context comfortably inside **2k–4k tokens** on an 8 GB RAM laptop.

---

## 6. Hybrid PDF & Selective Local OCR Pipeline

1. **Upload validation**: Enforces file-size cap, allowed extensions, magic-byte verification (PDF `%PDF-`, PNG/JPEG headers), and DOCX/ZIP member path-traversal + uncompressed ratio checks.
2. **Native extraction first**: Attempts text extraction per page (`pymupdf`/`fitz` when installed, pure-Python stream fallback otherwise).
3. **Selective OCR**: Pages with sufficient extractable native text skip OCR entirely. Only blank, image-heavy, or low-character pages trigger `glm-ocr:q8_0` sequentially via `OllamaModelManager` (which unloads the text model first if needed to preserve RAM).
4. **Confidence & Review**: Low-confidence OCR snippets open human review items rather than silently corrupting attendance or scores.

---

## 7. Idempotent 18-Step Daily Runner (`relay/runner.py`)

Each day's execution runs inside explicit tracking (`daily_runs`) with semantic deduplication:
- Document dedup key: `(project_id, sha256_hash, effective_date, batch_code)` — correctly skips true same-day resends (e.g., `skillcraft_attendance_2026-11-18_RESEND.csv`) while still recording legitimate consecutive sessions even when an upstream register file hash repeats (`DQ-06`: exact 5 SkillCraft sessions).
- Record-level `idempotency_key` unique constraints prevent duplicate `attendance_records`, `assessment_results`, `update_events`, `alerts`, `message_drafts`, `human_review_items`, and `financial_ledger_entries`.
- Verified by full 5-day snapshot equality test: feeding all 5 days twice leaves SQLite business table counts and ledger totals unchanged.
