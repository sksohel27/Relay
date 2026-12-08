# Requirements-to-Implementation Traceability Matrix

| Requirement Area | Assessment / Prompt Ref | Implementation Module(s) | Verification |
| --- | --- | --- | --- |
| Three distinct agents (Planner, Extractor, Drafter) | Guide §3, Prompt §12 | `relay/agents/planner.py`, `extractor.py`, `drafter.py` | Unit + integration + eval |
| Shared local Ollama model manager & serial queue | Guide §1, Prompt §6–7 | `relay/services/model_manager.py`, `relay/agents/llm.py` | Mocked + live Ollama smoke |
| Hybrid PDF & local GLM-OCR ingestion | Prompt §8 | `relay/ingestion/pdf_parser.py`, `ocr.py`, `classifier.py` | Synthetic PDF & OCR tests |
| Normalized SQLite schema & additive migrations | Guide §2, Prompt §9–10 | `relay/database.py`, `relay/migrations/` | Migration & constraint tests |
| Strict typed schemas & extraction status | Guide §2, Prompt §11 | `relay/schemas.py` | Contract tests |
| Deterministic rule engine (19+ policies) | Scenario B #2, Prompt §14 | `relay/rules.py` | Boundary unit tests |
| Generic vendor allocation & schedule optimizer | Scenario B #2, Prompt §15 | `relay/tools/vendor_optimizer.py`, `schedule_checker.py` | Allocation & invariant tests |
| Multi-round client clarification workflow | Scenario B #1, Prompt §16 | `relay/agents/planner.py`, `relay/orchestrator.py` | Brief B tests |
| 7-tier generic identity resolution | Scenario B, Prompt §17 | `relay/tools/identity_resolver.py` | Fuzzy/collision tests |
| Uncertainty, rumours, conflicts & modality | Scenario B, Prompt §18 | `relay/agents/extractor.py`, `relay/runner.py` | Uncertainty & conflict tests |
| 8 explicit state machines | Scenario B #4, Prompt §19 | `relay/states.py` | Transition matrix tests |
| Day-by-day runner with simulated clock | Scenario B #4, Prompt §20 | `relay/runner.py` | Full 5-day E2E test |
| Stuck & at-risk detection | Scenario B #5, Prompt §21 | `relay/services/risk_service.py` | Risk rule & weekend tests |
| Auditable content-hash human approvals | Scenario B #3, Prompt §22 | `relay/approvals.py` | Stale/role/hash tests |
| Immutable plan versioning & change impact | Scenario B #7, Prompt §23 | `relay/versioning.py` | Day 3 Logic change test |
| Append-oriented integer financial ledger | Scenario B, Prompt §24 | `relay/ledger.py`, `relay/tools/cost_calculator.py` | Reconciliation & refund tests |
| Multi-layer idempotency (file/event/record) | Scenario B #4, Prompt §25 | `relay/runner.py`, `relay/database.py` | Snapshot equality tests |
| LLM validation pipeline & failure handling | Guide §5, Prompt §26–27 | `relay/agents/llm.py`, `relay/ingestion/email_parser.py` | Injection/JSON/OOM tests |
| Safe email drafting & local outbox | Scenario B #6, Prompt §28 | `relay/services/communication_service.py` | Approval gate & export tests |
| Lightweight 9-section operations workbench | Prompt §29 | `src/App.tsx`, `src/pages/*`, `src/components/*` | Live browser + build check |
| Typed REST API + Express proxy | Prompt §30 | `relay/api.py`, `server.ts` | API integration tests |
| Streaming CSV, pagination, scale benchmarks | Prompt §31 | `relay/ingestion/csv_parser.py`, `relay/evaluation/run_eval.py` | 20–10,000 trainee benchmark |
| Full structured trace & observability | Guide §4, Prompt §33 | `relay/tracing.py` | Trace assertion tests |
| Comprehensive 104+ test suite & unseen sets | Prompt §34–35 | `relay/tests/`, `relay/run_tests.py` | `python3 relay/run_tests.py` |
| Independent evaluation harness (≥10 cases) | Guide §4, Prompt §36 | `relay/evaluation/run_eval.py` | Measured report output |
