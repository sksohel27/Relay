-- Migration 006: Targeted SQLite performance indexes eliminating full table scans and temp B-tree sorts.
-- Safe, additive, idempotent migration (IF NOT EXISTS).

-- Eliminates full SCAN event_evidence during withdrawal verification and evidence lookups
CREATE INDEX IF NOT EXISTS idx_event_evidence_event_ver
    ON event_evidence(event_id, verified_in_source);

-- Eliminates USE TEMP B-TREE FOR ORDER BY on recent agent trace listings
CREATE INDEX IF NOT EXISTS idx_agent_traces_proj_id_desc
    ON agent_traces(project_id, id DESC);

-- Optimizes stage-filtered agent trace queries (e.g., semantic_intent_validation, brief_extraction_and_planning)
CREATE INDEX IF NOT EXISTS idx_agent_traces_proj_stage_id
    ON agent_traces(project_id, processing_stage, id DESC);

-- Optimizes Human Review Queue filtering by project, status, and category
CREATE INDEX IF NOT EXISTS idx_review_items_proj_status_cat
    ON review_items(project_id, status, category);

-- Optimizes multi-source brief & clarification document retrieval
CREATE INDEX IF NOT EXISTS idx_source_docs_proj_type_id
    ON source_documents(project_id, doc_type, id DESC);

-- Optimizes pending/approved draft listings per project
CREATE INDEX IF NOT EXISTS idx_message_drafts_proj_status_id
    ON message_drafts(project_id, approval_status, id DESC);

-- Optimizes latest plan requirement loading during clarification merges and manual edits
CREATE INDEX IF NOT EXISTS idx_client_reqs_proj_pv_status
    ON client_requirements(project_id, plan_version_id, extraction_status);

-- Optimizes bounded inference cache pruning by creation timestamp
CREATE INDEX IF NOT EXISTS idx_inference_cache_created
    ON inference_cache(created_at);
