-- Migration 004: Additive tables & metadata columns for persistent settings,
-- requirement revision history, enhanced clarification management, and trace parameters.

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    updated_by TEXT NOT NULL DEFAULT 'user'
);

CREATE TABLE IF NOT EXISTS requirement_revisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    plan_version_id INTEGER REFERENCES plan_versions(id) ON DELETE SET NULL,
    field_key TEXT NOT NULL,
    ai_original_value_json TEXT,
    previous_value_json TEXT,
    new_value_json TEXT,
    previous_status TEXT,
    new_status TEXT,
    source_type TEXT NOT NULL DEFAULT 'AI_EXTRACTION',
    merge_decision TEXT NOT NULL DEFAULT 'RECORDED',
    source_document_id INTEGER REFERENCES source_documents(id) ON DELETE SET NULL,
    supporting_evidence TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT '',
    reviewer_name TEXT NOT NULL DEFAULT '',
    reviewer_role TEXT NOT NULL DEFAULT '',
    effective_date TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_req_revisions_project ON requirement_revisions(project_id, field_key, id DESC);
CREATE INDEX IF NOT EXISTS idx_req_revisions_plan ON requirement_revisions(plan_version_id, id DESC);

ALTER TABLE clarification_requests ADD COLUMN reason TEXT NOT NULL DEFAULT '';
ALTER TABLE clarification_requests ADD COLUMN track_skill TEXT NOT NULL DEFAULT '';
ALTER TABLE clarification_requests ADD COLUMN evidence_text TEXT NOT NULL DEFAULT '';
ALTER TABLE clarification_requests ADD COLUMN answer_text TEXT NOT NULL DEFAULT '';
ALTER TABLE clarification_requests ADD COLUMN answered_by TEXT NOT NULL DEFAULT '';
ALTER TABLE clarification_requests ADD COLUMN updated_at TEXT;

ALTER TABLE client_requirements ADD COLUMN ai_original_value_json TEXT;
ALTER TABLE client_requirements ADD COLUMN corrected_by TEXT;
ALTER TABLE client_requirements ADD COLUMN correction_reason TEXT;
ALTER TABLE client_requirements ADD COLUMN updated_at TEXT;

ALTER TABLE agent_traces ADD COLUMN thinking_enabled INTEGER DEFAULT 0;
ALTER TABLE agent_traces ADD COLUMN context_length INTEGER;
ALTER TABLE agent_traces ADD COLUMN max_output_tokens INTEGER;
ALTER TABLE agent_traces ADD COLUMN params_json TEXT;
