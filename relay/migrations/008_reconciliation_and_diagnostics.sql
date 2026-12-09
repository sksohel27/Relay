-- Migration 008: Additive columns & tables for document diagnostics and deferred consent reconciliation.

ALTER TABLE source_documents ADD COLUMN processing_diagnostics_json TEXT NOT NULL DEFAULT '{}';
ALTER TABLE source_documents ADD COLUMN last_processed_at TEXT;

CREATE TABLE IF NOT EXISTS pending_consents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    trainee_id INTEGER NOT NULL REFERENCES trainees(id) ON DELETE CASCADE,
    skill TEXT NOT NULL,
    normalized_skill TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('PENDING','CONSENT_GIVEN','CONSENT_REFUSED','CONSENT_WITHDRAWN','UNCONFIRMED_QUESTION','UNDECIDED','CONDITIONAL')),
    channel TEXT NOT NULL,
    quote TEXT,
    quoted_fee_paise INTEGER,
    source_document_id INTEGER REFERENCES source_documents(id),
    effective_at TEXT NOT NULL,
    reconciliation_state TEXT NOT NULL DEFAULT 'PENDING_PLAN' CHECK (reconciliation_state IN ('PENDING_PLAN','RECONCILED','CONFLICT_REVIEW','DISMISSED')),
    reconciled_track_id INTEGER REFERENCES training_tracks(id),
    reconciled_plan_version_id INTEGER REFERENCES plan_versions(id),
    reconciled_consent_id INTEGER REFERENCES consent_records(id),
    diagnostic_note TEXT,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    reconciled_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_pending_consents_proj_stat ON pending_consents(project_id, reconciliation_state, normalized_skill);
