-- Migration 007: Additive metadata columns for structured temporal extraction and incremental reconciliation auditability.
-- Note: SQLite ALTER TABLE ADD COLUMN is transactional; database.py executes pending migrations once under lock.

ALTER TABLE client_requirements ADD COLUMN temporal_metadata_json TEXT;
ALTER TABLE client_requirements ADD COLUMN reconciliation_action TEXT NOT NULL DEFAULT '';
ALTER TABLE plan_versions ADD COLUMN diagnostics_json TEXT NOT NULL DEFAULT '{}';
