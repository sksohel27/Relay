-- Additive migration 003: scoped idempotency keys & queue indexing for async processing_jobs.
-- Existing rows retain NULL payload_hash / caller_idempotency_key cleanly.

ALTER TABLE processing_jobs ADD COLUMN payload_hash TEXT;
ALTER TABLE processing_jobs ADD COLUMN caller_idempotency_key TEXT;

CREATE INDEX IF NOT EXISTS idx_jobs_status ON processing_jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_caller_idem ON processing_jobs(caller_idempotency_key);
CREATE INDEX IF NOT EXISTS idx_jobs_scope_active ON processing_jobs(project_id, job_type, payload_hash, status);
