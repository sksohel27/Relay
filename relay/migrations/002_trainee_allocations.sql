-- Additive migration 002: exact per-trainee vendor allocation & fee binding for multi-batch tracks.
-- Safely extends existing tables without dropping or rewriting historical rows.

ALTER TABLE trainee_track_states ADD COLUMN vendor_allocation_id INTEGER REFERENCES vendor_allocations(id);
ALTER TABLE trainee_track_states ADD COLUMN assigned_fee_paise INTEGER;
ALTER TABLE trainee_track_states ADD COLUMN assigned_cert_fee_paise INTEGER;

ALTER TABLE assessment_attempts ADD COLUMN vendor_batch_id INTEGER REFERENCES vendor_batches(id);
ALTER TABLE certification_records ADD COLUMN vendor_batch_id INTEGER REFERENCES vendor_batches(id);

CREATE INDEX IF NOT EXISTS idx_tts_batch ON trainee_track_states(project_id, training_track_id, vendor_batch_id);
CREATE INDEX IF NOT EXISTS idx_tts_alloc ON trainee_track_states(vendor_allocation_id);
