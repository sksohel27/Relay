-- Migration 005: Preserve requirement/certification uncertainty, headcount qualification, and structured readiness
PRAGMA foreign_keys = ON;

ALTER TABLE plan_version_tracks ADD COLUMN certification_status TEXT NOT NULL DEFAULT 'UNKNOWN';
ALTER TABLE plan_version_tracks ADD COLUMN certification_scope TEXT NOT NULL DEFAULT 'UNKNOWN';
ALTER TABLE plan_version_tracks ADD COLUMN requirement_scope TEXT NOT NULL DEFAULT 'REQUIRED';

ALTER TABLE training_tracks ADD COLUMN certification_status TEXT NOT NULL DEFAULT 'UNKNOWN';
ALTER TABLE training_tracks ADD COLUMN certification_scope TEXT NOT NULL DEFAULT 'UNKNOWN';
ALTER TABLE training_tracks ADD COLUMN requirement_scope TEXT NOT NULL DEFAULT 'REQUIRED';

ALTER TABLE plan_versions ADD COLUMN headcount_qualification TEXT NOT NULL DEFAULT 'UNKNOWN';
ALTER TABLE plan_versions ADD COLUMN readiness_json TEXT NOT NULL DEFAULT '{}';

-- Backfill confirmed statuses for already-approved/active historical rows without overwriting uncertain drafts
UPDATE plan_version_tracks
SET certification_status = CASE
    WHEN certification_required = 1 THEN 'KNOWN'
    WHEN plan_version_id IN (SELECT id FROM plan_versions WHERE status IN ('ACTIVE','APPROVED','SUPERSEDED','AWAITING_APPROVAL')) THEN 'KNOWN'
    ELSE 'UNKNOWN'
END,
certification_scope = CASE
    WHEN certification_required = 1 THEN 'ALL_TRAINEES'
    WHEN plan_version_id IN (SELECT id FROM plan_versions WHERE status IN ('ACTIVE','APPROVED','SUPERSEDED','AWAITING_APPROVAL')) THEN 'NONE'
    ELSE 'UNKNOWN'
END
WHERE certification_status = 'UNKNOWN';

UPDATE training_tracks
SET certification_status = CASE
    WHEN certification_required = 1 THEN 'KNOWN'
    WHEN project_id IN (SELECT id FROM projects WHERE active_plan_version_id IS NOT NULL) THEN 'KNOWN'
    ELSE 'UNKNOWN'
END,
certification_scope = CASE
    WHEN certification_required = 1 THEN 'ALL_TRAINEES'
    WHEN project_id IN (SELECT id FROM projects WHERE active_plan_version_id IS NOT NULL) THEN 'NONE'
    ELSE 'UNKNOWN'
END
WHERE certification_status = 'UNKNOWN';

UPDATE plan_versions
SET headcount_qualification = CASE
    WHEN headcount_status IN ('KNOWN', 'HUMAN_VERIFIED') AND headcount IS NOT NULL AND headcount > 0 THEN 'EXACT'
    WHEN headcount_status = 'UNCONFIRMED' AND headcount IS NOT NULL THEN 'APPROXIMATE'
    ELSE 'UNKNOWN'
END
WHERE headcount_qualification = 'UNKNOWN';
