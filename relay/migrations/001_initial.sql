-- Migration 001: Initial normalized schema for Relay Agentic Trainee Operations Coordinator
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS clients (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    primary_contact_name TEXT,
    primary_contact_email TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS business_policy_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    version_tag TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    config_json TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS payer_policies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    policy_version_id INTEGER NOT NULL REFERENCES business_policy_versions(id) ON DELETE CASCADE,
    rule_code TEXT NOT NULL,
    description TEXT NOT NULL,
    parameters_json TEXT NOT NULL,
    UNIQUE(policy_version_id, rule_code)
);

CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    client_id INTEGER NOT NULL REFERENCES clients(id),
    project_code TEXT NOT NULL,
    title TEXT NOT NULL,
    location TEXT,
    work_mode TEXT NOT NULL DEFAULT 'unknown' CHECK (work_mode IN ('on_site', 'off_site', 'hybrid', 'unknown')),
    training_mode_preference TEXT DEFAULT 'unknown',
    status TEXT NOT NULL DEFAULT 'DRAFT' CHECK (status IN ('DRAFT','NEEDS_CLARIFICATION','AWAITING_APPROVAL','ACTIVE','COMPLETED','BLOCKED')),
    active_plan_version_id INTEGER,
    simulated_date TEXT NOT NULL,
    timezone TEXT NOT NULL DEFAULT 'Asia/Kolkata',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(client_id, project_code)
);

CREATE TABLE IF NOT EXISTS source_documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    logical_name TEXT,
    doc_type TEXT NOT NULL,
    mime_type TEXT NOT NULL DEFAULT 'text/plain',
    byte_size INTEGER NOT NULL CHECK (byte_size >= 0),
    sha256_hash TEXT NOT NULL,
    storage_path TEXT,
    effective_date TEXT,
    batch_code TEXT,
    day_label TEXT,
    is_duplicate INTEGER NOT NULL DEFAULT 0 CHECK (is_duplicate IN (0, 1)),
    duplicate_of_id INTEGER REFERENCES source_documents(id),
    extraction_status TEXT NOT NULL DEFAULT 'PARSED',
    content_text TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    ingested_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_source_docs_proj_hash ON source_documents(project_id, sha256_hash);
CREATE INDEX IF NOT EXISTS idx_source_docs_proj_day ON source_documents(project_id, effective_date);

CREATE TABLE IF NOT EXISTS extracted_document_pages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES source_documents(id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL CHECK (page_number >= 1),
    document_sha256 TEXT NOT NULL,
    extraction_method TEXT NOT NULL,
    extracted_text TEXT NOT NULL,
    table_json TEXT,
    coordinates_json TEXT,
    quality_indicators_json TEXT NOT NULL DEFAULT '{}',
    model_id TEXT,
    ocr_duration_ms INTEGER NOT NULL DEFAULT 0,
    warnings_json TEXT NOT NULL DEFAULT '[]',
    review_status TEXT NOT NULL DEFAULT 'OK' CHECK (review_status IN ('OK','NEEDS_REVIEW','VERIFIED','FAILED')),
    extraction_version INTEGER NOT NULL DEFAULT 1,
    source_ref TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(document_id, page_number, extraction_version)
);

CREATE TABLE IF NOT EXISTS plan_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    version_number INTEGER NOT NULL CHECK (version_number >= 1),
    status TEXT NOT NULL DEFAULT 'DRAFT' CHECK (status IN ('DRAFT','NEEDS_CLARIFICATION','AWAITING_APPROVAL','APPROVED','ACTIVE','SUPERSEDED','REJECTED','BLOCKED')),
    policy_version_id INTEGER NOT NULL REFERENCES business_policy_versions(id),
    content_hash TEXT NOT NULL,
    headcount INTEGER,
    headcount_status TEXT NOT NULL DEFAULT 'UNKNOWN',
    start_date TEXT,
    interview_date TEXT,
    offer_date TEXT,
    joining_date TEXT,
    feasibility_status TEXT NOT NULL DEFAULT 'INSUFFICIENT_INFORMATION' CHECK (feasibility_status IN ('FEASIBLE','PARTIALLY_FEASIBLE','INFEASIBLE','INSUFFICIENT_INFORMATION','SEARCH_TIMED_OUT')),
    summary_json TEXT NOT NULL DEFAULT '{}',
    change_reason TEXT,
    source_document_id INTEGER REFERENCES source_documents(id),
    approved_at TEXT,
    activated_at TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(project_id, version_number)
);

CREATE TABLE IF NOT EXISTS client_requirements (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    plan_version_id INTEGER REFERENCES plan_versions(id) ON DELETE CASCADE,
    field_key TEXT NOT NULL,
    value_json TEXT,
    requirement_type TEXT NOT NULL DEFAULT 'mandatory' CHECK (requirement_type IN ('mandatory','preference','question','constraint')),
    extraction_status TEXT NOT NULL CHECK (extraction_status IN ('KNOWN','UNKNOWN','INFERRED','UNCONFIRMED','CONFLICTED','REJECTED','HUMAN_VERIFIED')),
    source_document_id INTEGER REFERENCES source_documents(id),
    source_location TEXT,
    supporting_quote TEXT,
    confidence_estimate REAL NOT NULL DEFAULT 0.0 CHECK (confidence_estimate >= 0.0 AND confidence_estimate <= 1.0),
    validation_status TEXT NOT NULL DEFAULT 'PENDING',
    review_required INTEGER NOT NULL DEFAULT 0 CHECK (review_required IN (0, 1)),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS clarification_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    round_number INTEGER NOT NULL DEFAULT 1,
    field_key TEXT NOT NULL,
    question_text TEXT NOT NULL,
    priority TEXT NOT NULL DEFAULT 'HIGH' CHECK (priority IN ('LOW','MEDIUM','HIGH','CRITICAL')),
    status TEXT NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN','SENT','ANSWERED','CLOSED')),
    draft_id INTEGER,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS clarification_responses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    clarification_request_id INTEGER NOT NULL REFERENCES clarification_requests(id) ON DELETE CASCADE,
    source_document_id INTEGER REFERENCES source_documents(id),
    response_text TEXT NOT NULL,
    resolved_value_json TEXT,
    received_at TEXT NOT NULL,
    recorded_by TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS training_tracks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    stable_track_key TEXT NOT NULL,
    skill TEXT NOT NULL,
    is_required INTEGER NOT NULL DEFAULT 1 CHECK (is_required IN (0, 1)),
    payer TEXT NOT NULL DEFAULT 'UNKNOWN' CHECK (payer IN ('ABC','CLIENT','TRAINEE','UNKNOWN')),
    certification_required INTEGER NOT NULL DEFAULT 0 CHECK (certification_required IN (0, 1)),
    min_attendance_pct INTEGER NOT NULL DEFAULT 80,
    pass_score INTEGER NOT NULL DEFAULT 60,
    max_retests INTEGER NOT NULL DEFAULT 1,
    retest_window_days INTEGER NOT NULL DEFAULT 7,
    created_at TEXT NOT NULL,
    UNIQUE(project_id, stable_track_key)
);

CREATE TABLE IF NOT EXISTS plan_version_tracks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_version_id INTEGER NOT NULL REFERENCES plan_versions(id) ON DELETE CASCADE,
    training_track_id INTEGER NOT NULL REFERENCES training_tracks(id) ON DELETE CASCADE,
    payer TEXT NOT NULL CHECK (payer IN ('ABC','CLIENT','TRAINEE','UNKNOWN')),
    certification_required INTEGER NOT NULL DEFAULT 0 CHECK (certification_required IN (0, 1)),
    status TEXT NOT NULL DEFAULT 'PROPOSED',
    UNIQUE(plan_version_id, training_track_id)
);

CREATE TABLE IF NOT EXISTS vendors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_scope TEXT NOT NULL DEFAULT 'GLOBAL',
    vendor_code TEXT NOT NULL,
    vendor_name TEXT NOT NULL,
    city TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('classroom','online','hybrid')),
    contact_email TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(project_scope, vendor_code)
);

CREATE TABLE IF NOT EXISTS vendor_skills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    vendor_id INTEGER NOT NULL REFERENCES vendors(id) ON DELETE CASCADE,
    skill TEXT NOT NULL,
    fee_per_trainee_paise INTEGER NOT NULL CHECK (fee_per_trainee_paise >= 0),
    certification_offered INTEGER NOT NULL DEFAULT 0 CHECK (certification_offered IN (0, 1)),
    certification_fee_paise INTEGER CHECK (certification_fee_paise IS NULL OR certification_fee_paise >= 0),
    seats_per_batch INTEGER NOT NULL CHECK (seats_per_batch > 0),
    UNIQUE(vendor_id, skill)
);

CREATE TABLE IF NOT EXISTS vendor_batches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    vendor_id INTEGER NOT NULL REFERENCES vendors(id) ON DELETE CASCADE,
    skill TEXT NOT NULL,
    batch_code TEXT NOT NULL,
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    sessions_schedule TEXT NOT NULL,
    test_day TEXT,
    cert_exam_date TEXT,
    retest_day TEXT,
    seats_total INTEGER NOT NULL CHECK (seats_total > 0),
    seats_left INTEGER NOT NULL CHECK (seats_left >= 0),
    notes TEXT,
    UNIQUE(vendor_id, batch_code)
);

CREATE TABLE IF NOT EXISTS vendor_allocations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_version_id INTEGER NOT NULL REFERENCES plan_versions(id) ON DELETE CASCADE,
    training_track_id INTEGER NOT NULL REFERENCES training_tracks(id) ON DELETE CASCADE,
    vendor_id INTEGER NOT NULL REFERENCES vendors(id),
    vendor_batch_id INTEGER NOT NULL REFERENCES vendor_batches(id),
    allocated_seats INTEGER NOT NULL CHECK (allocated_seats >= 0),
    allocation_status TEXT NOT NULL CHECK (allocation_status IN ('PROPOSED','RESERVED','ACTIVE','RELEASED','REJECTED')),
    rejection_reason TEXT,
    score_metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS capacity_reservations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    plan_version_id INTEGER NOT NULL REFERENCES plan_versions(id) ON DELETE CASCADE,
    vendor_batch_id INTEGER NOT NULL REFERENCES vendor_batches(id),
    seats_reserved INTEGER NOT NULL CHECK (seats_reserved > 0),
    status TEXT NOT NULL CHECK (status IN ('PROPOSED','CONFIRMED','RELEASED')),
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trainees (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    trainee_code TEXT NOT NULL,
    full_name TEXT NOT NULL,
    normalized_name TEXT NOT NULL,
    phone TEXT,
    email TEXT,
    city TEXT,
    sourced_from TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(project_id, trainee_code)
);

CREATE INDEX IF NOT EXISTS idx_trainees_proj_norm ON trainees(project_id, normalized_name);
CREATE INDEX IF NOT EXISTS idx_trainees_proj_email ON trainees(project_id, email);

CREATE TABLE IF NOT EXISTS trainee_aliases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    trainee_id INTEGER NOT NULL REFERENCES trainees(id) ON DELETE CASCADE,
    alias_text TEXT NOT NULL,
    normalized_alias TEXT NOT NULL,
    vendor_scope TEXT NOT NULL DEFAULT 'ANY',
    source_document_id INTEGER REFERENCES source_documents(id),
    approved_by TEXT NOT NULL,
    approved_at TEXT NOT NULL,
    UNIQUE(project_id, normalized_alias, vendor_scope)
);

CREATE TABLE IF NOT EXISTS project_memberships (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    trainee_id INTEGER NOT NULL REFERENCES trainees(id) ON DELETE CASCADE,
    overall_stage TEXT NOT NULL DEFAULT 'ENROLLED' CHECK (overall_stage IN (
        'ENROLLED','IN_TRAINING','TRAINING_COMPLETE','CERTIFICATION',
        'READY_FOR_INTERVIEW','INTERVIEWED','SHORTLISTED','OFFERED','ONBOARDED',
        'DROPPED','NOT_CLEARED'
    )),
    stage_updated_at TEXT NOT NULL,
    dropout_reason TEXT,
    dropout_confirmed_by TEXT,
    dropout_confirmed_at TEXT,
    UNIQUE(project_id, trainee_id)
);

CREATE INDEX IF NOT EXISTS idx_membership_proj_stage ON project_memberships(project_id, overall_stage);

CREATE TABLE IF NOT EXISTS trainee_stage_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    trainee_id INTEGER NOT NULL REFERENCES trainees(id) ON DELETE CASCADE,
    from_stage TEXT,
    to_stage TEXT NOT NULL,
    reason TEXT NOT NULL,
    source_event_id INTEGER,
    approved_by TEXT,
    effective_at TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trainee_track_states (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    trainee_id INTEGER NOT NULL REFERENCES trainees(id) ON DELETE CASCADE,
    training_track_id INTEGER NOT NULL REFERENCES training_tracks(id) ON DELETE CASCADE,
    vendor_batch_id INTEGER REFERENCES vendor_batches(id),
    track_state TEXT NOT NULL DEFAULT 'NOT_ENROLLED' CHECK (track_state IN (
        'NOT_ENROLLED','PENDING_CONSENT','ENROLLED','ENROLMENT_ISSUE','IN_TRAINING',
        'TEST_PENDING','RETEST_PENDING','COMPLETED','CERTIFICATION_PENDING',
        'CERTIFIED','FAILED_NOT_CLEARED','DROPPED'
    )),
    enrolment_status TEXT NOT NULL DEFAULT 'PENDING' CHECK (enrolment_status IN ('PENDING','CONFIRMED','DELAYED_ISSUE','BLOCKED_CONSENT','WITHDRAWN')),
    enrolled_effective_date TEXT,
    sessions_held INTEGER NOT NULL DEFAULT 0,
    sessions_enrolled INTEGER NOT NULL DEFAULT 0,
    sessions_present INTEGER NOT NULL DEFAULT 0,
    sessions_absent INTEGER NOT NULL DEFAULT 0,
    sessions_missing INTEGER NOT NULL DEFAULT 0,
    sessions_conflicted INTEGER NOT NULL DEFAULT 0,
    attendance_pct_bp INTEGER,
    attendance_enrolled_pct_bp INTEGER,
    eligibility_status TEXT NOT NULL DEFAULT 'UNKNOWN' CHECK (eligibility_status IN ('ELIGIBLE','INELIGIBLE','UNKNOWN','BLOCKED')),
    assessment_state TEXT NOT NULL DEFAULT 'NOT_STARTED' CHECK (assessment_state IN ('NOT_STARTED','PASSED','FAILED_AWAITING_RETEST','ABSENT_AWAITING_REVIEW','RETEST_PASSED','RETEST_FAILED','RETEST_ABSENT_REVIEW','NOT_CLEARED')),
    certification_state TEXT NOT NULL DEFAULT 'NOT_REQUIRED' CHECK (certification_state IN ('NOT_REQUIRED','NOT_ELIGIBLE','ELIGIBLE','SCHEDULED','SAT_PENDING_RESULT','PASSED','FAILED','ABSENT')),
    updated_at TEXT NOT NULL,
    UNIQUE(project_id, trainee_id, training_track_id)
);

CREATE INDEX IF NOT EXISTS idx_tts_proj_track ON trainee_track_states(project_id, training_track_id);

CREATE TABLE IF NOT EXISTS training_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    training_track_id INTEGER NOT NULL REFERENCES training_tracks(id) ON DELETE CASCADE,
    vendor_batch_id INTEGER REFERENCES vendor_batches(id),
    session_date TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'HELD',
    UNIQUE(project_id, training_track_id, session_date)
);

CREATE TABLE IF NOT EXISTS attendance_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    trainee_id INTEGER NOT NULL REFERENCES trainees(id) ON DELETE CASCADE,
    training_track_id INTEGER NOT NULL REFERENCES training_tracks(id) ON DELETE CASCADE,
    vendor_batch_id INTEGER REFERENCES vendor_batches(id),
    session_date TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('PRESENT','ABSENT','MISSING_FROM_REGISTER','CONFLICTED','EXCUSED')),
    raw_status TEXT,
    source_document_id INTEGER REFERENCES source_documents(id),
    source_row_number INTEGER,
    record_state TEXT NOT NULL DEFAULT 'ACCEPTED' CHECK (record_state IN ('ACCEPTED','CONFLICTED','SUPERSEDED','OBSERVATION')),
    idempotency_key TEXT NOT NULL UNIQUE,
    effective_at TEXT NOT NULL,
    ingested_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_att_proj_trainee_track ON attendance_records(project_id, trainee_id, training_track_id, session_date);

CREATE TABLE IF NOT EXISTS assessment_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    trainee_id INTEGER NOT NULL REFERENCES trainees(id) ON DELETE CASCADE,
    training_track_id INTEGER NOT NULL REFERENCES training_tracks(id) ON DELETE CASCADE,
    attempt_number INTEGER NOT NULL CHECK (attempt_number IN (1, 2)),
    attempt_type TEXT NOT NULL CHECK (attempt_type IN ('PRIMARY','RETEST')),
    exam_date TEXT NOT NULL,
    score INTEGER CHECK (score IS NULL OR (score >= 0 AND score <= 100)),
    raw_score TEXT,
    outcome TEXT NOT NULL CHECK (outcome IN ('PASS','FAIL','ABSENT','EXCUSED_ABSENCE','INVALID','PENDING_REVIEW','UNREPORTED')),
    source_document_id INTEGER REFERENCES source_documents(id),
    idempotency_key TEXT NOT NULL UNIQUE,
    ingested_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS certification_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    trainee_id INTEGER NOT NULL REFERENCES trainees(id) ON DELETE CASCADE,
    training_track_id INTEGER NOT NULL REFERENCES training_tracks(id) ON DELETE CASCADE,
    exam_date TEXT,
    status TEXT NOT NULL CHECK (status IN ('NOT_REQUIRED','NOT_ELIGIBLE','ELIGIBLE','SCHEDULED','SAT_PENDING_RESULT','PASSED','FAILED','ABSENT')),
    sat_exam INTEGER NOT NULL DEFAULT 0 CHECK (sat_exam IN (0, 1)),
    fee_charged INTEGER NOT NULL DEFAULT 0 CHECK (fee_charged IN (0, 1)),
    source_document_id INTEGER REFERENCES source_documents(id),
    updated_at TEXT NOT NULL,
    UNIQUE(project_id, trainee_id, training_track_id)
);

CREATE TABLE IF NOT EXISTS consent_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    trainee_id INTEGER NOT NULL REFERENCES trainees(id) ON DELETE CASCADE,
    training_track_id INTEGER NOT NULL REFERENCES training_tracks(id) ON DELETE CASCADE,
    plan_version_id INTEGER REFERENCES plan_versions(id),
    status TEXT NOT NULL CHECK (status IN ('PENDING','CONSENT_GIVEN','CONSENT_REFUSED','CONSENT_WITHDRAWN','UNCONFIRMED_QUESTION','UNDECIDED','CONDITIONAL')),
    channel TEXT NOT NULL,
    quote TEXT,
    source_document_id INTEGER REFERENCES source_documents(id),
    effective_at TEXT NOT NULL,
    ingested_at TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS update_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    run_id TEXT,
    canonical_event_key TEXT NOT NULL UNIQUE,
    event_type TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    entity_id TEXT,
    raw_entity_ref TEXT,
    effective_at TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    certainty TEXT NOT NULL CHECK (certainty IN ('CONFIRMED','UNCONFIRMED','HYPOTHETICAL','FUTURE','RUMOUR','CONFLICTED')),
    event_state TEXT NOT NULL CHECK (event_state IN ('RECEIVED','UNCONFIRMED','CONFLICTED','VALIDATED','NEEDS_REVIEW','APPROVED','APPLIED','REJECTED','SUPERSEDED')),
    confidence_estimate REAL NOT NULL DEFAULT 0.0,
    review_required INTEGER NOT NULL DEFAULT 0 CHECK (review_required IN (0, 1)),
    source_document_id INTEGER REFERENCES source_documents(id),
    ingested_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_proj_type ON update_events(project_id, event_type, event_state);

CREATE TABLE IF NOT EXISTS event_evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id INTEGER NOT NULL REFERENCES update_events(id) ON DELETE CASCADE,
    source_document_id INTEGER NOT NULL REFERENCES source_documents(id) ON DELETE CASCADE,
    source_location TEXT,
    supporting_quote TEXT NOT NULL,
    verified_in_source INTEGER NOT NULL DEFAULT 0 CHECK (verified_in_source IN (0, 1))
);

CREATE TABLE IF NOT EXISTS contact_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    trainee_id INTEGER NOT NULL REFERENCES trainees(id) ON DELETE CASCADE,
    direction TEXT NOT NULL CHECK (direction IN ('OUTBOUND','INBOUND')),
    channel TEXT NOT NULL,
    delivery_status TEXT NOT NULL CHECK (delivery_status IN ('SENT','DELIVERED','NO_REPLY','REPLIED','FAILED')),
    summary TEXT,
    source_document_id INTEGER REFERENCES source_documents(id),
    effective_at TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    incident_key TEXT NOT NULL,
    trainee_id INTEGER REFERENCES trainees(id) ON DELETE CASCADE,
    training_track_id INTEGER REFERENCES training_tracks(id) ON DELETE CASCADE,
    rule_id TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('INFO','LOW','MEDIUM','HIGH','CRITICAL')),
    title TEXT NOT NULL,
    facts_json TEXT NOT NULL DEFAULT '{}',
    suggested_action TEXT,
    status TEXT NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN','ACKNOWLEDGED','RESOLVED','DISMISSED')),
    resolution_evidence TEXT,
    created_at TEXT NOT NULL,
    last_evaluated_at TEXT NOT NULL,
    resolved_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_alerts_proj_status ON alerts(project_id, status, incident_key);

CREATE TABLE IF NOT EXISTS message_drafts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    purpose TEXT NOT NULL,
    recipient_role TEXT NOT NULL,
    recipient_ref TEXT,
    recipient_name TEXT,
    recipient_contact TEXT,
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    supporting_fact_ids_json TEXT NOT NULL DEFAULT '[]',
    related_alert_id INTEGER REFERENCES alerts(id),
    related_event_id INTEGER REFERENCES update_events(id),
    content_hash TEXT NOT NULL,
    approval_status TEXT NOT NULL DEFAULT 'DRAFTED' CHECK (approval_status IN ('DRAFTED','APPROVED','REJECTED','NEEDS_REAPPROVAL')),
    dispatch_status TEXT NOT NULL DEFAULT 'NOT_SENT' CHECK (dispatch_status IN ('NOT_SENT','QUEUED','SIMULATED_OUTBOX','SENT','FAILED','DELIVERY_UNKNOWN')),
    inference_mode TEXT NOT NULL DEFAULT 'deterministic_template',
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS approvals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    target_version TEXT,
    content_hash TEXT NOT NULL,
    reviewer_name TEXT NOT NULL,
    reviewer_role TEXT NOT NULL CHECK (reviewer_role IN ('COORDINATOR','ACCOUNT_LEAD','ADMIN')),
    decision TEXT NOT NULL CHECK (decision IN ('APPROVED','REJECTED','CHANGES_REQUESTED')),
    comments TEXT,
    evidence_json TEXT NOT NULL DEFAULT '{}',
    decided_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS financial_ledger_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    trainee_id INTEGER REFERENCES trainees(id),
    training_track_id INTEGER NOT NULL REFERENCES training_tracks(id),
    vendor_allocation_id INTEGER REFERENCES vendor_allocations(id),
    plan_version_id INTEGER NOT NULL REFERENCES plan_versions(id),
    payer TEXT NOT NULL CHECK (payer IN ('ABC','CLIENT','TRAINEE','PROVISIONAL')),
    currency TEXT NOT NULL DEFAULT 'INR',
    amount_paise INTEGER NOT NULL,
    charge_type TEXT NOT NULL CHECK (charge_type IN ('TRAINING_FEE','CERTIFICATION_FEE','RETEST_FEE','ADJUSTMENT')),
    charge_status TEXT NOT NULL CHECK (charge_status IN ('FORECAST','PROPOSED','COMMITTED','INCURRED','ADJUSTED','REVERSED')),
    effective_at TEXT NOT NULL,
    supporting_event_id INTEGER REFERENCES update_events(id),
    approval_id INTEGER REFERENCES approvals(id),
    notes TEXT,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ledger_proj_status ON financial_ledger_entries(project_id, charge_status, payer);

CREATE TABLE IF NOT EXISTS review_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    category TEXT NOT NULL CHECK (category IN (
        'AMBIGUOUS_IDENTITY','CONFLICTING_RECORD','LOW_CONFIDENCE','UNCERTAIN_EVENT',
        'POLICY_AMBIGUITY','DROPOUT_CONFIRMATION','VENDOR_ISSUE','OCR_REVIEW',
        'UNSUPPORTED_DOCUMENT','PROMPT_INJECTION','PLAN_CHANGE','PENDING_INFERENCE'
    )),
    severity TEXT NOT NULL CHECK (severity IN ('LOW','MEDIUM','HIGH','CRITICAL')),
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    entity_type TEXT,
    entity_id TEXT,
    source_document_id INTEGER REFERENCES source_documents(id),
    evidence_quote TEXT,
    options_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN','RESOLVED','DISMISSED')),
    resolution_json TEXT,
    resolved_by TEXT,
    resolved_role TEXT,
    resolved_at TEXT,
    idempotency_key TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_review_proj_status ON review_items(project_id, status);

CREATE TABLE IF NOT EXISTS processing_jobs (
    id TEXT PRIMARY KEY,
    project_id INTEGER REFERENCES projects(id) ON DELETE CASCADE,
    job_type TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN (
        'NEW','QUEUED','IN_PROGRESS','NEEDS_CLARIFICATION','NEEDS_REVIEW',
        'AWAITING_APPROVAL','BLOCKED','COMPLETED','FAILED_RETRYABLE','FAILED_PERMANENT'
    )),
    progress_pct INTEGER NOT NULL DEFAULT 0 CHECK (progress_pct >= 0 AND progress_pct <= 100),
    current_step TEXT,
    next_required_action TEXT,
    request_idempotency_key TEXT UNIQUE,
    result_json TEXT,
    error_category TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS run_logs (
    id TEXT PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    job_id TEXT REFERENCES processing_jobs(id),
    run_type TEXT NOT NULL,
    project_date TEXT NOT NULL,
    plan_version_id INTEGER REFERENCES plan_versions(id),
    status TEXT NOT NULL,
    documents_total INTEGER NOT NULL DEFAULT 0,
    documents_processed INTEGER NOT NULL DEFAULT 0,
    documents_duplicate INTEGER NOT NULL DEFAULT 0,
    documents_quarantined INTEGER NOT NULL DEFAULT 0,
    events_created INTEGER NOT NULL DEFAULT 0,
    events_applied INTEGER NOT NULL DEFAULT 0,
    reviews_opened INTEGER NOT NULL DEFAULT 0,
    alerts_opened INTEGER NOT NULL DEFAULT 0,
    drafts_created INTEGER NOT NULL DEFAULT 0,
    summary_json TEXT NOT NULL DEFAULT '{}',
    started_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS agent_traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    project_id INTEGER REFERENCES projects(id) ON DELETE CASCADE,
    job_id TEXT,
    processing_stage TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    agent_version TEXT NOT NULL DEFAULT '1.0.0',
    model_id TEXT NOT NULL,
    model_digest TEXT,
    prompt_version TEXT,
    schema_version TEXT,
    input_reference TEXT,
    input_summary TEXT,
    output_reference TEXT,
    output_json TEXT,
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    validation_results_json TEXT NOT NULL DEFAULT '[]',
    confidence_indicators_json TEXT NOT NULL DEFAULT '{}',
    retry_count INTEGER NOT NULL DEFAULT 0,
    processing_status TEXT NOT NULL,
    human_review_required INTEGER NOT NULL DEFAULT 0 CHECK (human_review_required IN (0, 1)),
    cache_hit INTEGER NOT NULL DEFAULT 0 CHECK (cache_hit IN (0, 1)),
    is_live_llm INTEGER NOT NULL DEFAULT 0 CHECK (is_live_llm IN (0, 1)),
    execution_duration_ms INTEGER NOT NULL DEFAULT 0,
    error_category TEXT,
    error_message TEXT,
    timestamp TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_traces_proj_ts ON agent_traces(project_id, timestamp DESC);

CREATE TABLE IF NOT EXISTS inference_cache (
    cache_key TEXT PRIMARY KEY,
    source_hash TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_digest TEXT NOT NULL DEFAULT '',
    prompt_version TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    context_hash TEXT NOT NULL,
    params_hash TEXT NOT NULL,
    policy_version TEXT NOT NULL DEFAULT '',
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rule_evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    plan_version_id INTEGER REFERENCES plan_versions(id) ON DELETE CASCADE,
    rule_id TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN ('PASSED','FAILED','UNKNOWN','NOT_APPLICABLE')),
    severity TEXT NOT NULL,
    explanation TEXT NOT NULL,
    evaluated_facts_json TEXT NOT NULL DEFAULT '{}',
    source_reference TEXT,
    required_next_action TEXT,
    evaluated_at TEXT NOT NULL
);
