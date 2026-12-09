export type NavSection =
  | 'overview'
  | 'brief-plan'
  | 'daily-execution'
  | 'plan-changes'
  | 'human-review'
  | 'drafts-approvals'
  | 'ledger'
  | 'trace-eval'
  | 'settings';

export type ReviewerRole = 'COORDINATOR' | 'ACCOUNT_LEAD' | 'ADMIN';

export interface ReviewerIdentity {
  name: string;
  role: ReviewerRole;
  label: string;
}

export const LOCAL_REVIEWERS: ReviewerIdentity[] = [
  { name: 'Neha Kapoor', role: 'COORDINATOR', label: 'Neha Kapoor (Coordinator)' },
  { name: 'Vikram Sethi', role: 'ACCOUNT_LEAD', label: 'Vikram Sethi (Account Lead)' },
];

export interface HealthResponse {
  ok: boolean;
  service: string;
  version: string;
  database_ok: boolean;
  ollama_status: string;
  ollama_version?: string | null;
  text_model: string;
  fallback_model?: string;
  ocr_model: string;
  planner_model?: string;
  extractor_model?: string;
  drafter_model?: string;
  text_model_ready: boolean;
  fallback_model_ready?: boolean;
  ocr_model_ready: boolean;
  planner_model_ready?: boolean;
  extractor_model_ready?: boolean;
  drafter_model_ready?: boolean;
  model_verification_status?: string;
  applied_models?: Record<string, string>;
  saved_preferences?: Record<string, string>;
  verified_configuration?: Record<string, string>;
  effective_configuration?: Record<string, string>;
  pending_configuration?: Record<string, string>;
  active_job_configuration?: Record<string, Record<string, unknown>>;
  unverified_preferences?: Record<string, string>;
  model_validation_errors?: string[];
  think_mode?: boolean;
  cloud_enabled: boolean;
  auto_send_enabled: boolean;
  hardware_mode: string;
  resource_preset?: string;
  text_context_length?: number;
  low_memory_context_length?: number;
  effective_text_context_length?: number;
  ocr_context_length?: number;
  ocr_max_output_tokens?: number;
  ollama_max_loaded_models?: number;
  ollama_num_parallel?: number;
  max_concurrent_inference?: number;
  gpu_offload_active?: boolean;
  loaded_models?: Array<Record<string, unknown>>;
  in_flight?: Record<string, unknown>;
  error?: string | null;
  recovery_hint?: string | null;
  env_overridden_keys?: string[];
  hardware?: {
    os?: string;
    cpu_count?: number;
    total_ram_gb?: number;
    available_ram_gb?: number;
    used_ram_pct?: number;
    gpu_detected?: boolean;
    gpu_name?: string;
    gpu_vram_mb?: number;
    ollama_installed?: boolean;
    tesseract_installed?: boolean;
  };
}

export interface DiscoveredModel {
  name: string;
  digest: string;
  size_bytes: number;
  size_gb: number;
  modified_at?: string;
  family?: string | null;
  parameter_size?: string | null;
  quantization_level?: string | null;
  native_context_length?: number | null;
  capabilities: string[];
  supports_thinking: boolean;
  supports_vision: boolean;
  supports_tools: boolean;
  is_embedding_only: boolean;
  is_ocr_only: boolean;
  compatible_text: boolean;
  compatible_fallback: boolean;
  compatible_ocr: boolean;
  text_incompatibility_reason?: string | null;
  ocr_incompatibility_reason?: string | null;
  loaded: boolean;
  size_vram_bytes?: number;
  estimated_ram_gb?: number | null;
  ram_warning?: string | null;
}

export interface ParameterMeta {
  label: string;
  group: string;
  type: 'int' | 'float' | 'bool' | 'string' | 'select' | string;
  min?: number;
  max?: number;
  step?: number;
  default?: unknown;
  options?: string[];
  description?: string;
  requires_ollama_restart?: boolean;
  restart_required?: boolean;
  advanced?: boolean;
  low_memory_note?: string;
}

export interface AvailableVendorBatch {
  vendor_batch_id: number;
  batch_code: string;
  skill: string;
  start_date: string;
  end_date: string;
  sessions_schedule: string;
  test_day?: string | null;
  seats_total: number;
  seats_left: number;
  seats_reserved: number;
  seats_remaining: number;
  notes?: string | null;
  vendor_id: number;
  vendor_code: string;
  vendor_name: string;
  city: string;
  mode: string;
  fee_per_trainee_paise: number;
  certification_offered: number;
  certification_fee_paise: number;
  cert_exam_date?: string | null;
  eligibility_status?: 'ELIGIBLE' | 'ELIGIBLE_WITH_SPLIT' | 'CONDITIONAL' | 'INELIGIBLE' | 'REQUIRES_CLARIFICATION' | string;
  eligible_for_single_switch?: boolean;
  eligibility_reasons?: string[];
  soft_warnings?: string[];
}

export interface RequirementRevision {
  id: number;
  project_id: number;
  plan_version_id: number | null;
  field_key: string;
  ai_original_value?: unknown;
  previous_value?: unknown;
  prior_value?: unknown;
  new_value?: unknown;
  previous_status?: string;
  new_status?: string;
  source_type: string;
  merge_decision?: string;
  supporting_evidence?: string;
  evidence_quote?: string;
  reason?: string;
  reviewer_name?: string;
  reviewer_role?: string;
  changed_by?: string;
  changed_role?: string;
  created_at: string;
}

export interface ProjectListItem {
  id: number;
  client_id: number;
  client_name: string;
  primary_contact_name: string;
  primary_contact_email: string;
  project_code: string;
  title: string;
  location: string;
  status: string;
  simulated_date: string;
  active_plan_version_id: number | null;
  active_version_number: number | null;
  trainee_count: number;
  open_alerts: number;
  open_reviews: number;
}

export interface PayerBreakdown {
  incurred_paise: number;
  incurred_display?: string;
  committed_paise?: number;
  committed_display?: string;
  forecast_paise?: number;
  proposed_paise?: number;
  training_paise?: number;
  certification_paise?: number;
  total_paise?: number;
  display?: string;
}

export interface JobProgressMeta {
  stage?: string;
  detail?: string;
  pct?: number;
  completed_stages?: string[];
  elapsed_ms?: number;
  model_id?: string | null;
  cache_hit?: boolean;
  inference_mode?: string | null;
  budget?: {
    max_calls?: number;
    calls_used?: number;
    max_repairs?: number;
    repairs_used?: number;
    elapsed_sec?: number;
  };
}

export interface ProcessingJob {
  id: string;
  project_id: number | null;
  job_type: string;
  status: 'QUEUED' | 'IN_PROGRESS' | 'COMPLETED' | 'FAILED_RETRYABLE' | 'FAILED_PERMANENT' | 'CANCELLED' | string;
  progress_pct: number;
  current_step: string;
  progress?: JobProgressMeta | null;
  next_required_action?: string | null;
  request_idempotency_key?: string | null;
  caller_idempotency_key?: string | null;
  payload_hash?: string | null;
  result: Record<string, unknown> | null;
  error_category?: string | null;
  error_message?: string | null;
  created_at: string;
  updated_at: string;
}

export interface TrackProgress {
  id: number;
  skill: string;
  payer: string;
  certification_required: number;
  enrolled_count: number;
  passed_count: number;
  retest_count: number;
  certified_count: number;
  ineligible_count: number;
  sessions_held: number;
}

export interface RunLogItem {
  id: string;
  project_date: string;
  status: string;
  documents_processed: number;
  documents_duplicate: number;
  documents_quarantined: number;
  events_created: number;
  reviews_opened: number;
  alerts_opened: number;
  drafts_created: number;
  started_at: string;
  completed_at: string | null;
  summary: Record<string, unknown>;
}

export interface PlanReadiness {
  requirement_completeness?: string;
  vendor_skill_feasibility?: string;
  capacity_feasibility?: string;
  schedule_feasibility?: string;
  certification_feasibility?: string;
  payer_feasibility?: string;
  consent_completeness?: string;
  financial_authorization?: string;
  overall_readiness?: string;
  provisional_feasibility?: string;
  blocking_reasons?: string[];
}

export interface PlanVersionSummary {
  id: number;
  project_id?: number;
  version_number: number;
  status: string;
  feasibility_status: string;
  content_hash: string;
  headcount: number | null;
  headcount_status?: string;
  headcount_qualification?: 'EXACT' | 'APPROXIMATE' | 'RANGE' | 'UNKNOWN' | string;
  readiness?: PlanReadiness;
  delivery_mode?: string;
  location?: string;
  start_date: string | null;
  interview_date: string | null;
  offer_date: string | null;
  joining_date: string | null;
  change_reason?: string;
  created_at?: string;
  activated_at?: string | null;
  summary?: Record<string, unknown>;
  tracks?: PlanTrackItem[];
  rule_evaluations?: RuleEvaluationItem[];
  allocations?: PlanAllocationItem[];
  rejected_options?: RejectedOptionItem[];
}

export interface PlanTrackItem {
  id?: number;
  training_track_id?: number;
  skill: string;
  payer: string;
  certification_required: number | boolean | null;
  certification_status?: string;
  certification_scope?: string;
  requirement_scope?: string;
  delivery_mode?: string;
  batch_code?: string;
  vendor_code?: string;
  vendor_name?: string;
  start_date?: string;
  end_date?: string;
  sessions_schedule?: string;
  fee_per_trainee_paise?: number;
  total_training_fee_paise?: number;
  cert_fee_paise?: number;
  certification_fee_paise?: number;
  seats_allocated?: number;
  allocation_status?: string;
  allocations?: Array<{
    vendor_allocation_id?: number;
    vendor_batch_id?: number;
    vendor_code?: string;
    vendor_name?: string;
    batch_code?: string;
    allocated_seats?: number;
    fee_per_trainee_paise?: number;
    certification_fee_paise?: number;
    start_date?: string;
    end_date?: string;
    sessions_schedule?: string;
    city?: string;
    mode?: string;
    allocation_status?: string;
  }>;
  status?: string;
  change_type?: string;
}

export interface PlanAllocationItem {
  skill: string;
  vendor_code: string;
  vendor_name: string;
  batch_code: string;
  seats_allocated: number;
  seats_left: number;
  fee_per_trainee_paise: number;
  cert_fee_paise: number;
  start_date: string;
  end_date: string;
  sessions_schedule: string;
  mode: string;
  city: string;
}

export interface RejectedOptionItem {
  skill: string;
  vendor_code: string;
  vendor_name?: string;
  batch_code?: string;
  reasons?: string[];
  rejection_reasons?: string[];
}

export interface RuleEvaluationItem {
  id?: number;
  rule_id: string;
  rule_name?: string;
  outcome: 'PASSED' | 'FAILED' | 'WARNING' | 'UNKNOWN' | string;
  message?: string;
  explanation?: string;
  subject_ref?: string;
  policy_version?: string;
}

export interface ProjectOverview {
  project: ProjectListItem;
  active_plan: PlanVersionSummary | null;
  latest_plan: PlanVersionSummary | null;
  trainee_count: number;
  stage_counts: Record<string, number>;
  track_progress: TrackProgress[];
  proposed_tracks?: Array<Record<string, unknown>>;
  open_alerts: number;
  open_reviews: number;
  pending_drafts: number;
  pending_approvals: number;
  financial: {
    total_incurred_paise: number;
    total_incurred_display: string;
    total_committed_paise?: number;
    total_committed_display?: string;
    total_forecast_paise: number;
    total_forecast_display?: string;
    total_proposed_paise: number;
    total_proposed_display?: string;
    abc_exceeds_threshold: boolean;
    reconciled: boolean;
    arithmetic_reconciled?: boolean;
    budget_aligned?: boolean;
    incurred_exceeds_forecast?: boolean;
    budget_discrepancy_notes?: string[];
    by_payer: Record<string, PayerBreakdown>;
  };
  recent_runs: RunLogItem[];
  completed_dates: string[];
}

export interface TemporalMetadata {
  original_text?: string;
  normalized_date?: string | null;
  interval_start?: string | null;
  interval_end?: string | null;
  precision?: string;
  milestone_type?: string;
  uncertainty_status?: string;
  document_date?: string | null;
  evidence_quote?: string;
}

export interface ClientRequirement {
  id: number;
  plan_version_id: number;
  field_key: string;
  value: unknown;
  ai_original_value?: unknown;
  extraction_status: string;
  source_document_id: number | null;
  source_location: string;
  supporting_quote: string;
  confidence_estimate: number | null;
  temporal_metadata?: TemporalMetadata | null;
  reconciliation_action?: string | null;
  last_edited_by?: string | null;
  edit_reason?: string | null;
}

export interface ClarificationItem {
  id: number;
  round_number: number;
  field_key: string;
  question: string;
  question_text?: string;
  reason?: string;
  track_skill?: string;
  severity: string;
  priority?: string;
  status: string;
  answer_text?: string | null;
  evidence_text?: string | null;
  answered_by?: string | null;
}

export interface ExtractedPage {
  id: number;
  document_id: number;
  page_number: number;
  extraction_method: string;
  extracted_text: string;
  review_status: string;
  quality_indicators: Record<string, unknown>;
  warnings: string[];
  model_id?: string;
  duration_ms?: number;
}

export interface BriefPlanData {
  versions: PlanVersionSummary[];
  active?: PlanVersionSummary | null;
  proposed?: PlanVersionSummary | null;
  active_version?: PlanVersionSummary | null;
  proposed_version?: PlanVersionSummary | null;
  diff?: {
    added_tracks: string[];
    removed_tracks: string[];
    changed_tracks: Array<Record<string, unknown>>;
    unchanged_tracks: string[];
    trainee_impacts?: Array<Record<string, unknown>>;
  } | null;
  requirements: ClientRequirement[];
  clarifications: ClarificationItem[];
  revisions?: RequirementRevision[];
  available_batches_by_skill?: Record<string, AvailableVendorBatch[]>;
  brief_documents: Array<{
    id: number;
    filename: string;
    logical_name: string;
    doc_type: string;
    mime_type: string;
    byte_size: number;
    sha256_hash: string;
    extraction_status: string;
    content_text: string;
    ingested_at: string;
  }>;
  extracted_pages: ExtractedPage[];
}

export interface TraineeTrackState {
  id: number;
  training_track_id: number;
  vendor_batch_id?: number | null;
  batch_code?: string | null;
  vendor_name?: string | null;
  assigned_fee_paise?: number | null;
  exact_fee_paise?: number | null;
  enrolled_effective_date?: string | null;
  enrolment_state_hash?: string;
  skill: string;
  payer: string;
  certification_required: number;
  enrolment_state?: string;
  enrolment_status?: string;
  sessions_held: number;
  sessions_present: number;
  sessions_late?: number;
  sessions_absent: number;
  sessions_missing: number;
  sessions_conflicted: number;
  attendance_pct_bp?: number | null;
  attendance_pct_held_bp?: number | null;
  eligibility_status: string;
  assessment_state: string;
  certification_state: string;
  consent_status: string;
}

export interface TraineeRow {
  id: number;
  trainee_code: string;
  full_name: string;
  phone: string;
  email: string;
  city: string;
  sourced_from: string;
  overall_stage: string;
  stage_updated_at: string;
  dropout_reason: string | null;
  dropout_confirmed_by: string | null;
  tracks: TraineeTrackState[];
  assessments: Array<{
    id: number;
    skill: string;
    attempt_number: number;
    exam_date: string;
    score: number | null;
    raw_value: string;
    outcome: string;
    notes?: string;
  }>;
  open_alerts: Array<{
    id: number;
    rule_id: string;
    severity: string;
    title: string;
  }>;
  consents: Record<string, { status: string; quote: string }>;
}

export interface TraineeDetail extends Omit<TraineeRow, 'consents'> {
  dropout_confirmed_at: string | null;
  consents: Array<{
    id: number;
    skill: string;
    status: string;
    quote?: string | null;
    raw_quote?: string | null;
    effective_at?: string | null;
  }>;
  attendance: Array<{
    id: number;
    skill: string;
    session_date: string;
    status: string;
    raw_status: string;
    raw_name: string;
    source_filename: string;
    notes: string;
  }>;
  contacts: Array<{
    id: number;
    direction: string;
    channel: string;
    effective_at: string;
    summary: string;
  }>;
  stage_history: Array<{
    id: number;
    from_stage: string | null;
    to_stage: string;
    reason: string;
    triggered_by: string;
    created_at: string;
  }>;
  aliases: Array<{
    id: number;
    alias_text: string;
    approved_by: string;
    created_at: string;
  }>;
  open_reviews?: Array<{
    id: number;
    category: string;
    severity: string;
    title: string;
    description: string;
    evidence_quote?: string | null;
    created_at: string;
  }>;
  ledger?: Array<{
    id: number;
    skill: string;
    payer: string;
    amount_paise: number;
    charge_type: string;
    charge_status: string;
    effective_at: string;
    notes?: string;
  }>;
  timeline?: Array<{
    date: string;
    type: string;
    skill?: string | null;
    status?: string | null;
    title: string;
    detail?: string;
    source?: string | null;
  }>;
  summary?: {
    overall_attendance_pct?: number | null;
    total_sessions_held?: number;
    total_sessions_present?: number;
    total_sessions_absent?: number;
    tracks_total?: number;
    tracks_passed?: number;
    open_alerts_count?: number;
    open_reviews_count?: number;
    incurred_paise?: number;
    retests_used?: number;
  };
}

export interface UpdateEventItem {
  id: number;
  event_type: string;
  certainty: string;
  effective_date: string;
  raw_subject: string;
  summary: string;
  source_filename: string | null;
  supporting_quote: string | null;
  confidence_estimate: number | null;
  payload: Record<string, unknown>;
}

export interface AlertItem {
  id: number;
  trainee_id: number | null;
  trainee_code?: string;
  full_name?: string;
  rule_id: string;
  severity: string;
  status: string;
  title: string;
  description: string;
  suggested_action: string;
  created_at: string;
}

export interface ReviewItem {
  id: number;
  project_id: number;
  trainee_id: number | null;
  category: string;
  category_label?: string;
  applicable_rule?: string;
  severity: string;
  status: string;
  title: string;
  description: string;
  evidence_quote: string | null;
  source_document_id: number | null;
  source_filename?: string | null;
  suggested_actions?: string[];
  options?: Array<{ action: string; label?: string; description?: string; payload?: Record<string, unknown> }>;
  trainee_snapshot?: {
    trainee_id: number;
    trainee_code: string;
    full_name: string;
    overall_stage: string;
    open_alerts?: number;
    tracks?: Array<Record<string, unknown>>;
    assessments?: Array<Record<string, unknown>>;
  } | null;
  payload?: Record<string, unknown>;
  resolution_action: string | null;
  resolved_by: string | null;
  resolved_role: string | null;
  resolved_at: string | null;
  resolution_comments: string | null;
  created_at: string;
}

export interface MessageDraftItem {
  id: number;
  project_id: number;
  purpose: string;
  recipient_role: string;
  recipient_ref: string;
  recipient_name: string;
  recipient_contact: string;
  subject: string;
  body: string;
  content_hash: string;
  approval_status: string;
  dispatch_status: string;
  supporting_fact_ids: string[];
  inference_mode: string;
  created_at: string;
  updated_at: string;
  dispatched_at: string | null;
}

export interface ApprovalItem {
  id: number;
  project_id: number;
  target_type: string;
  target_id: string;
  content_hash: string;
  decision: string;
  reviewer_name: string;
  reviewer_role: string;
  comments: string;
  created_at: string;
}

export interface FinancialSummary {
  total_incurred_paise: number;
  total_incurred_display: string;
  total_committed_paise?: number;
  total_committed_display?: string;
  total_forecast_paise: number;
  total_forecast_display?: string;
  total_proposed_paise: number;
  total_proposed_display?: string;
  forecast_plan_version_id?: number | null;
  proposed_plan_version_id?: number | null;
  abc_threshold_paise: number;
  abc_exceeds_threshold: boolean;
  reconciled: boolean;
  arithmetic_reconciled?: boolean;
  budget_aligned?: boolean;
  incurred_exceeds_forecast?: boolean;
  budget_discrepancy_notes?: string[];
  reconciliation_notes?: string[];
  by_payer: Record<string, PayerBreakdown>;
  by_track: Array<Record<string, unknown>>;
  by_vendor: Array<Record<string, unknown>>;
  by_trainee: Array<Record<string, unknown>>;
  entries: Array<{
    id: number;
    entry_type?: string;
    cost_category?: string;
    charge_type?: string;
    charge_status?: string;
    plan_version_id?: number | null;
    included_in_summary?: boolean;
    payer: string;
    amount_paise: number;
    skill?: string;
    vendor_code?: string;
    trainee_code?: string;
    trainee_name?: string;
    full_name?: string;
    effective_at?: string;
    effective_date?: string;
    notes?: string;
    note?: string;
    idempotency_key: string;
    created_at: string;
  }>;
}

export interface AgentTraceItem {
  id: number;
  run_id: string;
  project_id: number | null;
  processing_stage: string;
  agent_name: string;
  agent_version: string;
  model_id: string;
  model_digest: string;
  prompt_version: string;
  schema_version: string;
  input_reference: string;
  input_summary: string;
  output_payload: unknown;
  tool_calls: Array<Record<string, unknown>>;
  validation_results: Array<Record<string, unknown>>;
  confidence_indicators: Record<string, unknown>;
  retry_count: number;
  processing_status: string;
  human_review_required: number;
  cache_hit: number;
  is_live_llm: number;
  execution_duration_ms: number;
  execution_mode?: string;
  thinking_enabled?: number | boolean | null;
  context_length?: number | null;
  max_output_tokens?: number | null;
  params_used?: Record<string, unknown>;
  error_category: string | null;
  error_message: string | null;
  timestamp?: string;
  created_at: string;
}

export interface TraceListResponse {
  total: number;
  items: AgentTraceItem[];
  limit: number;
  offset: number;
}

export interface ConsentSummary {
  skill: string;
  active_trainees?: number;
  history_count?: number;
  counts: Record<string, number>;
  details: Array<{
    trainee_id: number;
    trainee_code: string;
    full_name: string;
    overall_stage?: string;
    status: string;
    quote: string | null;
    effective_at?: string | null;
    channel?: string | null;
  }>;
  history?: Array<Record<string, unknown>>;
}

export interface EvaluationReport {
  generated_at: string;
  platform?: string;
  ollama_live_status: string;
  requested_models?: string[] | null;
  memory_snapshot?: {
    current_rss_mb?: number | null;
    peak_working_set_mb?: number | null;
    memory_method?: string;
  };
  summary: {
    total_cases: number;
    deterministic_total?: number;
    passed: number;
    failed: number;
    skipped_live_ollama: number;
    pass_rate_executed_pct: number;
    live_llm_status?: string;
    real_ocr_status?: string;
  };
  cases: Array<{
    id: string;
    category: string;
    title: string;
    mode: string;
    status: string;
    duration_ms: number;
    details: string;
  }>;
  live_llm_eval?: {
    execution_status: string;
    reason?: string;
    configured_primary_model?: string;
    configured_fallback_model?: string;
    not_installed_models?: string[];
    models_evaluated?: Array<{
      model: string;
      model_digest?: string;
      tasks_passed: number;
      tasks_total: number;
      mean_field_accuracy: number;
      total_duration_ms: number;
      use_cache?: boolean;
      tasks?: Array<Record<string, unknown>>;
    }>;
    model_comparison?: {
      models: Array<Record<string, unknown>>;
      note?: string;
    } | null;
  };
  real_ocr_eval?: {
    ocr_model?: string;
    execution_status: string;
    native_pdf_pages_verified?: string;
    measured_ocr_pages?: number;
    mean_cer?: number | null;
    mean_wer?: number | null;
    mean_critical_field_accuracy?: number | null;
    fixture_results?: Array<Record<string, unknown>>;
  };
  ocr_eval?: {
    execution_status?: string;
    measured_ocr_pages?: number;
    mean_cer?: number | null;
    mean_wer?: number | null;
    mean_critical_field_accuracy?: number | null;
    synthetic_cases?: Array<{
      name: string;
      method: string;
      cer: number;
      wer: number;
      status: string;
    }>;
  };
  scale_benchmarks?: Array<{
    trainees: number;
    seed_ms: number;
    attendance_ingest_ms: number;
    recalc_ms: number;
    paginated_query_ms: number;
    ledger_reconcile_ms: number;
    db_size_kb: number;
    current_rss_mb?: number | null;
    peak_working_set_mb?: number | null;
    rss_mb: number | null;
    memory_method?: string;
    note: string;
  }>;
}

export function formatInrPaise(paise: number | null | undefined): string {
  const n = typeof paise === 'number' && Number.isFinite(paise) ? paise : 0;
  const rupees = n / 100;
  const isWhole = n % 100 === 0;
  return `₹${rupees.toLocaleString('en-IN', {
    minimumFractionDigits: isWhole ? 0 : 2,
    maximumFractionDigits: 2,
  })}`;
}

export function formatStageLabel(stage: string): string {
  return (stage || 'UNKNOWN').replace(/_/g, ' ');
}

export function stageToneClass(stage: string): string {
  switch (stage) {
    case 'READY_FOR_INTERVIEW':
    case 'TRAINING_COMPLETE':
    case 'CERTIFIED':
    case 'PASSED':
    case 'PASS':
    case 'RETEST_PASSED':
    case 'APPROVED':
    case 'ACTIVE':
    case 'COMPLETED':
    case 'SIMULATED_OUTBOX':
    case 'CONSENT_GIVEN':
    case 'EXPLICIT_YES':
    case 'FEASIBLE':
    case 'KNOWN':
    case 'HUMAN_VERIFIED':
    case 'CONFIRMED':
    case 'RESOLVED':
    case 'EXTRACTED_APPLIED':
    case 'PLAN_REVISION_GENERATED':
      return 'text-[#16843A]';
    case 'AT_RISK':
    case 'PENDING':
    case 'DELAYED_ISSUE':
    case 'BLOCKED_CONSENT':
    case 'QUEUED':
    case 'AWAITING_APPROVAL':
    case 'NEEDS_REAPPROVAL':
    case 'NEEDS_CLARIFICATION':
    case 'DRAFTED':
    case 'FAILED_AWAITING_RETEST':
    case 'RETEST_ABSENT_REVIEW':
    case 'PENDING_REVIEW':
    case 'PARTIAL_SUCCESS':
    case 'WARNING':
    case 'UNCONFIRMED_QUESTION':
    case 'QUESTION_ASKED':
    case 'UNDECIDED':
    case 'CONDITIONAL':
    case 'INFERRED':
    case 'UNKNOWN':
    case 'AMBIGUOUS':
    case 'UNCONFIRMED':
    case 'NEEDS_REVIEW':
    case 'NO_ACTIONABLE_EVENTS':
    case 'MEDIUM':
    case 'HIGH':
    case 'OPEN':
      return 'text-[#B45309]';
    case 'DROPPED':
    case 'DROPPED_OUT':
    case 'WITHDRAWN':
    case 'FAILED_PERMANENT':
    case 'FAILED_RETRYABLE':
    case 'OUTPUT_TRUNCATED':
    case 'PENDING_INFERENCE':
    case 'VALIDATION_FAILED':
    case 'PLAN_REVISION_FAILED':
    case 'OLLAMA_OFFLINE':
    case 'MODEL_NOT_INSTALLED':
    case 'MODEL_TIMEOUT':
    case 'OUT_OF_MEMORY':
    case 'BUDGET_EXHAUSTED':
    case 'NOT_CLEARED':
    case 'FAILED':
    case 'FAIL':
    case 'BLOCKED':
    case 'REJECTED':
    case 'INELIGIBLE':
    case 'CONSENT_REFUSED':
    case 'CONSENT_WITHDRAWN':
    case 'EXPLICIT_NO':
    case 'INFEASIBLE':
    case 'CRITICAL':
    case 'CONFLICTED':
    case 'RUMOUR':
    case 'ABSENT':
      return 'text-[#C62828]';
    case 'IN_TRAINING':
    case 'IN_PROGRESS':
    case 'CERTIFICATION':
    case 'CERTIFICATION_PENDING':
    case 'ENROLLED':
    case 'SCHEDULED':
    case 'ELIGIBLE':
    case 'SHORTLISTED':
    case 'SUPERSEDED':
    case 'HYPOTHETICAL':
    case 'FUTURE':
      return 'text-[#1D4ED8]';
    default:
      return 'text-[#666666]';
  }
}
