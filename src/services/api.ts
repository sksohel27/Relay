import type {
  AgentTraceItem,
  AlertItem,
  ApprovalItem,
  BriefPlanData,
  ConsentSummary,
  DiscoveredModel,
  EvaluationReport,
  FinancialSummary,
  HealthResponse,
  MessageDraftItem,
  ParameterMeta,
  ProcessingJob,
  ProjectListItem,
  ProjectOverview,
  RequirementRevision,
  ReviewItem,
  TraceListResponse,
  TraineeDetail,
  TraineeRow,
  UpdateEventItem,
} from '../types/relay';

function fallbackHashHex(input: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x811c9dc5;
  for (let i = 0; i < input.length; i += 1) {
    const ch = input.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 0x01000193);
    h2 = Math.imul(h2 ^ (ch + i), 0x01000193);
  }
  return `${(h1 >>> 0).toString(16).padStart(8, '0')}${(h2 >>> 0).toString(16).padStart(8, '0')}`;
}

/**
 * Deterministic idempotency key scoped to project, operation, and request payload.
 * Prevents duplicate submissions of the same action while ensuring different payloads
 * never collide on the same Idempotency-Key header.
 */
export async function buildScopedIdempotencyKey(
  scope: string,
  payload: unknown,
  nonce = '',
): Promise<string> {
  const safeScope = scope.replace(/[^A-Za-z0-9._:-]/g, '_').slice(0, 48);
  const raw = JSON.stringify(payload);
  let digest = '';
  try {
    if (typeof crypto !== 'undefined' && crypto.subtle) {
      const bytes = new TextEncoder().encode(raw);
      const buf = await crypto.subtle.digest('SHA-256', bytes);
      digest = Array.from(new Uint8Array(buf))
        .slice(0, 12)
        .map((b) => b.toString(16).padStart(2, '0'))
        .join('');
    } else {
      digest = fallbackHashHex(raw);
    }
  } catch {
    digest = fallbackHashHex(raw);
  }
  const suffix = nonce ? `:${nonce.replace(/[^A-Za-z0-9_-]/g, '').slice(0, 16)}` : '';
  return `${safeScope}:${digest}${suffix}`.slice(0, 120);
}

export interface AsyncJobSubmitResponse {
  ok: boolean;
  deduplicated: boolean;
  job: ProcessingJob;
}

export async function pollJobUntilDone(
  jobId: string,
  onProgress?: (job: ProcessingJob) => void,
  options?: { intervalMs?: number; maxWaitMs?: number; signal?: AbortSignal },
): Promise<ProcessingJob> {
  const fixedInterval = options?.intervalMs;
  const maxWaitMs = options?.maxWaitMs ?? 15 * 60 * 1000;
  const started = Date.now();
  while (true) {
    if (options?.signal?.aborted) {
      throw new DOMException('Polling stopped', 'AbortError');
    }
    const res = await relayApi.getJob(jobId);
    const job = res.data;
    onProgress?.(job);
    if (
      job.status === 'COMPLETED' ||
      job.status === 'FAILED_PERMANENT' ||
      job.status === 'FAILED_RETRYABLE' ||
      job.status === 'CANCELLED'
    ) {
      return job;
    }
    const elapsed = Date.now() - started;
    if (elapsed > maxWaitMs) {
      throw new Error(`Job ${jobId} is still running in the background. Reload or check job status shortly.`);
    }
    // Adaptive backoff reduces idle backend & SQLite load during multi-second local Ollama inference
    const waitMs =
      fixedInterval !== undefined
        ? fixedInterval
        : elapsed < 5000
          ? 900
          : elapsed < 20000
            ? 1800
            : 3000;
    await new Promise<void>((resolve, reject) => {
      const onAbort = () => {
        window.clearTimeout(t);
        reject(new DOMException('Polling stopped', 'AbortError'));
      };
      const t = window.setTimeout(() => {
        options?.signal?.removeEventListener('abort', onAbort);
        resolve();
      }, waitMs);
      if (options?.signal) {
        options.signal.addEventListener('abort', onAbort, { once: true });
      }
    });
  }
}

export const API_TIMEOUTS = {
  defaultMs: 20_000,
  resetDbMs: 30_000,
  sampleImportMs: 60_000,
  modelProbeMs: 45_000,
  syncLongOpMs: 180_000,
} as const;

export async function requestJson<T>(
  url: string,
  init?: RequestInit,
  timeoutMs: number = API_TIMEOUTS.defaultMs,
): Promise<T> {
  const controller = new AbortController();
  const externalSignal = init?.signal;
  let timedOut = false;

  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      externalSignal.addEventListener('abort', onExternalAbort, { once: true });
    }
  }

  const timer =
    timeoutMs > 0
      ? globalThis.setTimeout(() => {
          timedOut = true;
          controller.abort();
        }, timeoutMs)
      : null;

  let res: Response;
  try {
    res = await fetch(url, {
      ...init,
      signal: controller.signal,
      headers: {
        'Content-Type': 'application/json',
        'X-Requested-With': 'relay-ui',
        ...(init?.headers || {}),
      },
    });
  } catch (err) {
    if (timedOut) {
      throw new Error(`Request timed out after ${Math.max(1, Math.ceil(timeoutMs / 1000))}s calling ${url}.`);
    }
    throw err;
  } finally {
    if (timer !== null) globalThis.clearTimeout(timer);
    if (externalSignal) externalSignal.removeEventListener('abort', onExternalAbort);
  }

  const text = await res.text();
  let parsed: Record<string, unknown> = {};
  try {
    parsed = text ? (JSON.parse(text) as Record<string, unknown>) : {};
  } catch {
    const cleanSnippet = text.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 180);
    throw new Error(`HTTP ${res.status}: ${cleanSnippet || 'Unexpected non-JSON response from server'}`);
  }
  if (!res.ok || parsed.ok === false) {
    const msg =
      (typeof parsed.error === 'string' && parsed.error) ||
      (typeof parsed.message === 'string' && parsed.message) ||
      `Request failed (${res.status})`;
    throw new Error(msg);
  }
  return parsed as unknown as T;
}

export async function fileToBase64(file: File): Promise<string> {
  const buf = await file.arrayBuffer();
  const bytes = new Uint8Array(buf);
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

export function triggerTextDownload(filename: string, content: string, mime = 'text/plain;charset=utf-8'): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export const relayApi = {
  getHealth: (refresh = false) =>
    requestJson<HealthResponse>(`/api/health${refresh ? '?refresh=1' : ''}`),

  getModelStatus: () =>
    requestJson<{ ok: boolean; data: Record<string, unknown> }>('/api/models/status'),

  discoverModels: (includeShow = true) =>
    requestJson<{
      ok: boolean;
      data: {
        ollama_status: string;
        ollama_version?: string | null;
        models: DiscoveredModel[];
        loaded_models?: Array<Record<string, unknown>>;
        gpu_offload_active?: boolean;
        error?: string | null;
        recovery_hint?: string | null;
      };
    }>(`/api/models/discover?include_show=${includeShow ? 'true' : 'false'}`, undefined, API_TIMEOUTS.modelProbeMs),

  testModel: (model: string, taskType: 'text' | 'ocr' = 'text') =>
    requestJson<{ ok: boolean; data: Record<string, unknown> }>(
      '/api/models/test',
      {
        method: 'POST',
        body: JSON.stringify({ model, task_type: taskType }),
      },
      API_TIMEOUTS.modelProbeMs,
    ),

  getHardware: (refresh = false) =>
    requestJson<{ ok: boolean; data: Record<string, unknown> }>(`/api/hardware${refresh ? '?refresh=1' : ''}`),

  unloadModel: (model?: string) =>
    requestJson<{ ok: boolean; unloaded: boolean }>(
      '/api/models/unload',
      {
        method: 'POST',
        body: JSON.stringify(model ? { model } : {}),
      },
      API_TIMEOUTS.modelProbeMs,
    ),

  getSettings: () =>
    requestJson<{
      ok: boolean;
      data: {
        config: Record<string, unknown>;
        hardware: Record<string, unknown>;
        policy: Record<string, unknown>;
        parameter_metadata?: Record<string, ParameterMeta>;
        resource_presets?: Record<string, Record<string, unknown>>;
        env_overridden_keys?: string[];
        in_flight?: Record<string, unknown>;
        active_jobs?: number;
        sample_days: Array<{ day: number; date: string; label: string; file_count: number }>;
      };
    }>('/api/settings'),

  updateSettings: (patch: Record<string, unknown>) =>
    requestJson<{
      ok: boolean;
      data: Record<string, unknown>;
      persisted?: boolean;
      changed_keys?: string[];
      warnings?: string[];
      model_verification_status?: string;
      applied_models?: Record<string, string>;
      unverified_preferences?: Record<string, string>;
      restart_required_keys?: string[];
      active_jobs_warning?: string | null;
      env_overridden_keys?: string[];
    }>('/api/settings', {
      method: 'POST',
      body: JSON.stringify(patch),
    }),

  resetSettings: (preserveModels = true) =>
    requestJson<{ ok: boolean; data: Record<string, unknown>; preserve_models: boolean; reset_keys: string[] }>(
      '/api/settings/reset',
      { method: 'POST', body: JSON.stringify({ preserve_models: preserveModels }) },
    ),

  createBackup: (label = 'manual') =>
    requestJson<{
      ok: boolean;
      data: { backup_path: string | null; filename: string | null; size_bytes: number; created_at: string };
    }>('/api/admin/backup', {
      method: 'POST',
      body: JSON.stringify({ label }),
    }),

  auditDatabase: () =>
    requestJson<{
      ok: boolean;
      data: {
        ok: boolean;
        sqlite_integrity: string[];
        foreign_key_errors: Array<Record<string, unknown>>;
        applied_migrations: string[];
        table_counts: Record<string, number>;
        findings_count: number;
        findings: Array<{ severity: string; check: string; detail: string }>;
        audited_at: string;
      };
    }>('/api/admin/audit'),

  resetDatabase: (confirm: string) =>
    requestJson<{ ok: boolean; message: string; backup_path: string | null }>(
      '/api/settings/reset-db',
      {
        method: 'POST',
        body: JSON.stringify({ confirm }),
      },
      API_TIMEOUTS.resetDbMs,
    ),

  importSamplePack: () =>
    requestJson<Record<string, unknown>>(
      '/api/datasets/import-sample',
      { method: 'POST', body: '{}' },
      API_TIMEOUTS.sampleImportMs,
    ),

  listVendors: () =>
    requestJson<{ ok: boolean; data: { vendors: Array<Record<string, unknown>>; batches: Array<Record<string, unknown>> } }>('/api/vendors'),

  listProjects: () =>
    requestJson<{ ok: boolean; data: ProjectListItem[] }>('/api/projects'),

  createProject: (payload: {
    client_name: string;
    project_code: string;
    title: string;
    simulated_date?: string;
    contact_name?: string;
    contact_email?: string;
    location?: string;
  }) =>
    requestJson<{ ok: boolean; data: ProjectListItem }>('/api/projects', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getOverview: (projectId: number) =>
    requestJson<{ ok: boolean; data: ProjectOverview }>(`/api/projects/${projectId}/overview`),

  getBriefPlan: (projectId: number) =>
    requestJson<{ ok: boolean; data: BriefPlanData }>(`/api/projects/${projectId}/brief-plan`),

  uploadBrief: (
    projectId: number,
    payload: {
      filename: string;
      content_base64?: string;
      content_text?: string;
      is_clarification_reply?: boolean;
      base_plan_version_id?: number;
      force_new_brief?: boolean;
      use_cache?: boolean;
      model_override?: string;
    },
  ) =>
    requestJson<Record<string, unknown>>(
      `/api/projects/${projectId}/brief`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
      API_TIMEOUTS.syncLongOpMs,
    ),

  uploadBriefAsync: (
    projectId: number,
    payload: {
      filename: string;
      content_base64?: string;
      content_text?: string;
      is_clarification_reply?: boolean;
      base_plan_version_id?: number;
      force_new_brief?: boolean;
      use_cache?: boolean;
      model_override?: string;
    },
    idempotencyKey: string,
  ) =>
    requestJson<AsyncJobSubmitResponse>(`/api/projects/${projectId}/brief?async=1`, {
      method: 'POST',
      headers: { 'Idempotency-Key': idempotencyKey },
      body: JSON.stringify(payload),
    }),

  saveRequirementCorrections: (
    projectId: number,
    planVersionId: number,
    payload: {
      corrections: Record<string, unknown>;
      tracks?: Array<{
        skill: string;
        required: boolean;
        payer: string;
        certification_required: boolean | null;
      }>;
      reviewer_name: string;
      reviewer_role: string;
      evidence: string;
      reason: string;
    },
  ) =>
    requestJson<{
      ok: boolean;
      plan_version_id: number;
      version_number?: number;
      created_new_version?: boolean;
      message?: string;
    }>(`/api/projects/${projectId}/plans/${planVersionId}/requirements`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  reextractBriefAsync: (
    projectId: number,
    planVersionId: number,
    idempotencyKey: string,
    modelOverride?: string,
  ) =>
    requestJson<AsyncJobSubmitResponse>(
      `/api/projects/${projectId}/plans/${planVersionId}/reextract?async=1`,
      {
        method: 'POST',
        headers: { 'Idempotency-Key': idempotencyKey },
        body: JSON.stringify(modelOverride ? { model_override: modelOverride } : {}),
      },
    ),

  selectAlternativeVendor: (
    projectId: number,
    planVersionId: number,
    payload: {
      skill: string;
      vendor_batch_id: number;
      reviewer_name: string;
      reviewer_role: string;
      reason?: string;
    },
  ) =>
    requestJson<{ ok: boolean; message: string; data: unknown }>(
      `/api/projects/${projectId}/plans/${planVersionId}/select-vendor`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  listRequirementRevisions: (projectId: number, planVersionId: number) =>
    requestJson<{ ok: boolean; data: RequirementRevision[] }>(
      `/api/projects/${projectId}/plans/${planVersionId}/revisions`,
    ),

  updateClarification: (
    projectId: number,
    clarificationId: number,
    payload: {
      action: 'EDIT' | 'ANSWER' | 'MARK_NA' | 'REOPEN';
      question_text?: string;
      answer_value?: unknown;
      evidence?: string;
      reason?: string;
      reviewer_name?: string;
      reviewer_role?: string;
    },
  ) =>
    requestJson<{ ok: boolean; message?: string; error?: string }>(
      `/api/projects/${projectId}/clarifications/${clarificationId}`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  listDocuments: (projectId: number) =>
    requestJson<{
      ok: boolean;
      data: Array<{
        id: number;
        filename: string;
        logical_name: string;
        doc_type: string;
        mime_type: string;
        byte_size: number;
        effective_date: string | null;
        day_label: string | null;
        is_duplicate: number;
        extraction_status: string;
        ingested_at: string;
        metadata?: Record<string, unknown>;
        processing_diagnostics?: Record<string, unknown>;
        last_processed_at?: string | null;
      }>;
    }>(`/api/projects/${projectId}/documents`),

  reextractDocumentAsync: (
    projectId: number,
    documentId: number,
    idempotencyKey: string,
    modelOverride?: string,
  ) =>
    requestJson<AsyncJobSubmitResponse>(
      `/api/projects/${projectId}/documents/${documentId}/reextract?async=1`,
      {
        method: 'POST',
        headers: { 'Idempotency-Key': idempotencyKey },
        body: JSON.stringify({ use_cache: false, ...(modelOverride ? { model_override: modelOverride } : {}) }),
      },
    ),

  recoverDocumentsAsync: (
    projectId: number,
    idempotencyKey: string,
    modelOverride?: string,
  ) =>
    requestJson<AsyncJobSubmitResponse>(
      `/api/projects/${projectId}/documents/recover?async=1`,
      {
        method: 'POST',
        headers: { 'Idempotency-Key': idempotencyKey },
        body: JSON.stringify({ use_cache: false, ...(modelOverride ? { model_override: modelOverride } : {}) }),
      },
    ),

  uploadRoster: (projectId: number, payload: { filename: string; content_base64?: string; content_text?: string }) =>
    requestJson<{ ok: boolean; data: Record<string, unknown> }>(`/api/projects/${projectId}/roster`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getPlans: (projectId: number) =>
    requestJson<{ ok: boolean; data: BriefPlanData }>(`/api/projects/${projectId}/plans`),

  approvePlan: (
    projectId: number,
    planVersionId: number,
    payload: {
      reviewer_name: string;
      reviewer_role: string;
      content_hash: string;
      comments?: string;
      authorize_abc_threshold?: boolean;
      confirm_enrolment_on_activation?: boolean;
    },
  ) =>
    requestJson<{ ok: boolean; message: string; data: unknown }>(
      `/api/projects/${projectId}/plans/${planVersionId}/approve`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  confirmTraineeEnrolment: (
    projectId: number,
    traineeId: number,
    payload: {
      training_track_id: number;
      reviewer_name: string;
      reviewer_role: string;
      evidence_summary: string;
      supporting_event_id?: number;
      effective_at?: string;
      content_hash?: string;
    },
  ) =>
    requestJson<{ ok: boolean; message: string }>(
      `/api/projects/${projectId}/trainees/${traineeId}/confirm-enrolment`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  getJob: (jobId: string) =>
    requestJson<{ ok: boolean; data: ProcessingJob }>(`/api/jobs/${encodeURIComponent(jobId)}`),

  listJobs: (params?: { projectId?: number; jobType?: string; status?: string; limit?: number }) => {
    const qs = new URLSearchParams();
    if (params?.projectId !== undefined) qs.set('project_id', String(params.projectId));
    if (params?.jobType) qs.set('job_type', params.jobType);
    if (params?.status) qs.set('status', params.status);
    qs.set('limit', String(params?.limit ?? 20));
    return requestJson<{ ok: boolean; data: ProcessingJob[]; queue_depth: number; max_queue_size: number }>(
      `/api/jobs?${qs.toString()}`,
    );
  },

  listProjectJobs: (projectId: number, limit = 30) =>
    requestJson<{ ok: boolean; data: ProcessingJob[] }>(`/api/projects/${projectId}/jobs?limit=${limit}`),

  updatePlanPayer: (projectId: number, planVersionId: number, payer: string) =>
    requestJson<{ ok: boolean; message: string; data: unknown }>(
      `/api/projects/${projectId}/plans/${planVersionId}/payer`,
      { method: 'POST', body: JSON.stringify({ payer }) },
    ),

  proposePlanChange: (
    projectId: number,
    payload: {
      skill: string;
      payer: string;
      certification_required?: boolean;
      change_reason?: string;
      effective_date?: string;
    },
  ) =>
    requestJson<{ ok: boolean; message: string; data: unknown }>(
      `/api/projects/${projectId}/plans/propose-change`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  runSampleDay: (projectId: number, dayNumber: number) =>
    requestJson<Record<string, unknown>>(
      `/api/projects/${projectId}/sample-days/${dayNumber}`,
      {
        method: 'POST',
        body: '{}',
      },
      API_TIMEOUTS.syncLongOpMs,
    ),

  runSampleDayAsync: (projectId: number, dayNumber: number, idempotencyKey: string) =>
    requestJson<AsyncJobSubmitResponse>(`/api/projects/${projectId}/sample-days/${dayNumber}?async=1`, {
      method: 'POST',
      headers: { 'Idempotency-Key': idempotencyKey },
      body: '{}',
    }),

  runDailyBatch: (
    projectId: number,
    payload: {
      project_date: string;
      day_label?: string;
      files: Array<{ filename: string; content_base64?: string; content_text?: string }>;
    },
  ) =>
    requestJson<Record<string, unknown>>(
      `/api/projects/${projectId}/daily-run`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
      API_TIMEOUTS.syncLongOpMs,
    ),

  runDailyBatchAsync: (
    projectId: number,
    payload: {
      project_date: string;
      day_label?: string;
      files: Array<{ filename: string; content_base64?: string; content_text?: string }>;
    },
    idempotencyKey: string,
  ) =>
    requestJson<AsyncJobSubmitResponse>(`/api/projects/${projectId}/daily-run?async=1`, {
      method: 'POST',
      headers: { 'Idempotency-Key': idempotencyKey },
      body: JSON.stringify(payload),
    }),

  listTrainees: (projectId: number, params: { search?: string; stage?: string; limit?: number; offset?: number }) => {
    const qs = new URLSearchParams();
    if (params.search) qs.set('search', params.search);
    if (params.stage && params.stage !== 'ALL') qs.set('stage', params.stage);
    qs.set('limit', String(params.limit ?? 25));
    qs.set('offset', String(params.offset ?? 0));
    return requestJson<{ ok: boolean; data: { total: number; items: TraineeRow[]; limit: number; offset: number } }>(
      `/api/projects/${projectId}/trainees?${qs.toString()}`,
    );
  },

  getTraineeDetail: (projectId: number, traineeId: number) =>
    requestJson<{ ok: boolean; data: TraineeDetail }>(`/api/projects/${projectId}/trainees/${traineeId}`),

  listEvents: (projectId: number, limit = 150) =>
    requestJson<{ ok: boolean; data: UpdateEventItem[] }>(`/api/projects/${projectId}/events?limit=${limit}`),

  listAlerts: (projectId: number, status?: string) =>
    requestJson<{ ok: boolean; data: AlertItem[] }>(
      `/api/projects/${projectId}/alerts${status ? `?status=${encodeURIComponent(status)}` : ''}`,
    ),

  listReviews: (projectId: number, status?: string) =>
    requestJson<{ ok: boolean; data: ReviewItem[] }>(
      `/api/projects/${projectId}/reviews${status ? `?status=${encodeURIComponent(status)}` : ''}`,
    ),

  resolveReview: (
    reviewId: number,
    payload: {
      action: string;
      payload?: Record<string, unknown>;
      reviewer_name: string;
      reviewer_role: string;
      comments?: string;
    },
  ) =>
    requestJson<{ ok: boolean; message: string; data: unknown }>(`/api/reviews/${reviewId}/resolve`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getConsents: (projectId: number, skill = 'Logic') =>
    requestJson<{ ok: boolean; data: ConsentSummary }>(
      `/api/projects/${projectId}/consents?skill=${encodeURIComponent(skill)}`,
    ),

  listDrafts: (projectId: number) =>
    requestJson<{ ok: boolean; data: MessageDraftItem[] }>(`/api/projects/${projectId}/drafts`),

  updateDraft: (draftId: number, subject: string, body: string) =>
    requestJson<{ ok: boolean; message: string; data: MessageDraftItem }>(`/api/drafts/${draftId}`, {
      method: 'PATCH',
      body: JSON.stringify({ subject, body }),
    }),

  decideDraft: (
    draftId: number,
    payload: {
      decision: 'APPROVED' | 'REJECTED';
      reviewer_name: string;
      reviewer_role: string;
      content_hash: string;
      comments?: string;
    },
  ) =>
    requestJson<{ ok: boolean; message: string; data: MessageDraftItem }>(`/api/drafts/${draftId}/decide`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  dispatchDraft: (draftId: number) =>
    requestJson<{ ok: boolean; message: string; data: MessageDraftItem }>(`/api/drafts/${draftId}/dispatch`, {
      method: 'POST',
      body: '{}',
    }),

  exportDraftText: async (draftId: number, format: 'eml' | 'txt'): Promise<string> => {
    const res = await fetch(`/api/drafts/${draftId}/export?format=${format}`);
    if (!res.ok) throw new Error(`Export failed (${res.status})`);
    return res.text();
  },

  listApprovals: (projectId: number) =>
    requestJson<{ ok: boolean; data: ApprovalItem[] }>(`/api/projects/${projectId}/approvals`),

  getLedger: (projectId: number) =>
    requestJson<{ ok: boolean; data: FinancialSummary }>(`/api/projects/${projectId}/ledger`),

  createLedgerAdjustment: (
    projectId: number,
    payload: {
      payer: 'ABC' | 'CLIENT' | 'TRAINEE';
      amount_paise: number;
      reason: string;
      evidence: string;
      reviewer_name: string;
      reviewer_role: string;
      training_track_id?: number;
      trainee_id?: number;
      effective_at?: string;
    },
  ) =>
    requestJson<{ ok: boolean; message: string; data: unknown }>(
      `/api/projects/${projectId}/ledger/adjustment`,
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  listTraces: (
    projectId: number,
    params:
      | number
      | {
          limit?: number;
          offset?: number;
          agent_name?: string;
          model_id?: string;
          status?: string;
          search?: string;
        } = 100,
  ) => {
    const opts = typeof params === 'number' ? { limit: params } : params;
    const qs = new URLSearchParams();
    qs.set('limit', String(opts.limit ?? 100));
    if (opts.offset) qs.set('offset', String(opts.offset));
    if (opts.agent_name) qs.set('agent_name', opts.agent_name);
    if (opts.model_id) qs.set('model_id', opts.model_id);
    if (opts.status) qs.set('status', opts.status);
    if (opts.search) qs.set('search', opts.search);
    return requestJson<{ ok: boolean; data: TraceListResponse | AgentTraceItem[] }>(
      `/api/projects/${projectId}/traces?${qs.toString()}`,
    );
  },

  getReport: (projectId: number) =>
    requestJson<{ ok: boolean; data: Record<string, unknown> }>(`/api/projects/${projectId}/report`),

  getEvaluation: () =>
    requestJson<{ ok: boolean; data: EvaluationReport | null; message?: string }>('/api/evaluation'),

  runEvaluation: (includeScale = false, models?: string[]) =>
    requestJson<{ ok: boolean; data: EvaluationReport }>(
      '/api/evaluation/run',
      {
        method: 'POST',
        body: JSON.stringify({ include_scale: includeScale, ...(models && models.length ? { models } : {}) }),
      },
      API_TIMEOUTS.syncLongOpMs,
    ),

  runEvaluationAsync: (includeScale: boolean, idempotencyKey: string, models?: string[]) =>
    requestJson<AsyncJobSubmitResponse>('/api/evaluation/run?async=1', {
      method: 'POST',
      headers: { 'Idempotency-Key': idempotencyKey },
      body: JSON.stringify({ include_scale: includeScale, ...(models && models.length ? { models } : {}) }),
    }),
};
