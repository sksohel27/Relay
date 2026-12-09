import { useCallback, useEffect, useRef, useState } from 'react';
import { ChevronDown, ChevronRight, FileText, Play, RefreshCw, Search, Upload } from 'lucide-react';
import { JobProgressBar } from '../components/JobProgressBar';
import { TraineeDetailDrawer } from '../components/TraineeDetailDrawer';
import {
  buildScopedIdempotencyKey,
  fileToBase64,
  pollJobUntilDone,
  relayApi,
} from '../services/api';
import {
  formatStageLabel,
  stageToneClass,
  type AlertItem,
  type ProcessingJob,
  type ReviewerIdentity,
  type TraineeRow,
  type UpdateEventItem,
} from '../types/relay';

interface DailyExecutionPageProps {
  projectId: number;
  projectCode: string;
  simulatedDate: string;
  completedDates: string[];
  reviewer: ReviewerIdentity;
  onRefreshGlobal: () => void;
  onNotify: (msg: string, tone?: 'ok' | 'err') => void;
}

interface SourceDocRow {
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
}

const SAMPLE_DAYS = [
  { day: 1, date: '2026-11-16', label: 'Day 1 · Mon 16 Nov' },
  { day: 2, date: '2026-11-17', label: 'Day 2 · Tue 17 Nov' },
  { day: 3, date: '2026-11-18', label: 'Day 3 · Wed 18 Nov' },
  { day: 4, date: '2026-11-19', label: 'Day 4 · Thu 19 Nov' },
  { day: 5, date: '2026-11-20', label: 'Day 5 · Fri 20 Nov' },
];

export function DailyExecutionPage({
  projectId,
  projectCode,
  simulatedDate,
  completedDates,
  reviewer,
  onRefreshGlobal,
  onNotify,
}: DailyExecutionPageProps) {
  const [tab, setTab] = useState<'tracker' | 'events' | 'alerts'>('tracker');
  const [search, setSearch] = useState('');
  const [stage, setStage] = useState('ALL');
  const [offset, setOffset] = useState(0);
  const limit = 25;

  const [trainees, setTrainees] = useState<TraineeRow[]>([]);
  const [total, setTotal] = useState(0);
  const [events, setEvents] = useState<UpdateEventItem[]>([]);
  const [alerts, setAlerts] = useState<AlertItem[]>([]);
  const [documents, setDocuments] = useState<SourceDocRow[]>([]);
  const [showDocs, setShowDocs] = useState(false);
  const [reextractingDocId, setReextractingDocId] = useState<number | null>(null);

  const [lastRun, setLastRun] = useState<Record<string, unknown> | null>(null);
  const [busy, setBusy] = useState(false);
  const [activeJob, setActiveJob] = useState<ProcessingJob | null>(null);
  const [jobDeduped, setJobDeduped] = useState(false);
  const [lastRetryAction, setLastRetryAction] = useState<(() => void) | null>(null);
  const [selectedTraineeId, setSelectedTraineeId] = useState<number | null>(null);

  const [customDate, setCustomDate] = useState(simulatedDate || '2026-11-16');
  const [customFiles, setCustomFiles] = useState<File[]>([]);
  const pollAbortRef = useRef<AbortController | null>(null);

  const loadData = useCallback(async () => {
    try {
      const [trRes, evRes, alRes, docRes] = await Promise.all([
        relayApi.listTrainees(projectId, { search, stage, limit, offset }),
        relayApi.listEvents(projectId, 150),
        relayApi.listAlerts(projectId, 'OPEN'),
        relayApi.listDocuments(projectId).catch(() => ({ ok: true, data: [] as SourceDocRow[] })),
      ]);
      setTrainees(Array.isArray(trRes?.data?.items) ? trRes.data.items : []);
      setTotal(typeof trRes?.data?.total === 'number' ? trRes.data.total : 0);
      setEvents(Array.isArray(evRes?.data) ? evRes.data : []);
      setAlerts(Array.isArray(alRes?.data) ? alRes.data : []);
      setDocuments(Array.isArray(docRes?.data) ? docRes.data : []);
    } catch (e) {
      onNotify((e as Error).message, 'err');
    }
  }, [projectId, search, stage, limit, offset, onNotify]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  useEffect(() => {
    setCustomDate(simulatedDate || '2026-11-16');
  }, [simulatedDate]);

  useEffect(() => {
    pollAbortRef.current?.abort();
    const ctrl = new AbortController();
    pollAbortRef.current = ctrl;
    relayApi
      .listProjectJobs(projectId, 10)
      .then(async (res) => {
        if (ctrl.signal.aborted) return;
        const jobs = Array.isArray(res?.data) ? res.data : [];
        const running = jobs.find(
          (j) =>
            (j.job_type === 'SAMPLE_DAY_RUN' ||
              j.job_type === 'DAILY_RUN' ||
              j.job_type === 'DOC_REEXTRACT' ||
              j.job_type === 'DOC_RECOVERY' ||
              j.job_type === 'DOCUMENT_REEXTRACT') &&
            (j.status === 'QUEUED' || j.status === 'IN_PROGRESS'),
        );
        if (running) {
          setBusy(true);
          setActiveJob(running);
          setJobDeduped(false);
          const done = await pollJobUntilDone(running.id, (j) => setActiveJob(j), { signal: ctrl.signal });
          setBusy(false);
          if (done.status === 'COMPLETED' && done.result) {
            setLastRun(done.result);
            await loadData();
            onRefreshGlobal();
          }
        }
      })
      .catch((e: unknown) => {
        if ((e as Error)?.name !== 'AbortError') setBusy(false);
      });
    return () => {
      ctrl.abort();
    };
  }, [projectId, loadData, onRefreshGlobal]);

  const waitForDailyJob = async (
    submitJob: ProcessingJob,
    deduplicated: boolean,
    label: string,
    onCompleted?: () => void,
  ) => {
    pollAbortRef.current?.abort();
    const ctrl = new AbortController();
    pollAbortRef.current = ctrl;
    setActiveJob(submitJob);
    setJobDeduped(deduplicated);
    const done = await pollJobUntilDone(submitJob.id, (j) => setActiveJob(j), { signal: ctrl.signal });
    if (done.status !== 'COMPLETED') {
      const msg = done.error_message || `${label} failed (${done.status}).`;
      onNotify(msg, 'err');
      return;
    }
    const res = done.result || {};
    setLastRun(res);
    onCompleted?.();
    onNotify(
      `${label} (${String(res.project_date || '')}): ${String(res.documents_processed ?? 0)} processed, ${String(res.documents_duplicate ?? 0)} duplicate, ${String(res.events_created ?? 0)} events, ${String(res.reviews_opened ?? 0)} reviews.${deduplicated ? ' (reused job)' : ''}`,
    );
    await loadData();
    onRefreshGlobal();
  };

  const runSampleDay = async (dayNo: number, retryNonce = '') => {
    if (busy) return;
    setBusy(true);
    setLastRetryAction(() => () => void runSampleDay(dayNo, String(Date.now())));
    try {
      const isAlreadyDone = completedDates.includes(
        SAMPLE_DAYS.find((d) => d.day === dayNo)?.date || '',
      );
      const idemKey = await buildScopedIdempotencyKey(
        `p${projectId}:sample-day-${dayNo}`,
        { projectId, dayNo },
        retryNonce || (isAlreadyDone ? `rerun${Date.now()}` : ''),
      );
      const sub = await relayApi.runSampleDayAsync(projectId, dayNo, idemKey);
      await waitForDailyJob(sub.job, sub.deduplicated, `Day ${dayNo}`);
    } catch (e) {
      if ((e as Error)?.name !== 'AbortError') onNotify((e as Error).message, 'err');
    } finally {
      setBusy(false);
    }
  };

  const runCustomBatch = async (retryNonce = '') => {
    if (busy || customFiles.length === 0) return;
    setBusy(true);
    setLastRetryAction(() => () => void runCustomBatch(String(Date.now())));
    try {
      const payloadFiles = await Promise.all(
        customFiles.map(async (f) => ({
          filename: f.name,
          content_base64: await fileToBase64(f),
        })),
      );
      const payload = {
        project_date: customDate,
        day_label: `Custom batch ${customDate}`,
        files: payloadFiles,
      };
      const idemKey = await buildScopedIdempotencyKey(
        `p${projectId}:daily-run:${customDate}`,
        payload,
        retryNonce,
      );
      const sub = await relayApi.runDailyBatchAsync(projectId, payload, idemKey);
      await waitForDailyJob(sub.job, sub.deduplicated, `Batch ${customDate}`, () => setCustomFiles([]));
    } catch (e) {
      if ((e as Error)?.name !== 'AbortError') onNotify((e as Error).message, 'err');
    } finally {
      setBusy(false);
    }
  };

  const handleReextractDoc = async (doc: SourceDocRow) => {
    if (busy) return;
    setBusy(true);
    setReextractingDocId(doc.id);
    setLastRetryAction(() => () => void handleReextractDoc(doc));
    pollAbortRef.current?.abort();
    const ctrl = new AbortController();
    pollAbortRef.current = ctrl;
    try {
      const idemKey = await buildScopedIdempotencyKey(
        `p${projectId}:doc-reextract:${doc.id}`,
        { projectId, documentId: doc.id, use_cache: false },
        String(Date.now()),
      );
      const sub = await relayApi.reextractDocumentAsync(projectId, doc.id, idemKey);
      setActiveJob(sub.job);
      setJobDeduped(sub.deduplicated);
      const done = await pollJobUntilDone(sub.job.id, (j) => setActiveJob(j), { signal: ctrl.signal });
      if (done.status !== 'COMPLETED') {
        onNotify(done.error_message || `Re-extraction failed for ${doc.filename}.`, 'err');
        return;
      }
      const resData = (done.result || {}) as Record<string, unknown>;
      const stLabel = String(resData.extraction_status || 'UPDATED');
      onNotify(`Re-extracted ${doc.filename} (${stLabel}).`);
      await loadData();
      onRefreshGlobal();
    } catch (e) {
      if ((e as Error)?.name !== 'AbortError') onNotify((e as Error).message, 'err');
    } finally {
      setBusy(false);
      setReextractingDocId(null);
    }
  };

  const handleRecoverDocs = async () => {
    if (busy) return;
    setBusy(true);
    setLastRetryAction(() => () => void handleRecoverDocs());
    pollAbortRef.current?.abort();
    const ctrl = new AbortController();
    pollAbortRef.current = ctrl;
    try {
      const idemKey = await buildScopedIdempotencyKey(
        `p${projectId}:doc-recovery`,
        { projectId, ts: Date.now() },
        String(Date.now()),
      );
      const sub = await relayApi.recoverDocumentsAsync(projectId, idemKey);
      setActiveJob(sub.job);
      setJobDeduped(sub.deduplicated);
      const done = await pollJobUntilDone(sub.job.id, (j) => setActiveJob(j), { signal: ctrl.signal });
      if (done.status !== 'COMPLETED') {
        onNotify(done.error_message || 'Document recovery failed.', 'err');
        return;
      }
      const rec = (done.result || {}) as Record<string, unknown>;
      onNotify(
        `Recovered ${String(rec.documents_recovered ?? 0)} document(s); ${String(rec.consents_reconciled ?? 0)} deferred consent(s) reconciled.`,
      );
      await loadData();
      onRefreshGlobal();
    } catch (e) {
      if ((e as Error)?.name !== 'AbortError') onNotify((e as Error).message, 'err');
    } finally {
      setBusy(false);
    }
  };

  const isNorthstar = projectCode === 'NL-01';
  const isDocRecoverable = (d: SourceDocRow): boolean => {
    if (d.is_duplicate) return false;
    if (
      [
        'OUTPUT_TRUNCATED',
        'PENDING_INFERENCE',
        'FAILED',
        'FAILED_RETRYABLE',
        'FAILED_PERMANENT',
        'PARTIAL_SUCCESS',
        'NO_ACTIONABLE_EVENTS',
        'VALIDATION_FAILED',
        'PLAN_REVISION_FAILED',
        'OLLAMA_OFFLINE',
        'MODEL_NOT_INSTALLED',
        'MODEL_TIMEOUT',
        'OUT_OF_MEMORY',
        'BUDGET_EXHAUSTED',
      ].includes(d.extraction_status)
    ) {
      return true;
    }
    if (
      d.extraction_status === 'PARSED' &&
      ![
        'attendance_csv',
        'test_results_csv',
        'retest_results_csv',
        'project_brief',
        'client_brief',
        'clarification_reply',
        'client_clarification',
        'roster_csv',
        'vendor_csv',
        'vendors_csv',
        'vendor_batches_csv',
        'generic_csv',
        'policy_doc',
        'reference_doc',
        'pdf_document',
        'image_document',
      ].includes(d.doc_type)
    ) {
      return true;
    }
    return false;
  };
  const failedOrPendingDocs = documents.filter(isDocRecoverable);
  const filteredTraineeIds = trainees.map((t) => t.id);

  return (
    <div className="space-y-6">
      {/* Runner controls */}
      <section className="relay-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#DDDDDD]">
          <div>
            <h2 className="font-display text-[15px] font-bold text-[#303030] heading-accent">
              Day-by-Day Operations Runner
            </h2>
            <p className="text-[12px] text-[#666666] mt-1">
              Idempotent ingestion keyed by (project, SHA-256, effective date, batch code). Re-running a completed day changes nothing.
            </p>
          </div>
          <span className="font-mono text-[12px] text-[#303030] tabular-nums font-semibold">
            Project date: {simulatedDate}
          </span>
        </div>

        {isNorthstar && (
          <div className="flex flex-wrap items-center gap-2">
            {SAMPLE_DAYS.map((d) => {
              const done = completedDates.includes(d.date);
              return (
                <button
                  key={d.day}
                  type="button"
                  disabled={busy}
                  onClick={() => void runSampleDay(d.day)}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-[12px] rounded whitespace-nowrap shrink-0 cursor-pointer ${
                    done ? 'btn-secondary' : 'btn-brand'
                  }`}
                  title={done ? 'Click to verify idempotent duplicate re-run' : `Run ${d.label}`}
                >
                  {done ? <RefreshCw className="w-3.5 h-3.5 text-[#16843A]" /> : <Play className="w-3.5 h-3.5" />}
                  {d.label}
                </button>
              );
            })}
          </div>
        )}

        {/* Custom multi-file upload */}
        <div className="pt-3 border-t border-[#EEEEEE] flex flex-wrap items-center gap-3">
          <input
            type="date"
            value={customDate}
            onChange={(e) => setCustomDate(e.target.value)}
            className="relay-input h-9 text-[12px] font-mono"
            aria-label="Effective project date"
          />
          <label className="btn-secondary inline-flex items-center gap-2 h-9 px-3 text-[12px] rounded cursor-pointer whitespace-nowrap">
            <Upload className="w-3.5 h-3.5 text-[#A34E00]" />
            {customFiles.length > 0 ? `${customFiles.length} file(s) selected` : 'Attach daily files'}
            <input
              type="file"
              multiple
              accept=".csv,.txt,.eml,.md,.pdf,.docx,.png,.jpg,.jpeg"
              className="hidden"
              onChange={(e) => setCustomFiles(Array.from(e.target.files || []))}
            />
          </label>
          <button
            type="button"
            disabled={busy || customFiles.length === 0}
            onClick={() => void runCustomBatch()}
            className="btn-dark h-9 px-4 text-[12px] rounded cursor-pointer whitespace-nowrap shrink-0"
          >
            {busy ? 'Running...' : 'Run Custom Batch'}
          </button>
        </div>

        <JobProgressBar
          job={activeJob}
          deduplicated={jobDeduped}
          onDismiss={() => setActiveJob(null)}
          onRetry={lastRetryAction || undefined}
        />

        {lastRun && (
          <div className="pt-3 border-t border-[#EEEEEE] text-[12px] font-mono text-[#303030] flex flex-wrap gap-x-5 gap-y-1 tabular-nums">
            <span>Last run: {String(lastRun.run_id || '—')}</span>
            <span className={`font-semibold ${stageToneClass(String(lastRun.status || ''))}`}>
              {String(lastRun.status || '')}
            </span>
            <span>Docs: {String(lastRun.documents_processed ?? 0)}</span>
            <span>Duplicates skipped: {String(lastRun.documents_duplicate ?? 0)}</span>
            <span>Events: {String(lastRun.events_created ?? 0)}</span>
            <span>Reviews: {String(lastRun.reviews_opened ?? 0)}</span>
            <span>Drafts: {String(lastRun.drafts_created ?? 0)}</span>
          </div>
        )}
      </section>

      {/* Collapsible Ingested Documents with Uncached Re-extract & Recovery */}
      {documents.length > 0 && (
        <section className="relay-card p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <button
              type="button"
              onClick={() => setShowDocs((s) => !s)}
              className="flex-1 flex flex-wrap items-center justify-between gap-2 text-left cursor-pointer"
            >
              <span className="inline-flex items-center gap-2 text-[13px] font-bold text-[#303030]">
                <FileText className="w-4 h-4 text-[#A34E00]" />
                Ingested Documents ({documents.length})
                {failedOrPendingDocs.length > 0 && (
                  <span className="font-mono text-[11px] text-[#C62828] font-semibold">
                    · {failedOrPendingDocs.length} need recovery / re-extraction
                  </span>
                )}
              </span>
              {showDocs ? (
                <ChevronDown className="w-4 h-4 text-[#666666]" />
              ) : (
                <ChevronRight className="w-4 h-4 text-[#666666]" />
              )}
            </button>
            {failedOrPendingDocs.length > 0 && (
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleRecoverDocs()}
                className="btn-brand inline-flex items-center gap-1.5 px-3 py-1 text-[11px] rounded cursor-pointer whitespace-nowrap"
              >
                <RefreshCw className={`w-3 h-3 ${busy ? 'animate-spin' : ''}`} />
                Recover Unapplied Docs ({failedOrPendingDocs.length})
              </button>
            )}
          </div>
          {showDocs && (
            <div className="mt-3 overflow-x-auto border border-[#DDDDDD] rounded">
              <table className="w-full text-[12px] text-left">
                <thead className="bg-[#F5F5F5] text-[10px] uppercase tracking-wider text-[#666666] border-b border-[#DDDDDD]">
                  <tr>
                    <th className="px-3 py-2 font-semibold">Filename &amp; Diagnostics</th>
                    <th className="px-3 py-2 font-semibold">Type</th>
                    <th className="px-3 py-2 font-semibold">Effective Date</th>
                    <th className="px-3 py-2 font-semibold">Status</th>
                    <th className="px-3 py-2 font-semibold text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#EEEEEE]">
                  {documents.map((doc) => {
                    const needsRetry = isDocRecoverable(doc);
                    const diag = doc.processing_diagnostics || {};
                    const diagParts: string[] = [];
                    if (typeof diag.event_count === 'number') {
                      diagParts.push(`${diag.event_count} event(s)`);
                    }
                    if (typeof diag.events_applied === 'number' && diag.events_applied > 0) {
                      diagParts.push(`${diag.events_applied} applied`);
                    }
                    if (typeof diag.consents_deferred === 'number' && diag.consents_deferred > 0) {
                      diagParts.push(`${diag.consents_deferred} deferred consent(s)`);
                    }
                    if (typeof diag.plan_version_number === 'number') {
                      diagParts.push(`Plan v${diag.plan_version_number}`);
                    }
                    const diagErrs = Array.isArray(diag.errors) ? diag.errors : [];
                    const diagWarns = Array.isArray(diag.warnings) ? diag.warnings : [];
                    return (
                      <tr key={doc.id}>
                        <td className="px-3 py-2">
                          <div className="font-mono text-[#303030]">{doc.filename}</div>
                          {(diagParts.length > 0 || diagErrs.length > 0 || diagWarns.length > 0) && (
                            <div className="text-[11px] text-[#666666] mt-0.5 font-mono">
                              {diagParts.join(' · ')}
                              {diagErrs.length > 0 && (
                                <span className="text-[#C62828] block">{String(diagErrs[0])}</span>
                              )}
                              {diagErrs.length === 0 && diagWarns.length > 0 && (
                                <span className="text-[#B45309] block">{String(diagWarns[0])}</span>
                              )}
                            </div>
                          )}
                        </td>
                        <td className="px-3 py-2 text-[#666666]">{doc.doc_type}</td>
                        <td className="px-3 py-2 font-mono text-[#666666]">{doc.effective_date || '—'}</td>
                        <td className={`px-3 py-2 font-mono font-semibold ${stageToneClass(doc.extraction_status)}`}>
                          {doc.extraction_status}
                          {doc.is_duplicate ? ' (dupe)' : ''}
                        </td>
                        <td className="px-3 py-2 text-right">
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() => void handleReextractDoc(doc)}
                            className={`inline-flex items-center gap-1 px-2.5 py-1 text-[11px] rounded cursor-pointer ${
                              needsRetry ? 'btn-brand' : 'btn-secondary'
                            }`}
                          >
                            <RefreshCw
                              className={`w-3 h-3 ${reextractingDocId === doc.id ? 'animate-spin' : ''}`}
                            />
                            Re-extract Without Cache
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* Tabs: Tracker | Open Alerts | Extracted Events */}
      <section className="relay-card overflow-hidden">
        <div className="px-5 py-3 border-b border-[#DDDDDD] flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-6 text-[13px]">
            <button
              type="button"
              onClick={() => setTab('tracker')}
              className={`pb-1 border-b-2 whitespace-nowrap cursor-pointer ${
                tab === 'tracker'
                  ? 'border-[#FFA500] font-bold text-[#303030]'
                  : 'border-transparent text-[#666666] hover:text-[#303030]'
              }`}
            >
              Trainee Tracker ({total})
            </button>
            <button
              type="button"
              onClick={() => setTab('alerts')}
              className={`pb-1 border-b-2 whitespace-nowrap cursor-pointer ${
                tab === 'alerts'
                  ? 'border-[#FFA500] font-bold text-[#303030]'
                  : 'border-transparent text-[#666666] hover:text-[#303030]'
              }`}
            >
              Open Alerts ({alerts.length})
            </button>
            <button
              type="button"
              onClick={() => setTab('events')}
              className={`pb-1 border-b-2 whitespace-nowrap cursor-pointer ${
                tab === 'events'
                  ? 'border-[#FFA500] font-bold text-[#303030]'
                  : 'border-transparent text-[#666666] hover:text-[#303030]'
              }`}
            >
              Extracted Events ({events.length})
            </button>
          </div>

          {tab === 'tracker' && (
            <div className="flex items-center gap-2">
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-[#666666] absolute left-2.5 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={search}
                  onChange={(e) => {
                    setOffset(0);
                    setSearch(e.target.value);
                  }}
                  placeholder="Search ID, name, email"
                  className="relay-input h-8 pl-8 pr-2.5 text-[12px] w-52"
                />
              </div>
              <select
                value={stage}
                onChange={(e) => {
                  setOffset(0);
                  setStage(e.target.value);
                }}
                className="relay-input h-8 px-2 py-0 text-[12px] cursor-pointer"
                aria-label="Filter stage"
              >
                <option value="ALL">All stages</option>
                <option value="ENROLLED">Enrolled</option>
                <option value="IN_TRAINING">In training</option>
                <option value="TRAINING_COMPLETE">Training complete</option>
                <option value="CERTIFICATION">Certification</option>
                <option value="READY_FOR_INTERVIEW">Ready for interview</option>
                <option value="INTERVIEWED">Interviewed</option>
                <option value="SHORTLISTED">Shortlisted</option>
                <option value="OFFERED">Offered</option>
                <option value="ONBOARDED">Onboarded</option>
                <option value="NOT_CLEARED">Not cleared</option>
                <option value="DROPPED">Dropped</option>
              </select>
            </div>
          )}
        </div>

        {tab === 'tracker' && (
          <>
            <div className="overflow-x-auto">
              <table className="w-full text-[12px] text-left">
                <thead className="bg-[#F5F5F5] text-[10px] uppercase tracking-wider text-[#666666] border-b border-[#DDDDDD]">
                  <tr>
                    <th className="px-5 py-2.5 font-semibold">ID · Trainee</th>
                    <th className="px-4 py-2.5 font-semibold">Overall Stage</th>
                    <th className="px-4 py-2.5 font-semibold">Track Progress &amp; Attendance</th>
                    <th className="px-4 py-2.5 font-semibold">Assessments</th>
                    <th className="px-5 py-2.5 font-semibold">Alerts</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#EEEEEE]">
                  {trainees.map((t) => (
                    <tr
                      key={t.id}
                      onClick={() => setSelectedTraineeId(t.id)}
                      className="hover:bg-[#FFF8EB] cursor-pointer transition-colors"
                    >
                      <td className="px-5 py-2.5">
                        <div className="font-semibold text-[#303030]">{t.full_name}</div>
                        <div className="font-mono text-[11px] text-[#666666]">{t.trainee_code}</div>
                      </td>
                      <td className={`px-4 py-2.5 font-semibold whitespace-nowrap ${stageToneClass(t.overall_stage)}`}>
                        {formatStageLabel(t.overall_stage)}
                      </td>
                      <td className="px-4 py-2.5 space-y-0.5">
                        {(t.tracks || []).length === 0 ? (
                          <span className="text-[#666666]">Not enrolled</span>
                        ) : (
                          (t.tracks || []).map((tr) => {
                            const bp = tr.attendance_pct_bp ?? tr.attendance_pct_held_bp ?? 0;
                            return (
                              <div key={tr.id} className="font-mono text-[11px] tabular-nums text-[#303030]">
                                <span className="font-sans font-semibold text-[#303030]">{tr.skill}</span>{' '}
                                {tr.sessions_present}/{tr.sessions_held} ({(Number(bp) / 100).toFixed(0)}%)
                                {tr.sessions_conflicted > 0 && (
                                  <span className="text-[#C62828]"> · {tr.sessions_conflicted} conflict</span>
                                )}
                                {tr.sessions_missing > 0 && (
                                  <span className="text-[#B45309]"> · {tr.sessions_missing} missing</span>
                                )}
                              </div>
                            );
                          })
                        )}
                      </td>
                      <td className="px-4 py-2.5 font-mono text-[11px] tabular-nums space-y-0.5">
                        {(t.assessments || []).length === 0 ? (
                          <span className="text-[#666666]">—</span>
                        ) : (
                          (t.assessments || []).map((a) => (
                            <div key={a.id} className={stageToneClass(a.outcome)}>
                              {a.skill} #{a.attempt_number}: {a.score !== null ? a.score : a.raw_value} ({a.outcome})
                            </div>
                          ))
                        )}
                      </td>
                      <td className="px-5 py-2.5 text-[11px]">
                        {(t.open_alerts || []).length === 0 ? (
                          <span className="text-[#16843A]">Clear</span>
                        ) : (
                          <div className="space-y-0.5">
                            {(t.open_alerts || []).slice(0, 2).map((a) => (
                              <div key={a.id} className={stageToneClass(a.severity)}>
                                {a.rule_id} · {a.title}
                              </div>
                            ))}
                            {(t.open_alerts || []).length > 2 && (
                              <div className="text-[#666666]">+{t.open_alerts.length - 2} more</div>
                            )}
                          </div>
                        )}
                      </td>
                    </tr>
                  ))}
                  {trainees.length === 0 && (
                    <tr>
                      <td colSpan={5} className="px-5 py-6 text-center text-[#666666]">
                        No trainees match the current filter.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
            {total > limit && (
              <div className="px-5 py-3 border-t border-[#DDDDDD] flex items-center justify-between text-[12px] text-[#666666] tabular-nums">
                <span>
                  Showing {offset + 1}–{Math.min(offset + limit, total)} of {total}
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={offset === 0}
                    onClick={() => setOffset(Math.max(0, offset - limit))}
                    className="btn-secondary px-2.5 py-1 rounded cursor-pointer"
                  >
                    Previous
                  </button>
                  <button
                    type="button"
                    disabled={offset + limit >= total}
                    onClick={() => setOffset(offset + limit)}
                    className="btn-secondary px-2.5 py-1 rounded cursor-pointer"
                  >
                    Next
                  </button>
                </div>
              </div>
            )}
          </>
        )}

        {tab === 'alerts' && (
          <div className="overflow-x-auto">
            <table className="w-full text-[12px] text-left">
              <thead className="bg-[#F5F5F5] text-[10px] uppercase tracking-wider text-[#666666] border-b border-[#DDDDDD]">
                <tr>
                  <th className="px-5 py-2.5 font-semibold">Severity · Rule</th>
                  <th className="px-4 py-2.5 font-semibold">Trainee</th>
                  <th className="px-4 py-2.5 font-semibold">Alert</th>
                  <th className="px-5 py-2.5 font-semibold">Suggested Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#EEEEEE]">
                {alerts.map((a) => (
                  <tr key={a.id}>
                    <td className="px-5 py-2.5 font-mono whitespace-nowrap">
                      <span className={`font-semibold ${stageToneClass(a.severity)}`}>{a.severity}</span>
                      <span className="text-[#666666]"> · {a.rule_id}</span>
                    </td>
                    <td className="px-4 py-2.5 text-[#303030] whitespace-nowrap">
                      {a.trainee_code ? `${a.trainee_code} · ${a.full_name}` : 'Project'}
                    </td>
                    <td className="px-4 py-2.5">
                      <div className="font-semibold text-[#303030]">{a.title}</div>
                      <div className="text-[#666666] text-[11px] mt-0.5">{a.description}</div>
                    </td>
                    <td className="px-5 py-2.5 text-[#303030]">{a.suggested_action}</td>
                  </tr>
                ))}
                {alerts.length === 0 && (
                  <tr>
                    <td colSpan={4} className="px-5 py-6 text-center text-[#666666]">
                      No open risk alerts.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}

        {tab === 'events' && (
          <div className="overflow-x-auto">
            <table className="w-full text-[12px] text-left">
              <thead className="bg-[#F5F5F5] text-[10px] uppercase tracking-wider text-[#666666] border-b border-[#DDDDDD]">
                <tr>
                  <th className="px-5 py-2.5 font-semibold">Date</th>
                  <th className="px-4 py-2.5 font-semibold">Type · Certainty</th>
                  <th className="px-4 py-2.5 font-semibold">Subject</th>
                  <th className="px-5 py-2.5 font-semibold">Summary &amp; Verbatim Quote</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#EEEEEE]">
                {events.map((ev) => (
                  <tr key={ev.id}>
                    <td className="px-5 py-2.5 font-mono tabular-nums text-[#666666] whitespace-nowrap">
                      {ev.effective_date}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-[11px] whitespace-nowrap">
                      <div className="text-[#303030] font-semibold">{ev.event_type}</div>
                      <div className={`font-semibold ${stageToneClass(ev.certainty)}`}>{ev.certainty}</div>
                    </td>
                    <td className="px-4 py-2.5 text-[#303030]">{ev.raw_subject || '—'}</td>
                    <td className="px-5 py-2.5">
                      <div className="text-[#303030]">{ev.summary}</div>
                      {ev.supporting_quote && (
                        <div className="font-mono text-[11px] text-[#666666] mt-0.5">
                          “{ev.supporting_quote}” ({ev.source_filename || 'source'})
                        </div>
                      )}
                    </td>
                  </tr>
                ))}
                {events.length === 0 && (
                  <tr>
                    <td colSpan={4} className="px-5 py-6 text-center text-[#666666]">
                      No unstructured update events extracted yet.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <TraineeDetailDrawer
        projectId={projectId}
        traineeId={selectedTraineeId}
        traineeIds={filteredTraineeIds}
        onSelectTrainee={(id) => setSelectedTraineeId(id)}
        reviewer={reviewer}
        simulatedDate={simulatedDate}
        onNotify={onNotify}
        onEnrolmentConfirmed={() => {
          void loadData();
          onRefreshGlobal();
        }}
        onClose={() => setSelectedTraineeId(null)}
      />
    </div>
  );
}
