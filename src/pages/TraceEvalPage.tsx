import { useCallback, useEffect, useRef, useState } from 'react';
import { ChevronDown, ChevronRight, Download, Play, RefreshCw, Search } from 'lucide-react';
import { JobProgressBar } from '../components/JobProgressBar';
import {
  buildScopedIdempotencyKey,
  pollJobUntilDone,
  relayApi,
  triggerTextDownload,
} from '../services/api';
import {
  stageToneClass,
  type AgentTraceItem,
  type DiscoveredModel,
  type EvaluationReport,
  type ProcessingJob,
  type TraceListResponse,
} from '../types/relay';

interface TraceEvalPageProps {
  projectId: number;
  onNotify: (msg: string, tone?: 'ok' | 'err') => void;
}

const PAGE_LIMIT = 50;

function unwrapTraces(payload: TraceListResponse | AgentTraceItem[] | null | undefined): {
  items: AgentTraceItem[];
  total: number;
} {
  if (Array.isArray(payload)) {
    return { items: payload, total: payload.length };
  }
  if (payload && typeof payload === 'object') {
    const items = Array.isArray(payload.items) ? payload.items : [];
    const total = typeof payload.total === 'number' ? payload.total : items.length;
    return { items, total };
  }
  return { items: [], total: 0 };
}

function escapeCsvCell(val: unknown): string {
  const s = val === null || val === undefined ? '' : String(val);
  if (s.includes(',') || s.includes('"') || s.includes('\n')) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function TraceEvalPage({ projectId, onNotify }: TraceEvalPageProps) {
  const [tab, setTab] = useState<'traces' | 'eval'>('traces');
  const [traces, setTraces] = useState<AgentTraceItem[]>([]);
  const [totalTraces, setTotalTraces] = useState(0);
  const [loadingTraces, setLoadingTraces] = useState(false);
  const [offset, setOffset] = useState(0);
  const [search, setSearch] = useState('');
  const [agentFilter, setAgentFilter] = useState('');
  const [modelFilter, setModelFilter] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [expandedId, setExpandedId] = useState<number | null>(null);

  const [evalReport, setEvalReport] = useState<EvaluationReport | null>(null);
  const [loadingEval, setLoadingEval] = useState(false);
  const [discoveredModels, setDiscoveredModels] = useState<DiscoveredModel[]>([]);
  const [selectedModels, setSelectedModels] = useState<string[]>([]);
  const [includeScale, setIncludeScale] = useState(false);
  const [runningEval, setRunningEval] = useState(false);
  const [activeJob, setActiveJob] = useState<ProcessingJob | null>(null);
  const [jobDeduped, setJobDeduped] = useState(false);
  const pollAbortRef = useRef<AbortController | null>(null);

  const loadTraces = useCallback(async () => {
    setLoadingTraces(true);
    try {
      const res = await relayApi.listTraces(projectId, {
        limit: PAGE_LIMIT,
        offset,
        agent_name: agentFilter || undefined,
        model_id: modelFilter.trim() || undefined,
        status: statusFilter || undefined,
        search: search.trim() || undefined,
      });
      const unwrapped = unwrapTraces(res?.data);
      setTraces(unwrapped.items);
      setTotalTraces(unwrapped.total);
    } catch (e) {
      setTraces([]);
      setTotalTraces(0);
      onNotify((e as Error).message || 'Failed to load execution traces.', 'err');
    } finally {
      setLoadingTraces(false);
    }
  }, [projectId, offset, agentFilter, modelFilter, statusFilter, search, onNotify]);

  const loadEvalAndModels = useCallback(async () => {
    setLoadingEval(true);
    try {
      const [eRes, mRes] = await Promise.all([
        relayApi.getEvaluation().catch(() => ({ ok: true, data: null })),
        relayApi.discoverModels(false).catch(() => null),
      ]);
      setEvalReport(eRes?.data && typeof eRes.data === 'object' ? eRes.data : null);
      const list = Array.isArray(mRes?.data?.models) ? mRes.data.models : [];
      setDiscoveredModels(list.filter((m) => m.compatible_text));
    } finally {
      setLoadingEval(false);
    }
  }, []);

  useEffect(() => {
    setOffset(0);
    setExpandedId(null);
  }, [projectId, agentFilter, statusFilter]);

  useEffect(() => {
    void loadTraces();
  }, [loadTraces]);

  useEffect(() => {
    void loadEvalAndModels();
  }, [loadEvalAndModels]);

  // Resume polling if an evaluation job is already in progress
  useEffect(() => {
    pollAbortRef.current?.abort();
    const ctrl = new AbortController();
    pollAbortRef.current = ctrl;
    relayApi
      .listJobs({ jobType: 'EVALUATION_RUN', limit: 5 })
      .then(async (res) => {
        if (ctrl.signal.aborted) return;
        const jobs = Array.isArray(res?.data) ? res.data : [];
        const running = jobs.find((j) => j.status === 'QUEUED' || j.status === 'IN_PROGRESS');
        if (running) {
          setRunningEval(true);
          setActiveJob(running);
          const done = await pollJobUntilDone(running.id, (j) => setActiveJob(j), { signal: ctrl.signal });
          setRunningEval(false);
          if (done.status === 'COMPLETED') {
            const payload = (done.result?.data || done.result) as EvaluationReport | null;
            if (payload && payload.summary) {
              setEvalReport(payload);
            } else {
              const latest = await relayApi.getEvaluation();
              setEvalReport(latest?.data || null);
            }
          }
        }
      })
      .catch((e: unknown) => {
        if ((e as Error)?.name !== 'AbortError') setRunningEval(false);
      });
    return () => {
      ctrl.abort();
    };
  }, []);

  const handleRunEval = async (withScale: boolean) => {
    if (runningEval) return;
    setRunningEval(true);
    pollAbortRef.current?.abort();
    const ctrl = new AbortController();
    pollAbortRef.current = ctrl;
    try {
      const modelsArg = selectedModels.length > 0 ? selectedModels : undefined;
      const idemKey = await buildScopedIdempotencyKey(
        'global:evaluation',
        { include_scale: withScale, models: modelsArg || [] },
        String(Math.floor(Date.now() / 5000)),
      );
      const sub = await relayApi.runEvaluationAsync(withScale, idemKey, modelsArg);
      setActiveJob(sub.job);
      setJobDeduped(sub.deduplicated);
      const done = await pollJobUntilDone(sub.job.id, (j) => setActiveJob(j), { signal: ctrl.signal });
      if (done.status !== 'COMPLETED') {
        onNotify(done.error_message || `Evaluation job ended with ${done.status}.`, 'err');
        return;
      }
      const report =
        ((done.result?.data || done.result) as EvaluationReport | undefined)?.summary
          ? ((done.result?.data || done.result) as EvaluationReport)
          : (await relayApi.getEvaluation()).data;
      if (report) {
        setEvalReport(report);
        onNotify(
          `Evaluation finished: ${report.summary?.passed ?? 0}/${report.summary?.total_cases ?? 0} passed (${report.summary?.skipped_live_ollama ?? 0} live skipped).`,
        );
      }
    } catch (e) {
      if ((e as Error)?.name !== 'AbortError') {
        onNotify((e as Error).message, 'err');
      }
    } finally {
      setRunningEval(false);
    }
  };

  const handleExportJson = () => {
    triggerTextDownload(
      `relay_traces_project_${projectId}.json`,
      JSON.stringify({ total: totalTraces, exported: traces.length, items: traces }, null, 2),
      'application/json;charset=utf-8',
    );
    onNotify(`Exported ${traces.length} execution trace(s) as JSON.`);
  };

  const handleExportCsv = () => {
    const header = [
      'id',
      'created_at',
      'agent_name',
      'processing_stage',
      'processing_status',
      'execution_mode',
      'model_id',
      'thinking_enabled',
      'context_length',
      'max_output_tokens',
      'cache_hit',
      'retry_count',
      'execution_duration_ms',
      'error_category',
      'error_message',
    ];
    const rows = traces.map((t) => [
      t.id,
      t.created_at || t.timestamp || '',
      t.agent_name || '',
      t.processing_stage || '',
      t.processing_status || '',
      t.execution_mode || (t.is_live_llm ? 'LIVE_LLM' : 'DETERMINISTIC'),
      t.model_id || '',
      t.thinking_enabled === null || t.thinking_enabled === undefined ? '' : String(Boolean(t.thinking_enabled)),
      t.context_length ?? '',
      t.max_output_tokens ?? '',
      t.cache_hit ? 'yes' : 'no',
      t.retry_count ?? 0,
      t.execution_duration_ms ?? 0,
      t.error_category || '',
      t.error_message || '',
    ]);
    const csv = [header.join(','), ...rows.map((r) => r.map(escapeCsvCell).join(','))].join('\n');
    triggerTextDownload(`relay_traces_project_${projectId}.csv`, csv, 'text/csv;charset=utf-8');
    onNotify(`Exported ${traces.length} execution trace(s) as CSV.`);
  };

  const toggleModelSelection = (name: string) => {
    setSelectedModels((prev) => (prev.includes(name) ? prev.filter((m) => m !== name) : [...prev, name]));
  };

  const evalCases = Array.isArray(evalReport?.cases) ? evalReport.cases : [];
  const scaleBench = Array.isArray(evalReport?.scale_benchmarks) ? evalReport.scale_benchmarks : [];
  const modelsEval = Array.isArray(evalReport?.live_llm_eval?.models_evaluated)
    ? evalReport.live_llm_eval!.models_evaluated!
    : [];
  const ocrFixtures = Array.isArray(evalReport?.real_ocr_eval?.fixture_results)
    ? evalReport.real_ocr_eval!.fixture_results!
    : [];
  const summaryTotal = evalReport?.summary?.total_cases ?? evalCases.length;
  const summarySkipped = evalReport?.summary?.skipped_live_ollama ?? 0;
  const summaryExecuted = Math.max(0, summaryTotal - summarySkipped);

  return (
    <div className="space-y-5">
      {/* Header tabs */}
      <div className="relay-card px-5 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-6 text-[13px]">
          <button
            type="button"
            onClick={() => setTab('traces')}
            className={`pb-1 border-b-2 whitespace-nowrap cursor-pointer transition-colors ${
              tab === 'traces'
                ? 'border-[#FFA500] font-bold text-[#303030]'
                : 'border-transparent text-[#666666] hover:text-[#303030]'
            }`}
          >
            Execution Traces ({totalTraces})
          </button>
          <button
            type="button"
            onClick={() => setTab('eval')}
            className={`pb-1 border-b-2 whitespace-nowrap cursor-pointer transition-colors ${
              tab === 'eval'
                ? 'border-[#FFA500] font-bold text-[#303030]'
                : 'border-transparent text-[#666666] hover:text-[#303030]'
            }`}
          >
            Evaluation &amp; Benchmarks
          </button>
        </div>

        {tab === 'traces' ? (
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => void loadTraces()}
              className="btn-secondary inline-flex items-center gap-1.5 px-3 py-1.5 text-[12px] rounded cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loadingTraces ? 'animate-spin' : ''}`} />
              Refresh
            </button>
            <button
              type="button"
              disabled={traces.length === 0}
              onClick={handleExportJson}
              className="btn-secondary inline-flex items-center gap-1.5 px-3 py-1.5 text-[12px] rounded cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" /> JSON
            </button>
            <button
              type="button"
              disabled={traces.length === 0}
              onClick={handleExportCsv}
              className="btn-secondary inline-flex items-center gap-1.5 px-3 py-1.5 text-[12px] rounded cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" /> CSV
            </button>
          </div>
        ) : (
          <div className="flex flex-wrap items-center gap-2.5">
            <label className="inline-flex items-center gap-1.5 text-[12px] text-[#303030] cursor-pointer">
              <input
                type="checkbox"
                checked={includeScale}
                onChange={(e) => setIncludeScale(e.target.checked)}
                className="rounded border-[#DDDDDD]"
              />
              Include Scale Bench (20→10,000)
            </label>
            <button
              type="button"
              disabled={runningEval}
              onClick={() => void handleRunEval(includeScale)}
              className="btn-brand inline-flex items-center gap-1.5 px-3.5 py-1.5 text-[12px] rounded cursor-pointer whitespace-nowrap"
            >
              <Play className="w-3.5 h-3.5" />
              {runningEval ? 'Running Suite...' : 'Run Evaluation Suite'}
            </button>
          </div>
        )}
      </div>

      {/* TRACES TAB */}
      {tab === 'traces' && (
        <div className="space-y-4">
          {/* Filter bar */}
          <div className="relay-card p-3.5 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2.5">
            <div className="relative lg:col-span-2">
              <Search className="w-3.5 h-3.5 text-[#666666] absolute left-2.5 top-2.5 pointer-events-none" />
              <input
                type="text"
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value);
                  setOffset(0);
                }}
                placeholder="Search stage, input, run ID, or error..."
                className="relay-input w-full h-8 pl-8 text-[12px]"
              />
            </div>
            <select
              value={agentFilter}
              onChange={(e) => setAgentFilter(e.target.value)}
              aria-label="Filter by agent"
              className="relay-input h-8 text-[12px] py-0 cursor-pointer"
            >
              <option value="">All Agents</option>
              <option value="PlannerAgent">PlannerAgent</option>
              <option value="UpdateExtractorAgent">UpdateExtractorAgent</option>
              <option value="CommunicationDrafterAgent">CommunicationDrafterAgent</option>
            </select>
            <input
              type="text"
              value={modelFilter}
              onChange={(e) => {
                setModelFilter(e.target.value);
                setOffset(0);
              }}
              placeholder="Model (e.g. qwen3:4b)"
              className="relay-input h-8 text-[12px] font-mono"
            />
            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              aria-label="Filter by status"
              className="relay-input h-8 text-[12px] py-0 cursor-pointer"
            >
              <option value="">All Statuses</option>
              <option value="SUCCESS">SUCCESS</option>
              <option value="PARTIAL_SUCCESS">PARTIAL_SUCCESS</option>
              <option value="FAILED">FAILED</option>
              <option value="FALLBACK">FALLBACK</option>
              <option value="PENDING_INFERENCE">PENDING_INFERENCE</option>
            </select>
          </div>

          <section className="relay-card divide-y divide-[#EEEEEE] overflow-hidden">
            {loadingTraces && traces.length === 0 && (
              <div className="px-5 py-8 text-center text-[13px] text-[#666666]">Loading execution traces...</div>
            )}
            {!loadingTraces && traces.length === 0 && (
              <div className="px-5 py-10 text-center text-[13px] text-[#666666]">
                No agent execution traces match the current filters.
              </div>
            )}
            {traces.map((t) => {
              const open = expandedId === t.id;
              const ts = String(t.created_at || t.timestamp || '');
              const toolCalls = Array.isArray(t.tool_calls) ? t.tool_calls : [];
              const validations = Array.isArray(t.validation_results) ? t.validation_results : [];
              const paramsUsed =
                t.params_used && typeof t.params_used === 'object' ? t.params_used : null;
              const modeLabel = t.execution_mode || (t.is_live_llm ? 'LIVE_LLM' : 'DETERMINISTIC');
              return (
                <div key={t.id}>
                  <button
                    type="button"
                    onClick={() => setExpandedId(open ? null : t.id)}
                    className="w-full px-5 py-3 text-left hover:bg-[#FAFAFA] flex flex-wrap items-center justify-between gap-3 text-[12px] cursor-pointer"
                  >
                    <div className="flex flex-wrap items-center gap-2 min-w-0">
                      {open ? (
                        <ChevronDown className="w-4 h-4 text-[#666666] shrink-0" />
                      ) : (
                        <ChevronRight className="w-4 h-4 text-[#666666] shrink-0" />
                      )}
                      <span className="font-mono font-semibold text-[#303030]">{t.agent_name || 'Agent'}</span>
                      <span className="text-[#CCCCCC]">·</span>
                      <span className="text-[#303030] truncate max-w-[240px]">{t.processing_stage || '—'}</span>
                      <span className="text-[#CCCCCC]">·</span>
                      <span className={`font-mono font-semibold ${stageToneClass(t.processing_status || '')}`}>
                        {t.processing_status || 'UNKNOWN'}
                      </span>
                      <span className="text-[#CCCCCC]">·</span>
                      <span className="font-mono text-[11px] text-[#666666]">
                        {modeLabel}
                        {t.model_id ? ` (${t.model_id})` : ''}
                      </span>
                      {t.cache_hit ? (
                        <span className="font-mono text-[10px] text-[#1D4ED8] font-medium">cache-hit</span>
                      ) : null}
                    </div>
                    <div className="font-mono text-[11px] text-[#666666] tabular-nums shrink-0">
                      {t.execution_duration_ms ?? 0} ms · {t.prompt_version || '—'} ·{' '}
                      {ts ? ts.slice(0, 19).replace('T', ' ') : '—'}
                    </div>
                  </button>

                  {open && (
                    <div className="px-5 pb-4 pt-3 bg-[#FAFAFA] border-t border-[#EEEEEE] space-y-3 text-[11px] font-mono">
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-sans text-[12px] bg-white border border-[#DDDDDD] rounded p-3">
                        <div>
                          <div className="text-[10px] uppercase tracking-wider text-[#666666]">Execution Mode</div>
                          <div className="font-mono text-[#303030] font-semibold mt-0.5">{modeLabel}</div>
                        </div>
                        <div>
                          <div className="text-[10px] uppercase tracking-wider text-[#666666]">Thinking Enabled</div>
                          <div className="font-mono text-[#303030] mt-0.5">
                            {t.thinking_enabled === null || t.thinking_enabled === undefined
                              ? '—'
                              : t.thinking_enabled
                                ? 'true'
                                : 'false'}
                          </div>
                        </div>
                        <div>
                          <div className="text-[10px] uppercase tracking-wider text-[#666666]">Context / Max Out</div>
                          <div className="font-mono text-[#303030] tabular-nums mt-0.5">
                            {t.context_length ?? '—'} / {t.max_output_tokens ?? '—'}
                          </div>
                        </div>
                        <div>
                          <div className="text-[10px] uppercase tracking-wider text-[#666666]">Retries / Review</div>
                          <div className="font-mono text-[#303030] tabular-nums mt-0.5">
                            {t.retry_count ?? 0} retries · {t.human_review_required ? 'review req.' : 'ok'}
                          </div>
                        </div>
                      </div>

                      <div className="text-[#666666]">
                        Run: <span className="text-[#303030]">{t.run_id || '—'}</span> · Input:{' '}
                        <span className="text-[#303030]">{t.input_reference || '—'}</span>
                        {t.input_summary ? ` (${t.input_summary})` : ''}
                        {t.model_digest ? ` · Digest: ${t.model_digest.slice(0, 12)}` : ''}
                      </div>

                      {t.error_message && (
                        <div className="p-2.5 bg-[#FEF2F2] border border-[#FECACA] rounded text-[#C62828]">
                          Error ({t.error_category || 'ERROR'}): {t.error_message}
                        </div>
                      )}

                      {paramsUsed && Object.keys(paramsUsed).length > 0 && (
                        <div>
                          <div className="text-[#666666] uppercase tracking-wider mb-1 font-sans font-semibold text-[10px]">
                            Parameters Used
                          </div>
                          <pre className="p-2.5 bg-white border border-[#DDDDDD] rounded overflow-x-auto max-h-32 text-[#303030]">
                            {JSON.stringify(paramsUsed, null, 2)}
                          </pre>
                        </div>
                      )}

                      {validations.length > 0 && (
                        <div>
                          <div className="text-[#666666] uppercase tracking-wider mb-1 font-sans font-semibold text-[10px]">
                            Validation Checks ({validations.length})
                          </div>
                          <pre className="p-2.5 bg-white border border-[#DDDDDD] rounded overflow-x-auto max-h-40 text-[#303030]">
                            {JSON.stringify(validations, null, 2)}
                          </pre>
                        </div>
                      )}

                      {toolCalls.length > 0 && (
                        <div>
                          <div className="text-[#666666] uppercase tracking-wider mb-1 font-sans font-semibold text-[10px]">
                            Tool Calls ({toolCalls.length})
                          </div>
                          <pre className="p-2.5 bg-white border border-[#DDDDDD] rounded overflow-x-auto max-h-44 text-[#303030]">
                            {JSON.stringify(toolCalls, null, 2)}
                          </pre>
                        </div>
                      )}

                      {t.output_payload !== null && t.output_payload !== undefined && (
                        <div>
                          <div className="text-[#666666] uppercase tracking-wider mb-1 font-sans font-semibold text-[10px]">
                            Output Payload
                          </div>
                          <pre className="p-2.5 bg-white border border-[#DDDDDD] rounded overflow-x-auto max-h-56 text-[#303030]">
                            {typeof t.output_payload === 'string'
                              ? t.output_payload
                              : JSON.stringify(t.output_payload, null, 2)}
                          </pre>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </section>

          {/* Pagination */}
          {totalTraces > PAGE_LIMIT && (
            <div className="flex items-center justify-between text-[12px] text-[#666666]">
              <span className="font-mono tabular-nums">
                Showing {offset + 1}–{Math.min(offset + traces.length, totalTraces)} of {totalTraces}
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={offset === 0}
                  onClick={() => setOffset(Math.max(0, offset - PAGE_LIMIT))}
                  className="btn-secondary px-3 py-1 rounded text-[12px] cursor-pointer"
                >
                  Previous
                </button>
                <button
                  type="button"
                  disabled={offset + PAGE_LIMIT >= totalTraces}
                  onClick={() => setOffset(offset + PAGE_LIMIT)}
                  className="btn-secondary px-3 py-1 rounded text-[12px] cursor-pointer"
                >
                  Next
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* EVALUATION TAB */}
      {tab === 'eval' && (
        <div className="space-y-5">
          {/* Optional multi-model comparison picker */}
          {discoveredModels.length > 0 && (
            <div className="relay-card p-4 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-[12px] font-bold uppercase tracking-wider text-[#303030]">
                  Optional Live Model Comparison
                </h3>
                <span className="text-[11px] text-[#666666]">
                  Leave unchecked to evaluate the configured primary model only.
                </span>
              </div>
              <div className="flex flex-wrap gap-3 text-[12px]">
                {discoveredModels.map((m) => (
                  <label key={m.name} className="inline-flex items-center gap-1.5 cursor-pointer font-mono">
                    <input
                      type="checkbox"
                      checked={selectedModels.includes(m.name)}
                      onChange={() => toggleModelSelection(m.name)}
                      className="rounded border-[#DDDDDD]"
                    />
                    <span className="text-[#303030]">{m.name}</span>
                    <span className="text-[#666666] text-[11px]">({m.size_gb} GB)</span>
                  </label>
                ))}
              </div>
            </div>
          )}

          <JobProgressBar
            job={activeJob}
            deduplicated={jobDeduped}
            onDismiss={() => setActiveJob(null)}
            onRetry={() => void handleRunEval(includeScale)}
          />

          {loadingEval && !evalReport ? (
            <div className="relay-card p-8 text-center text-[13px] text-[#666666]">
              Loading latest evaluation report...
            </div>
          ) : evalReport ? (
            <>
              {/* Summary KPIs */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3.5">
                <div className="relay-card px-4 py-3.5">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">
                    Executed Passed
                  </div>
                  <div className="font-display text-[22px] font-bold text-[#16843A] tabular-nums mt-1">
                    {evalReport.summary?.passed ?? 0} / {summaryExecuted}
                  </div>
                </div>
                <div className="relay-card px-4 py-3.5">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">Failed</div>
                  <div
                    className={`font-display text-[22px] font-bold tabular-nums mt-1 ${
                      (evalReport.summary?.failed ?? 0) > 0 ? 'text-[#C62828]' : 'text-[#303030]'
                    }`}
                  >
                    {evalReport.summary?.failed ?? 0}
                  </div>
                </div>
                <div className="relay-card px-4 py-3.5">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">
                    Live Ollama Status
                  </div>
                  <div
                    className={`font-mono text-[13px] font-semibold mt-2 ${
                      evalReport.ollama_live_status === 'online' ? 'text-[#16843A]' : 'text-[#B45309]'
                    }`}
                  >
                    {evalReport.ollama_live_status || 'unknown'} ({summarySkipped} skipped)
                  </div>
                </div>
                <div className="relay-card px-4 py-3.5">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">
                    Generated / Platform
                  </div>
                  <div className="font-mono text-[11px] text-[#303030] tabular-nums mt-2">
                    {(evalReport.generated_at || '').slice(0, 19).replace('T', ' ') || '—'}
                  </div>
                  {evalReport.platform && (
                    <div className="font-mono text-[10px] text-[#666666] truncate">{evalReport.platform}</div>
                  )}
                </div>
              </div>

              {/* Deterministic Cases & EV-16 Probe */}
              <section className="relay-card overflow-hidden">
                <div className="px-5 py-3.5 border-b border-[#DDDDDD]">
                  <h3 className="font-display text-[14px] font-bold text-[#303030] heading-accent">
                    Deterministic Verification Cases &amp; Runtime Probe ({evalCases.length})
                  </h3>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-[12px] text-left">
                    <thead className="bg-[#F5F5F5] text-[10px] uppercase tracking-wider text-[#666666] border-b border-[#DDDDDD]">
                      <tr>
                        <th className="px-5 py-2.5 font-semibold">ID</th>
                        <th className="px-4 py-2.5 font-semibold">Category</th>
                        <th className="px-4 py-2.5 font-semibold">Case</th>
                        <th className="px-4 py-2.5 font-semibold">Mode</th>
                        <th className="px-4 py-2.5 font-semibold">Status</th>
                        <th className="px-5 py-2.5 font-semibold text-right">Time</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#EEEEEE]">
                      {evalCases.map((c) => (
                        <tr key={c.id}>
                          <td className="px-5 py-2 font-mono text-[#666666]">{c.id}</td>
                          <td className="px-4 py-2 text-[#303030]">{c.category}</td>
                          <td className="px-4 py-2">
                            <div className="font-semibold text-[#303030]">{c.title}</div>
                            <div className="text-[11px] text-[#666666]">{c.details}</div>
                          </td>
                          <td className="px-4 py-2 font-mono text-[11px] text-[#666666]">{c.mode}</td>
                          <td className={`px-4 py-2 font-mono font-semibold whitespace-nowrap ${stageToneClass(c.status)}`}>
                            {c.status}
                          </td>
                          <td className="px-5 py-2 text-right font-mono tabular-nums text-[#666666]">
                            {c.duration_ms ?? 0} ms
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              {/* Live LLM Evaluation & OCR Evaluation side-by-side */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <section className="relay-card p-5 space-y-3">
                  <div className="flex items-center justify-between gap-2 pb-2 border-b border-[#EEEEEE]">
                    <h3 className="font-display text-[14px] font-bold text-[#303030]">
                      Live Local LLM Evaluation (Uncached)
                    </h3>
                    <span className="font-mono text-[11px] font-semibold text-[#B45309]">
                      {evalReport.live_llm_eval?.execution_status || 'NOT_EXECUTED'}
                    </span>
                  </div>
                  {evalReport.live_llm_eval?.reason && (
                    <p className="text-[12px] text-[#666666]">{evalReport.live_llm_eval.reason}</p>
                  )}
                  {modelsEval.length > 0 ? (
                    <div className="overflow-x-auto">
                      <table className="w-full text-[12px] text-left">
                        <thead className="bg-[#F5F5F5] text-[10px] uppercase tracking-wider text-[#666666] border-b border-[#DDDDDD]">
                          <tr>
                            <th className="px-3 py-2 font-semibold">Model</th>
                            <th className="px-3 py-2 font-semibold text-right">Tasks Passed</th>
                            <th className="px-3 py-2 font-semibold text-right">Field Accuracy</th>
                            <th className="px-3 py-2 font-semibold text-right">Duration</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#EEEEEE] font-mono tabular-nums">
                          {modelsEval.map((m) => (
                            <tr key={m.model}>
                              <td className="px-3 py-2 text-[#303030] font-semibold">{m.model}</td>
                              <td className="px-3 py-2 text-right">
                                {m.tasks_passed}/{m.tasks_total}
                              </td>
                              <td className="px-3 py-2 text-right text-[#16843A]">
                                {(Number(m.mean_field_accuracy || 0) * 100).toFixed(1)}%
                              </td>
                              <td className="px-3 py-2 text-right">{m.total_duration_ms} ms</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : (
                    <div className="text-[12px] text-[#666666]">
                      No live Ollama model outputs measured in this run. Primary configured:{' '}
                      <span className="font-mono text-[#303030]">
                        {evalReport.live_llm_eval?.configured_primary_model || 'qwen3:4b'}
                      </span>
                      .
                    </div>
                  )}
                </section>

                <section className="relay-card p-5 space-y-3">
                  <div className="flex items-center justify-between gap-2 pb-2 border-b border-[#EEEEEE]">
                    <h3 className="font-display text-[14px] font-bold text-[#303030]">
                      PDF &amp; OCR Evaluation
                    </h3>
                    <span className="font-mono text-[11px] font-semibold text-[#B45309]">
                      {evalReport.real_ocr_eval?.execution_status ||
                        evalReport.ocr_eval?.execution_status ||
                        'NOT_EXECUTED'}
                    </span>
                  </div>
                  <div className="grid grid-cols-3 gap-2 text-[12px]">
                    <div>
                      <div className="text-[10px] uppercase text-[#666666]">OCR Model</div>
                      <div className="font-mono text-[#303030] mt-0.5">
                        {evalReport.real_ocr_eval?.ocr_model || 'glm-ocr:q8_0'}
                      </div>
                    </div>
                    <div>
                      <div className="text-[10px] uppercase text-[#666666]">Mean CER / WER</div>
                      <div className="font-mono text-[#303030] tabular-nums mt-0.5">
                        {evalReport.real_ocr_eval?.mean_cer !== null &&
                        evalReport.real_ocr_eval?.mean_cer !== undefined
                          ? `${(evalReport.real_ocr_eval.mean_cer * 100).toFixed(1)}% / ${((evalReport.real_ocr_eval.mean_wer ?? 0) * 100).toFixed(1)}%`
                          : 'Not measured'}
                      </div>
                    </div>
                    <div>
                      <div className="text-[10px] uppercase text-[#666666]">OCR Pages</div>
                      <div className="font-mono text-[#303030] tabular-nums mt-0.5">
                        {evalReport.real_ocr_eval?.measured_ocr_pages ?? 0}
                      </div>
                    </div>
                  </div>
                  {evalReport.real_ocr_eval?.native_pdf_pages_verified && (
                    <div className="text-[11px] text-[#666666]">
                      Native PDF text layer: {evalReport.real_ocr_eval.native_pdf_pages_verified}
                    </div>
                  )}
                  {ocrFixtures.length > 0 && (
                    <div className="text-[11px] font-mono text-[#666666] space-y-1 max-h-32 overflow-y-auto">
                      {ocrFixtures.map((f, i) => (
                        <div key={`ocr-${i}`} className="flex justify-between gap-2 border-b border-[#EEEEEE] pb-1">
                          <span className="truncate text-[#303030]">{String(f.name || f.fixture || `Fixture ${i + 1}`)}</span>
                          <span>{String(f.status || '—')}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </section>
              </div>

              {/* Scale Benchmarks (distinguishing Current RSS vs Peak Working Set) */}
              {scaleBench.length > 0 && (
                <section className="relay-card overflow-hidden">
                  <div className="px-5 py-3.5 border-b border-[#DDDDDD] flex flex-wrap items-center justify-between gap-2">
                    <h3 className="font-display text-[14px] font-bold text-[#303030] heading-accent">
                      Deterministic Bulk Scale Benchmarks (Measured)
                    </h3>
                    <span className="text-[11px] font-mono text-[#666666]">
                      Method: {scaleBench[0]?.memory_method || evalReport.memory_snapshot?.memory_method || 'psutil'}
                    </span>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-[12px] text-left">
                      <thead className="bg-[#F5F5F5] text-[10px] uppercase tracking-wider text-[#666666] border-b border-[#DDDDDD]">
                        <tr>
                          <th className="px-4 py-2.5 font-semibold text-right">Trainees</th>
                          <th className="px-3 py-2.5 font-semibold text-right">Seed (ms)</th>
                          <th className="px-3 py-2.5 font-semibold text-right">Attend. (ms)</th>
                          <th className="px-3 py-2.5 font-semibold text-right">Recalc (ms)</th>
                          <th className="px-3 py-2.5 font-semibold text-right">Page (ms)</th>
                          <th className="px-3 py-2.5 font-semibold text-right">Ledger (ms)</th>
                          <th className="px-3 py-2.5 font-semibold text-right">DB (KB)</th>
                          <th className="px-3 py-2.5 font-semibold text-right">Current RSS (MB)</th>
                          <th className="px-4 py-2.5 font-semibold text-right">Peak WS (MB)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#EEEEEE] font-mono tabular-nums">
                        {scaleBench.map((b) => (
                          <tr key={b.trainees}>
                            <td className="px-4 py-2 text-right font-semibold text-[#303030]">
                              {Number(b.trainees).toLocaleString()}
                            </td>
                            <td className="px-3 py-2 text-right">{b.seed_ms}</td>
                            <td className="px-3 py-2 text-right">{b.attendance_ingest_ms}</td>
                            <td className="px-3 py-2 text-right">{b.recalc_ms}</td>
                            <td className="px-3 py-2 text-right">{b.paginated_query_ms}</td>
                            <td className="px-3 py-2 text-right">{b.ledger_reconcile_ms}</td>
                            <td className="px-3 py-2 text-right">{b.db_size_kb}</td>
                            <td className="px-3 py-2 text-right">
                              {b.current_rss_mb ?? b.rss_mb ?? '—'}
                            </td>
                            <td className="px-4 py-2 text-right">{b.peak_working_set_mb ?? '—'}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}
            </>
          ) : (
            <div className="relay-card p-10 text-center text-[13px] text-[#666666]">
              No evaluation report saved yet. Click <span className="font-semibold text-[#303030]">Run Evaluation Suite</span> to execute checks.
            </div>
          )}
        </div>
      )}
    </div>
  );
}
