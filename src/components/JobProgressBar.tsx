import { useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, Loader2, X } from 'lucide-react';
import { formatStageLabel, type ProcessingJob } from '../types/relay';

interface JobProgressBarProps {
  job: ProcessingJob | null;
  deduplicated?: boolean;
  onDismiss?: () => void;
  onRetry?: () => void;
}

function formatElapsed(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return '0s';
  if (ms < 1000) return `${Math.round(ms)}ms`;
  const secs = ms / 1000;
  if (secs < 60) return `${secs.toFixed(1)}s`;
  const m = Math.floor(secs / 60);
  const s = Math.round(secs % 60);
  return `${m}m ${s}s`;
}

export function JobProgressBar({ job, deduplicated, onDismiss, onRetry }: JobProgressBarProps) {
  const isRunning = job?.status === 'QUEUED' || job?.status === 'IN_PROGRESS';
  const [liveElapsedMs, setLiveElapsedMs] = useState<number>(0);

  useEffect(() => {
    if (!job || !isRunning) return;
    const baseMs = typeof job.progress?.elapsed_ms === 'number' ? job.progress.elapsed_ms : 0;
    const anchor = Date.now() - baseMs;
    setLiveElapsedMs(baseMs);
    const id = window.setInterval(() => {
      setLiveElapsedMs(Date.now() - anchor);
    }, 1000);
    return () => window.clearInterval(id);
  }, [job?.id, isRunning, job?.progress?.elapsed_ms]);

  if (!job) return null;

  const isDone = job.status === 'COMPLETED';
  const isInterrupted = job.error_category === 'INTERRUPTED_ON_RESTART';
  const isFailed = job.status === 'FAILED_RETRYABLE' || job.status === 'FAILED_PERMANENT';
  const pct = Math.max(5, Math.min(100, Number(job.progress?.pct ?? job.progress_pct ?? 0)));
  const meta = job.progress;
  const elapsedDisplay = isRunning
    ? formatElapsed(Math.max(liveElapsedMs, Number(meta?.elapsed_ms ?? 0)))
    : typeof meta?.elapsed_ms === 'number'
      ? formatElapsed(meta.elapsed_ms)
      : null;
  const stageLabel = meta?.stage && isRunning ? formatStageLabel(meta.stage) : null;
  const callsUsed = meta?.budget?.calls_used;
  const completedCount = Array.isArray(meta?.completed_stages) ? meta.completed_stages.length : 0;

  const toneBox = isFailed
    ? 'bg-red-50 border-red-200 text-red-900'
    : isDone
      ? 'bg-emerald-50 border-emerald-200 text-emerald-900'
      : 'bg-slate-50 border-slate-200 text-slate-900';

  return (
    <div className={`border rounded-md px-3.5 py-2.5 text-[12px] space-y-1.5 ${toneBox}`} role="status">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          {isRunning && <Loader2 className="w-3.5 h-3.5 animate-spin text-blue-700 shrink-0" />}
          {isDone && <CheckCircle2 className="w-3.5 h-3.5 text-emerald-700 shrink-0" />}
          {isFailed && <AlertTriangle className="w-3.5 h-3.5 text-red-700 shrink-0" />}
          <span className="font-mono font-medium">
            {isInterrupted ? 'INTERRUPTED' : formatStageLabel(job.status)}
          </span>
          {stageLabel && (
            <>
              <span className="opacity-40">·</span>
              <span className="font-mono text-[11px] text-blue-800">{stageLabel}</span>
            </>
          )}
          <span className="opacity-40">·</span>
          <span className="truncate">{job.current_step || job.job_type}</span>
          {deduplicated && (
            <span className="font-mono text-[11px] text-slate-600">(reused existing job)</span>
          )}
        </div>
        <div className="flex items-center gap-2 font-mono text-[11px] shrink-0 tabular-nums">
          {meta?.model_id && (
            <span className="opacity-75 hidden sm:inline">
              {meta.model_id}
              {meta.cache_hit ? ' (cached)' : meta.inference_mode === 'deterministic_fallback' ? ' (fallback)' : ''}
            </span>
          )}
          {typeof callsUsed === 'number' && callsUsed > 0 && (
            <span className="opacity-70">{callsUsed} call{callsUsed === 1 ? '' : 's'}</span>
          )}
          {completedCount > 0 && isRunning && (
            <span className="opacity-70">{completedCount} step{completedCount === 1 ? '' : 's'} done</span>
          )}
          {elapsedDisplay && <span className="opacity-80">{elapsedDisplay}</span>}
          <span className="opacity-60">{job.id}</span>
          <span className="font-semibold">{pct}%</span>
          {isFailed && onRetry && job.status === 'FAILED_RETRYABLE' && (
            <button
              type="button"
              onClick={onRetry}
              className="px-2 py-0.5 text-[11px] font-sans font-medium bg-white border border-red-300 text-red-800 rounded hover:bg-red-100"
            >
              Retry
            </button>
          )}
          {!isRunning && onDismiss && (
            <button
              type="button"
              onClick={onDismiss}
              aria-label="Dismiss job status"
              className="opacity-60 hover:opacity-100"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {isRunning && (
        <div className="w-full h-1.5 bg-slate-200 rounded-full overflow-hidden">
          <div
            className="h-full bg-blue-700 transition-all duration-300"
            style={{ width: `${pct}%` }}
          />
        </div>
      )}

      {isFailed && job.error_message && (
        <div className="text-[11px] text-red-800">
          {job.error_message}
        </div>
      )}
    </div>
  );
}
