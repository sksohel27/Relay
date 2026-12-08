import { AlertTriangle, CheckCircle2, Loader2, X } from 'lucide-react';
import { formatStageLabel, type ProcessingJob } from '../types/relay';

interface JobProgressBarProps {
  job: ProcessingJob | null;
  deduplicated?: boolean;
  onDismiss?: () => void;
  onRetry?: () => void;
}

export function JobProgressBar({ job, deduplicated, onDismiss, onRetry }: JobProgressBarProps) {
  if (!job) return null;

  const isRunning = job.status === 'QUEUED' || job.status === 'IN_PROGRESS';
  const isDone = job.status === 'COMPLETED';
  const isInterrupted = job.error_category === 'INTERRUPTED_ON_RESTART';
  const isFailed = job.status === 'FAILED_RETRYABLE' || job.status === 'FAILED_PERMANENT';
  const pct = Math.max(5, Math.min(100, Number(job.progress_pct || 0)));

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
          <span className="opacity-40">·</span>
          <span className="truncate">{job.current_step || job.job_type}</span>
          {deduplicated && (
            <span className="font-mono text-[11px] text-slate-600">(reused existing job)</span>
          )}
        </div>
        <div className="flex items-center gap-2 font-mono text-[11px] shrink-0 tabular-nums">
          <span className="opacity-70">{job.id}</span>
          <span>{pct}%</span>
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
