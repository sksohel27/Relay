import { useCallback, useEffect, useState } from 'react';
import { AlertTriangle } from 'lucide-react';
import { relayApi } from '../services/api';
import { formatStageLabel, stageToneClass, type ReviewItem, type ReviewerIdentity } from '../types/relay';

interface HumanReviewPageProps {
  projectId: number;
  reviewer: ReviewerIdentity;
  onRefreshGlobal: () => void;
  onNotify: (msg: string, tone?: 'ok' | 'err') => void;
}

function actionButtonClass(action: string): string {
  const a = (action || '').toUpperCase();
  if (a.includes('DROPOUT') || a === 'MARK_NOT_CLEARED' || a === 'REJECT_EXPLANATION') {
    return 'px-3 py-1.5 text-[12px] font-semibold bg-[#C62828] text-white rounded hover:bg-[#A51E1E] disabled:opacity-40 whitespace-nowrap cursor-pointer';
  }
  if (
    a === 'ACCEPT_EXPLANATION' ||
    a === 'CONTINUE_TRAINING' ||
    a === 'CONFIRM_ELIGIBLE_RETEST' ||
    a === 'ALLOW_EXCUSED_RETEST_RESCHEDULE' ||
    a === 'APPROVE_ALIAS' ||
    a === 'EXCLUDE_VENDOR_OMISSION'
  ) {
    return 'btn-brand px-3 py-1.5 text-[12px] rounded whitespace-nowrap cursor-pointer';
  }
  if (a === 'RESOLVE_ATTENDANCE_CONFLICT') {
    return 'btn-dark px-3 py-1.5 text-[12px] rounded whitespace-nowrap cursor-pointer';
  }
  return 'btn-secondary px-3 py-1.5 text-[12px] rounded whitespace-nowrap cursor-pointer';
}

export function HumanReviewPage({ projectId, reviewer, onRefreshGlobal, onNotify }: HumanReviewPageProps) {
  const [statusFilter, setStatusFilter] = useState<'OPEN' | 'RESOLVED' | 'ALL'>('OPEN');
  const [categoryFilter, setCategoryFilter] = useState('ALL');
  const [items, setItems] = useState<ReviewItem[]>([]);
  const [busyId, setBusyId] = useState<number | null>(null);
  const [notesById, setNotesById] = useState<Record<number, string>>({});
  const [manualVerifyById, setManualVerifyById] = useState<Record<number, boolean>>({});
  const [errorById, setErrorById] = useState<Record<number, string>>({});

  const load = useCallback(async () => {
    try {
      const res = await relayApi.listReviews(projectId, statusFilter === 'ALL' ? undefined : statusFilter);
      setItems(Array.isArray(res?.data) ? res.data : []);
    } catch (e) {
      onNotify((e as Error).message, 'err');
    }
  }, [projectId, statusFilter, onNotify]);

  useEffect(() => {
    void load();
  }, [load]);

  const resolve = async (item: ReviewItem, action: string, payload: Record<string, unknown> = {}) => {
    setBusyId(item.id);
    setErrorById((prev) => {
      const next = { ...prev };
      delete next[item.id];
      return next;
    });
    try {
      const res = await relayApi.resolveReview(item.id, {
        action,
        payload,
        reviewer_name: reviewer.name,
        reviewer_role: reviewer.role,
        comments: notesById[item.id] || `Resolved via Human Review (${action})`,
      });
      onNotify(res.message || `Resolved review #${item.id}.`);
      await load();
      onRefreshGlobal();
    } catch (e) {
      const msg = (e as Error).message;
      setErrorById((prev) => ({ ...prev, [item.id]: msg }));
      onNotify(msg, 'err');
    } finally {
      setBusyId(null);
    }
  };

  const categories = Array.from(new Set(items.map((i) => i.category))).sort();
  const filtered = categoryFilter === 'ALL' ? items : items.filter((i) => i.category === categoryFilter);

  const buildDropoutPayload = (item: ReviewItem, base: Record<string, unknown> = {}): Record<string, unknown> => {
    const note = (notesById[item.id] || '').trim();
    const manualChecked = Boolean(manualVerifyById[item.id]);
    return {
      ...base,
      reason: note || item.title,
      ...(manualChecked
        ? { manual_verification: true, manual_verification_note: note }
        : {}),
    };
  };

  const needsOfflineManualVerify = (item: ReviewItem): boolean => {
    if (item.category !== 'DROPOUT_CONFIRMATION') return false;
    const hay = `${item.title || ''} ${item.description || ''}`.toLowerCase();
    return (
      hay.includes('pending_semantic_validation') ||
      hay.includes('semantic validation is pending') ||
      hay.includes('semantic validation pending') ||
      hay.includes('ollama was offline') ||
      hay.includes('manual verification')
    );
  };

  const renderActions = (item: ReviewItem) => {
    const busy = busyId === item.id;
    const p = item.payload || {};

    // Prefer structured backend options[] when provided
    if (Array.isArray(item.options) && item.options.length > 0) {
      return (
        <>
          {item.options.map((opt, idx) => (
            <button
              key={`${item.id}-opt-${idx}-${opt.action}`}
              type="button"
              disabled={busy}
              title={opt.description || undefined}
              onClick={() =>
                void resolve(
                  item,
                  opt.action,
                  opt.action === 'CONFIRM_DROPOUT'
                    ? buildDropoutPayload(item, opt.payload || {})
                    : { ...(opt.payload || {}) },
                )
              }
              className={actionButtonClass(opt.action)}
            >
              {opt.label || formatStageLabel(opt.action)}
            </button>
          ))}
        </>
      );
    }

    if (item.category === 'DROPOUT_CONFIRMATION') {
      return (
        <>
          <button
            type="button"
            disabled={busy}
            onClick={() => void resolve(item, 'CONFIRM_DROPOUT', buildDropoutPayload(item))}
            className={actionButtonClass('CONFIRM_DROPOUT')}
          >
            Confirm Dropout (No Refund)
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => void resolve(item, 'CONTINUE_TRAINING')}
            className={actionButtonClass('CONTINUE_TRAINING')}
          >
            Continue Training
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => void resolve(item, 'REQUEST_MORE_INFO')}
            className={actionButtonClass('REQUEST_MORE_INFO')}
          >
            Request More Info
          </button>
        </>
      );
    }

    if (item.category === 'CONFLICTING_RECORD' || item.category === 'ATTENDANCE_CONFLICT') {
      return (
        <>
          <button
            type="button"
            disabled={busy}
            onClick={() => void resolve(item, 'RESOLVE_ATTENDANCE_CONFLICT', { resolved_status: 'PRESENT' })}
            className="btn-dark px-3 py-1.5 text-[12px] rounded whitespace-nowrap cursor-pointer"
          >
            Resolve as PRESENT
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => void resolve(item, 'RESOLVE_ATTENDANCE_CONFLICT', { resolved_status: 'ABSENT' })}
            className="btn-secondary px-3 py-1.5 text-[12px] rounded whitespace-nowrap cursor-pointer"
          >
            Resolve as ABSENT
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => void resolve(item, 'RESOLVE_ATTENDANCE_CONFLICT', { resolved_status: 'LATE' })}
            className="btn-secondary px-3 py-1.5 text-[12px] rounded whitespace-nowrap cursor-pointer"
          >
            Resolve as LATE
          </button>
        </>
      );
    }

    if (item.category === 'AMBIGUOUS_IDENTITY' && Array.isArray(p.candidates)) {
      const cands = p.candidates as Array<{ trainee_id: number; trainee_code: string; full_name: string }>;
      return (
        <>
          {cands.slice(0, 3).map((c) => (
            <button
              key={c.trainee_id}
              type="button"
              disabled={busy}
              onClick={() =>
                void resolve(item, 'APPROVE_ALIAS', {
                  trainee_id: c.trainee_id,
                  alias_text: String(p.raw_name || ''),
                })
              }
              className="btn-brand px-3 py-1.5 text-[12px] rounded whitespace-nowrap cursor-pointer"
            >
              Link to {c.trainee_code} {c.full_name}
            </button>
          ))}
          <button
            type="button"
            disabled={busy}
            onClick={() => void resolve(item, 'DISMISS')}
            className="btn-secondary px-3 py-1.5 text-[12px] rounded whitespace-nowrap cursor-pointer"
          >
            Dismiss
          </button>
        </>
      );
    }

    if (item.category === 'POLICY_AMBIGUITY') {
      return (
        <>
          <button
            type="button"
            disabled={busy}
            onClick={() => void resolve(item, 'ALLOW_EXCUSED_RETEST_RESCHEDULE')}
            className={actionButtonClass('ALLOW_EXCUSED_RETEST_RESCHEDULE')}
          >
            Allow Excused Retest
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => void resolve(item, 'MARK_NOT_CLEARED')}
            className={actionButtonClass('MARK_NOT_CLEARED')}
          >
            Mark NOT CLEARED
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => void resolve(item, 'ACCEPT_EXPLANATION')}
            className="btn-secondary px-3 py-1.5 text-[12px] rounded whitespace-nowrap cursor-pointer"
          >
            Accept Explanation
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => void resolve(item, 'DISMISS')}
            className="btn-secondary px-3 py-1.5 text-[12px] rounded whitespace-nowrap cursor-pointer"
          >
            Hold / Dismiss
          </button>
        </>
      );
    }

    if (item.category === 'VENDOR_OMISSION') {
      return (
        <>
          <button
            type="button"
            disabled={busy}
            onClick={() => void resolve(item, 'EXCLUDE_VENDOR_OMISSION')}
            className={actionButtonClass('EXCLUDE_VENDOR_OMISSION')}
          >
            Exclude From Denominator
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => void resolve(item, 'DISMISS')}
            className="btn-secondary px-3 py-1.5 text-[12px] rounded whitespace-nowrap cursor-pointer"
          >
            Keep &amp; Dismiss
          </button>
        </>
      );
    }

    return (
      <>
        <button
          type="button"
          disabled={busy}
          onClick={() => void resolve(item, 'ACCEPT_EXPLANATION')}
          className="btn-brand px-3 py-1.5 text-[12px] rounded whitespace-nowrap cursor-pointer"
        >
          Accept Explanation
        </button>
        <button
          type="button"
          disabled={busy}
          onClick={() => void resolve(item, 'REQUEST_MORE_INFO')}
          className="btn-secondary px-3 py-1.5 text-[12px] rounded whitespace-nowrap cursor-pointer"
        >
          Request More Info
        </button>
        <button
          type="button"
          disabled={busy}
          onClick={() => void resolve(item, 'DISMISS')}
          className="btn-secondary px-3 py-1.5 text-[12px] rounded whitespace-nowrap cursor-pointer"
        >
          Acknowledge &amp; Dismiss
        </button>
      </>
    );
  };

  return (
    <div className="space-y-4">
      <div className="relay-card px-5 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-6 text-[13px]">
          {(['OPEN', 'RESOLVED', 'ALL'] as const).map((s) => (
            <button
              key={s}
              type="button"
              onClick={() => setStatusFilter(s)}
              className={`pb-1 border-b-2 whitespace-nowrap cursor-pointer ${
                statusFilter === s
                  ? 'border-[#FFA500] font-bold text-[#303030]'
                  : 'border-transparent text-[#666666] hover:text-[#303030]'
              }`}
            >
              {s === 'OPEN' ? 'Open Queue' : s === 'RESOLVED' ? 'Resolved' : 'All'}
            </button>
          ))}
        </div>

        <select
          value={categoryFilter}
          onChange={(e) => setCategoryFilter(e.target.value)}
          className="relay-input h-8 py-0 text-[12px] cursor-pointer"
          aria-label="Filter review category"
        >
          <option value="ALL">All categories ({items.length})</option>
          {categories.map((c) => {
            const sample = items.find((i) => i.category === c);
            return (
              <option key={c} value={c}>
                {sample?.category_label || formatStageLabel(c)}
              </option>
            );
          })}
        </select>
      </div>

      <div className="relay-card divide-y divide-[#DDDDDD]">
        {filtered.map((item) => {
          const snap = item.trainee_snapshot;
          const cardErr = errorById[item.id];
          return (
            <article key={item.id} className="p-5 space-y-3">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
                  <span className="text-[#666666]">#{item.id}</span>
                  <span className={`font-bold ${stageToneClass(item.severity)}`}>{item.severity}</span>
                  <span className="text-[#DDDDDD]">|</span>
                  <span className="font-sans font-semibold text-[#303030]">
                    {item.category_label || formatStageLabel(item.category)}
                  </span>
                  {item.applicable_rule && (
                    <>
                      <span className="text-[#DDDDDD]">|</span>
                      <span className="text-[#A34E00] font-semibold">Rule {item.applicable_rule}</span>
                    </>
                  )}
                  <span className="text-[#DDDDDD]">|</span>
                  <span className={`font-semibold ${stageToneClass(item.status)}`}>{item.status}</span>
                </div>
                <span className="font-mono text-[11px] text-[#666666] tabular-nums">
                  {item.source_filename ? `${item.source_filename} · ` : ''}
                  {(item.created_at || '').slice(0, 16).replace('T', ' ')}
                </span>
              </div>

              <div>
                <h3 className="font-display text-[15px] font-bold text-[#303030]">{item.title}</h3>
                <p className="text-[13px] text-[#666666] mt-1 leading-relaxed">{item.description}</p>
              </div>

              {/* Compact trainee snapshot */}
              {snap && (
                <div className="p-3 bg-[#FAFAFA] border border-[#DDDDDD] rounded text-[11px] flex flex-wrap items-center gap-x-4 gap-y-1">
                  <span className="font-semibold text-[#303030]">
                    <span className="font-mono text-[#666666] mr-1">{snap.trainee_code}</span>
                    {snap.full_name}
                  </span>
                  <span className={`font-mono font-semibold ${stageToneClass(snap.overall_stage)}`}>
                    {formatStageLabel(snap.overall_stage)}
                  </span>
                  {snap.open_alerts !== undefined && (
                    <span className="font-mono text-[#666666]">Alerts: {snap.open_alerts}</span>
                  )}
                  {Array.isArray(snap.tracks) &&
                    snap.tracks.map((tr, i) => (
                      <span key={`st-${i}`} className="font-mono text-[#303030] tabular-nums">
                        {String(tr.skill || '')}: {String(tr.sessions_present ?? 0)}/{String(tr.sessions_held ?? 0)}
                      </span>
                    ))}
                  {Array.isArray(snap.assessments) && snap.assessments.length > 0 && (
                    <span className="font-mono text-[#666666]">
                      Attempts:{' '}
                      {snap.assessments
                        .map((a) => `${String(a.skill || '')}#${String(a.attempt_number ?? 1)}=${a.score ?? a.raw_value ?? a.outcome}`)
                        .join(', ')}
                    </span>
                  )}
                </div>
              )}

              {item.evidence_quote && (
                <div className="bg-[#F5F5F5] border border-[#DDDDDD] rounded px-3 py-2 font-mono text-[11px] text-[#303030]">
                  Evidence: “{item.evidence_quote}”
                </div>
              )}

              {cardErr && (
                <div className="p-2.5 bg-[#FEF2F2] border border-[#FECACA] rounded text-[12px] text-[#C62828] flex items-start gap-2">
                  <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                  <span>{cardErr}</span>
                </div>
              )}

              {item.status === 'OPEN' ? (
                <div className="pt-1 space-y-2">
                  {needsOfflineManualVerify(item) && (
                    <label className="flex items-center gap-2 text-[12px] text-[#303030] bg-[#FFFBEB] border border-[#FDE68A] rounded px-3 py-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={Boolean(manualVerifyById[item.id])}
                        onChange={(e) =>
                          setManualVerifyById((prev) => ({ ...prev, [item.id]: e.target.checked }))
                        }
                      />
                      <span>
                        <strong>Offline manual verification completed</strong> (required with &ge;10-character verification note below if Ollama was offline)
                      </span>
                    </label>
                  )}
                  <div className="flex flex-wrap items-center gap-2">
                    <input
                      type="text"
                      value={notesById[item.id] || ''}
                      onChange={(e) => setNotesById((prev) => ({ ...prev, [item.id]: e.target.value }))}
                      placeholder={
                        manualVerifyById[item.id]
                          ? `Documented manual verification note (min 10 chars, ${reviewer.name})...`
                          : `Reviewer rationale (${reviewer.name})...`
                      }
                      className="relay-input flex-1 min-w-[210px] h-8 text-[12px]"
                    />
                    {renderActions(item)}
                  </div>
                </div>
              ) : (
                <div className="text-[12px] text-[#666666] font-mono">
                  Action: <span className="text-[#303030] font-semibold">{item.resolution_action || '—'}</span> · By{' '}
                  {item.resolved_by || '—'} ({item.resolved_role || '—'})
                  {item.resolution_comments ? ` — ${item.resolution_comments}` : ''}
                </div>
              )}
            </article>
          );
        })}

        {filtered.length === 0 && (
          <div className="px-5 py-10 text-center text-[13px] text-[#666666]">
            No {statusFilter === 'ALL' ? '' : statusFilter.toLowerCase()} human review items in this category.
          </div>
        )}
      </div>
    </div>
  );
}
