import { useCallback, useEffect, useState } from 'react';
import { CheckCircle2, ChevronLeft, ChevronRight, X } from 'lucide-react';
import { relayApi } from '../services/api';
import {
  formatInrPaise,
  formatStageLabel,
  stageToneClass,
  type ReviewerIdentity,
  type TraineeDetail,
} from '../types/relay';

interface TraineeDetailDrawerProps {
  projectId: number;
  traineeId: number | null;
  traineeIds?: number[];
  onSelectTrainee?: (id: number) => void;
  reviewer?: ReviewerIdentity;
  simulatedDate?: string;
  onNotify?: (msg: string, tone?: 'ok' | 'err') => void;
  onEnrolmentConfirmed?: () => void;
  onClose: () => void;
}

type DetailTab = 'timeline' | 'attendance' | 'assessments' | 'consents' | 'history';

export function TraineeDetailDrawer({
  projectId,
  traineeId,
  traineeIds,
  onSelectTrainee,
  reviewer,
  simulatedDate,
  onNotify,
  onEnrolmentConfirmed,
  onClose,
}: TraineeDetailDrawerProps) {
  const [detail, setDetail] = useState<TraineeDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<DetailTab>('timeline');
  const [confirmingTrackId, setConfirmingTrackId] = useState<number | null>(null);
  const [evidenceText, setEvidenceText] = useState('');
  const [effectiveDate, setEffectiveDate] = useState(simulatedDate || '');
  const [submittingEnrol, setSubmittingEnrol] = useState(false);

  const loadDetail = useCallback(async () => {
    if (!traineeId) {
      setDetail(null);
      return;
    }
    setLoading(true);
    setErr(null);
    try {
      const res = await relayApi.getTraineeDetail(projectId, traineeId);
      setDetail(res.data || null);
    } catch (e) {
      setErr((e as Error).message || 'Failed to load trainee details.');
      setDetail(null);
    } finally {
      setLoading(false);
    }
  }, [projectId, traineeId]);

  useEffect(() => {
    setConfirmingTrackId(null);
    setEvidenceText('');
    setEffectiveDate(simulatedDate || '');
    void loadDetail();
  }, [loadDetail, simulatedDate]);

  useEffect(() => {
    if (!traineeId) return;
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') {
        onClose();
      } else if (ev.key === 'ArrowLeft' && traineeIds && onSelectTrainee) {
        const idx = traineeIds.indexOf(traineeId);
        if (idx > 0) onSelectTrainee(traineeIds[idx - 1]);
      } else if (ev.key === 'ArrowRight' && traineeIds && onSelectTrainee) {
        const idx = traineeIds.indexOf(traineeId);
        if (idx >= 0 && idx < traineeIds.length - 1) onSelectTrainee(traineeIds[idx + 1]);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [traineeId, traineeIds, onSelectTrainee, onClose]);

  const handleConfirmEnrolment = async (trackId: number, stateHash?: string) => {
    if (!traineeId || !reviewer) return;
    const ev = evidenceText.trim();
    if (!ev) {
      const msg = 'Supporting evidence is required before confirming enrolment.';
      setErr(msg);
      onNotify?.(msg, 'err');
      return;
    }
    setSubmittingEnrol(true);
    setErr(null);
    try {
      const res = await relayApi.confirmTraineeEnrolment(projectId, traineeId, {
        training_track_id: trackId,
        reviewer_name: reviewer.name,
        reviewer_role: reviewer.role,
        evidence_summary: ev,
        effective_at: effectiveDate || simulatedDate || undefined,
        content_hash: stateHash || undefined,
      });
      setConfirmingTrackId(null);
      setEvidenceText('');
      onNotify?.(res.message || 'Enrolment confirmed and fee incurred.');
      await loadDetail();
      onEnrolmentConfirmed?.();
    } catch (e) {
      const msg = (e as Error).message;
      setErr(msg);
      onNotify?.(msg, 'err');
    } finally {
      setSubmittingEnrol(false);
    }
  };

  if (!traineeId) return null;

  const currentIdx = traineeIds ? traineeIds.indexOf(traineeId) : -1;
  const totalInList = traineeIds?.length ?? 0;
  const hasPrev = currentIdx > 0 && Boolean(onSelectTrainee);
  const hasNext = currentIdx >= 0 && currentIdx < totalInList - 1 && Boolean(onSelectTrainee);

  const tracks = Array.isArray(detail?.tracks) ? detail.tracks : [];
  const attendance = Array.isArray(detail?.attendance) ? detail.attendance : [];
  const assessments = Array.isArray(detail?.assessments) ? detail.assessments : [];
  const consents = Array.isArray(detail?.consents) ? detail.consents : [];
  const contacts = Array.isArray(detail?.contacts) ? detail.contacts : [];
  const stageHistory = Array.isArray(detail?.stage_history) ? detail.stage_history : [];
  const openAlerts = Array.isArray(detail?.open_alerts) ? detail.open_alerts : [];
  const openReviews = Array.isArray(detail?.open_reviews) ? detail.open_reviews : [];
  const ledger = Array.isArray(detail?.ledger) ? detail.ledger : [];
  const timeline = Array.isArray(detail?.timeline) ? detail.timeline : [];
  const aliases = Array.isArray(detail?.aliases) ? detail.aliases : [];

  const summary = detail?.summary || {};
  const totalHeld =
    summary.total_sessions_held ?? tracks.reduce((acc, t) => acc + (Number(t.sessions_held) || 0), 0);
  const totalPresent =
    summary.total_sessions_present ?? tracks.reduce((acc, t) => acc + (Number(t.sessions_present) || 0), 0);
  const overallAttPct =
    summary.overall_attendance_pct !== undefined && summary.overall_attendance_pct !== null
      ? Number(summary.overall_attendance_pct)
      : totalHeld > 0
        ? (totalPresent / totalHeld) * 100
        : null;
  const tracksPassed =
    summary.tracks_passed ??
    tracks.filter((t) => ['PASSED', 'RETEST_PASSED', 'CERTIFIED'].includes(t.assessment_state || '')).length;
  const tracksTotal = summary.tracks_total ?? tracks.length;
  const retestsUsed =
    summary.retests_used ?? assessments.filter((a) => Number(a.attempt_number) >= 2).length;
  const alertsCount = summary.open_alerts_count ?? openAlerts.length;
  const incurredPaise =
    summary.incurred_paise ??
    ledger
      .filter((l) => l.charge_status === 'INCURRED')
      .reduce((acc, l) => acc + (Number(l.amount_paise) || 0), 0);

  const numericAssessments = assessments.filter(
    (a) => typeof a.score === 'number' && Number.isFinite(a.score),
  );

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-[#1A1A1A]/40"
      role="dialog"
      aria-modal="true"
      aria-label="Trainee Profile and Analytics"
    >
      <div className="w-full max-w-4xl bg-white h-full border-l border-[#DDDDDD] flex flex-col overflow-hidden shadow-2xl">
        {/* Top sticky header with Prev / Next trainee navigation */}
        <div className="px-6 py-4 border-b border-[#DDDDDD] bg-white flex items-center justify-between gap-4 shrink-0">
          <div className="min-w-0">
            {detail ? (
              <>
                <div className="flex flex-wrap items-center gap-2 text-[12px] text-[#666666] font-mono">
                  <span className="font-semibold text-[#303030]">{detail.trainee_code}</span>
                  <span>·</span>
                  <span className={`font-semibold ${stageToneClass(detail.overall_stage)}`}>
                    {formatStageLabel(detail.overall_stage)}
                  </span>
                  {detail.city && (
                    <>
                      <span>·</span>
                      <span className="font-sans">{detail.city}</span>
                    </>
                  )}
                  {detail.sourced_from && (
                    <>
                      <span>·</span>
                      <span className="font-sans">{detail.sourced_from}</span>
                    </>
                  )}
                </div>
                <h2 className="font-display text-[19px] font-bold text-[#303030] truncate mt-0.5">
                  {detail.full_name}
                </h2>
              </>
            ) : (
              <h2 className="font-display text-[16px] font-bold text-[#303030]">Trainee Activity Record</h2>
            )}
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {traineeIds && totalInList > 0 && currentIdx >= 0 && onSelectTrainee && (
              <div className="flex items-center gap-1 border border-[#DDDDDD] rounded bg-[#F5F5F5] px-1 py-0.5">
                <button
                  type="button"
                  disabled={!hasPrev}
                  onClick={() => hasPrev && onSelectTrainee(traineeIds[currentIdx - 1])}
                  title="Previous trainee (Left Arrow)"
                  aria-label="Previous trainee"
                  className="p-1 rounded text-[#303030] hover:bg-white disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer"
                >
                  <ChevronLeft className="w-4 h-4" />
                </button>
                <span className="px-1.5 text-[11px] font-mono tabular-nums text-[#666666]">
                  {currentIdx + 1} of {totalInList}
                </span>
                <button
                  type="button"
                  disabled={!hasNext}
                  onClick={() => hasNext && onSelectTrainee(traineeIds[currentIdx + 1])}
                  title="Next trainee (Right Arrow)"
                  aria-label="Next trainee"
                  className="p-1 rounded text-[#303030] hover:bg-white disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer"
                >
                  <ChevronRight className="w-4 h-4" />
                </button>
              </div>
            )}
            <button
              type="button"
              onClick={onClose}
              aria-label="Close trainee profile"
              className="p-1.5 rounded text-[#666666] hover:bg-[#EEEEEE] hover:text-[#303030] cursor-pointer"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        </div>

        {/* Scrollable body */}
        <div className="flex-1 overflow-y-auto px-6 py-5 space-y-6 bg-[#F5F5F5]">
          {loading && (
            <div className="relay-card p-6 text-[13px] text-[#666666]">
              Loading trainee history and analytics...
            </div>
          )}
          {err && (
            <div className="p-3.5 text-[13px] text-[#C62828] bg-[#FEF2F2] border border-[#FECACA] rounded">
              {err}
            </div>
          )}

          {detail && !loading && (
            <>
              {/* Contact & Dropout notice */}
              <div className="relay-card p-4">
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-[12px]">
                  <div>
                    <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">Email</div>
                    <div className="font-mono text-[#303030] break-all mt-0.5">{detail.email || '—'}</div>
                  </div>
                  <div>
                    <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">Phone</div>
                    <div className="font-mono text-[#303030] mt-0.5">{detail.phone || '—'}</div>
                  </div>
                  <div>
                    <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">
                      Approved Aliases
                    </div>
                    <div className="text-[#303030] mt-0.5">
                      {aliases.length > 0 ? aliases.map((a) => a.alias_text).join(', ') : 'None recorded'}
                    </div>
                  </div>
                </div>
                {detail.dropout_confirmed_by && (
                  <div className="mt-3 pt-2.5 border-t border-[#FECACA] text-[12px] text-[#C62828]">
                    Dropout confirmed by <span className="font-semibold">{detail.dropout_confirmed_by}</span> (
                    {detail.dropout_confirmed_at?.slice(0, 10) || '—'}) —{' '}
                    {detail.dropout_reason || 'No reason recorded'}
                  </div>
                )}
              </div>

              {/* KPI strip */}
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
                <div className="relay-card p-3">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">Attendance</div>
                  <div
                    className={`mt-1 text-[18px] font-bold font-mono tabular-nums ${
                      overallAttPct === null
                        ? 'text-[#666666]'
                        : overallAttPct >= 80
                          ? 'text-[#16843A]'
                          : 'text-[#C62828]'
                    }`}
                  >
                    {overallAttPct !== null ? `${overallAttPct.toFixed(1)}%` : '—'}
                  </div>
                </div>
                <div className="relay-card p-3">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">Sessions</div>
                  <div className="mt-1 text-[18px] font-bold font-mono tabular-nums text-[#303030]">
                    {totalPresent}/{totalHeld}
                  </div>
                </div>
                <div className="relay-card p-3">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">Tracks Passed</div>
                  <div className="mt-1 text-[18px] font-bold font-mono tabular-nums text-[#303030]">
                    {tracksPassed}/{tracksTotal}
                  </div>
                </div>
                <div className="relay-card p-3">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">Retests Used</div>
                  <div
                    className={`mt-1 text-[18px] font-bold font-mono tabular-nums ${
                      retestsUsed >= 1 ? 'text-[#B45309]' : 'text-[#303030]'
                    }`}
                  >
                    {retestsUsed} / 1
                  </div>
                </div>
                <div className="relay-card p-3">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">Open Alerts</div>
                  <div
                    className={`mt-1 text-[18px] font-bold font-mono tabular-nums ${
                      alertsCount > 0 ? 'text-[#C62828]' : 'text-[#16843A]'
                    }`}
                  >
                    {alertsCount}
                  </div>
                </div>
                <div className="relay-card p-3">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">Incurred Cost</div>
                  <div className="mt-1 text-[16px] font-bold font-mono tabular-nums text-[#303030]">
                    {formatInrPaise(incurredPaise)}
                  </div>
                </div>
              </div>

              {/* Analytical Inline SVG/CSS Charts */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {/* Attendance per track vs 80% threshold */}
                <div className="relay-card p-4">
                  <div className="flex items-center justify-between mb-3">
                    <h3 className="text-[12px] font-bold uppercase tracking-wider text-[#303030]">
                      Attendance by Track
                    </h3>
                    <span className="text-[11px] font-mono text-[#666666]">Threshold: 80%</span>
                  </div>
                  {tracks.length === 0 ? (
                    <div className="text-[12px] text-[#666666] py-4">No track attendance yet.</div>
                  ) : (
                    <div className="space-y-3">
                      {tracks.map((tr) => {
                        const rawBp = tr.attendance_pct_bp ?? tr.attendance_pct_held_bp ?? null;
                        const pct =
                          rawBp !== null && rawBp !== undefined
                            ? Math.max(0, Math.min(100, Number(rawBp) / 100))
                            : tr.sessions_held > 0
                              ? Math.max(0, Math.min(100, (tr.sessions_present / tr.sessions_held) * 100))
                              : 0;
                        const barColor =
                          tr.sessions_held === 0
                            ? '#CCCCCC'
                            : pct >= 80
                              ? '#16843A'
                              : pct >= 60
                                ? '#D97706'
                                : '#C62828';
                        return (
                          <div key={`chart-att-${tr.id}`}>
                            <div className="flex items-center justify-between text-[12px] mb-1">
                              <span className="font-medium text-[#303030]">{tr.skill}</span>
                              <span className="font-mono tabular-nums text-[#666666]">
                                {tr.sessions_held > 0
                                  ? `${pct.toFixed(1)}% (${tr.sessions_present}/${tr.sessions_held})`
                                  : 'No sessions'}
                              </span>
                            </div>
                            <div className="relative h-3 bg-[#EEEEEE] rounded-sm overflow-hidden">
                              <div
                                className="h-full transition-all"
                                style={{ width: `${tr.sessions_held > 0 ? pct : 0}%`, backgroundColor: barColor }}
                              />
                              <div
                                className="absolute top-0 bottom-0 w-px border-r border-dashed border-[#303030]"
                                style={{ left: '80%' }}
                                title="80% eligibility threshold"
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>

                {/* Assessment scores vs 60 pass mark */}
                <div className="relay-card p-4">
                  <div className="flex items-center justify-between mb-3">
                    <h3 className="text-[12px] font-bold uppercase tracking-wider text-[#303030]">
                      Assessment Scores
                    </h3>
                    <span className="text-[11px] font-mono text-[#666666]">Pass mark: 60 / 100</span>
                  </div>
                  {numericAssessments.length === 0 ? (
                    <div className="text-[12px] text-[#666666] py-4">
                      {assessments.length > 0
                        ? 'Only non-numeric assessment entries recorded (e.g. ABSENT / PENDING).'
                        : 'No graded assessments recorded yet.'}
                    </div>
                  ) : (
                    <svg
                      viewBox={`0 0 360 ${Math.max(88, numericAssessments.length * 34 + 22)}`}
                      className="w-full h-auto"
                      role="img"
                      aria-label="Assessment scores compared to 60 point pass mark"
                    >
                      {/* 60% pass dashed line */}
                      <line
                        x1={108 + 212 * 0.6}
                        y1={6}
                        x2={108 + 212 * 0.6}
                        y2={numericAssessments.length * 34 + 4}
                        stroke="#303030"
                        strokeWidth="1"
                        strokeDasharray="3 3"
                      />
                      <text
                        x={108 + 212 * 0.6}
                        y={numericAssessments.length * 34 + 17}
                        textAnchor="middle"
                        fontSize="9"
                        fill="#666666"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        60
                      </text>
                      {numericAssessments.map((at, idx) => {
                        const score = Math.max(0, Math.min(100, Number(at.score ?? 0)));
                        const y = idx * 34 + 10;
                        const w = (score / 100) * 212;
                        const fill = score >= 60 ? '#16843A' : '#C62828';
                        return (
                          <g key={`sc-${at.id}-${idx}`}>
                            <text
                              x={0}
                              y={y + 13}
                              fontSize="10"
                              fill="#303030"
                              fontFamily="Plus Jakarta Sans, sans-serif"
                              fontWeight="600"
                            >
                              {at.skill} #{at.attempt_number}
                            </text>
                            <rect x={108} y={y + 2} width={212} height={14} rx={2} fill="#EEEEEE" />
                            <rect x={108} y={y + 2} width={w} height={14} rx={2} fill={fill} />
                            <text
                              x={326}
                              y={y + 13}
                              fontSize="10"
                              fill="#303030"
                              fontFamily="JetBrains Mono, monospace"
                              fontWeight="600"
                            >
                              {score}
                            </text>
                          </g>
                        );
                      })}
                    </svg>
                  )}
                </div>
              </div>

              {/* Per-track status & inline Enrolment Confirmation */}
              <section className="relay-card p-4">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                  <h3 className="text-[12px] font-bold uppercase tracking-wider text-[#303030] heading-accent">
                    Training Tracks &amp; Enrolment
                  </h3>
                  <span className="text-[11px] text-[#666666]">
                    Fees stay <span className="font-mono text-[#303030]">COMMITTED</span> until enrolment is confirmed with evidence.
                  </span>
                </div>
                <div className="overflow-x-auto border border-[#DDDDDD] rounded">
                  <table className="w-full text-[12px] text-left">
                    <thead className="bg-[#F5F5F5] text-[#666666] border-b border-[#DDDDDD]">
                      <tr>
                        <th className="px-3 py-2 font-semibold">Skill · Batch</th>
                        <th className="px-3 py-2 font-semibold">Payer · Fee</th>
                        <th className="px-3 py-2 font-semibold">Enrolment</th>
                        <th className="px-3 py-2 font-semibold">Attendance</th>
                        <th className="px-3 py-2 font-semibold">Eligibility</th>
                        <th className="px-3 py-2 font-semibold">Assessment</th>
                        <th className="px-3 py-2 font-semibold">Cert</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#EEEEEE] bg-white">
                      {tracks.map((tr) => {
                        const enrolSt = tr.enrolment_status || tr.enrolment_state || 'PENDING';
                        const isDropped = detail.overall_stage === 'DROPPED';
                        const canConfirm =
                          Boolean(reviewer) &&
                          !isDropped &&
                          (enrolSt === 'PENDING' || enrolSt === 'DELAYED_ISSUE');
                        const feePaise = tr.exact_fee_paise ?? tr.assigned_fee_paise ?? null;
                        const attPct = Number(tr.attendance_pct_bp ?? tr.attendance_pct_held_bp ?? 0) / 100;
                        return (
                          <tr key={tr.id}>
                            <td className="px-3 py-2">
                              <div className="font-semibold text-[#303030]">{tr.skill}</div>
                              {tr.batch_code && (
                                <div className="font-mono text-[10px] text-[#666666]">{tr.batch_code}</div>
                              )}
                            </td>
                            <td className="px-3 py-2 font-mono text-[#303030] tabular-nums whitespace-nowrap">
                              <div>{tr.payer}</div>
                              {feePaise !== null && (
                                <div className="text-[10px] text-[#666666]">{formatInrPaise(feePaise)}</div>
                              )}
                            </td>
                            <td className="px-3 py-2 whitespace-nowrap">
                              <div className={`font-mono text-[11px] font-semibold ${stageToneClass(enrolSt)}`}>
                                {formatStageLabel(enrolSt)}
                              </div>
                              {tr.enrolled_effective_date && enrolSt === 'CONFIRMED' && (
                                <div className="font-mono text-[10px] text-[#666666]">
                                  {tr.enrolled_effective_date}
                                </div>
                              )}
                              {canConfirm && confirmingTrackId !== tr.training_track_id && (
                                <button
                                  type="button"
                                  onClick={() => {
                                    setConfirmingTrackId(tr.training_track_id);
                                    setEffectiveDate(simulatedDate || '');
                                    setEvidenceText('');
                                    setErr(null);
                                  }}
                                  className="btn-brand mt-1 inline-flex items-center gap-1 px-2 py-0.5 text-[11px] font-sans rounded cursor-pointer"
                                >
                                  <CheckCircle2 className="w-3 h-3" />
                                  Confirm
                                </button>
                              )}
                            </td>
                            <td className="px-3 py-2 font-mono tabular-nums text-[#303030]">
                              {tr.sessions_present}/{tr.sessions_held} ({attPct.toFixed(1)}%)
                              {(tr.sessions_conflicted ?? 0) > 0 && (
                                <div className="text-[10px] text-[#C62828]">{tr.sessions_conflicted} conflict</div>
                              )}
                              {(tr.sessions_missing ?? 0) > 0 && (
                                <div className="text-[10px] text-[#B45309]">{tr.sessions_missing} missing</div>
                              )}
                            </td>
                            <td className={`px-3 py-2 font-semibold ${stageToneClass(tr.eligibility_status)}`}>
                              {formatStageLabel(tr.eligibility_status)}
                            </td>
                            <td className={`px-3 py-2 font-semibold ${stageToneClass(tr.assessment_state)}`}>
                              {formatStageLabel(tr.assessment_state)}
                            </td>
                            <td className={`px-3 py-2 ${stageToneClass(tr.certification_state)}`}>
                              {tr.certification_required ? formatStageLabel(tr.certification_state) : 'Not req.'}
                            </td>
                          </tr>
                        );
                      })}
                      {tracks.length === 0 && (
                        <tr>
                          <td colSpan={7} className="px-3 py-4 text-[#666666]">
                            Not assigned to any training track yet.
                          </td>
                        </tr>
                      )}
                    </tbody>
                  </table>
                </div>

                {/* Inline authorized enrolment confirmation form */}
                {confirmingTrackId !== null && reviewer && (() => {
                  const target = tracks.find((t) => t.training_track_id === confirmingTrackId);
                  if (!target) return null;
                  const feePaise = target.exact_fee_paise ?? target.assigned_fee_paise ?? 0;
                  return (
                    <div className="mt-3 p-4 bg-[#FFF8EB] border border-[#FFA500] rounded space-y-3 text-[12px]">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="font-bold text-[#303030]">
                          Confirm Enrolment — {target.skill} ({target.batch_code || 'Assigned batch'})
                        </div>
                        <span className="font-mono text-[11px] text-[#303030] tabular-nums">
                          Converts {formatInrPaise(feePaise)} ({target.payer}) COMMITTED → INCURRED
                        </span>
                      </div>
                      <div className="text-[11px] text-[#666666]">
                        Authorizing reviewer:{' '}
                        <span className="font-mono font-semibold text-[#303030]">
                          {reviewer.name} ({reviewer.role})
                        </span>
                        {target.enrolment_status === 'DELAYED_ISSUE' && (
                          <span className="ml-2 text-[#B45309] font-medium">
                            · Previously flagged DELAYED_ISSUE — verify vendor resolved register omission first.
                          </span>
                        )}
                      </div>
                      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                        <div className="sm:col-span-2">
                          <label className="block text-[11px] font-semibold text-[#303030] mb-1">
                            Supporting evidence (required)
                          </label>
                          <input
                            type="text"
                            value={evidenceText}
                            onChange={(e) => setEvidenceText(e.target.value)}
                            placeholder="e.g. Verified present on vendor register / confirmation email ref"
                            className="relay-input w-full h-8 text-[12px]"
                          />
                        </div>
                        <div>
                          <label className="block text-[11px] font-semibold text-[#303030] mb-1">
                            Effective date (project clock)
                          </label>
                          <input
                            type="date"
                            value={effectiveDate}
                            onChange={(e) => setEffectiveDate(e.target.value)}
                            className="relay-input w-full h-8 text-[12px] font-mono"
                          />
                        </div>
                      </div>
                      <div className="flex items-center justify-end gap-2">
                        <button
                          type="button"
                          disabled={submittingEnrol}
                          onClick={() => setConfirmingTrackId(null)}
                          className="btn-secondary px-3 py-1 text-[12px] rounded cursor-pointer"
                        >
                          Cancel
                        </button>
                        <button
                          type="button"
                          disabled={submittingEnrol || !evidenceText.trim()}
                          onClick={() =>
                            void handleConfirmEnrolment(target.training_track_id, target.enrolment_state_hash)
                          }
                          className="inline-flex items-center gap-1.5 px-3.5 py-1 text-[12px] font-semibold bg-[#16843A] text-white rounded hover:bg-[#126B2F] disabled:opacity-45 cursor-pointer"
                        >
                          <CheckCircle2 className="w-3.5 h-3.5" />
                          {submittingEnrol ? 'Confirming...' : 'Authorize & Incur Fee'}
                        </button>
                      </div>
                    </div>
                  );
                })()}
              </section>

              {/* Open Alerts / Open Reviews callout if present */}
              {(openAlerts.length > 0 || openReviews.length > 0) && (
                <div className="relay-card p-4 grid grid-cols-1 md:grid-cols-2 gap-4 text-[12px]">
                  <div>
                    <h4 className="text-[11px] font-bold uppercase tracking-wider text-[#C62828] mb-2">
                      Open Alerts ({openAlerts.length})
                    </h4>
                    {openAlerts.length === 0 ? (
                      <div className="text-[#666666]">None.</div>
                    ) : (
                      <ul className="space-y-1.5">
                        {openAlerts.map((al) => (
                          <li key={al.id} className="pb-1.5 border-b border-[#EEEEEE] last:border-0">
                            <span className="font-mono text-[11px] font-semibold text-[#C62828]">{al.rule_id}</span>
                            {' · '}
                            <span className="text-[#303030] font-medium">{al.title}</span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                  <div>
                    <h4 className="text-[11px] font-bold uppercase tracking-wider text-[#B45309] mb-2">
                      Open Review Items ({openReviews.length})
                    </h4>
                    {openReviews.length === 0 ? (
                      <div className="text-[#666666]">None.</div>
                    ) : (
                      <ul className="space-y-1.5">
                        {openReviews.map((rv) => (
                          <li key={rv.id} className="pb-1.5 border-b border-[#EEEEEE] last:border-0">
                            <span className="font-mono text-[11px] font-semibold text-[#B45309]">{rv.category}</span>
                            {' · '}
                            <span className="text-[#303030] font-medium">{rv.title}</span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                </div>
              )}

              {/* Tabbed Detail Views */}
              <div className="relay-card overflow-hidden">
                <div className="flex flex-wrap border-b border-[#DDDDDD] bg-[#FAFAFA] px-2">
                  {(
                    [
                      { id: 'timeline', label: `Timeline (${timeline.length})` },
                      { id: 'attendance', label: `Attendance (${attendance.length})` },
                      { id: 'assessments', label: `Assessments (${assessments.length})` },
                      { id: 'consents', label: `Consents & Contacts (${consents.length + contacts.length})` },
                      { id: 'history', label: `Stage & Ledger (${stageHistory.length + ledger.length})` },
                    ] as Array<{ id: DetailTab; label: string }>
                  ).map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => setActiveTab(tab.id)}
                      className={`px-3.5 py-2.5 text-[12px] font-semibold border-b-2 transition-colors cursor-pointer ${
                        activeTab === tab.id
                          ? 'border-[#FFA500] text-[#303030] bg-white'
                          : 'border-transparent text-[#666666] hover:text-[#303030]'
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>

                <div className="p-4">
                  {activeTab === 'timeline' && (
                    <div className="space-y-2 text-[12px]">
                      {timeline.length === 0 ? (
                        <div className="text-[#666666] py-3">No activity events recorded yet.</div>
                      ) : (
                        timeline.map((ev, idx) => (
                          <div
                            key={`tl-${idx}-${ev.date}-${ev.type}`}
                            className="flex items-start justify-between gap-3 py-2 border-b border-[#EEEEEE] last:border-0"
                          >
                            <div className="min-w-0">
                              <div className="flex flex-wrap items-center gap-1.5">
                                <span className="font-mono text-[10px] uppercase font-semibold text-[#666666]">
                                  {ev.type}
                                </span>
                                {ev.skill && (
                                  <span className="text-[11px] font-semibold text-[#A34E00]">· {ev.skill}</span>
                                )}
                                {ev.status && (
                                  <span className={`font-mono text-[11px] font-semibold ${stageToneClass(ev.status)}`}>
                                    · {formatStageLabel(ev.status)}
                                  </span>
                                )}
                              </div>
                              <div className="font-medium text-[#303030] mt-0.5">{ev.title}</div>
                              {ev.detail && <div className="text-[#666666] text-[11px] mt-0.5">{ev.detail}</div>}
                              {ev.source && (
                                <div className="font-mono text-[10px] text-[#666666] mt-0.5">
                                  Source: {ev.source}
                                </div>
                              )}
                            </div>
                            <span className="font-mono text-[11px] text-[#666666] tabular-nums shrink-0">
                              {(ev.date || '').slice(0, 16).replace('T', ' ')}
                            </span>
                          </div>
                        ))
                      )}
                    </div>
                  )}

                  {activeTab === 'attendance' && (
                    <div className="overflow-x-auto">
                      <table className="w-full text-[12px] text-left">
                        <thead className="bg-[#F5F5F5] text-[#666666] border-b border-[#DDDDDD]">
                          <tr>
                            <th className="px-3 py-2 font-semibold">Date</th>
                            <th className="px-3 py-2 font-semibold">Track</th>
                            <th className="px-3 py-2 font-semibold">Status</th>
                            <th className="px-3 py-2 font-semibold">Raw Name</th>
                            <th className="px-3 py-2 font-semibold">Source</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#EEEEEE]">
                          {attendance.map((a) => (
                            <tr key={a.id}>
                              <td className="px-3 py-1.5 font-mono tabular-nums text-[#303030]">{a.session_date}</td>
                              <td className="px-3 py-1.5 text-[#303030] font-medium">{a.skill}</td>
                              <td className={`px-3 py-1.5 font-mono font-semibold ${stageToneClass(a.status)}`}>
                                {a.status}
                                {a.raw_status && a.raw_status !== a.status ? ` (${a.raw_status})` : ''}
                              </td>
                              <td className="px-3 py-1.5 text-[#666666]">{a.raw_name || '—'}</td>
                              <td className="px-3 py-1.5 text-[#666666] font-mono text-[11px] truncate max-w-[190px]">
                                {a.source_filename || '—'}
                              </td>
                            </tr>
                          ))}
                          {attendance.length === 0 && (
                            <tr>
                              <td colSpan={5} className="px-3 py-4 text-[#666666]">
                                No attendance recorded yet.
                              </td>
                            </tr>
                          )}
                        </tbody>
                      </table>
                    </div>
                  )}

                  {activeTab === 'assessments' && (
                    <div className="overflow-x-auto">
                      <table className="w-full text-[12px] text-left">
                        <thead className="bg-[#F5F5F5] text-[#666666] border-b border-[#DDDDDD]">
                          <tr>
                            <th className="px-3 py-2 font-semibold">Date</th>
                            <th className="px-3 py-2 font-semibold">Track</th>
                            <th className="px-3 py-2 font-semibold">Attempt</th>
                            <th className="px-3 py-2 font-semibold">Score / Raw</th>
                            <th className="px-3 py-2 font-semibold">Outcome</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#EEEEEE]">
                          {assessments.map((at) => (
                            <tr key={at.id}>
                              <td className="px-3 py-1.5 font-mono tabular-nums text-[#303030]">{at.exam_date}</td>
                              <td className="px-3 py-1.5 text-[#303030] font-medium">{at.skill}</td>
                              <td className="px-3 py-1.5 font-mono tabular-nums text-[#666666]">
                                #{at.attempt_number}
                              </td>
                              <td className="px-3 py-1.5 font-mono tabular-nums text-[#303030] font-semibold">
                                {at.score !== null && at.score !== undefined ? at.score : at.raw_value || '—'}
                              </td>
                              <td className={`px-3 py-1.5 font-semibold ${stageToneClass(at.outcome)}`}>
                                {formatStageLabel(at.outcome)}
                              </td>
                            </tr>
                          ))}
                          {assessments.length === 0 && (
                            <tr>
                              <td colSpan={5} className="px-3 py-4 text-[#666666]">
                                No assessment attempts recorded yet.
                              </td>
                            </tr>
                          )}
                        </tbody>
                      </table>
                    </div>
                  )}

                  {activeTab === 'consents' && (
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-5 text-[12px]">
                      <div>
                        <h4 className="text-[11px] font-bold uppercase tracking-wider text-[#666666] mb-2">
                          Written Consent Records ({consents.length})
                        </h4>
                        <div className="space-y-2">
                          {consents.map((c) => {
                            const quoteText = c.quote || c.raw_quote;
                            return (
                              <div key={c.id} className="pb-2 border-b border-[#EEEEEE] last:border-0">
                                <div className="flex items-center gap-2">
                                  <span className="font-semibold text-[#303030]">{c.skill}</span>
                                  <span>·</span>
                                  <span className={`font-mono font-semibold ${stageToneClass(c.status)}`}>
                                    {formatStageLabel(c.status)}
                                  </span>
                                </div>
                                {quoteText && (
                                  <div className="text-[#666666] font-mono text-[11px] mt-0.5">
                                    “{quoteText}”
                                  </div>
                                )}
                                {c.effective_at && (
                                  <div className="text-[10px] font-mono text-[#666666] mt-0.5">
                                    {c.effective_at}
                                  </div>
                                )}
                              </div>
                            );
                          })}
                          {consents.length === 0 && <div className="text-[#666666]">None recorded.</div>}
                        </div>
                      </div>
                      <div>
                        <h4 className="text-[11px] font-bold uppercase tracking-wider text-[#666666] mb-2">
                          Contact Log ({contacts.length})
                        </h4>
                        <div className="space-y-2">
                          {contacts.map((ct) => (
                            <div key={ct.id} className="pb-2 border-b border-[#EEEEEE] last:border-0">
                              <div className="font-mono text-[11px] text-[#666666]">
                                {ct.effective_at} · {ct.direction} · {ct.channel}
                              </div>
                              <div className="text-[#303030] mt-0.5">{ct.summary}</div>
                            </div>
                          ))}
                          {contacts.length === 0 && <div className="text-[#666666]">None recorded.</div>}
                        </div>
                      </div>
                    </div>
                  )}

                  {activeTab === 'history' && (
                    <div className="space-y-5 text-[12px]">
                      <div>
                        <h4 className="text-[11px] font-bold uppercase tracking-wider text-[#666666] mb-2">
                          Stage Transitions ({stageHistory.length})
                        </h4>
                        {stageHistory.length === 0 ? (
                          <div className="text-[#666666]">No transitions recorded yet.</div>
                        ) : (
                          <div className="space-y-1.5">
                            {stageHistory.map((h) => (
                              <div
                                key={h.id}
                                className="flex items-start justify-between gap-3 py-1.5 border-b border-[#EEEEEE] last:border-0"
                              >
                                <div>
                                  <span className="font-mono text-[#666666]">{h.from_stage || 'INIT'}</span>
                                  <span className="mx-1.5 text-[#666666]">→</span>
                                  <span className={`font-mono font-semibold ${stageToneClass(h.to_stage)}`}>
                                    {h.to_stage}
                                  </span>
                                  <div className="text-[#666666] text-[11px] mt-0.5">{h.reason}</div>
                                </div>
                                <span className="font-mono text-[11px] text-[#666666] tabular-nums shrink-0">
                                  {(h.created_at || '').slice(0, 16).replace('T', ' ')}
                                </span>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>

                      <div>
                        <h4 className="text-[11px] font-bold uppercase tracking-wider text-[#666666] mb-2">
                          Trainee Ledger Entries ({ledger.length})
                        </h4>
                        {ledger.length === 0 ? (
                          <div className="text-[#666666]">No ledger entries linked directly to this trainee.</div>
                        ) : (
                          <div className="overflow-x-auto">
                            <table className="w-full text-[12px] text-left">
                              <thead className="bg-[#F5F5F5] text-[#666666] border-b border-[#DDDDDD]">
                                <tr>
                                  <th className="px-2.5 py-1.5 font-semibold">Date</th>
                                  <th className="px-2.5 py-1.5 font-semibold">Skill</th>
                                  <th className="px-2.5 py-1.5 font-semibold">Payer</th>
                                  <th className="px-2.5 py-1.5 font-semibold">Status</th>
                                  <th className="px-2.5 py-1.5 font-semibold text-right">Amount</th>
                                </tr>
                              </thead>
                              <tbody className="divide-y divide-[#EEEEEE]">
                                {ledger.map((l) => (
                                  <tr key={l.id}>
                                    <td className="px-2.5 py-1.5 font-mono text-[#666666]">
                                      {(l.effective_at || '').slice(0, 10) || '—'}
                                    </td>
                                    <td className="px-2.5 py-1.5 text-[#303030]">{l.skill || '—'}</td>
                                    <td className="px-2.5 py-1.5 font-mono text-[#303030]">{l.payer}</td>
                                    <td className="px-2.5 py-1.5 font-mono text-[11px] text-[#666666]">
                                      {l.charge_status}
                                    </td>
                                    <td className="px-2.5 py-1.5 font-mono tabular-nums text-right text-[#303030] font-semibold">
                                      {formatInrPaise(l.amount_paise)}
                                    </td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
