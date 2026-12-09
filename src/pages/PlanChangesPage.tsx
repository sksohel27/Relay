import { useCallback, useEffect, useState } from 'react';
import { CheckCircle2, Plus } from 'lucide-react';
import { relayApi } from '../services/api';
import {
  formatInrPaise,
  formatStageLabel,
  stageToneClass,
  type BriefPlanData,
  type ConsentSummary,
  type PlanTrackItem,
  type ReviewerIdentity,
} from '../types/relay';

interface PlanChangesPageProps {
  projectId: number;
  reviewer: ReviewerIdentity;
  onRefreshGlobal: () => void;
  onNotify: (msg: string, tone?: 'ok' | 'err') => void;
}

function trackVendorLabel(t: PlanTrackItem): string {
  if (Array.isArray(t.allocations) && t.allocations.length > 0) {
    return t.allocations
      .map((a) => `${a.vendor_name || a.vendor_code || 'Vendor'} (${a.batch_code || '—'})`)
      .join(' + ');
  }
  if (t.vendor_name || t.vendor_code) {
    return `${t.vendor_name || t.vendor_code} (${t.batch_code || '—'})`;
  }
  return 'Unassigned';
}

function trackFeePaise(t: PlanTrackItem): number | null {
  if (typeof t.fee_per_trainee_paise === 'number' && t.fee_per_trainee_paise > 0) {
    return t.fee_per_trainee_paise;
  }
  if (Array.isArray(t.allocations) && t.allocations.length > 0) {
    const first = t.allocations[0]?.fee_per_trainee_paise;
    if (typeof first === 'number') return first;
  }
  return t.fee_per_trainee_paise ?? null;
}

export function PlanChangesPage({ projectId, reviewer, onRefreshGlobal, onNotify }: PlanChangesPageProps) {
  const [plans, setPlans] = useState<BriefPlanData | null>(null);
  const [consents, setConsents] = useState<ConsentSummary | null>(null);
  const [busy, setBusy] = useState(false);
  const [newSkill, setNewSkill] = useState('Logic');
  const [newPayer, setNewPayer] = useState('TRAINEE');
  const [reason, setReason] = useState('Mid-flight client scope addition');
  const [approvalComment, setApprovalComment] = useState('');
  const [authorizeAbcThreshold, setAuthorizeAbcThreshold] = useState(false);
  const [confirmEnrolmentOnActivation, setConfirmEnrolmentOnActivation] = useState(false);

  const load = useCallback(async () => {
    try {
      const [pRes, cRes] = await Promise.all([
        relayApi.getPlans(projectId),
        relayApi.getConsents(projectId, 'Logic'),
      ]);
      setPlans(pRes.data);
      setConsents(cRes.data);
    } catch (e) {
      onNotify((e as Error).message, 'err');
    }
  }, [projectId, onNotify]);

  useEffect(() => {
    void load();
  }, [load]);

  const handlePropose = async () => {
    setBusy(true);
    try {
      const res = await relayApi.proposePlanChange(projectId, {
        skill: newSkill,
        payer: newPayer,
        change_reason: reason,
      });
      onNotify(res.message || 'Proposed new plan version.');
      await load();
      onRefreshGlobal();
    } catch (e) {
      onNotify((e as Error).message, 'err');
    } finally {
      setBusy(false);
    }
  };

  const handlePayerSwitch = async (pvId: number, payer: string) => {
    setBusy(true);
    try {
      const res = await relayApi.updatePlanPayer(projectId, pvId, payer);
      onNotify(res.message || `Updated proposed version payer to ${payer} (active plan unchanged).`);
      await load();
      onRefreshGlobal();
    } catch (e) {
      onNotify((e as Error).message, 'err');
    } finally {
      setBusy(false);
    }
  };

  const handleApproveProposed = async (pvId: number, contentHash: string) => {
    setBusy(true);
    try {
      const res = await relayApi.approvePlan(projectId, pvId, {
        reviewer_name: reviewer.name,
        reviewer_role: reviewer.role,
        content_hash: contentHash,
        comments: approvalComment || `Approved change version as ${reviewer.role}`,
        authorize_abc_threshold: authorizeAbcThreshold,
        confirm_enrolment_on_activation: confirmEnrolmentOnActivation,
      });
      setApprovalComment('');
      setAuthorizeAbcThreshold(false);
      setConfirmEnrolmentOnActivation(false);
      onNotify(res.message || 'Proposed plan version activated.');
      await load();
      onRefreshGlobal();
    } catch (e) {
      onNotify((e as Error).message, 'err');
    } finally {
      setBusy(false);
    }
  };

  const activeV = plans?.active ?? plans?.active_version ?? null;
  const proposedV = plans?.proposed ?? plans?.proposed_version ?? null;
  const diff = plans?.diff || null;
  const consentDetails = Array.isArray(consents?.details) ? consents.details : [];
  const historyCount = consents?.history_count ?? 0;

  return (
    <div className="space-y-6">
      {/* Side-by-side Active (Live Approved) vs Proposed (Unapproved Draft) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="relay-card p-5">
          <div className="flex items-center justify-between pb-3 border-b border-[#DDDDDD]">
            <div>
              <h2 className="font-display text-[15px] font-bold text-[#303030] heading-accent">
                Active Plan (Approved){activeV ? ` · v${activeV.version_number}` : ''}
              </h2>
              <p className="text-[11px] text-[#666666] mt-1">
                Live operational commitments. Unapproved proposals never alter active payers.
              </p>
            </div>
            <span className={`font-mono text-[11px] font-bold ${stageToneClass(activeV?.status || 'DRAFT')}`}>
              {activeV ? activeV.status : 'NONE'}
            </span>
          </div>
          {activeV ? (
            <div className="mt-3 space-y-3 text-[12px]">
              <div className="font-mono text-[11px] text-[#666666]">
                SHA {activeV.content_hash?.slice(0, 14) || '—'} · Interview {activeV.interview_date || '—'}
              </div>
              <div className="divide-y divide-[#EEEEEE]">
                {(activeV.tracks || []).map((t, i) => (
                  <div key={i} className="py-2.5 flex items-baseline justify-between gap-2">
                    <div>
                      <span className="font-semibold text-[#303030]">{t.skill}</span>
                      <span className="text-[#666666]"> · {trackVendorLabel(t)}</span>
                    </div>
                    <span className="font-mono text-[#303030] font-semibold tabular-nums whitespace-nowrap">
                      {t.payer} · {formatInrPaise(trackFeePaise(t))}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="py-6 text-[13px] text-[#666666]">
              Approve v1 in Brief &amp; Plan before versioning.
            </div>
          )}
        </section>

        <section className="relay-card p-5">
          <div className="flex items-center justify-between pb-3 border-b border-[#DDDDDD]">
            <div>
              <h2 className="font-display text-[15px] font-bold text-[#303030] heading-accent">
                Proposed Version (Unapproved){proposedV ? ` · v${proposedV.version_number}` : ''}
              </h2>
              <p className="text-[11px] text-[#666666] mt-1">
                Isolated draft change; only takes effect after Account Lead approval.
              </p>
            </div>
            {proposedV && (
              <span className={`font-mono text-[11px] font-bold ${stageToneClass(proposedV.status)}`}>
                {proposedV.status}
              </span>
            )}
          </div>
          {proposedV ? (
            <div className="mt-3 space-y-4 text-[12px]">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-[#303030] font-medium">{proposedV.change_reason || 'Mid-flight change'}</span>
                <span className="font-mono text-[11px] text-[#666666]">
                  SHA {proposedV.content_hash?.slice(0, 14) || '—'}
                </span>
              </div>

              {/* Hypothetical payer simulation on proposed version only */}
              <div className="p-2.5 bg-[#FAFAFA] border border-[#DDDDDD] rounded flex flex-wrap items-center justify-between gap-2">
                <span className="text-[10px] font-bold uppercase tracking-wider text-[#666666]">
                  Simulate Added-Track Payer (Proposed Only):
                </span>
                <div className="flex items-center gap-1.5">
                  {(['TRAINEE', 'ABC', 'CLIENT'] as const).map((p) => (
                    <button
                      key={p}
                      type="button"
                      disabled={busy}
                      onClick={() => void handlePayerSwitch(proposedV.id, p)}
                      className="btn-secondary px-2.5 py-1 text-[11px] font-mono rounded cursor-pointer whitespace-nowrap"
                    >
                      {p}
                    </button>
                  ))}
                </div>
              </div>

              <div className="divide-y divide-[#EEEEEE]">
                {(proposedV.tracks || []).map((t, i) => {
                  const isAdded = diff?.added_tracks?.includes(t.skill);
                  return (
                    <div key={i} className="py-2.5 flex items-baseline justify-between gap-2">
                      <div>
                        <span className="font-semibold text-[#303030]">{t.skill}</span>
                        {isAdded && (
                          <span className="ml-1.5 font-mono text-[10px] font-bold text-[#1D4ED8]">ADDED</span>
                        )}
                        <span className="text-[#666666]"> · {trackVendorLabel(t)}</span>
                      </div>
                      <span className="font-mono text-[#303030] font-semibold tabular-nums whitespace-nowrap">
                        {t.payer} · {formatInrPaise(trackFeePaise(t))}
                      </span>
                    </div>
                  );
                })}
              </div>

              {/* Rule evaluations */}
              {proposedV.rule_evaluations && proposedV.rule_evaluations.length > 0 && (
                <div className="pt-2 border-t border-[#DDDDDD] space-y-1">
                  {proposedV.rule_evaluations
                    .filter((r) => r.outcome !== 'PASSED')
                    .map((r, i) => (
                      <div key={i} className="text-[11px]">
                        <span className={`font-mono font-bold ${stageToneClass(r.outcome)}`}>
                          {r.rule_id} {r.outcome}
                        </span>
                        <span className="text-[#303030]"> — {r.explanation || r.message}</span>
                      </div>
                    ))}
                </div>
              )}

              {/* Rejected vendor options */}
              {proposedV.rejected_options && proposedV.rejected_options.length > 0 && (
                <div className="pt-2 border-t border-[#DDDDDD] space-y-1 text-[11px]">
                  <div className="uppercase tracking-wider text-[#666666] font-bold text-[10px]">
                    Rejected Vendor Options
                  </div>
                  {proposedV.rejected_options.map((rej, i) => (
                    <div key={i} className="text-[#666666]">
                      <span className="font-mono text-[#303030] font-semibold">
                        {rej.vendor_code} {rej.batch_code || ''}
                      </span>
                      :{' '}
                      <span className="text-[#C62828]">
                        {(rej.rejection_reasons || rej.reasons || []).join('; ')}
                      </span>
                    </div>
                  ))}
                </div>
              )}

              {/* Approval controls */}
              {(() => {
                const hasPlanAuthority = reviewer.role === 'ACCOUNT_LEAD' || reviewer.role === 'ADMIN';
                const needsPr05Auth = (proposedV.rule_evaluations || []).some(
                  (r) => r.rule_id === 'PR-05' && r.outcome !== 'PASSED',
                );
                return (
                  <div className="pt-3 border-t border-[#DDDDDD] space-y-2.5">
                    {!hasPlanAuthority && (
                      <div className="text-[11px] text-[#92400E] bg-[#FFF8EB] border border-[#F59E0B] rounded px-2.5 py-1.5">
                        Revised plan activation requires <strong>Account Lead</strong> or <strong>Admin</strong> role. Switch reviewer in the sidebar.
                      </div>
                    )}
                    {needsPr05Auth && (
                      <label className="block text-[11px] text-[#B45309] font-semibold cursor-pointer select-none">
                        <input
                          type="checkbox"
                          checked={authorizeAbcThreshold}
                          onChange={(e) => setAuthorizeAbcThreshold(e.target.checked)}
                          className="rounded border-[#F59E0B] mr-1.5"
                        />
                        Explicitly authorize ABC spend &gt; ₹60,000 (PR-05 Financial Commitment)
                      </label>
                    )}
                    <label className="block text-[11px] text-[#303030] cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={confirmEnrolmentOnActivation}
                        onChange={(e) => setConfirmEnrolmentOnActivation(e.target.checked)}
                        className="rounded border-[#DDDDDD] mr-1.5"
                      />
                      Confirm new-track enrolment &amp; incur fees immediately (default unchecked: reserve seats as COMMITTED)
                    </label>
                    <div className="flex flex-wrap items-center gap-2">
                      <input
                        type="text"
                        value={approvalComment}
                        onChange={(e) => setApprovalComment(e.target.value)}
                        placeholder={`Note as ${reviewer.name} (${reviewer.role})`}
                        className="relay-input flex-1 min-w-[160px] h-8 text-[12px]"
                      />
                      <button
                        type="button"
                        disabled={busy || !hasPlanAuthority || (needsPr05Auth && !authorizeAbcThreshold)}
                        onClick={() => void handleApproveProposed(proposedV.id, proposedV.content_hash)}
                        className="btn-dark inline-flex items-center gap-1.5 h-8 px-3.5 text-[12px] rounded cursor-pointer whitespace-nowrap shrink-0"
                      >
                        <CheckCircle2 className="w-3.5 h-3.5 text-[#FFA500]" />
                        Approve v{proposedV.version_number}
                      </button>
                    </div>
                  </div>
                );
              })()}
            </div>
          ) : (
            <div className="mt-3 space-y-3">
              <p className="text-[12px] text-[#666666]">
                No proposed change pending. Run Day 3 on Northstar NL-01 or manually propose an additional training track below.
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                <select
                  value={newSkill}
                  onChange={(e) => setNewSkill(e.target.value)}
                  className="relay-input h-9 text-[12px] py-0"
                >
                  <option value="Logic">Logic</option>
                  <option value="Computer">Computer</option>
                  <option value="Business">Business</option>
                </select>
                <select
                  value={newPayer}
                  onChange={(e) => setNewPayer(e.target.value)}
                  className="relay-input h-9 text-[12px] py-0"
                >
                  <option value="TRAINEE">TRAINEE</option>
                  <option value="ABC">ABC</option>
                  <option value="CLIENT">CLIENT</option>
                </select>
              </div>
              <input
                type="text"
                value={reason}
                onChange={(e) => setReason(e.target.value)}
                className="relay-input w-full h-9 text-[12px]"
                placeholder="Change reason"
              />
              <button
                type="button"
                disabled={busy || !activeV}
                onClick={() => void handlePropose()}
                className="btn-brand inline-flex items-center gap-1.5 px-3.5 py-2 text-[12px] rounded cursor-pointer whitespace-nowrap"
              >
                <Plus className="w-3.5 h-3.5" /> Propose Add-Track Version
              </button>
            </div>
          )}
        </section>
      </div>

      {/* Written Consent Matrix */}
      <section className="relay-card overflow-hidden">
        <div className="px-5 py-3.5 border-b border-[#DDDDDD] flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-display text-[15px] font-bold text-[#303030] heading-accent">
              Trainee Written Consent Matrix · Logic (Rule PR-02B)
            </h2>
            <p className="text-[12px] text-[#666666] mt-1">
              Questions, undecided replies, and non-responses never count as written consent.
              {historyCount > 0 ? ` · ${historyCount} preserved history event(s).` : ''}
            </p>
          </div>
          {consents?.counts && (
            <div className="font-mono text-[11px] font-semibold tabular-nums flex flex-wrap gap-x-4 gap-y-1">
              <span className="text-[#16843A]">GIVEN: {consents.counts.CONSENT_GIVEN || 0}</span>
              <span className="text-[#C62828]">REFUSED: {consents.counts.CONSENT_REFUSED || 0}</span>
              <span className="text-[#B45309]">QUESTION: {consents.counts.UNCONFIRMED_QUESTION || 0}</span>
              <span className="text-[#B45309]">UNDECIDED: {consents.counts.UNDECIDED || 0}</span>
              <span className="text-[#B45309]">CONDITIONAL: {consents.counts.CONDITIONAL || 0}</span>
              <span className="text-[#666666]">PENDING: {consents.counts.PENDING || 0}</span>
            </div>
          )}
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-[12px] text-left">
            <thead className="bg-[#F5F5F5] text-[10px] uppercase tracking-wider text-[#666666] border-b border-[#DDDDDD]">
              <tr>
                <th className="px-5 py-2.5 font-semibold">Trainee</th>
                <th className="px-4 py-2.5 font-semibold">Consent Status</th>
                <th className="px-4 py-2.5 font-semibold">Channel · Date</th>
                <th className="px-5 py-2.5 font-semibold">Verbatim Reply Quote</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#EEEEEE]">
              {consentDetails.map((c) => (
                <tr key={c.trainee_id}>
                  <td className="px-5 py-2 text-[#303030] whitespace-nowrap font-medium">
                    <span className="font-mono text-[#666666] mr-2">{c.trainee_code}</span>
                    {c.full_name}
                  </td>
                  <td className={`px-4 py-2 font-mono font-semibold whitespace-nowrap ${stageToneClass(c.status)}`}>
                    {formatStageLabel(c.status)}
                  </td>
                  <td className="px-4 py-2 font-mono text-[11px] text-[#666666] whitespace-nowrap">
                    {c.channel || '—'}
                    {c.effective_at ? ` · ${c.effective_at.slice(0, 10)}` : ''}
                  </td>
                  <td className="px-5 py-2 font-mono text-[11px] text-[#666666]">
                    {c.quote ? `“${c.quote}”` : 'No reply received'}
                  </td>
                </tr>
              ))}
              {consentDetails.length === 0 && (
                <tr>
                  <td colSpan={4} className="px-5 py-6 text-center text-[#666666]">
                    No Logic consent records yet. Run Day 4 to ingest WhatsApp fee replies.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
