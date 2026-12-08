import { useCallback, useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, Plus } from 'lucide-react';
import { relayApi } from '../services/api';
import { formatInrPaise, type FinancialSummary, type ReviewerIdentity } from '../types/relay';

interface LedgerPageProps {
  projectId: number;
  reviewer: ReviewerIdentity;
  simulatedDate?: string;
  onRefreshGlobal?: () => void;
  onNotify: (msg: string, tone?: 'ok' | 'err') => void;
}

export function LedgerPage({ projectId, reviewer, simulatedDate, onRefreshGlobal, onNotify }: LedgerPageProps) {
  const [data, setData] = useState<FinancialSummary | null>(null);
  const [view, setView] = useState<'payer' | 'track' | 'vendor' | 'entries'>('payer');
  const [payerFilter, setPayerFilter] = useState('ALL');
  const [showAdjust, setShowAdjust] = useState(false);
  const [adjPayer, setAdjPayer] = useState<'CLIENT' | 'ABC' | 'TRAINEE'>('ABC');
  const [adjRupees, setAdjRupees] = useState('');
  const [adjReason, setAdjReason] = useState('');
  const [adjEvidence, setAdjEvidence] = useState('');
  const [adjBusy, setAdjBusy] = useState(false);

  const load = useCallback(async () => {
    try {
      const res = await relayApi.getLedger(projectId);
      setData(res.data);
    } catch (e) {
      onNotify((e as Error).message, 'err');
    }
  }, [projectId, onNotify]);

  useEffect(() => {
    void load();
  }, [load]);

  const handlePostAdjustment = async () => {
    const parsedRupees = Number(adjRupees);
    if (!Number.isFinite(parsedRupees) || parsedRupees === 0) {
      onNotify('Enter a non-zero INR amount (positive charge or negative credit).', 'err');
      return;
    }
    if (!adjReason.trim() || !adjEvidence.trim()) {
      onNotify('Both reason and supporting evidence are required for ledger adjustments.', 'err');
      return;
    }
    const amountPaise = Math.round(parsedRupees * 100);
    setAdjBusy(true);
    try {
      const res = await relayApi.createLedgerAdjustment(projectId, {
        payer: adjPayer,
        amount_paise: amountPaise,
        reason: adjReason.trim(),
        evidence: adjEvidence.trim(),
        reviewer_name: reviewer.name,
        reviewer_role: reviewer.role,
        effective_at: simulatedDate,
      });
      setAdjRupees('');
      setAdjReason('');
      setAdjEvidence('');
      setShowAdjust(false);
      onNotify(res.message || 'Append-only financial adjustment recorded.');
      await load();
      onRefreshGlobal?.();
    } catch (e) {
      onNotify((e as Error).message, 'err');
    } finally {
      setAdjBusy(false);
    }
  };

  if (!data) {
    return <div className="relay-card p-6 text-sm text-[#666666]">Loading financial ledger...</div>;
  }

  const allEntries = Array.isArray(data.entries) ? data.entries : [];
  const entries = payerFilter === 'ALL' ? allEntries : allEntries.filter((e) => e.payer === payerFilter);
  const arithOk = data.arithmetic_reconciled ?? data.reconciled;
  const budgetAligned = data.budget_aligned ?? !data.incurred_exceeds_forecast;
  const overrun = Boolean(data.incurred_exceeds_forecast);
  const discrepancyNotes = Array.isArray(data.budget_discrepancy_notes) ? data.budget_discrepancy_notes : [];
  const canAdjust = reviewer.role === 'ACCOUNT_LEAD' || reviewer.role === 'ADMIN';

  return (
    <div className="space-y-6">
      {/* Danger alert when incurred exceeds forecast */}
      {overrun && (
        <div className="p-4 bg-[#FEF2F2] border border-[#C62828] rounded flex items-start gap-3 text-[13px] text-[#C62828]">
          <AlertTriangle className="w-5 h-5 shrink-0 mt-0.5" />
          <div>
            <div className="font-bold">Incurred spend exceeds active plan forecast</div>
            <div className="text-[12px] mt-0.5">
              Confirmed incurred total ({formatInrPaise(data.total_incurred_paise)}) is above active forecast (
              {formatInrPaise(data.total_forecast_paise)}). Review vendor charges, retests, or post an authorized adjustment.
            </div>
            {discrepancyNotes.length > 0 && (
              <ul className="mt-1.5 text-[11px] font-mono list-disc list-inside">
                {discrepancyNotes.map((n, i) => (
                  <li key={`dn-${i}`}>{n}</li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}

      {/* Top totals separating Active Forecast, Latest Proposed, Committed, Incurred, Audit */}
      <div className="grid grid-cols-2 lg:grid-cols-6 gap-3.5">
        <div className="relay-card px-4 py-3.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">
            Incurred (Confirmed)
          </div>
          <div
            className={`font-display text-[20px] font-bold tabular-nums mt-1 ${
              overrun ? 'text-[#C62828]' : 'text-[#303030]'
            }`}
          >
            {formatInrPaise(data.total_incurred_paise)}
          </div>
          <div className="text-[10px] text-[#666666] mt-1">Confirmed enrolments &amp; cert sittings</div>
        </div>

        <div className="relay-card px-4 py-3.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">
            Reserved (Committed)
          </div>
          <div className="font-display text-[20px] font-bold text-[#B45309] tabular-nums mt-1">
            {formatInrPaise(data.total_committed_paise ?? 0)}
          </div>
          <div className="text-[10px] text-[#666666] mt-1">Pending enrolment confirmation</div>
        </div>

        <div className="relay-card px-4 py-3.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">
            Active Forecast
          </div>
          <div className="font-display text-[20px] font-bold text-[#303030] tabular-nums mt-1">
            {formatInrPaise(data.total_forecast_paise)}
          </div>
          <div className="text-[10px] font-mono text-[#666666] mt-1">
            {data.forecast_plan_version_id ? `Plan #${data.forecast_plan_version_id}` : 'No active plan'}
          </div>
        </div>

        <div className="relay-card px-4 py-3.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">
            Latest Proposed
          </div>
          <div className="font-display text-[20px] font-bold text-[#1D4ED8] tabular-nums mt-1">
            {formatInrPaise(data.total_proposed_paise)}
          </div>
          <div className="text-[10px] font-mono text-[#666666] mt-1">
            {data.proposed_plan_version_id
              ? `Unapproved #${data.proposed_plan_version_id}`
              : 'None pending'}
          </div>
        </div>

        <div className="relay-card px-4 py-3.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">
            Arithmetic Reconciled
          </div>
          <div
            className={`font-display text-[15px] font-bold mt-2 flex items-center gap-1 ${
              arithOk ? 'text-[#16843A]' : 'text-[#C62828]'
            }`}
          >
            {arithOk ? <CheckCircle2 className="w-4 h-4" /> : <AlertTriangle className="w-4 h-4" />}
            {arithOk ? 'YES' : 'MISMATCH'}
          </div>
          <div className="text-[10px] text-[#666666] mt-1">Payer = Track = Vendor = Trainee</div>
        </div>

        <div className="relay-card px-4 py-3.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">
            Budget Aligned
          </div>
          <div
            className={`font-display text-[15px] font-bold mt-2 flex items-center gap-1 ${
              budgetAligned ? 'text-[#16843A]' : 'text-[#C62828]'
            }`}
          >
            {budgetAligned ? <CheckCircle2 className="w-4 h-4" /> : <AlertTriangle className="w-4 h-4" />}
            {budgetAligned ? 'WITHIN' : 'OVERRUN'}
          </div>
          <div className="text-[10px] text-[#666666] mt-1">Incurred vs Active Forecast</div>
        </div>
      </div>

      {/* Authorized Financial Adjustment Panel */}
      <div className="relay-card p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="text-[13px] font-bold text-[#303030]">Append-Only Financial Adjustments</div>
            <div className="text-[11px] text-[#666666]">
              Historical ledger entries are never deleted or overwritten. Post compensating charges or credits with audit evidence.
            </div>
          </div>
          <button
            type="button"
            disabled={!canAdjust}
            onClick={() => setShowAdjust((s) => !s)}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-[12px] rounded cursor-pointer ${
              canAdjust ? 'btn-brand' : 'btn-secondary'
            }`}
            title={!canAdjust ? 'Switch reviewer to Account Lead or Admin to post adjustments' : undefined}
          >
            <Plus className="w-3.5 h-3.5" />
            {canAdjust ? (showAdjust ? 'Close Form' : 'Post Financial Adjustment') : 'Account Lead Only'}
          </button>
        </div>

        {showAdjust && canAdjust && (
          <div className="pt-3 border-t border-[#DDDDDD] grid grid-cols-1 sm:grid-cols-12 gap-3 text-[12px]">
            <div className="sm:col-span-2">
              <label className="block text-[10px] font-semibold uppercase text-[#666666] mb-1">Payer</label>
              <select
                value={adjPayer}
                onChange={(e) => setAdjPayer(e.target.value as 'CLIENT' | 'ABC' | 'TRAINEE')}
                className="relay-input w-full h-9 py-0"
              >
                <option value="CLIENT">CLIENT</option>
                <option value="ABC">ABC</option>
                <option value="TRAINEE">TRAINEE</option>
              </select>
            </div>
            <div className="sm:col-span-2">
              <label className="block text-[10px] font-semibold uppercase text-[#666666] mb-1">
                Amount (INR ₹)
              </label>
              <input
                type="number"
                step="0.01"
                value={adjRupees}
                onChange={(e) => setAdjRupees(e.target.value)}
                placeholder="-2500 or 1500"
                className="relay-input w-full h-9 font-mono"
              />
            </div>
            <div className="sm:col-span-4">
              <label className="block text-[10px] font-semibold uppercase text-[#666666] mb-1">
                Reason (required)
              </label>
              <input
                type="text"
                value={adjReason}
                onChange={(e) => setAdjReason(e.target.value)}
                placeholder="e.g. Vendor credit note for duplicate fee"
                className="relay-input w-full h-9"
              />
            </div>
            <div className="sm:col-span-4">
              <label className="block text-[10px] font-semibold uppercase text-[#666666] mb-1">
                Supporting Evidence (required)
              </label>
              <input
                type="text"
                value={adjEvidence}
                onChange={(e) => setAdjEvidence(e.target.value)}
                placeholder="e.g. Credit note #CN-204 / vendor email"
                className="relay-input w-full h-9"
              />
            </div>
            <div className="sm:col-span-12 flex items-center justify-between pt-1">
              <span className="text-[11px] font-mono text-[#666666]">
                Stored as integer paise · Authorizer: {reviewer.name} ({reviewer.role})
              </span>
              <button
                type="button"
                disabled={adjBusy || !adjRupees || !adjReason.trim() || !adjEvidence.trim()}
                onClick={() => void handlePostAdjustment()}
                className="btn-dark px-4 py-1.5 text-[12px] rounded cursor-pointer"
              >
                {adjBusy ? 'Posting...' : 'Record Adjustment Entry'}
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Summary & Entry Tabs */}
      <section className="relay-card overflow-hidden">
        <div className="px-5 py-3 border-b border-[#DDDDDD] flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-6 text-[13px]">
            {(
              [
                ['payer', 'By Payer'],
                ['track', 'By Track'],
                ['vendor', 'By Vendor'],
                ['entries', `Ledger Entries (${allEntries.length})`],
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                type="button"
                onClick={() => setView(k)}
                className={`pb-1 border-b-2 whitespace-nowrap cursor-pointer ${
                  view === k
                    ? 'border-[#FFA500] font-bold text-[#303030]'
                    : 'border-transparent text-[#666666] hover:text-[#303030]'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {view === 'entries' && (
            <select
              value={payerFilter}
              onChange={(e) => setPayerFilter(e.target.value)}
              className="relay-input h-8 py-0 text-[12px] cursor-pointer"
            >
              <option value="ALL">All payers</option>
              <option value="CLIENT">CLIENT</option>
              <option value="ABC">ABC</option>
              <option value="TRAINEE">TRAINEE</option>
            </select>
          )}
        </div>

        {view === 'payer' && (
          <div className="overflow-x-auto">
            <table className="w-full text-[13px] text-left">
              <thead className="bg-[#F5F5F5] text-[10px] uppercase tracking-wider text-[#666666] border-b border-[#DDDDDD]">
                <tr>
                  <th className="px-5 py-2.5 font-semibold">Payer</th>
                  <th className="px-4 py-2.5 font-semibold text-right">Incurred</th>
                  <th className="px-4 py-2.5 font-semibold text-right">Reserved (Committed)</th>
                  <th className="px-4 py-2.5 font-semibold text-right">Active Forecast</th>
                  <th className="px-5 py-2.5 font-semibold text-right">Latest Proposed</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#EEEEEE]">
                {(['CLIENT', 'ABC', 'TRAINEE'] as const).map((p) => {
                  const row = data.by_payer?.[p];
                  return (
                    <tr key={p}>
                      <td className="px-5 py-3 font-mono font-bold text-[#303030]">{p}</td>
                      <td className="px-4 py-3 text-right font-mono font-semibold tabular-nums text-[#303030]">
                        {formatInrPaise(row?.incurred_paise)}
                      </td>
                      <td className="px-4 py-3 text-right font-mono tabular-nums text-[#B45309]">
                        {formatInrPaise(row?.committed_paise ?? 0)}
                      </td>
                      <td className="px-4 py-3 text-right font-mono tabular-nums text-[#303030]">
                        {formatInrPaise(row?.forecast_paise)}
                      </td>
                      <td className="px-5 py-3 text-right font-mono tabular-nums text-[#1D4ED8]">
                        {formatInrPaise(row?.proposed_paise)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        {view === 'track' && (
          <div className="overflow-x-auto">
            <table className="w-full text-[13px] text-left">
              <thead className="bg-[#F5F5F5] text-[10px] uppercase tracking-wider text-[#666666] border-b border-[#DDDDDD]">
                <tr>
                  <th className="px-5 py-2.5 font-semibold">Track Skill</th>
                  <th className="px-4 py-2.5 font-semibold">Active Payer</th>
                  <th className="px-4 py-2.5 font-semibold text-right">Entries</th>
                  <th className="px-5 py-2.5 font-semibold text-right">Incurred</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#EEEEEE]">
                {(data.by_track || []).map((t, i) => (
                  <tr key={i}>
                    <td className="px-5 py-3 font-semibold text-[#303030]">{String(t.skill || '—')}</td>
                    <td className="px-4 py-3 font-mono text-[#303030]">{String(t.payer || '—')}</td>
                    <td className="px-4 py-3 text-right font-mono tabular-nums">{String(t.entry_count ?? 0)}</td>
                    <td className="px-5 py-3 text-right font-mono font-semibold tabular-nums text-[#303030]">
                      {formatInrPaise(Number(t.incurred_paise ?? 0))}
                    </td>
                  </tr>
                ))}
                {(data.by_track || []).length === 0 && (
                  <tr>
                    <td colSpan={4} className="px-5 py-6 text-center text-[#666666]">
                      No incurred track costs yet.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}

        {view === 'vendor' && (
          <div className="overflow-x-auto">
            <table className="w-full text-[13px] text-left">
              <thead className="bg-[#F5F5F5] text-[10px] uppercase tracking-wider text-[#666666] border-b border-[#DDDDDD]">
                <tr>
                  <th className="px-5 py-2.5 font-semibold">Vendor</th>
                  <th className="px-4 py-2.5 font-semibold text-right">Entries</th>
                  <th className="px-5 py-2.5 font-semibold text-right">Incurred</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#EEEEEE]">
                {(data.by_vendor || []).map((v, i) => (
                  <tr key={i}>
                    <td className="px-5 py-3 font-semibold text-[#303030]">
                      {String(v.vendor_code || '—')} · {String(v.vendor_name || '')}
                    </td>
                    <td className="px-4 py-3 text-right font-mono tabular-nums">{String(v.entry_count ?? 0)}</td>
                    <td className="px-5 py-3 text-right font-mono font-semibold tabular-nums text-[#303030]">
                      {formatInrPaise(Number(v.incurred_paise ?? 0))}
                    </td>
                  </tr>
                ))}
                {(data.by_vendor || []).length === 0 && (
                  <tr>
                    <td colSpan={3} className="px-5 py-6 text-center text-[#666666]">
                      No vendor commitments yet.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}

        {view === 'entries' && (
          <div className="overflow-x-auto max-h-[540px] overflow-y-auto">
            <table className="w-full text-[12px] text-left">
              <thead className="bg-[#F5F5F5] text-[10px] uppercase tracking-wider text-[#666666] border-b border-[#DDDDDD] sticky top-0">
                <tr>
                  <th className="px-5 py-2.5 font-semibold">Date</th>
                  <th className="px-4 py-2.5 font-semibold">Category · Status</th>
                  <th className="px-4 py-2.5 font-semibold">Payer</th>
                  <th className="px-4 py-2.5 font-semibold">Track · Trainee</th>
                  <th className="px-4 py-2.5 font-semibold text-right">Amount</th>
                  <th className="px-5 py-2.5 font-semibold">Note</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#EEEEEE]">
                {entries.map((e) => {
                  const excluded = e.included_in_summary === false;
                  return (
                    <tr key={e.id} className={excluded ? 'opacity-55 bg-[#FAFAFA]' : ''}>
                      <td className="px-5 py-2 font-mono tabular-nums text-[#666666] whitespace-nowrap">
                        {(e.effective_at || e.effective_date || '').slice(0, 10)}
                      </td>
                      <td className="px-4 py-2 font-mono text-[#303030]">
                        {e.charge_type || e.cost_category} · {e.charge_status || e.entry_type}
                        {excluded && (
                          <span className="ml-1.5 text-[10px] text-[#666666]">(superseded / excluded)</span>
                        )}
                      </td>
                      <td className="px-4 py-2 font-mono font-semibold text-[#303030]">{e.payer}</td>
                      <td className="px-4 py-2 text-[#303030]">
                        {e.skill || '—'} · {e.trainee_code || '—'} {e.trainee_name || e.full_name || ''}
                      </td>
                      <td
                        className={`px-4 py-2 text-right font-mono font-semibold tabular-nums ${
                          e.amount_paise < 0 ? 'text-[#16843A]' : 'text-[#303030]'
                        }`}
                      >
                        {formatInrPaise(e.amount_paise)}
                      </td>
                      <td className="px-5 py-2 text-[#666666] text-[11px]">{e.notes || e.note || '—'}</td>
                    </tr>
                  );
                })}
                {entries.length === 0 && (
                  <tr>
                    <td colSpan={6} className="px-5 py-6 text-center text-[#666666]">
                      No ledger entries yet.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
