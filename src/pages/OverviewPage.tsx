import { AlertTriangle, ArrowRight, Download, Play } from 'lucide-react';
import {
  formatInrPaise,
  formatStageLabel,
  stageToneClass,
  type HealthResponse,
  type NavSection,
  type ProjectOverview,
} from '../types/relay';

interface OverviewPageProps {
  overview: ProjectOverview | null;
  health: HealthResponse | null;
  busy: boolean;
  onImportSample: () => void;
  onNavigate: (s: NavSection) => void;
  onExportReport: () => void;
  onCreateProjectClick: () => void;
}

const STAGE_ORDER = [
  'ENROLLED',
  'IN_TRAINING',
  'TRAINING_COMPLETE',
  'CERTIFICATION',
  'READY_FOR_INTERVIEW',
  'INTERVIEWED',
  'SHORTLISTED',
  'OFFERED',
  'ONBOARDED',
  'NOT_CLEARED',
  'DROPPED',
];

export function OverviewPage({
  overview,
  health,
  busy,
  onImportSample,
  onNavigate,
  onExportReport,
  onCreateProjectClick,
}: OverviewPageProps) {
  if (!overview) {
    return (
      <div className="relay-card p-10 max-w-2xl">
        <h2 className="font-display text-[22px] font-bold text-[#303030] heading-accent">
          No trainee project loaded yet
        </h2>
        <p className="text-[14px] text-[#666666] mt-4 leading-relaxed">
          Import the read-only Scenario B reference pack (Northstar Logistics NL-01 with 20 trainees,
          Lumen Health LH-01 vague brief, and vendor batch schedules) or create a custom project.
        </p>
        <div className="mt-6 flex flex-wrap items-center gap-3">
          <button
            type="button"
            disabled={busy}
            onClick={onImportSample}
            className="btn-brand inline-flex items-center gap-2 px-4 py-2 text-[13px] rounded cursor-pointer whitespace-nowrap shrink-0"
          >
            <Play className="w-4 h-4" />
            {busy ? 'Importing...' : 'Import Sample Pack'}
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={onCreateProjectClick}
            className="btn-secondary inline-flex items-center gap-2 px-4 py-2 text-[13px] rounded cursor-pointer whitespace-nowrap shrink-0"
          >
            New Custom Project
          </button>
        </div>
        <div className="mt-6 pt-4 border-t border-[#DDDDDD] text-[12px] text-[#666666] space-y-1">
          <div>
            Local inference engine:{' '}
            <span
              className={`font-mono font-semibold ${
                health?.ollama_status === 'online' ? 'text-[#16843A]' : 'text-[#B45309]'
              }`}
            >
              Ollama {health?.ollama_status || 'unknown'}
            </span>
            {health?.ollama_status !== 'online' &&
              ' — deterministic parser & template fallback active and explicitly labeled on every trace.'}
          </div>
          <div>
            Safety controls: Cloud disabled · External auto-send disabled · All approvals bound to SHA-256 content hash.
          </div>
        </div>
      </div>
    );
  }

  const {
    project,
    active_plan,
    latest_plan,
    financial,
    stage_counts,
    track_progress,
    proposed_tracks,
    recent_runs,
  } = overview;
  const totalTrainees = Math.max(overview.trainee_count || 0, 1);
  const safeStageCounts = stage_counts || {};
  const activeStages = STAGE_ORDER.filter((s) => (safeStageCounts[s] || 0) > 0);
  const byPayer = financial?.by_payer || {};
  const tracks = Array.isArray(track_progress) ? track_progress : [];
  const pendingTracks = Array.isArray(proposed_tracks) ? proposed_tracks : [];
  const runs = Array.isArray(recent_runs) ? recent_runs : [];
  const arithOk = financial?.arithmetic_reconciled ?? financial?.reconciled ?? true;
  const budgetAlert = Boolean(financial?.incurred_exceeds_forecast);
  const hasPendingVersion = Boolean(
    latest_plan && (!active_plan || latest_plan.id !== active_plan.id) && latest_plan.status !== 'SUPERSEDED',
  );

  return (
    <div className="space-y-6">
      {/* Warning banners for budget overrun or PR-05 threshold */}
      {(budgetAlert || financial?.abc_exceeds_threshold) && (
        <div className="space-y-2">
          {budgetAlert && (
            <div className="p-3.5 bg-[#FEF2F2] border border-[#FECACA] rounded flex items-start justify-between gap-3 text-[12px] text-[#C62828]">
              <div className="flex items-start gap-2">
                <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                <div>
                  <span className="font-bold">Budget overrun detected:</span> Incurred charges (
                  {formatInrPaise(financial.total_incurred_paise)}) exceed the active plan forecast (
                  {formatInrPaise(financial.total_forecast_paise)}).
                  {Array.isArray(financial.budget_discrepancy_notes) && financial.budget_discrepancy_notes.length > 0 && (
                    <span className="ml-1">{financial.budget_discrepancy_notes.join(' · ')}</span>
                  )}
                </div>
              </div>
              <button
                type="button"
                onClick={() => onNavigate('ledger')}
                className="font-semibold underline whitespace-nowrap cursor-pointer"
              >
                Inspect Ledger
              </button>
            </div>
          )}
          {financial?.abc_exceeds_threshold && (
            <div className="p-3 bg-[#FFF8EB] border border-[#F59E0B] rounded flex items-start justify-between gap-3 text-[12px] text-[#92400E]">
              <div className="flex items-start gap-2">
                <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>
                  <strong>Rule PR-05:</strong> ABC cumulative spend exceeds ₹60,000 threshold (Account Lead authorization required).
                </span>
              </div>
              <button
                type="button"
                onClick={() => onNavigate('plan-changes')}
                className="font-semibold underline whitespace-nowrap cursor-pointer"
              >
                Review Plans
              </button>
            </div>
          )}
        </div>
      )}

      {/* Clickable KPI strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <button
          type="button"
          onClick={() => onNavigate('daily-execution')}
          className="relay-card px-5 py-4 text-left hover:border-[#FFA500] transition-colors cursor-pointer"
        >
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">Trainees</div>
          <div className="font-display text-[26px] font-bold text-[#303030] tabular-nums mt-1">
            {overview.trainee_count}
          </div>
          <div className="text-[11px] text-[#666666] mt-1 font-mono tabular-nums flex items-center justify-between">
            <span>Clock {project.simulated_date}</span>
            <ArrowRight className="w-3.5 h-3.5 text-[#A34E00]" />
          </div>
        </button>

        <button
          type="button"
          onClick={() => onNavigate(hasPendingVersion ? 'plan-changes' : 'brief-plan')}
          className="relay-card px-5 py-4 text-left hover:border-[#FFA500] transition-colors cursor-pointer"
        >
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">Active Plan</div>
          <div className="font-display text-[26px] font-bold text-[#303030] tabular-nums mt-1">
            {active_plan ? `v${active_plan.version_number}` : 'Draft'}
          </div>
          <div
            className={`text-[11px] font-semibold mt-1 flex items-center justify-between ${stageToneClass(
              active_plan?.status || latest_plan?.status || 'DRAFT',
            )}`}
          >
            <span className="truncate">
              {active_plan
                ? hasPendingVersion
                  ? `Active · v${latest_plan!.version_number} pending`
                  : 'Active · Approved'
                : latest_plan
                  ? `v${latest_plan.version_number} · ${formatStageLabel(latest_plan.status)}`
                  : 'No brief uploaded'}
            </span>
            <ArrowRight className="w-3.5 h-3.5 text-[#A34E00] shrink-0" />
          </div>
        </button>

        <button
          type="button"
          onClick={() => onNavigate(overview.open_reviews > 0 ? 'human-review' : 'drafts-approvals')}
          className="relay-card px-5 py-4 text-left hover:border-[#FFA500] transition-colors cursor-pointer"
        >
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">Open Attention</div>
          <div
            className={`font-display text-[26px] font-bold tabular-nums mt-1 ${
              overview.open_reviews + overview.open_alerts > 0 ? 'text-[#B45309]' : 'text-[#16843A]'
            }`}
          >
            {overview.open_reviews + overview.open_alerts}
          </div>
          <div className="text-[11px] text-[#666666] mt-1 tabular-nums flex items-center justify-between">
            <span>
              {overview.open_reviews} reviews · {overview.open_alerts} alerts · {overview.pending_drafts} drafts
            </span>
            <ArrowRight className="w-3.5 h-3.5 text-[#A34E00] shrink-0" />
          </div>
        </button>

        <button
          type="button"
          onClick={() => onNavigate('ledger')}
          className="relay-card px-5 py-4 text-left hover:border-[#FFA500] transition-colors cursor-pointer"
        >
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">Incurred Ledger</div>
          <div
            className={`font-display text-[26px] font-bold tabular-nums mt-1 ${
              budgetAlert ? 'text-[#C62828]' : 'text-[#303030]'
            }`}
          >
            {formatInrPaise(financial.total_incurred_paise)}
          </div>
          <div
            className={`text-[11px] font-medium mt-1 flex items-center justify-between ${
              !arithOk || budgetAlert ? 'text-[#C62828]' : 'text-[#16843A]'
            }`}
          >
            <span>
              {!arithOk
                ? 'Arithmetic mismatch'
                : budgetAlert
                  ? 'Exceeds forecast'
                  : `Committed ${formatInrPaise(financial.total_committed_paise ?? 0)}`}
            </span>
            <ArrowRight className="w-3.5 h-3.5 text-[#A34E00] shrink-0" />
          </div>
        </button>
      </div>

      {/* Stage distribution + Cost by payer */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <section className="lg:col-span-2 relay-card p-5">
          <div className="flex items-center justify-between gap-4 pb-3 border-b border-[#DDDDDD]">
            <h2 className="font-display text-[15px] font-bold text-[#303030] heading-accent">
              Trainee Stage Distribution
            </h2>
            <button
              type="button"
              onClick={() => onNavigate('daily-execution')}
              className="inline-flex items-center gap-1 text-[12px] font-semibold text-[#A34E00] hover:underline whitespace-nowrap shrink-0 cursor-pointer"
            >
              Open tracker <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
          {activeStages.length === 0 ? (
            <div className="py-8 text-[13px] text-[#666666]">No trainees imported for this project yet.</div>
          ) : (
            <div className="mt-4 space-y-3">
              {activeStages.map((stage) => {
                const count = safeStageCounts[stage] || 0;
                const pct = Math.round((count / totalTrainees) * 100);
                const fillColor =
                  stage === 'READY_FOR_INTERVIEW' || stage === 'TRAINING_COMPLETE' || stage === 'ONBOARDED'
                    ? '#16843A'
                    : stage === 'DROPPED' || stage === 'NOT_CLEARED'
                      ? '#C62828'
                      : '#FFA500';
                return (
                  <div key={stage} className="space-y-1">
                    <div className="flex items-center justify-between text-[13px]">
                      <span className={`font-semibold ${stageToneClass(stage)}`}>{formatStageLabel(stage)}</span>
                      <span className="font-mono text-[12px] tabular-nums text-[#303030]">
                        {count} <span className="text-[#666666]">({pct}%)</span>
                      </span>
                    </div>
                    <div className="w-full h-2.5 bg-[#EEEEEE] rounded-sm overflow-hidden">
                      <div
                        className="h-full rounded-sm transition-all"
                        style={{ width: `${Math.max(pct, 2)}%`, backgroundColor: fillColor }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        <section className="relay-card p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between gap-4 pb-3 border-b border-[#DDDDDD]">
              <h2 className="font-display text-[15px] font-bold text-[#303030] heading-accent">
                Active Plan Cost by Payer
              </h2>
              <button
                type="button"
                onClick={() => onNavigate('ledger')}
                className="inline-flex items-center gap-1 text-[12px] font-semibold text-[#A34E00] hover:underline whitespace-nowrap shrink-0 cursor-pointer"
              >
                Ledger <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>
            <div className="mt-3 divide-y divide-[#EEEEEE] text-[13px]">
              {(['CLIENT', 'ABC', 'TRAINEE'] as const).map((payer) => {
                const row = byPayer[payer];
                const inc = row?.incurred_paise ?? 0;
                const com = row?.committed_paise ?? 0;
                const fct = row?.forecast_paise ?? 0;
                const prop = row?.proposed_paise ?? 0;
                return (
                  <div key={payer} className="py-3 flex items-baseline justify-between gap-3">
                    <div>
                      <div className="font-bold text-[#303030]">{payer}</div>
                      <div className="text-[11px] text-[#666666] tabular-nums font-mono">
                        Forecast {formatInrPaise(fct)}
                        {com > 0 ? ` · Committed ${formatInrPaise(com)}` : ''}
                      </div>
                      {prop > 0 && (
                        <div className="text-[11px] text-[#1D4ED8] tabular-nums font-mono">
                          Unapproved proposed: {formatInrPaise(prop)}
                        </div>
                      )}
                    </div>
                    <div className="font-mono font-bold text-[#303030] tabular-nums">
                      {formatInrPaise(inc)}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="mt-4 pt-3 border-t border-[#DDDDDD] flex items-center justify-between text-[12px] text-[#666666]">
            <span>Cert fees sit-only · Integer paise</span>
            <button
              type="button"
              onClick={onExportReport}
              className="inline-flex items-center gap-1 font-semibold text-[#303030] hover:text-[#A34E00] whitespace-nowrap cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" /> Export JSON
            </button>
          </div>
        </section>
      </div>

      {/* Active Track Progress table */}
      <section className="relay-card overflow-hidden">
        <div className="px-5 py-3.5 border-b border-[#DDDDDD] flex flex-wrap items-center justify-between gap-4">
          <h2 className="font-display text-[15px] font-bold text-[#303030] heading-accent">
            Active Training Track Progress
          </h2>
          <span className="text-[12px] font-mono text-[#666666]">
            {active_plan?.interview_date ? `Interview ${active_plan.interview_date}` : 'Schedule pending approval'}
            {active_plan?.joining_date ? ` · Joining ${active_plan.joining_date}` : ''}
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-[13px] text-left">
            <thead className="bg-[#F5F5F5] text-[10px] uppercase tracking-wider text-[#666666] border-b border-[#DDDDDD]">
              <tr>
                <th className="px-5 py-2.5 font-semibold">Skill</th>
                <th className="px-4 py-2.5 font-semibold">Active Payer</th>
                <th className="px-4 py-2.5 font-semibold text-right">Enrolled</th>
                <th className="px-4 py-2.5 font-semibold text-right">Sessions</th>
                <th className="px-4 py-2.5 font-semibold text-right">Passed</th>
                <th className="px-4 py-2.5 font-semibold text-right">Retest / Hold</th>
                <th className="px-4 py-2.5 font-semibold text-right">Ineligible</th>
                <th className="px-5 py-2.5 font-semibold text-right">Certified</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#EEEEEE]">
              {tracks.map((tr) => (
                <tr key={tr.id} className="hover:bg-[#FAFAFA]">
                  <td className="px-5 py-3 font-semibold text-[#303030]">{tr.skill}</td>
                  <td className="px-4 py-3 font-mono text-[12px] font-semibold text-[#303030]">{tr.payer}</td>
                  <td className="px-4 py-3 text-right font-mono tabular-nums">{tr.enrolled_count}</td>
                  <td className="px-4 py-3 text-right font-mono tabular-nums">{tr.sessions_held}</td>
                  <td className="px-4 py-3 text-right font-mono tabular-nums font-semibold text-[#16843A]">
                    {tr.passed_count}
                  </td>
                  <td className="px-4 py-3 text-right font-mono tabular-nums font-semibold text-[#B45309]">
                    {tr.retest_count}
                  </td>
                  <td className="px-4 py-3 text-right font-mono tabular-nums font-semibold text-[#C62828]">
                    {tr.ineligible_count}
                  </td>
                  <td className="px-5 py-3 text-right font-mono tabular-nums text-[#303030]">
                    {tr.certification_required === null || tr.certification_required === undefined
                      ? 'Pending'
                      : tr.certification_required
                      ? tr.certified_count
                      : 'N/A'}
                  </td>
                </tr>
              ))}
              {tracks.length === 0 && (
                <tr>
                  <td colSpan={8} className="px-5 py-6 text-[#666666] text-center">
                    No active training tracks yet. Review and approve the draft plan in Brief &amp; Plan.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
        {pendingTracks.length > 0 && (
          <div className="px-5 py-3 bg-[#EFF6FF] border-t border-[#BFDBFE] flex flex-wrap items-center justify-between gap-2 text-[12px] text-[#1D4ED8]">
            <div>
              <span className="font-semibold">Pending unapproved tracks (separate from active plan):</span>{' '}
              {pendingTracks
                .map((pt) => `${String(pt.skill || 'Track')} (${String(pt.payer || 'UNKNOWN')})`)
                .join(', ')}
            </div>
            <button
              type="button"
              onClick={() => onNavigate('plan-changes')}
              className="font-semibold underline whitespace-nowrap cursor-pointer"
            >
              Inspect proposed version
            </button>
          </div>
        )}
      </section>

      {/* Recent daily batch runs */}
      <section className="relay-card overflow-hidden">
        <div className="px-5 py-3.5 border-b border-[#DDDDDD] flex items-center justify-between gap-4">
          <h2 className="font-display text-[15px] font-bold text-[#303030] heading-accent">
            Recent Daily Batch Runs
          </h2>
          <button
            type="button"
            onClick={() => onNavigate('daily-execution')}
            className="text-[12px] font-semibold text-[#A34E00] hover:underline whitespace-nowrap cursor-pointer"
          >
            Run day batch →
          </button>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-[12px] text-left">
            <thead className="bg-[#F5F5F5] text-[10px] uppercase tracking-wider text-[#666666] border-b border-[#DDDDDD]">
              <tr>
                <th className="px-5 py-2.5 font-semibold">Run Date</th>
                <th className="px-4 py-2.5 font-semibold">Run ID</th>
                <th className="px-4 py-2.5 font-semibold">Status</th>
                <th className="px-4 py-2.5 font-semibold text-right">Docs</th>
                <th className="px-4 py-2.5 font-semibold text-right">Dupes</th>
                <th className="px-4 py-2.5 font-semibold text-right">Events</th>
                <th className="px-4 py-2.5 font-semibold text-right">Reviews</th>
                <th className="px-5 py-2.5 font-semibold text-right">Drafts</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#EEEEEE]">
              {runs.map((r) => (
                <tr key={r.id} className="hover:bg-[#FAFAFA]">
                  <td className="px-5 py-2.5 font-mono tabular-nums text-[#303030] font-medium">{r.project_date}</td>
                  <td className="px-4 py-2.5 font-mono text-[#666666]">{r.id}</td>
                  <td className={`px-4 py-2.5 font-semibold ${stageToneClass(r.status)}`}>
                    {formatStageLabel(r.status)}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono tabular-nums">{r.documents_processed}</td>
                  <td className="px-4 py-2.5 text-right font-mono tabular-nums text-[#666666]">
                    {r.documents_duplicate}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono tabular-nums">{r.events_created}</td>
                  <td className="px-4 py-2.5 text-right font-mono tabular-nums font-semibold text-[#B45309]">
                    {r.reviews_opened}
                  </td>
                  <td className="px-5 py-2.5 text-right font-mono tabular-nums">{r.drafts_created}</td>
                </tr>
              ))}
              {runs.length === 0 && (
                <tr>
                  <td colSpan={8} className="px-5 py-5 text-[#666666] text-center">
                    No daily updates executed yet.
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
