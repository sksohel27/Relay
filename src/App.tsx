import { useCallback, useEffect, useRef, useState } from 'react';
import { Download, Play, Plus, X } from 'lucide-react';
import { ErrorBoundary } from './components/ErrorBoundary';
import { Sidebar } from './components/Sidebar';
import { BriefPlanPage } from './pages/BriefPlanPage';
import { DailyExecutionPage } from './pages/DailyExecutionPage';
import { DraftsApprovalsPage } from './pages/DraftsApprovalsPage';
import { HumanReviewPage } from './pages/HumanReviewPage';
import { LedgerPage } from './pages/LedgerPage';
import { OverviewPage } from './pages/OverviewPage';
import { PlanChangesPage } from './pages/PlanChangesPage';
import { SettingsPage } from './pages/SettingsPage';
import { TraceEvalPage } from './pages/TraceEvalPage';
import { relayApi, triggerTextDownload } from './services/api';
import {
  LOCAL_REVIEWERS,
  type HealthResponse,
  type NavSection,
  type ProjectListItem,
  type ProjectOverview,
  type ReviewerIdentity,
} from './types/relay';

const SECTION_TITLES: Record<NavSection, string> = {
  overview: 'Overview',
  'brief-plan': 'Brief & Plan',
  'daily-execution': 'Daily Execution',
  'plan-changes': 'Plan Changes',
  'human-review': 'Human Review',
  'drafts-approvals': 'Drafts & Approvals',
  ledger: 'Financial Ledger',
  'trace-eval': 'Trace & Evaluation',
  settings: 'Settings',
};

export default function App() {
  const [section, setSection] = useState<NavSection>('overview');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [projects, setProjects] = useState<ProjectListItem[]>([]);
  const [activeProjectId, setActiveProjectId] = useState<number | null>(null);
  const [overview, setOverview] = useState<ProjectOverview | null>(null);
  const [reviewer, setReviewer] = useState<ReviewerIdentity>(LOCAL_REVIEWERS[0]);
  const [busy, setBusy] = useState(false);
  const [toast, setToast] = useState<{ msg: string; tone: 'ok' | 'err' } | null>(null);

  const [showNewModal, setShowNewModal] = useState(false);
  const [newClient, setNewClient] = useState('');
  const [newCode, setNewCode] = useState('');
  const [newTitle, setNewTitle] = useState('');
  const [newCity, setNewCity] = useState('');

  const importInFlightRef = useRef(false);
  const createInFlightRef = useRef(false);

  const notify = useCallback((msg: string, tone: 'ok' | 'err' = 'ok') => {
    setToast({ msg, tone });
  }, []);

  useEffect(() => {
    if (!toast || toast.tone === 'err') return;
    const t = window.setTimeout(() => setToast(null), 6500);
    return () => window.clearTimeout(t);
  }, [toast]);

  const refreshGlobal = useCallback(
    async (refreshHealth = false): Promise<ProjectListItem[]> => {
      try {
        const [hRes, pRes] = await Promise.all([
          relayApi.getHealth(refreshHealth),
          relayApi.listProjects(),
        ]);
        setHealth(hRes);
        const list = Array.isArray(pRes?.data) ? pRes.data : [];
        setProjects(list);
        setActiveProjectId((prev) => {
          if (prev && list.some((p) => p.id === prev)) return prev;
          return list.length > 0 ? list[0].id : null;
        });
        if (list.length === 0) {
          setOverview(null);
        }
        return list;
      } catch (e) {
        notify((e as Error).message, 'err');
        return [];
      }
    },
    [notify],
  );

  useEffect(() => {
    void refreshGlobal(false);
  }, [refreshGlobal]);

  const refreshOverview = useCallback(async () => {
    if (!activeProjectId) {
      setOverview(null);
      return;
    }
    try {
      const res = await relayApi.getOverview(activeProjectId);
      setOverview(res.data);
    } catch {
      setOverview(null);
    }
  }, [activeProjectId]);

  useEffect(() => {
    void refreshOverview();
  }, [refreshOverview]);

  const handleImportSample = async () => {
    if (importInFlightRef.current || busy) return;
    importInFlightRef.current = true;
    setBusy(true);
    try {
      const res = await relayApi.importSamplePack();
      const nsStatus = String((res?.northstar as Record<string, unknown> | undefined)?.plan_status || '');
      const lhStatus = String((res?.lumen as Record<string, unknown> | undefined)?.plan_status || '');
      notify(
        nsStatus && lhStatus
          ? `Imported Scenario B sample pack (NL-01: ${nsStatus}, LH-01: ${lhStatus}).`
          : 'Imported Scenario B sample pack (Northstar NL-01 & Lumen Health LH-01).',
      );
      const list = await refreshGlobal(false);
      if (activeProjectId && list.some((p) => p.id === activeProjectId)) {
        await refreshOverview();
      }
    } catch (e) {
      notify((e as Error).message || 'Sample pack import failed.', 'err');
    } finally {
      importInFlightRef.current = false;
      setBusy(false);
    }
  };

  const handleExportReport = async () => {
    if (!activeProjectId) return;
    try {
      const res = await relayApi.getReport(activeProjectId);
      const code = overview?.project.project_code || String(activeProjectId);
      triggerTextDownload(
        `relay_report_${code}.json`,
        JSON.stringify(res.data, null, 2),
        'application/json;charset=utf-8',
      );
      notify(`Exported JSON status report for ${code}.`);
    } catch (e) {
      notify((e as Error).message, 'err');
    }
  };

  const handleCreateProject = async () => {
    if (createInFlightRef.current || busy) return;
    if (!newClient.trim() || !newCode.trim() || !newTitle.trim()) return;
    createInFlightRef.current = true;
    setBusy(true);
    try {
      const res = await relayApi.createProject({
        client_name: newClient.trim(),
        project_code: newCode.trim(),
        title: newTitle.trim(),
        location: newCity.trim(),
      });
      setShowNewModal(false);
      setNewClient('');
      setNewCode('');
      setNewTitle('');
      setNewCity('');
      setActiveProjectId(res.data.id);
      setSection('brief-plan');
      notify(`Created project ${res.data.project_code}.`);
      await refreshGlobal(false);
    } catch (e) {
      notify((e as Error).message, 'err');
    } finally {
      createInFlightRef.current = false;
      setBusy(false);
    }
  };

  const activeProject = projects.find((p) => p.id === activeProjectId) || null;
  const activeSimDate = overview?.project?.simulated_date || activeProject?.simulated_date || null;

  const refreshAll = useCallback(() => {
    void refreshGlobal(false);
    void refreshOverview();
  }, [refreshGlobal, refreshOverview]);

  const handleDatabaseReset = useCallback(async () => {
    setProjects([]);
    setActiveProjectId(null);
    setOverview(null);
    await refreshGlobal(false);
  }, [refreshGlobal]);

  return (
    <ErrorBoundary scope="Relay Application" onReset={() => void refreshGlobal(true)}>
      <div className="min-h-screen flex bg-[#F5F5F5] text-[#303030]">
        <Sidebar
          section={section}
          onSelectSection={setSection}
          projects={projects}
          activeProjectId={activeProjectId}
          onSelectProject={(id) => setActiveProjectId(id)}
          reviewer={reviewer}
          onSelectReviewer={setReviewer}
          counts={{
            openReviews: overview?.open_reviews ?? 0,
            pendingDrafts: overview?.pending_drafts ?? 0,
            openAlerts: overview?.open_alerts ?? 0,
          }}
          health={health}
        />

        <div className="flex-1 min-w-0 flex flex-col">
          {/* Top bar */}
          <header className="h-14 px-6 bg-white border-b border-[#DDDDDD] flex items-center justify-between gap-4 sticky top-0 z-20">
            <div className="min-w-0 flex items-center gap-3">
              <h1 className="font-display text-[16px] font-bold text-[#303030] truncate">
                {SECTION_TITLES[section]}
              </h1>
              {activeProject && (
                <span className="text-[12px] text-[#666666] truncate hidden md:inline border-l border-[#DDDDDD] pl-3">
                  <span className="font-mono font-semibold text-[#303030]">{activeProject.project_code}</span>
                  {' · '}
                  {activeProject.title}
                </span>
              )}
              {activeSimDate && (
                <span className="text-[11px] font-mono text-[#666666] hidden lg:inline border-l border-[#DDDDDD] pl-3 tabular-nums">
                  Clock {activeSimDate}
                </span>
              )}
            </div>

            <div className="flex items-center gap-3 shrink-0">
              {health && (
                <span className="text-[11px] text-[#666666] hidden xl:inline font-mono">
                  {health.text_model || 'no-model'} ·{' '}
                  <span className={health.ollama_status === 'online' ? 'text-[#16843A] font-medium' : 'text-[#B45309] font-medium'}>
                    {health.ollama_status === 'online' ? 'Ollama online' : 'Ollama offline'}
                  </span>
                </span>
              )}
              {projects.length === 0 ? (
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void handleImportSample()}
                  className="btn-brand inline-flex items-center gap-1.5 h-8 px-3.5 text-[12px] rounded cursor-pointer whitespace-nowrap"
                >
                  <Play className="w-3.5 h-3.5" />
                  {busy ? 'Importing...' : 'Import Sample Pack'}
                </button>
              ) : (
                <>
                  <button
                    type="button"
                    onClick={() => setShowNewModal(true)}
                    className="btn-secondary inline-flex items-center gap-1 h-8 px-3 text-[12px] rounded cursor-pointer whitespace-nowrap"
                  >
                    <Plus className="w-3.5 h-3.5" /> Project
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleExportReport()}
                    className="btn-dark inline-flex items-center gap-1.5 h-8 px-3.5 text-[12px] rounded cursor-pointer whitespace-nowrap"
                  >
                    <Download className="w-3.5 h-3.5" /> Export Report
                  </button>
                </>
              )}
            </div>
          </header>

          {/* Inline notification banner */}
          {toast && (
            <div
              role="status"
              className={`px-6 py-2.5 text-[13px] border-b flex items-center justify-between gap-4 ${
                toast.tone === 'err'
                  ? 'bg-[#FEF2F2] border-[#FECACA] text-[#C62828]'
                  : 'bg-[#F0FDF4] border-[#BBF7D0] text-[#16843A]'
              }`}
            >
              <span className="font-medium">{toast.msg}</span>
              <button
                type="button"
                onClick={() => setToast(null)}
                aria-label="Dismiss message"
                className="text-current opacity-70 hover:opacity-100 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          )}

          {/* Active route wrapped in its own recoverable ErrorBoundary */}
          <main className="flex-1 p-6 max-w-[1440px] w-full mx-auto">
            <ErrorBoundary key={`${section}-${activeProjectId ?? 'none'}`} scope={SECTION_TITLES[section]} onReset={refreshAll}>
              {section === 'overview' && (
                <OverviewPage
                  overview={overview}
                  health={health}
                  busy={busy}
                  onImportSample={() => void handleImportSample()}
                  onNavigate={setSection}
                  onExportReport={() => void handleExportReport()}
                  onCreateProjectClick={() => setShowNewModal(true)}
                />
              )}

              {section === 'brief-plan' && activeProjectId && (
                <BriefPlanPage
                  projectId={activeProjectId}
                  reviewer={reviewer}
                  onRefreshGlobal={refreshAll}
                  onNotify={notify}
                />
              )}

              {section === 'daily-execution' && activeProjectId && activeProject && (
                <DailyExecutionPage
                  projectId={activeProjectId}
                  projectCode={activeProject.project_code}
                  simulatedDate={overview?.project.simulated_date || activeProject.simulated_date}
                  completedDates={overview?.completed_dates || []}
                  reviewer={reviewer}
                  onRefreshGlobal={refreshAll}
                  onNotify={notify}
                />
              )}

              {section === 'plan-changes' && activeProjectId && (
                <PlanChangesPage
                  projectId={activeProjectId}
                  reviewer={reviewer}
                  onRefreshGlobal={refreshAll}
                  onNotify={notify}
                />
              )}

              {section === 'human-review' && activeProjectId && (
                <HumanReviewPage
                  projectId={activeProjectId}
                  reviewer={reviewer}
                  onRefreshGlobal={refreshAll}
                  onNotify={notify}
                />
              )}

              {section === 'drafts-approvals' && activeProjectId && (
                <DraftsApprovalsPage
                  projectId={activeProjectId}
                  reviewer={reviewer}
                  onRefreshGlobal={refreshAll}
                  onNotify={notify}
                />
              )}

              {section === 'ledger' && activeProjectId && (
                <LedgerPage
                  projectId={activeProjectId}
                  reviewer={reviewer}
                  simulatedDate={activeSimDate || undefined}
                  onRefreshGlobal={refreshAll}
                  onNotify={notify}
                />
              )}

              {section === 'trace-eval' && activeProjectId && (
                <TraceEvalPage projectId={activeProjectId} onNotify={notify} />
              )}

              {section === 'settings' && (
                <SettingsPage
                  health={health}
                  onRefreshGlobal={(refreshHealth = false) => {
                    void refreshGlobal(refreshHealth);
                  }}
                  onDatabaseReset={handleDatabaseReset}
                  onNotify={notify}
                />
              )}

              {!activeProjectId && section !== 'overview' && section !== 'settings' && (
                <div className="relay-card p-8 text-[13px] text-[#666666]">
                  Select or import a project from Overview first.
                </div>
              )}
            </ErrorBoundary>
          </main>
        </div>

        {/* Create custom project modal */}
        {showNewModal && (
          <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-[#1A1A1A]/45 p-4"
            role="dialog"
            aria-modal="true"
            aria-label="New Project"
          >
            <div className="relay-card w-full max-w-md p-6 space-y-4 shadow-xl">
              <div className="flex items-center justify-between pb-3 border-b border-[#DDDDDD]">
                <h2 className="font-display text-[16px] font-bold text-[#303030] heading-accent">
                  New Project
                </h2>
                <button
                  type="button"
                  onClick={() => setShowNewModal(false)}
                  aria-label="Close modal"
                  className="text-[#666666] hover:text-[#303030] cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
              <div className="space-y-3 text-[13px]">
                <div>
                  <label className="block text-[11px] font-semibold uppercase tracking-wider text-[#666666] mb-1">
                    Client Name
                  </label>
                  <input
                    type="text"
                    value={newClient}
                    onChange={(e) => setNewClient(e.target.value)}
                    placeholder="Acme Logistics"
                    className="relay-input w-full h-9"
                  />
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="block text-[11px] font-semibold uppercase tracking-wider text-[#666666] mb-1">
                      Project Code
                    </label>
                    <input
                      type="text"
                      value={newCode}
                      onChange={(e) => setNewCode(e.target.value)}
                      placeholder="AL-01"
                      className="relay-input w-full h-9 font-mono"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] font-semibold uppercase tracking-wider text-[#666666] mb-1">
                      City
                    </label>
                    <input
                      type="text"
                      value={newCity}
                      onChange={(e) => setNewCity(e.target.value)}
                      placeholder="Pune"
                      className="relay-input w-full h-9"
                    />
                  </div>
                </div>
                <div>
                  <label className="block text-[11px] font-semibold uppercase tracking-wider text-[#666666] mb-1">
                    Project Title
                  </label>
                  <input
                    type="text"
                    value={newTitle}
                    onChange={(e) => setNewTitle(e.target.value)}
                    placeholder="Warehouse Associates Batch"
                    className="relay-input w-full h-9"
                  />
                </div>
              </div>
              <div className="pt-2 flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setShowNewModal(false)}
                  className="btn-secondary px-3.5 py-1.5 text-[12px] rounded cursor-pointer"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  disabled={busy || !newClient.trim() || !newCode.trim() || !newTitle.trim()}
                  onClick={() => void handleCreateProject()}
                  className="btn-brand px-4 py-1.5 text-[12px] rounded cursor-pointer"
                >
                  Create Project
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </ErrorBoundary>
  );
}
