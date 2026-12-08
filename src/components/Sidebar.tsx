import {
  Activity,
  AlertTriangle,
  CalendarClock,
  FileText,
  GitCompare,
  IndianRupee,
  LayoutDashboard,
  MailCheck,
  Settings,
} from 'lucide-react';
import {
  LOCAL_REVIEWERS,
  type HealthResponse,
  type NavSection,
  type ProjectListItem,
  type ReviewerIdentity,
} from '../types/relay';

interface SidebarProps {
  section: NavSection;
  onSelectSection: (s: NavSection) => void;
  projects: ProjectListItem[];
  activeProjectId: number | null;
  onSelectProject: (id: number) => void;
  reviewer: ReviewerIdentity;
  onSelectReviewer: (r: ReviewerIdentity) => void;
  counts: {
    openReviews: number;
    pendingDrafts: number;
    openAlerts: number;
  };
  health: HealthResponse | null;
}

const NAV_ITEMS: Array<{ id: NavSection; label: string; icon: typeof LayoutDashboard }> = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'brief-plan', label: 'Brief & Plan', icon: FileText },
  { id: 'daily-execution', label: 'Daily Execution', icon: CalendarClock },
  { id: 'plan-changes', label: 'Plan Changes', icon: GitCompare },
  { id: 'human-review', label: 'Human Review', icon: AlertTriangle },
  { id: 'drafts-approvals', label: 'Drafts & Approvals', icon: MailCheck },
  { id: 'ledger', label: 'Financial Ledger', icon: IndianRupee },
  { id: 'trace-eval', label: 'Trace & Evaluation', icon: Activity },
  { id: 'settings', label: 'Settings', icon: Settings },
];

export function Sidebar({
  section,
  onSelectSection,
  projects,
  activeProjectId,
  onSelectProject,
  reviewer,
  onSelectReviewer,
  counts,
  health,
}: SidebarProps) {
  const ollamaOnline = health?.ollama_status === 'online';

  return (
    <aside className="w-[252px] shrink-0 bg-white border-r border-[#DDDDDD] flex flex-col min-h-screen select-none sticky top-0 h-screen">
      {/* Brand header */}
      <div className="px-5 py-4 border-b border-[#DDDDDD]">
        <div className="flex items-center gap-3">
          <svg width="28" height="28" viewBox="0 0 28 28" fill="none" aria-hidden="true" className="shrink-0">
            <rect width="28" height="28" rx="5" fill="#303030" />
            <path
              d="M7.5 19.5V8.5H14C16.3 8.5 17.8 9.7 17.8 11.7C17.8 13.4 16.7 14.5 15 14.9L18.3 19.5H15.5L12.6 15.2H10V19.5H7.5ZM10 13.1H13.6C14.7 13.1 15.3 12.6 15.3 11.7C15.3 10.9 14.7 10.4 13.6 10.4H10V13.1Z"
              fill="#FFFFFF"
            />
            <rect x="20" y="8.5" width="2.4" height="11" fill="#FFA500" />
          </svg>
          <div className="min-w-0">
            <div className="font-display text-[16px] font-bold tracking-tight text-[#303030] leading-tight flex items-center gap-1.5">
              Relay
              <span className="inline-block w-1.5 h-1.5 rounded-full bg-[#FFA500]" aria-hidden="true" />
            </div>
            <div className="text-[11px] text-[#666666] truncate">Trainee Ops Coordinator</div>
          </div>
        </div>
      </div>

      {/* Project switcher */}
      <div className="px-4 py-3.5 border-b border-[#DDDDDD]">
        <label
          htmlFor="project-switcher"
          className="block text-[10px] font-semibold uppercase tracking-wider text-[#666666] mb-1.5"
        >
          Active Project
        </label>
        <select
          id="project-switcher"
          value={activeProjectId ?? ''}
          onChange={(e) => {
            const val = Number(e.target.value);
            if (val) onSelectProject(val);
          }}
          className="relay-input w-full h-9 text-[13px] bg-[#F5F5F5] truncate cursor-pointer"
        >
          {projects.length === 0 ? (
            <option value="">No projects loaded</option>
          ) : (
            projects.map((p) => (
              <option key={p.id} value={p.id}>
                {p.project_code} · {p.client_name}
              </option>
            ))
          )}
        </select>
      </div>

      {/* Primary navigation */}
      <nav aria-label="Operations sections" className="flex-1 px-2.5 py-3 space-y-0.5 overflow-y-auto">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = section === item.id;
          let count = 0;
          if (item.id === 'human-review') count = counts.openReviews;
          if (item.id === 'drafts-approvals') count = counts.pendingDrafts;
          if (item.id === 'daily-execution') count = counts.openAlerts;

          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectSection(item.id)}
              aria-current={active ? 'page' : undefined}
              className={`w-full flex items-center justify-between gap-2 px-3 py-2 text-[13px] transition-colors whitespace-nowrap rounded-r cursor-pointer border-l-2 ${
                active
                  ? 'bg-[#FFF8EB] border-[#FFA500] text-[#303030] font-semibold'
                  : 'border-transparent text-[#555555] hover:bg-[#F5F5F5] hover:text-[#303030]'
              }`}
            >
              <span className="flex items-center gap-2.5 min-w-0">
                <Icon className={`w-4 h-4 shrink-0 ${active ? 'text-[#A34E00]' : 'text-[#666666]'}`} />
                <span className="truncate">{item.label}</span>
              </span>
              {count > 0 && (
                <span
                  className={`font-mono text-[11px] tabular-nums shrink-0 font-semibold ${
                    active ? 'text-[#A34E00]' : 'text-[#B45309]'
                  }`}
                >
                  {count}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Local reviewer identity & runtime footer */}
      <div className="px-4 py-3.5 border-t border-[#DDDDDD] space-y-3 bg-[#FAFAFA]">
        <div>
          <label
            htmlFor="reviewer-role"
            className="block text-[10px] font-semibold uppercase tracking-wider text-[#666666] mb-1"
          >
            Reviewer Identity
          </label>
          <select
            id="reviewer-role"
            value={reviewer.role}
            onChange={(e) => {
              const found = LOCAL_REVIEWERS.find((r) => r.role === e.target.value);
              if (found) onSelectReviewer(found);
            }}
            className="relay-input w-full h-8 text-[12px] py-1 cursor-pointer"
          >
            {LOCAL_REVIEWERS.map((r) => (
              <option key={r.role} value={r.role}>
                {r.label}
              </option>
            ))}
          </select>
        </div>

        <div className="pt-2.5 border-t border-[#DDDDDD] text-[11px] text-[#666666] space-y-1">
          <div className="flex items-center justify-between gap-2">
            <span>Ollama runtime</span>
            <span className={`font-mono font-semibold ${ollamaOnline ? 'text-[#16843A]' : 'text-[#B45309]'}`}>
              {ollamaOnline ? 'online' : 'offline'}
            </span>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span>Hardware mode</span>
            <span className="font-mono text-[#303030]">{health?.hardware_mode || 'low_memory'}</span>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span>Auto-send</span>
            <span className="font-mono text-[#303030]">{health?.auto_send_enabled ? 'on' : 'disabled'}</span>
          </div>
        </div>
      </div>
    </aside>
  );
}
