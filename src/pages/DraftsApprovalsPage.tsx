import { useCallback, useEffect, useState } from 'react';
import { Check, Copy, Download, Send, X } from 'lucide-react';
import { relayApi, triggerTextDownload } from '../services/api';
import {
  formatStageLabel,
  stageToneClass,
  type ApprovalItem,
  type MessageDraftItem,
  type ReviewerIdentity,
} from '../types/relay';

interface DraftsApprovalsPageProps {
  projectId: number;
  reviewer: ReviewerIdentity;
  onRefreshGlobal: () => void;
  onNotify: (msg: string, tone?: 'ok' | 'err') => void;
}

export function DraftsApprovalsPage({ projectId, reviewer, onRefreshGlobal, onNotify }: DraftsApprovalsPageProps) {
  const [tab, setTab] = useState<'drafts' | 'approvals'>('drafts');
  const [drafts, setDrafts] = useState<MessageDraftItem[]>([]);
  const [approvals, setApprovals] = useState<ApprovalItem[]>([]);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [editSubject, setEditSubject] = useState('');
  const [editBody, setEditBody] = useState('');
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    try {
      const [dRes, aRes] = await Promise.all([
        relayApi.listDrafts(projectId),
        relayApi.listApprovals(projectId),
      ]);
      const dList = Array.isArray(dRes?.data) ? dRes.data : [];
      const aList = Array.isArray(aRes?.data) ? aRes.data : [];
      setDrafts(dList);
      setApprovals(aList);
      setSelectedId((prev) => {
        if (dList.length === 0) return null;
        const keep = dList.find((d) => d.id === prev) || dList[0];
        setEditSubject(keep.subject);
        setEditBody(keep.body);
        return keep.id;
      });
    } catch (e) {
      onNotify((e as Error).message, 'err');
    }
  }, [projectId, onNotify]);

  useEffect(() => {
    void load();
  }, [load]);

  const selected = drafts.find((d) => d.id === selectedId) || null;
  const isDirty = selected ? editSubject !== selected.subject || editBody !== selected.body : false;

  const selectDraft = (d: MessageDraftItem) => {
    setSelectedId(d.id);
    setEditSubject(d.subject);
    setEditBody(d.body);
  };

  const handleSave = async () => {
    if (!selected) return;
    setBusy(true);
    try {
      const res = await relayApi.updateDraft(selected.id, editSubject, editBody);
      onNotify(res.message || 'Draft updated (re-approval required if previously approved).');
      await load();
      onRefreshGlobal();
    } catch (e) {
      onNotify((e as Error).message, 'err');
    } finally {
      setBusy(false);
    }
  };

  const handleDecide = async (decision: 'APPROVED' | 'REJECTED') => {
    if (!selected) return;
    if (isDirty) {
      onNotify('Save your edits before approving or rejecting (content hash changes on edit).', 'err');
      return;
    }
    setBusy(true);
    try {
      const res = await relayApi.decideDraft(selected.id, {
        decision,
        reviewer_name: reviewer.name,
        reviewer_role: reviewer.role,
        content_hash: selected.content_hash,
      });
      onNotify(res.message || `Draft ${decision.toLowerCase()}.`);
      await load();
      onRefreshGlobal();
    } catch (e) {
      onNotify((e as Error).message, 'err');
    } finally {
      setBusy(false);
    }
  };

  const handleDispatch = async () => {
    if (!selected) return;
    setBusy(true);
    try {
      const res = await relayApi.dispatchDraft(selected.id);
      onNotify(res.message || 'Recorded in simulated safe outbox.');
      await load();
      onRefreshGlobal();
    } catch (e) {
      onNotify((e as Error).message, 'err');
    } finally {
      setBusy(false);
    }
  };

  const handleExport = async (fmt: 'eml' | 'txt') => {
    if (!selected) return;
    try {
      const txt = await relayApi.exportDraftText(selected.id, fmt);
      triggerTextDownload(
        `relay_draft_${selected.id}.${fmt}`,
        txt,
        fmt === 'eml' ? 'message/rfc822;charset=utf-8' : 'text/plain;charset=utf-8',
      );
    } catch (e) {
      onNotify((e as Error).message, 'err');
    }
  };

  const handleCopy = async () => {
    if (!selected) return;
    try {
      await navigator.clipboard.writeText(`To: ${selected.recipient_contact}\nSubject: ${editSubject}\n\n${editBody}`);
      onNotify('Copied draft text to clipboard.');
    } catch {
      onNotify('Clipboard copy blocked in this browser frame.', 'err');
    }
  };

  return (
    <div className="space-y-4">
      <div className="relay-card px-5 py-3 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-6 text-[13px]">
          <button
            type="button"
            onClick={() => setTab('drafts')}
            className={`pb-1 border-b-2 whitespace-nowrap cursor-pointer ${
              tab === 'drafts'
                ? 'border-[#FFA500] font-bold text-[#303030]'
                : 'border-transparent text-[#666666] hover:text-[#303030]'
            }`}
          >
            Message Drafts ({drafts.length})
          </button>
          <button
            type="button"
            onClick={() => setTab('approvals')}
            className={`pb-1 border-b-2 whitespace-nowrap cursor-pointer ${
              tab === 'approvals'
                ? 'border-[#FFA500] font-bold text-[#303030]'
                : 'border-transparent text-[#666666] hover:text-[#303030]'
            }`}
          >
            Approval Audit Log ({approvals.length})
          </button>
        </div>
        <span className="text-[11px] text-[#666666]">
          External auto-send disabled · `.example.com` addresses route to simulated outbox only
        </span>
      </div>

      {tab === 'drafts' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-4 relay-card divide-y divide-[#EEEEEE] max-h-[680px] overflow-y-auto">
            {drafts.map((d) => {
              const isSel = selectedId === d.id;
              return (
                <button
                  key={d.id}
                  type="button"
                  onClick={() => selectDraft(d)}
                  className={`w-full text-left px-4 py-3 transition-colors cursor-pointer border-l-2 ${
                    isSel
                      ? 'bg-[#FFF8EB] border-[#FFA500]'
                      : 'border-transparent hover:bg-[#FAFAFA]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-[11px] font-mono">
                    <span className="text-[#666666]">{d.recipient_role}</span>
                    <span className={`font-semibold ${stageToneClass(d.approval_status)}`}>
                      {formatStageLabel(d.approval_status)}
                    </span>
                  </div>
                  <div className="text-[13px] font-semibold text-[#303030] truncate mt-0.5">{d.subject}</div>
                  <div className="text-[11px] text-[#666666] truncate mt-0.5">
                    {d.recipient_name} · {d.dispatch_status}
                  </div>
                </button>
              );
            })}
            {drafts.length === 0 && (
              <div className="p-6 text-[13px] text-[#666666] text-center">No drafts generated yet.</div>
            )}
          </div>

          <div className="lg:col-span-8 relay-card p-5">
            {selected ? (
              <div className="space-y-4">
                <div className="flex flex-wrap items-baseline justify-between gap-2 pb-3 border-b border-[#DDDDDD]">
                  <div className="text-[12px] text-[#666666]">
                    To: <span className="font-semibold text-[#303030]">{selected.recipient_name}</span>{' '}
                    <span className="font-mono text-[#666666]">&lt;{selected.recipient_contact || 'no-email'}&gt;</span>
                  </div>
                  <div className="font-mono text-[11px] text-[#666666]">
                    {selected.inference_mode} · SHA {selected.content_hash?.slice(0, 12) || '—'}
                  </div>
                </div>

                <div>
                  <label
                    htmlFor="draft-subject"
                    className="block text-[10px] font-semibold uppercase tracking-wider text-[#666666] mb-1"
                  >
                    Subject
                  </label>
                  <input
                    id="draft-subject"
                    type="text"
                    value={editSubject}
                    onChange={(e) => setEditSubject(e.target.value)}
                    className="relay-input w-full h-9 text-[13px]"
                  />
                </div>

                <div>
                  <label
                    htmlFor="draft-body"
                    className="block text-[10px] font-semibold uppercase tracking-wider text-[#666666] mb-1"
                  >
                    Body
                  </label>
                  <textarea
                    id="draft-body"
                    rows={12}
                    value={editBody}
                    onChange={(e) => setEditBody(e.target.value)}
                    className="relay-input w-full p-3 text-[13px] font-mono leading-relaxed"
                  />
                </div>

                {Array.isArray(selected.supporting_fact_ids) && selected.supporting_fact_ids.length > 0 && (
                  <div className="text-[11px] text-[#666666] font-mono">
                    Grounded facts: {selected.supporting_fact_ids.join(', ')}
                  </div>
                )}

                {isDirty && selected.approval_status === 'APPROVED' && (
                  <div className="text-[12px] text-[#B45309] font-medium">
                    Saving edits to an approved draft changes its SHA-256 hash and automatically resets status to NEEDS REAPPROVAL.
                  </div>
                )}

                <div className="pt-3 border-t border-[#DDDDDD] flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    {isDirty && (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void handleSave()}
                        className="btn-brand px-3.5 py-1.5 text-[12px] rounded cursor-pointer whitespace-nowrap"
                      >
                        Save Edits
                      </button>
                    )}
                    <button
                      type="button"
                      disabled={busy || isDirty || selected.approval_status === 'APPROVED'}
                      onClick={() => void handleDecide('APPROVED')}
                      className="btn-dark inline-flex items-center gap-1.5 px-3.5 py-1.5 text-[12px] rounded cursor-pointer whitespace-nowrap"
                    >
                      <Check className="w-3.5 h-3.5 text-[#FFA500]" /> Approve
                    </button>
                    <button
                      type="button"
                      disabled={busy || isDirty}
                      onClick={() => void handleDecide('REJECTED')}
                      className="btn-secondary inline-flex items-center gap-1.5 px-3 py-1.5 text-[12px] rounded cursor-pointer whitespace-nowrap"
                    >
                      <X className="w-3.5 h-3.5" /> Reject
                    </button>
                    <button
                      type="button"
                      disabled={
                        busy ||
                        selected.approval_status !== 'APPROVED' ||
                        selected.dispatch_status === 'SIMULATED_OUTBOX'
                      }
                      onClick={() => void handleDispatch()}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 text-[12px] font-semibold border border-[#16843A] text-[#16843A] rounded hover:bg-[#F0FDF4] disabled:opacity-40 cursor-pointer whitespace-nowrap"
                    >
                      <Send className="w-3.5 h-3.5" />
                      {selected.dispatch_status === 'SIMULATED_OUTBOX' ? 'In Simulated Outbox' : 'Simulate Safe Send'}
                    </button>
                  </div>

                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => void handleCopy()}
                      className="btn-secondary inline-flex items-center gap-1 px-2.5 py-1.5 text-[12px] rounded cursor-pointer whitespace-nowrap"
                    >
                      <Copy className="w-3.5 h-3.5" /> Copy
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleExport('eml')}
                      className="btn-secondary inline-flex items-center gap-1 px-2.5 py-1.5 text-[12px] rounded cursor-pointer whitespace-nowrap"
                    >
                      <Download className="w-3.5 h-3.5" /> .eml
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleExport('txt')}
                      className="btn-secondary inline-flex items-center gap-1 px-2.5 py-1.5 text-[12px] rounded cursor-pointer whitespace-nowrap"
                    >
                      <Download className="w-3.5 h-3.5" /> .txt
                    </button>
                  </div>
                </div>
              </div>
            ) : (
              <div className="py-12 text-center text-[13px] text-[#666666]">
                Select a draft to review or edit.
              </div>
            )}
          </div>
        </div>
      )}

      {tab === 'approvals' && (
        <section className="relay-card overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-[12px] text-left">
              <thead className="bg-[#F5F5F5] text-[10px] uppercase tracking-wider text-[#666666] border-b border-[#DDDDDD]">
                <tr>
                  <th className="px-5 py-2.5 font-semibold">Timestamp</th>
                  <th className="px-4 py-2.5 font-semibold">Target</th>
                  <th className="px-4 py-2.5 font-semibold">Decision</th>
                  <th className="px-4 py-2.5 font-semibold">Reviewer</th>
                  <th className="px-4 py-2.5 font-semibold">Content Hash</th>
                  <th className="px-5 py-2.5 font-semibold">Comments</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#EEEEEE]">
                {approvals.map((a) => (
                  <tr key={a.id}>
                    <td className="px-5 py-2.5 font-mono text-[11px] tabular-nums text-[#666666] whitespace-nowrap">
                      {(a.created_at || '').slice(0, 19).replace('T', ' ')}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-[#303030] font-medium whitespace-nowrap">
                      {a.target_type} #{a.target_id}
                    </td>
                    <td className={`px-4 py-2.5 font-mono font-semibold ${stageToneClass(a.decision)}`}>
                      {a.decision}
                    </td>
                    <td className="px-4 py-2.5 text-[#303030] whitespace-nowrap">
                      {a.reviewer_name} <span className="text-[#666666]">· {a.reviewer_role}</span>
                    </td>
                    <td className="px-4 py-2.5 font-mono text-[11px] text-[#666666]">
                      {a.content_hash?.slice(0, 14) || '—'}…
                    </td>
                    <td className="px-5 py-2.5 text-[#666666]">{a.comments || '—'}</td>
                  </tr>
                ))}
                {approvals.length === 0 && (
                  <tr>
                    <td colSpan={6} className="px-5 py-6 text-center text-[#666666]">
                      No approvals recorded yet.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
