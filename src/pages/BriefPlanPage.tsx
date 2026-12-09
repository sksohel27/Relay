import { useCallback, useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Edit3,
  History,
  Plus,
  RefreshCw,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { JobProgressBar } from '../components/JobProgressBar';
import {
  buildScopedIdempotencyKey,
  fileToBase64,
  pollJobUntilDone,
  relayApi,
} from '../services/api';
import {
  formatInrPaise,
  formatStageLabel,
  stageToneClass,
  type BriefPlanData,
  type ClarificationItem,
  type PlanTrackItem,
  type ProcessingJob,
  type ReviewerIdentity,
} from '../types/relay';

interface BriefPlanPageProps {
  projectId: number;
  reviewer: ReviewerIdentity;
  onRefreshGlobal: () => void;
  onNotify: (msg: string, tone?: 'ok' | 'err') => void;
}

const SCALAR_FIELDS: Array<{ key: string; label: string; type?: 'text' | 'number' | 'date' }> = [
  { key: 'client_name', label: 'Client Name' },
  { key: 'contact_name', label: 'Primary Contact Name' },
  { key: 'contact_email', label: 'Primary Contact Email' },
  { key: 'role_title', label: 'Role / Batch Title' },
  { key: 'location', label: 'City / Location' },
  { key: 'headcount', label: 'Headcount', type: 'number' },
  { key: 'work_mode', label: 'Work Mode (on-site / hybrid / remote)' },
  { key: 'training_mode_preference', label: 'Training Mode Preference' },
  { key: 'preferred_vendor', label: 'Preferred Vendor' },
  { key: 'start_date', label: 'Training Start Date', type: 'date' },
  { key: 'interview_date', label: 'Interview Date', type: 'date' },
  { key: 'offer_date', label: 'Offer Date', type: 'date' },
  { key: 'joining_date', label: 'Joining Date', type: 'date' },
];

interface DraftTrackRow {
  skill: string;
  payer: string;
  cert: 'yes' | 'no' | 'unknown';
}

function displayValue(val: unknown): string {
  if (val === null || val === undefined || val === '') return '—';
  if (typeof val === 'object') return JSON.stringify(val);
  return String(val);
}

export function BriefPlanPage({ projectId, reviewer, onRefreshGlobal, onNotify }: BriefPlanPageProps) {
  const [data, setData] = useState<BriefPlanData | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [isClarReply, setIsClarReply] = useState(false);
  const [forceNewBrief, setForceNewBrief] = useState(false);
  const [pasteText, setPasteText] = useState('');
  const [pasteName, setPasteName] = useState('client_clarification.txt');
  const [comment, setComment] = useState('');
  const [authorizeAbcThreshold, setAuthorizeAbcThreshold] = useState(false);
  const [confirmEnrolmentOnActivation, setConfirmEnrolmentOnActivation] = useState(false);
  const [selectedVersionId, setSelectedVersionId] = useState<number | null>(null);
  const [activeJob, setActiveJob] = useState<ProcessingJob | null>(null);
  const [jobDeduped, setJobDeduped] = useState(false);
  const [lastRetryAction, setLastRetryAction] = useState<(() => void) | null>(null);
  const pollAbortRef = useRef<AbortController | null>(null);
  const prevLatestVersionIdRef = useRef<number | null>(null);
  const prevProjectIdRef = useRef<number>(projectId);
  const manualModeProjectRef = useRef<number | null>(null);

  // Manual correction modal state
  const [showEditModal, setShowEditModal] = useState(false);
  const [editScalars, setEditScalars] = useState<Record<string, string>>({});
  const [editAiOriginals, setEditAiOriginals] = useState<Record<string, string>>({});
  const [editTracks, setEditTracks] = useState<DraftTrackRow[]>([]);
  const [editEvidence, setEditEvidence] = useState('');
  const [editReason, setEditReason] = useState('');

  // Inline clarification action state
  const [activeClarId, setActiveClarId] = useState<number | null>(null);
  const [clarAction, setClarAction] = useState<'EDIT' | 'ANSWER' | 'MARK_NA' | null>(null);
  const [clarText, setClarText] = useState('');
  const [clarEvidence, setClarEvidence] = useState('');
  const [clarReason, setClarReason] = useState('');

  // Revision history toggle
  const [showRevisions, setShowRevisions] = useState(false);

  const load = useCallback(async (selectLatest = false) => {
    setLoading(true);
    try {
      const res = await relayApi.getBriefPlan(projectId);
      setData(res.data);
      const versions = Array.isArray(res.data?.versions) ? res.data.versions : [];
      const clars = Array.isArray(res.data?.clarifications) ? res.data.clarifications : [];
      const latest = versions.length > 0 ? versions[versions.length - 1] : null;
      const openClars = clars.some((c) => c.status === 'OPEN' || c.status === 'SENT');
      const shouldDefaultClar = Boolean(latest && (latest.status === 'NEEDS_CLARIFICATION' || openClars));
      if (manualModeProjectRef.current !== projectId) {
        setIsClarReply(shouldDefaultClar);
        setForceNewBrief(false);
      }
      if (versions.length > 0 && latest) {
        const projectChanged = prevProjectIdRef.current !== projectId;
        const newVersionCreated =
          prevLatestVersionIdRef.current !== null && latest.id !== prevLatestVersionIdRef.current;
        prevProjectIdRef.current = projectId;
        prevLatestVersionIdRef.current = latest.id;
        setSelectedVersionId((prev) =>
          selectLatest || projectChanged || newVersionCreated || !prev || !versions.some((v) => v.id === prev)
            ? latest.id
            : prev,
        );
      } else {
        prevProjectIdRef.current = projectId;
        prevLatestVersionIdRef.current = null;
        setSelectedVersionId(null);
      }
    } catch (e) {
      onNotify((e as Error).message, 'err');
    } finally {
      setLoading(false);
    }
  }, [projectId, onNotify]);

  useEffect(() => {
    manualModeProjectRef.current = null;
    void load(true);
  }, [load]);

  useEffect(() => {
    pollAbortRef.current?.abort();
    const ctrl = new AbortController();
    pollAbortRef.current = ctrl;
    relayApi
      .listProjectJobs(projectId, 10)
      .then(async (res) => {
        if (ctrl.signal.aborted) return;
        const jobs = Array.isArray(res?.data) ? res.data : [];
        const running = jobs.find(
          (j) =>
            (j.job_type === 'BRIEF_PLAN' || j.job_type === 'BRIEF_REEXTRACT') &&
            (j.status === 'QUEUED' || j.status === 'IN_PROGRESS'),
        );
        if (running) {
          setBusy(true);
          setActiveJob(running);
          setJobDeduped(false);
          const done = await pollJobUntilDone(running.id, (j) => setActiveJob(j), { signal: ctrl.signal });
          setBusy(false);
          if (done.status === 'COMPLETED') {
            await load(true);
            onRefreshGlobal();
          }
        }
      })
      .catch((e: unknown) => {
        if ((e as Error)?.name !== 'AbortError') setBusy(false);
      });
    return () => {
      ctrl.abort();
    };
  }, [projectId, load, onRefreshGlobal]);

  const submitBriefPayloadAsync = async (
    payload: {
      filename: string;
      content_base64?: string;
      content_text?: string;
      is_clarification_reply: boolean;
      base_plan_version_id?: number;
      force_new_brief?: boolean;
    },
    label: string,
    retryNonce = '',
    onSuccess?: () => void,
  ) => {
    if (busy) return;
    setBusy(true);
    setLastRetryAction(() => () => void submitBriefPayloadAsync(payload, label, String(Date.now()), onSuccess));
    pollAbortRef.current?.abort();
    const ctrl = new AbortController();
    pollAbortRef.current = ctrl;
    try {
      const idemKey = await buildScopedIdempotencyKey(
        `p${projectId}:brief`,
        {
          projectId,
          filename: payload.filename,
          is_clarification_reply: payload.is_clarification_reply,
          base_plan_version_id: payload.base_plan_version_id ?? null,
          force_new_brief: Boolean(payload.force_new_brief),
          content: payload.content_base64 ?? payload.content_text ?? '',
        },
        retryNonce,
      );
      const sub = await relayApi.uploadBriefAsync(projectId, payload, idemKey);
      setActiveJob(sub.job);
      setJobDeduped(sub.deduplicated);
      const done = await pollJobUntilDone(sub.job.id, (j) => setActiveJob(j), { signal: ctrl.signal });
      if (done.status !== 'COMPLETED') {
        onNotify(done.error_message || `Brief planning failed (${done.status}).`, 'err');
        return;
      }
      const res = done.result || {};
      manualModeProjectRef.current = null;
      setForceNewBrief(false);
      onSuccess?.();
      onNotify(
        `Processed ${label} → Plan v${String(res.version_number ?? '')} (${String(res.status ?? '')}, mode: ${String(res.inference_mode ?? 'unknown')}).${sub.deduplicated ? ' (reused job)' : ''}`,
      );
      await load(true);
      onRefreshGlobal();
    } catch (e) {
      if ((e as Error)?.name !== 'AbortError') {
        onNotify((e as Error).message, 'err');
      }
    } finally {
      setBusy(false);
    }
  };

  const handleReextractPlan = async (pvId: number) => {
    if (busy) return;
    setBusy(true);
    setLastRetryAction(() => () => void handleReextractPlan(pvId));
    pollAbortRef.current?.abort();
    const ctrl = new AbortController();
    pollAbortRef.current = ctrl;
    try {
      const idemKey = await buildScopedIdempotencyKey(
        `p${projectId}:reextract:${pvId}`,
        { projectId, pvId, use_cache: false },
        String(Date.now()),
      );
      const sub = await relayApi.reextractBriefAsync(projectId, pvId, idemKey);
      setActiveJob(sub.job);
      setJobDeduped(sub.deduplicated);
      const done = await pollJobUntilDone(sub.job.id, (j) => setActiveJob(j), { signal: ctrl.signal });
      if (done.status !== 'COMPLETED') {
        onNotify(done.error_message || `Re-extraction ended with ${done.status}.`, 'err');
        return;
      }
      onNotify('Re-extracted brief without cache and updated plan safely (preserving human edits).');
      await load(true);
      onRefreshGlobal();
    } catch (e) {
      if ((e as Error)?.name !== 'AbortError') {
        onNotify((e as Error).message, 'err');
      }
    } finally {
      setBusy(false);
    }
  };

  const handleFileUpload = async (file: File) => {
    const versionsList = Array.isArray(data?.versions) ? data.versions : [];
    const curLatest = versionsList.length > 0 ? versionsList[versionsList.length - 1] : null;
    const hasOpenClar =
      Boolean(curLatest && curLatest.status === 'NEEDS_CLARIFICATION') ||
      (Array.isArray(data?.clarifications) ? data.clarifications : []).some(
        (c) => c.status === 'OPEN' || c.status === 'SENT',
      );
    if (hasOpenClar && !isClarReply && !forceNewBrief) {
      onNotify(
        'Open clarification items exist. Choose Clarification Reply or explicitly confirm creating a standalone new brief.',
        'err',
      );
      return;
    }
    try {
      const b64 = await fileToBase64(file);
      await submitBriefPayloadAsync(
        {
          filename: file.name,
          content_base64: b64,
          is_clarification_reply: isClarReply,
          base_plan_version_id: curLatest?.id,
          force_new_brief: forceNewBrief,
        },
        file.name,
      );
    } catch (e) {
      onNotify((e as Error).message, 'err');
    }
  };

  const handlePasteSubmit = async () => {
    if (!pasteText.trim()) return;
    const versionsList = Array.isArray(data?.versions) ? data.versions : [];
    const curLatest = versionsList.length > 0 ? versionsList[versionsList.length - 1] : null;
    const hasOpenClar =
      Boolean(curLatest && curLatest.status === 'NEEDS_CLARIFICATION') ||
      (Array.isArray(data?.clarifications) ? data.clarifications : []).some(
        (c) => c.status === 'OPEN' || c.status === 'SENT',
      );
    if (hasOpenClar && !isClarReply && !forceNewBrief) {
      onNotify(
        'Open clarification items exist. Choose Clarification Reply or explicitly confirm creating a standalone new brief.',
        'err',
      );
      return;
    }
    const fname = pasteName.trim() || 'brief.txt';
    await submitBriefPayloadAsync(
      {
        filename: fname,
        content_text: pasteText,
        is_clarification_reply: isClarReply,
        base_plan_version_id: curLatest?.id,
        force_new_brief: forceNewBrief,
      },
      'text brief',
      '',
      () => setPasteText(''),
    );
  };

  const handleApprove = async (pvId: number, contentHash: string) => {
    setBusy(true);
    try {
      const res = await relayApi.approvePlan(projectId, pvId, {
        reviewer_name: reviewer.name,
        reviewer_role: reviewer.role,
        content_hash: contentHash,
        comments: comment || `Approved via workbench by ${reviewer.name}`,
        authorize_abc_threshold: authorizeAbcThreshold,
        confirm_enrolment_on_activation: confirmEnrolmentOnActivation,
      });
      setComment('');
      setAuthorizeAbcThreshold(false);
      setConfirmEnrolmentOnActivation(false);
      onNotify(res.message || 'Plan version approved and activated.');
      await load(true);
      onRefreshGlobal();
    } catch (e) {
      onNotify((e as Error).message, 'err');
    } finally {
      setBusy(false);
    }
  };

  const handleSelectAltBatch = async (pvId: number, skill: string, vendorBatchId: number) => {
    if (!vendorBatchId) return;
    setBusy(true);
    try {
      const res = await relayApi.selectAlternativeVendor(projectId, pvId, {
        skill,
        vendor_batch_id: vendorBatchId,
        reviewer_name: reviewer.name,
        reviewer_role: reviewer.role,
        reason: `Manual vendor batch selection by ${reviewer.name}`,
      });
      onNotify(res.message || `Updated ${skill} batch allocation.`);
      await load(true);
      onRefreshGlobal();
    } catch (e) {
      onNotify((e as Error).message, 'err');
    } finally {
      setBusy(false);
    }
  };

  const openEditModal = () => {
    if (!selectedPlan) return;
    const reqsForPlan = (data?.requirements || []).filter((r) => r.plan_version_id === selectedPlan.id);
    const scalars: Record<string, string> = {};
    const originals: Record<string, string> = {};
    for (const sf of SCALAR_FIELDS) {
      const match = reqsForPlan.find((r) => r.field_key === sf.key);
      let fallback: unknown = undefined;
      if (sf.key === 'headcount') fallback = selectedPlan.headcount;
      if (sf.key === 'location') fallback = selectedPlan.location;
      if (sf.key === 'start_date') fallback = selectedPlan.start_date;
      if (sf.key === 'interview_date') fallback = selectedPlan.interview_date;
      if (sf.key === 'offer_date') fallback = selectedPlan.offer_date;
      if (sf.key === 'joining_date') fallback = selectedPlan.joining_date;
      const v = match?.value ?? fallback ?? '';
      scalars[sf.key] = v === null || v === undefined ? '' : String(v);
      if (match?.ai_original_value !== undefined && match?.ai_original_value !== null) {
        originals[sf.key] = displayValue(match.ai_original_value);
      }
    }
    const existingTracks = Array.isArray(selectedPlan.tracks) ? selectedPlan.tracks : [];
    const mappedTracks: DraftTrackRow[] = existingTracks.map((t) => ({
      skill: t.skill,
      payer: t.payer || 'UNKNOWN',
      cert:
        t.certification_required === true || t.certification_required === 1
          ? 'yes'
          : t.certification_required === false || t.certification_required === 0
            ? 'no'
            : 'unknown',
    }));
    setEditScalars(scalars);
    setEditAiOriginals(originals);
    setEditTracks(mappedTracks);
    setEditEvidence('');
    setEditReason('');
    setShowEditModal(true);
  };

  const handleSaveCorrections = async () => {
    if (!selectedPlan) return;
    if (!editEvidence.trim() || !editReason.trim()) {
      onNotify('Both supporting evidence and reason are required for manual requirement corrections.', 'err');
      return;
    }
    setBusy(true);
    try {
      const corrections: Record<string, unknown> = {};
      for (const sf of SCALAR_FIELDS) {
        const raw = (editScalars[sf.key] ?? '').trim();
        if (raw === '') continue;
        if (sf.type === 'number') {
          const n = parseInt(raw, 10);
          if (!Number.isNaN(n)) corrections[sf.key] = n;
        } else {
          corrections[sf.key] = raw;
        }
      }
      const tracksPayload = editTracks
        .filter((t) => t.skill.trim())
        .map((t) => ({
          skill: t.skill.trim(),
          required: true,
          payer: t.payer || 'UNKNOWN',
          certification_required: t.cert === 'yes' ? true : t.cert === 'no' ? false : null,
        }));

      const res = await relayApi.saveRequirementCorrections(projectId, selectedPlan.id, {
        corrections,
        tracks: tracksPayload,
        reviewer_name: reviewer.name,
        reviewer_role: reviewer.role,
        evidence: editEvidence.trim(),
        reason: editReason.trim(),
      });
      setShowEditModal(false);
      onNotify(
        res.message ||
          (res.created_new_version
            ? `Created new proposed plan v${res.version_number ?? ''} with your manual corrections (active plan unchanged).`
            : 'Saved manual requirement corrections and re-validated plan.'),
      );
      await load(true);
      if (res.plan_version_id) setSelectedVersionId(res.plan_version_id);
      onRefreshGlobal();
    } catch (e) {
      onNotify((e as Error).message, 'err');
    } finally {
      setBusy(false);
    }
  };

  const startClarAction = (q: ClarificationItem, action: 'EDIT' | 'ANSWER' | 'MARK_NA') => {
    setActiveClarId(q.id);
    setClarAction(action);
    setClarText(action === 'EDIT' ? q.question || q.question_text || '' : q.answer_text || '');
    setClarEvidence(q.evidence_text || '');
    setClarReason('');
  };

  const submitClarAction = async (clarId: number, action: 'EDIT' | 'ANSWER' | 'MARK_NA' | 'REOPEN') => {
    setBusy(true);
    try {
      const payload: {
        action: 'EDIT' | 'ANSWER' | 'MARK_NA' | 'REOPEN';
        question_text?: string;
        answer_value?: unknown;
        evidence?: string;
        reason?: string;
        reviewer_name: string;
        reviewer_role: string;
      } = {
        action,
        reviewer_name: reviewer.name,
        reviewer_role: reviewer.role,
      };
      if (action === 'EDIT') payload.question_text = clarText.trim();
      if (action === 'ANSWER') {
        payload.answer_value = clarText.trim();
        payload.evidence = clarEvidence.trim();
      }
      if (action === 'MARK_NA') {
        payload.reason = clarReason.trim();
      }
      const res = await relayApi.updateClarification(projectId, clarId, payload);
      setActiveClarId(null);
      setClarAction(null);
      onNotify(res.message || `Clarification updated (${action}).`);
      await load(true);
      onRefreshGlobal();
    } catch (e) {
      onNotify((e as Error).message, 'err');
    } finally {
      setBusy(false);
    }
  };

  if (loading && !data) {
    return <div className="relay-card p-6 text-sm text-[#666666]">Loading brief and plan versions...</div>;
  }

  const versions = Array.isArray(data?.versions) ? data.versions : [];
  const latestPlan = versions.length > 0 ? versions[versions.length - 1] : null;
  const selectedPlan = versions.find((v) => v.id === selectedVersionId) || latestPlan || null;
  const isOutdatedPlan = Boolean(
    selectedPlan && latestPlan && selectedPlan.id !== latestPlan.id && selectedPlan.status !== 'ACTIVE',
  );
  const isHistoricalPlan = Boolean(selectedPlan && latestPlan && selectedPlan.id !== latestPlan.id);
  const reqs = (Array.isArray(data?.requirements) ? data.requirements : []).filter(
    (r) => !selectedPlan || r.plan_version_id === selectedPlan.id,
  );
  const projectClarifications = Array.isArray(data?.clarifications) ? data.clarifications : [];
  const clarList = isHistoricalPlan ? [] : projectClarifications;
  const revisions = Array.isArray(data?.revisions) ? data.revisions : [];
  const availableBySkill = data?.available_batches_by_skill || {};
  const canApprove = Boolean(
    selectedPlan &&
      !isOutdatedPlan &&
      selectedPlan.status !== 'ACTIVE' &&
      selectedPlan.status !== 'SUPERSEDED' &&
      selectedPlan.status !== 'REJECTED',
  );

  const renderTrackAllocationRows = (tr: PlanTrackItem) => {
    const allocs = Array.isArray(tr.allocations) && tr.allocations.length > 0 ? tr.allocations : null;
    if (allocs) {
      return (
        <div className="space-y-1">
          {allocs.map((a, idx) => (
            <div key={`${tr.skill}-alloc-${idx}`} className="text-[12px]">
              <span className="font-semibold text-[#303030]">{a.vendor_name || a.vendor_code || 'Vendor'}</span>
              {a.batch_code && <span className="font-mono text-[11px] text-[#666666]"> ({a.batch_code})</span>}
              {a.allocated_seats !== undefined && (
                <span className="font-mono text-[10px] text-[#666666]"> · {a.allocated_seats} seats</span>
              )}
              {a.fee_per_trainee_paise !== undefined && allocs.length > 1 && (
                <span className="font-mono text-[10px] text-[#303030]">
                  {' '}
                  · {formatInrPaise(a.fee_per_trainee_paise)}/tr
                </span>
              )}
            </div>
          ))}
        </div>
      );
    }
    if (tr.vendor_name || tr.vendor_code || tr.batch_code) {
      return (
        <div>
          <span className="font-semibold text-[#303030]">{tr.vendor_name || tr.vendor_code}</span>
          {tr.batch_code && <span className="font-mono text-[11px] text-[#666666]"> ({tr.batch_code})</span>}
          {tr.seats_allocated ? (
            <span className="font-mono text-[10px] text-[#666666]"> · {tr.seats_allocated} seats</span>
          ) : null}
        </div>
      );
    }
    return <span className="text-[#B45309] font-medium">Unassigned</span>;
  };

  const getTrackFeePaise = (tr: PlanTrackItem): number | null => {
    if (typeof tr.fee_per_trainee_paise === 'number' && tr.fee_per_trainee_paise > 0) {
      return tr.fee_per_trainee_paise;
    }
    if (Array.isArray(tr.allocations) && tr.allocations.length > 0) {
      const first = tr.allocations[0]?.fee_per_trainee_paise;
      if (typeof first === 'number') return first;
    }
    return tr.fee_per_trainee_paise ?? null;
  };

  const getTrackCertPaise = (tr: PlanTrackItem): number | null => {
    if (typeof tr.certification_fee_paise === 'number') return tr.certification_fee_paise;
    if (typeof tr.cert_fee_paise === 'number') return tr.cert_fee_paise;
    if (Array.isArray(tr.allocations) && tr.allocations.length > 0) {
      const first = tr.allocations[0]?.certification_fee_paise;
      if (typeof first === 'number') return first;
    }
    return 0;
  };

  const hasActiveOpenClarification = Boolean(
    (latestPlan && latestPlan.status === 'NEEDS_CLARIFICATION') ||
      projectClarifications.some((c) => c.status === 'OPEN' || c.status === 'SENT'),
  );
  const blockStandaloneWithoutConfirm = hasActiveOpenClarification && !isClarReply && !forceNewBrief;
  const reqByFieldKey = new Map(reqs.map((r) => [r.field_key, r]));
  const formatMilestoneCell = (fieldKey: string, confirmedVal: string | null | undefined) => {
    if (confirmedVal) return confirmedVal;
    const row = reqByFieldKey.get(fieldKey);
    if (!row || row.value === null || row.value === undefined || row.value === '') return 'Missing';
    const rawStr = displayValue(row.value);
    return row.extraction_status === 'UNCONFIRMED' ? `${rawStr} (unconfirmed)` : rawStr;
  };

  return (
    <div className="space-y-6">
      {/* Brief / Clarification Upload Panel */}
      <section className="relay-card p-5">
        <div className="flex flex-wrap items-start justify-between gap-3 pb-3 border-b border-[#DDDDDD]">
          <div>
            <h2 className="font-display text-[15px] font-bold text-[#303030] heading-accent">
              Ingest Client Brief or Clarification Reply
            </h2>
            <p className="text-[12px] text-[#666666] mt-1">
              Supports TXT, EML, MD, DOCX, native/scanned PDF, PNG, and JPEG (local Ollama GLM-OCR when online).
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-[12px]" role="radiogroup" aria-label="Document ingestion mode">
            <button
              type="button"
              disabled={!latestPlan}
              onClick={() => {
                manualModeProjectRef.current = projectId;
                setIsClarReply(true);
                setForceNewBrief(false);
              }}
              className={`px-3 py-1.5 rounded border cursor-pointer font-medium transition-colors ${
                isClarReply
                  ? 'bg-[#303030] text-white border-[#303030]'
                  : 'bg-white text-[#303030] border-[#CCCCCC] hover:bg-[#FAFAFA]'
              } ${!latestPlan ? 'opacity-50 cursor-not-allowed' : ''}`}
            >
              Clarification reply {latestPlan ? `(v${latestPlan.version_number} → v${latestPlan.version_number + 1})` : ''}
            </button>
            <button
              type="button"
              onClick={() => {
                manualModeProjectRef.current = projectId;
                setIsClarReply(false);
              }}
              className={`px-3 py-1.5 rounded border cursor-pointer font-medium transition-colors ${
                !isClarReply
                  ? 'bg-[#303030] text-white border-[#303030]'
                  : 'bg-white text-[#303030] border-[#CCCCCC] hover:bg-[#FAFAFA]'
              }`}
            >
              New standalone brief
            </button>
          </div>
        </div>

        {hasActiveOpenClarification && isClarReply && latestPlan && (
          <div className="mt-3 bg-[#F4F8FB] border border-[#CBD5E1] rounded px-3 py-2 text-[12px] text-[#1E3A5F]">
            Routing as <strong>Clarification reply against Plan v{latestPlan.version_number}</strong> — confirmed prior fields and human edits will be preserved, and a new <strong>Plan v{latestPlan.version_number + 1}</strong> will be created.
          </div>
        )}

        {hasActiveOpenClarification && !isClarReply && latestPlan && (
          <div className="mt-3 bg-[#FFF8EB] border border-[#F59E0B] rounded px-3 py-2.5 text-[12px] text-[#92400E] space-y-2">
            <div>
              <strong>Warning:</strong> Plan v{latestPlan.version_number} has open clarification items. Submitting a <strong>New standalone brief</strong> creates a brand-new plan version without merging prior answers or requirements from Plan v{latestPlan.version_number}.
            </div>
            <label className="inline-flex items-center gap-2 font-semibold cursor-pointer select-none text-[#78350F]">
              <input
                type="checkbox"
                checked={forceNewBrief}
                onChange={(e) => setForceNewBrief(e.target.checked)}
                className="rounded border-[#F59E0B]"
              />
              Confirm submitting as a standalone brief instead of a clarification reply
            </label>
          </div>
        )}

        <div className="mt-4 grid grid-cols-1 lg:grid-cols-3 gap-4">
          <div>
            <label className={`flex flex-col items-center justify-center h-28 px-4 border border-dashed rounded text-center transition-colors ${
              blockStandaloneWithoutConfirm
                ? 'border-[#DDDDDD] bg-[#FAFAFA] opacity-60 cursor-not-allowed'
                : 'border-[#CCCCCC] cursor-pointer hover:bg-[#FAFAFA] hover:border-[#FFA500]'
            }`}>
              <Upload className="w-5 h-5 text-[#A34E00] mb-1.5" />
              <span className="text-[12px] font-semibold text-[#303030]">
                {busy ? 'Processing...' : 'Choose brief file'}
              </span>
              <span className="text-[11px] text-[#666666] mt-0.5">.txt, .eml, .pdf, .docx, .png, .jpg</span>
              <input
                type="file"
                disabled={busy || blockStandaloneWithoutConfirm}
                accept=".txt,.eml,.md,.pdf,.docx,.png,.jpg,.jpeg"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void handleFileUpload(f);
                  e.target.value = '';
                }}
              />
            </label>
          </div>

          <div className="lg:col-span-2 space-y-2">
            <textarea
              rows={3}
              value={pasteText}
              onChange={(e) => setPasteText(e.target.value)}
              placeholder={
                isClarReply
                  ? 'Paste the client clarification email reply to merge into a new plan version...'
                  : 'Or paste a new client brief directly...'
              }
              className="relay-input w-full text-[13px]"
            />
            <div className="flex flex-wrap items-center justify-between gap-2">
              <input
                type="text"
                value={pasteName}
                onChange={(e) => setPasteName(e.target.value)}
                className="relay-input h-8 text-[12px] font-mono w-60"
                aria-label="Brief filename"
              />
              <button
                type="button"
                disabled={busy || !pasteText.trim() || blockStandaloneWithoutConfirm}
                onClick={() => void handlePasteSubmit()}
                className="btn-brand px-4 py-1.5 text-[12px] rounded cursor-pointer whitespace-nowrap shrink-0"
              >
                {busy ? 'Planning...' : isClarReply ? 'Apply Clarification & Re-plan' : 'Extract & Build Plan'}
              </button>
            </div>
          </div>
        </div>
        {activeJob && (
          <div className="mt-4">
            <JobProgressBar
              job={activeJob}
              deduplicated={jobDeduped}
              onDismiss={() => setActiveJob(null)}
              onRetry={lastRetryAction || undefined}
            />
          </div>
        )}
      </section>

      {/* Plan Version selector, Actions & Approval bar */}
      {selectedPlan && (
        <section className="relay-card p-5 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#DDDDDD]">
            <div className="flex flex-wrap items-center gap-3">
              <span className="font-display text-[15px] font-bold text-[#303030]">Plan Version</span>
              <div className="flex items-center gap-1">
                {versions.map((v) => (
                  <button
                    key={v.id}
                    type="button"
                    onClick={() => setSelectedVersionId(v.id)}
                    className={`px-2.5 py-1 text-[12px] font-mono rounded cursor-pointer whitespace-nowrap ${
                      v.id === selectedPlan.id
                        ? 'bg-[#303030] text-white font-semibold'
                        : 'text-[#666666] hover:bg-[#EEEEEE]'
                    }`}
                  >
                    v{v.version_number}
                  </button>
                ))}
              </div>
              <span className="text-[#DDDDDD]">|</span>
              <span className={`text-[12px] font-semibold ${stageToneClass(selectedPlan.status)}`}>
                {formatStageLabel(selectedPlan.status)}
              </span>
              <span className="text-[#DDDDDD]">|</span>
              {(() => {
                const provFeas = selectedPlan.readiness?.provisional_feasibility;
                const displayFeas =
                  selectedPlan.status === 'NEEDS_CLARIFICATION' && provFeas === 'PROVISIONALLY_FEASIBLE'
                    ? 'PROVISIONALLY FEASIBLE (PENDING CLARIFICATION)'
                    : selectedPlan.status === 'NEEDS_CLARIFICATION' && selectedPlan.feasibility_status === 'FEASIBLE'
                      ? 'INSUFFICIENT INFORMATION'
                      : selectedPlan.feasibility_status;
                const feasTone =
                  displayFeas.includes('PROVISIONALLY') || displayFeas.includes('INSUFFICIENT')
                    ? 'text-[#B45309]'
                    : stageToneClass(selectedPlan.feasibility_status);
                return (
                  <span className={`text-[12px] font-mono font-semibold ${feasTone}`}>
                    {displayFeas}
                  </span>
                );
              })()}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={busy}
                onClick={openEditModal}
                className="btn-brand inline-flex items-center gap-1.5 px-3 py-1.5 text-[12px] rounded cursor-pointer whitespace-nowrap"
              >
                <Edit3 className="w-3.5 h-3.5" />
                Edit Requirements
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleReextractPlan(selectedPlan.id)}
                className="btn-secondary inline-flex items-center gap-1.5 px-3 py-1.5 text-[12px] rounded cursor-pointer whitespace-nowrap"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Re-extract Without Cache
              </button>
              <span className="font-mono text-[11px] text-[#666666] tabular-nums hidden xl:inline ml-1">
                SHA {selectedPlan.content_hash?.slice(0, 10) || '—'}
              </span>
            </div>
          </div>

          {isOutdatedPlan && latestPlan && (
            <div className="bg-[#FFF8EB] border border-[#F59E0B] rounded px-3 py-2 text-[12px] text-[#92400E] flex flex-wrap items-center justify-between gap-3">
              <span>
                Viewing outdated <strong>Plan v{selectedPlan.version_number}</strong>. Newer{' '}
                <strong>Plan v{latestPlan.version_number}</strong> ({formatStageLabel(latestPlan.status)}) is available.
              </span>
              <button
                type="button"
                onClick={() => setSelectedVersionId(latestPlan.id)}
                className="btn-brand px-3 py-1 text-[12px] rounded cursor-pointer whitespace-nowrap"
              >
                Switch to Latest Plan v{latestPlan.version_number}
              </button>
            </div>
          )}

          {selectedPlan.readiness && selectedPlan.readiness.overall_readiness && selectedPlan.readiness.overall_readiness !== 'READY_FOR_APPROVAL' && (
            <div className="bg-[#FFF8EB] border border-[#F59E0B] rounded px-3 py-2 text-[12px] text-[#92400E] space-y-1">
              <div className="font-semibold">
                Readiness: {formatStageLabel(selectedPlan.readiness.overall_readiness)}
                {selectedPlan.readiness.provisional_feasibility ? ` · Vendor check: ${formatStageLabel(selectedPlan.readiness.provisional_feasibility)}` : ''}
              </div>
              {selectedPlan.readiness.blocking_reasons && selectedPlan.readiness.blocking_reasons.length > 0 && (
                <div className="text-[11px] text-[#78350F]">
                  Blockers: {selectedPlan.readiness.blocking_reasons.join(' · ')}
                </div>
              )}
            </div>
          )}

          <div className="grid grid-cols-2 sm:grid-cols-5 gap-4 text-[13px]">
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">Headcount</div>
              <div className="font-mono font-semibold tabular-nums text-[#303030] mt-0.5">
                {selectedPlan.headcount !== null && selectedPlan.headcount !== undefined
                  ? (selectedPlan.headcount_qualification === 'APPROXIMATE' || selectedPlan.headcount_status === 'UNCONFIRMED')
                    ? `Approximately ${selectedPlan.headcount} — confirmation required`
                    : selectedPlan.headcount_qualification === 'RANGE'
                      ? `Range (~${selectedPlan.headcount}) — confirmation required`
                      : selectedPlan.headcount
                  : 'Missing'}
              </div>
            </div>
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">Start</div>
              <div className="font-mono tabular-nums text-[#303030] mt-0.5">
                {formatMilestoneCell('start_date', selectedPlan.start_date)}
              </div>
            </div>
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">Interview</div>
              <div className="font-mono tabular-nums text-[#303030] mt-0.5">
                {formatMilestoneCell('interview_date', selectedPlan.interview_date)}
              </div>
            </div>
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">Offers</div>
              <div className="font-mono tabular-nums text-[#303030] mt-0.5">
                {formatMilestoneCell('offer_date', selectedPlan.offer_date)}
              </div>
            </div>
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">Joining</div>
              <div className="font-mono tabular-nums text-[#303030] mt-0.5">
                {formatMilestoneCell('joining_date', selectedPlan.joining_date)}
              </div>
            </div>
          </div>

          {/* Vendor Allocations table with Alternative Batch Switcher */}
          {selectedPlan.tracks && selectedPlan.tracks.length > 0 && (
            <div className="space-y-2">
              <div className="text-[11px] font-bold uppercase tracking-wider text-[#303030]">
                Training Tracks &amp; Vendor Batch Allocations
              </div>
              <div className="overflow-x-auto border border-[#DDDDDD] rounded">
                <table className="w-full text-[12px] text-left">
                  <thead className="bg-[#F5F5F5] text-[#666666] border-b border-[#DDDDDD]">
                    <tr>
                      <th className="px-3 py-2 font-semibold">Skill</th>
                      <th className="px-3 py-2 font-semibold">Payer</th>
                      <th className="px-3 py-2 font-semibold">Vendor · Batch</th>
                      <th className="px-3 py-2 font-semibold">Schedule</th>
                      <th className="px-3 py-2 font-semibold text-right">Training Fee</th>
                      <th className="px-3 py-2 font-semibold text-right">Cert Fee</th>
                      {selectedPlan.status !== 'ACTIVE' && (
                        <th className="px-3 py-2 font-semibold">Alternative Batch</th>
                      )}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#EEEEEE]">
                    {selectedPlan.tracks.map((tr, i) => {
                      const feePaise = getTrackFeePaise(tr);
                      const certPaise = getTrackCertPaise(tr);
                      const altBatches = availableBySkill[tr.skill] || [];
                      const currentBatchId = tr.allocations?.[0]?.vendor_batch_id ?? '';
                      const firstAlloc = tr.allocations?.[0];
                      const schedStart = tr.start_date || firstAlloc?.start_date;
                      const schedEnd = tr.end_date || firstAlloc?.end_date;
                      const schedText = tr.sessions_schedule || firstAlloc?.sessions_schedule;
                      const certUncertain =
                        tr.certification_required === null ||
                        tr.certification_status === 'UNCONFIRMED' ||
                        tr.certification_status === 'UNKNOWN';
                      return (
                        <tr key={`${tr.skill}-${i}`}>
                          <td className="px-3 py-2.5 font-semibold text-[#303030]">
                            <div>{tr.skill}</div>
                            {tr.requirement_scope === 'PROPOSED' && (
                              <div className="text-[10px] font-normal text-[#B45309]">
                                Proposed — confirm mandatory
                              </div>
                            )}
                          </td>
                          <td className={`px-3 py-2.5 font-mono font-semibold ${stageToneClass(tr.payer)}`}>
                            {tr.payer}
                          </td>
                          <td className="px-3 py-2.5">{renderTrackAllocationRows(tr)}</td>
                          <td className="px-3 py-2.5 font-mono text-[11px] text-[#666666]">
                            {schedStart ? `${schedStart} → ${schedEnd || ''}` : '—'}
                            {schedText ? ` · ${schedText}` : ''}
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono tabular-nums text-[#303030]">
                            <div>{feePaise !== null ? formatInrPaise(feePaise) : '—'}</div>
                            {typeof tr.total_training_fee_paise === 'number' && tr.total_training_fee_paise > 0 && (
                              <div className="text-[10px] text-[#666666]">
                                Total {formatInrPaise(tr.total_training_fee_paise)}
                              </div>
                            )}
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono tabular-nums text-[#666666]">
                            {certUncertain ? (
                              <span className="text-[#B45309] font-sans text-[11px] font-medium">
                                Certification pending clarification
                                {tr.certification_scope === 'UNCONFIRMED_SUBSET' ? ' (subset)' : ''}
                              </span>
                            ) : tr.certification_required ? (
                              formatInrPaise(certPaise)
                            ) : (
                              'Not req.'
                            )}
                          </td>
                          {selectedPlan.status !== 'ACTIVE' && (
                            <td className="px-3 py-2.5">
                              {altBatches.length > 0 ? (
                                <select
                                  aria-label={`Select alternative batch for ${tr.skill}`}
                                  value={String(currentBatchId)}
                                  disabled={busy}
                                  onChange={(e) => {
                                    const id = Number(e.target.value);
                                    if (id) void handleSelectAltBatch(selectedPlan.id, tr.skill, id);
                                  }}
                                  className="relay-input h-7 text-[11px] py-0 max-w-[260px] cursor-pointer"
                                >
                                  <option value="">Switch batch…</option>
                                  {altBatches.map((ab) => {
                                    const st = ab.eligibility_status || 'ELIGIBLE';
                                    const isBlocked = ab.eligible_for_single_switch === false || st === 'INELIGIBLE';
                                    const firstReason = ab.eligibility_reasons?.[0];
                                    return (
                                      <option
                                        key={ab.vendor_batch_id}
                                        value={ab.vendor_batch_id}
                                        disabled={isBlocked}
                                      >
                                        [{st}] {ab.vendor_name} · {ab.batch_code} ({ab.mode}/{ab.city}, {ab.start_date}→{ab.end_date}, {formatInrPaise(ab.fee_per_trainee_paise)}, {ab.seats_remaining ?? ab.seats_left} seats)
                                        {firstReason ? ` — ${firstReason}` : ''}
                                      </option>
                                    );
                                  })}
                                </select>
                              ) : (
                                <span className="text-[11px] text-[#666666]">No alternatives</span>
                              )}
                            </td>
                          )}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Rejected vendor options */}
          {selectedPlan.rejected_options && selectedPlan.rejected_options.length > 0 && (
            <div className="text-[12px]">
              <div className="text-[11px] font-bold uppercase tracking-wider text-[#666666] mb-1.5">
                Rejected Vendor / Batch Options (Deterministic Optimizer)
              </div>
              <div className="divide-y divide-[#EEEEEE] border border-[#DDDDDD] rounded">
                {selectedPlan.rejected_options.map((rej, idx) => (
                  <div key={idx} className="px-3 py-2 flex flex-wrap items-baseline justify-between gap-2">
                    <span className="font-mono text-[#303030]">
                      {rej.skill} · {rej.vendor_code} {rej.batch_code ? `(${rej.batch_code})` : ''}
                    </span>
                    <span className="text-[#C62828]">{(rej.rejection_reasons || rej.reasons || []).join('; ')}</span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Deterministic rule checks */}
          {selectedPlan.rule_evaluations && selectedPlan.rule_evaluations.length > 0 && (
            <div>
              <div className="text-[11px] font-bold uppercase tracking-wider text-[#666666] mb-1.5">
                Business Rule Checks (Code-Enforced)
              </div>
              <div className="overflow-x-auto border border-[#DDDDDD] rounded">
                <table className="w-full text-[12px] text-left">
                  <thead className="bg-[#F5F5F5] text-[#666666] border-b border-[#DDDDDD]">
                    <tr>
                      <th className="px-3 py-2 font-semibold w-24">Rule</th>
                      <th className="px-3 py-2 font-semibold w-28">Outcome</th>
                      <th className="px-3 py-2 font-semibold">Explanation</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#EEEEEE]">
                    {selectedPlan.rule_evaluations.map((re, idx) => (
                      <tr key={idx}>
                        <td className="px-3 py-2 font-mono font-semibold text-[#303030]">{re.rule_id}</td>
                        <td className={`px-3 py-2 font-mono font-semibold ${stageToneClass(re.outcome)}`}>
                          {re.outcome}
                        </td>
                        <td className="px-3 py-2 text-[#303030]">{re.explanation || re.message}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Human approval action */}
          {canApprove && (() => {
            const hasPlanAuthority = reviewer.role === 'ACCOUNT_LEAD' || reviewer.role === 'ADMIN';
            const needsPr05Auth = (selectedPlan.rule_evaluations || []).some(
              (r) => r.rule_id === 'PR-05' && r.outcome !== 'PASSED',
            );
            return (
              <div className="pt-4 border-t border-[#DDDDDD] space-y-3">
                {!hasPlanAuthority && (
                  <div className="text-[12px] text-[#92400E] bg-[#FFF8EB] border border-[#F59E0B] rounded px-3 py-2">
                    Plan activation requires <strong>Account Lead</strong> or <strong>Admin</strong> role. Switch reviewer identity in the sidebar.
                  </div>
                )}
                <div className="flex flex-wrap items-center gap-5 text-[12px] text-[#303030]">
                  <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
                    <input
                      type="checkbox"
                      checked={confirmEnrolmentOnActivation}
                      onChange={(e) => setConfirmEnrolmentOnActivation(e.target.checked)}
                      className="rounded border-[#DDDDDD]"
                    />
                    Confirm trainee enrolment &amp; incur fees immediately (default unchecked: reserve seats as COMMITTED)
                  </label>
                  {needsPr05Auth && (
                    <label className="inline-flex items-center gap-1.5 cursor-pointer select-none text-[#B45309] font-semibold">
                      <input
                        type="checkbox"
                        checked={authorizeAbcThreshold}
                        onChange={(e) => setAuthorizeAbcThreshold(e.target.checked)}
                        className="rounded border-[#F59E0B]"
                      />
                      Authorize ABC spend above ₹60,000 threshold (PR-05)
                    </label>
                  )}
                </div>
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <input
                    type="text"
                    value={comment}
                    onChange={(e) => setComment(e.target.value)}
                    placeholder={`Approval note as ${reviewer.name} (${reviewer.role})...`}
                    className="relay-input flex-1 min-w-[220px] h-9 text-[13px]"
                  />
                  <button
                    type="button"
                    disabled={busy || !hasPlanAuthority || (needsPr05Auth && !authorizeAbcThreshold)}
                    onClick={() => void handleApprove(selectedPlan.id, selectedPlan.content_hash)}
                    className="btn-dark inline-flex items-center gap-2 px-4 py-2 text-[13px] rounded cursor-pointer whitespace-nowrap shrink-0"
                  >
                    <CheckCircle2 className="w-4 h-4 text-[#FFA500]" />
                    Approve &amp; Activate v{selectedPlan.version_number}
                  </button>
                </div>
              </div>
            );
          })()}
        </section>
      )}

      {/* Human-Readable Clarification Questions with Inline Actions */}
      {isHistoricalPlan && projectClarifications.length > 0 && latestPlan ? (
        <section className="relay-card p-5 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="font-display text-[15px] font-bold text-[#303030] heading-accent">
              Clarification Questions (Current Project-Level)
            </h2>
            <button
              type="button"
              onClick={() => setSelectedVersionId(latestPlan.id)}
              className="btn-secondary px-3 py-1 text-[12px] rounded cursor-pointer whitespace-nowrap"
            >
              View in Latest Plan v{latestPlan.version_number}
            </button>
          </div>
          <p className="text-[12px] text-[#666666]">
            Clarification questions and answers ({projectClarifications.length}) are stored as current project-level
            records rather than historical plan snapshots. They are hidden while viewing historical Plan v
            {selectedPlan?.version_number} so newer answers are not mistaken for historical plan state.
          </p>
        </section>
      ) : clarList.length > 0 ? (
        <section className="relay-card p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="font-display text-[15px] font-bold text-[#303030] heading-accent">
              Clarification Questions ({clarList.length})
            </h2>
            <span className="text-[11px] text-[#666666]">Current project-level clarification state</span>
          </div>
          <div className="divide-y divide-[#EEEEEE] text-[13px]">
            {clarList.map((q) => {
              const prose = q.question || q.question_text || `Please confirm ${q.field_key.replace(/_/g, ' ')}.`;
              const isOpen = q.status === 'OPEN';
              const isEditingThis = activeClarId === q.id && clarAction !== null;
              return (
                <div key={q.id} className="py-3 space-y-2">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="min-w-0 flex-1">
                      <div className="text-[#303030] font-medium">{prose}</div>
                      {q.reason && <div className="text-[12px] text-[#666666] mt-0.5">{q.reason}</div>}
                      <div className="text-[11px] font-mono text-[#666666] mt-1">
                        Field: {q.field_key}
                        {q.track_skill ? ` · Track: ${q.track_skill}` : ''} · Priority: {q.severity || q.priority || 'MEDIUM'}
                      </div>
                      {q.answer_text && (
                        <div className="text-[12px] text-[#16843A] mt-1">
                          Answer: <span className="font-medium">{q.answer_text}</span>
                          {q.evidence_text ? ` (Evidence: ${q.evidence_text})` : ''}
                          {q.answered_by ? ` — ${q.answered_by}` : ''}
                        </div>
                      )}
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                      <span className={`font-mono text-[11px] font-semibold mr-2 ${stageToneClass(q.status)}`}>
                        R{q.round_number} · {q.status}
                      </span>
                      {isOpen ? (
                        <>
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() => startClarAction(q, 'ANSWER')}
                            className="btn-brand px-2.5 py-1 text-[11px] rounded cursor-pointer"
                          >
                            Answer
                          </button>
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() => startClarAction(q, 'EDIT')}
                            className="btn-secondary px-2 py-1 text-[11px] rounded cursor-pointer"
                          >
                            Edit
                          </button>
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() => startClarAction(q, 'MARK_NA')}
                            className="btn-secondary px-2 py-1 text-[11px] rounded cursor-pointer"
                          >
                            Mark N/A
                          </button>
                        </>
                      ) : (
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => void submitClarAction(q.id, 'REOPEN')}
                          className="btn-secondary px-2.5 py-1 text-[11px] rounded cursor-pointer"
                        >
                          Reopen
                        </button>
                      )}
                    </div>
                  </div>

                  {isEditingThis && (
                    <div className="p-3 bg-[#FAFAFA] border border-[#DDDDDD] rounded space-y-2 text-[12px]">
                      {clarAction === 'EDIT' && (
                        <input
                          type="text"
                          value={clarText}
                          onChange={(e) => setClarText(e.target.value)}
                          placeholder="Updated question text..."
                          className="relay-input w-full h-8 text-[12px]"
                        />
                      )}
                      {clarAction === 'ANSWER' && (
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                          <input
                            type="text"
                            value={clarText}
                            onChange={(e) => setClarText(e.target.value)}
                            placeholder="Confirmed answer value (updates plan)..."
                            className="relay-input h-8 text-[12px]"
                          />
                          <input
                            type="text"
                            value={clarEvidence}
                            onChange={(e) => setClarEvidence(e.target.value)}
                            placeholder="Evidence / email reference (required)..."
                            className="relay-input h-8 text-[12px]"
                          />
                        </div>
                      )}
                      {clarAction === 'MARK_NA' && (
                        <input
                          type="text"
                          value={clarReason}
                          onChange={(e) => setClarReason(e.target.value)}
                          placeholder="Justification for marking N/A (blocked on mandatory fields)..."
                          className="relay-input w-full h-8 text-[12px]"
                        />
                      )}
                      <div className="flex justify-end gap-2">
                        <button
                          type="button"
                          onClick={() => {
                            setActiveClarId(null);
                            setClarAction(null);
                          }}
                          className="btn-secondary px-2.5 py-1 text-[11px] rounded cursor-pointer"
                        >
                          Cancel
                        </button>
                        <button
                          type="button"
                          disabled={
                            busy ||
                            (clarAction === 'EDIT' && !clarText.trim()) ||
                            (clarAction === 'ANSWER' && (!clarText.trim() || !clarEvidence.trim())) ||
                            (clarAction === 'MARK_NA' && !clarReason.trim())
                          }
                          onClick={() => clarAction && void submitClarAction(q.id, clarAction)}
                          className="btn-dark px-3 py-1 text-[11px] rounded cursor-pointer"
                        >
                          Save
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>
      ) : null}

      {/* Structured requirements table */}
      <section className="relay-card overflow-hidden">
        <div className="px-5 py-3.5 border-b border-[#DDDDDD] flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-display text-[15px] font-bold text-[#303030] heading-accent">
            Extracted Structured Requirements ({reqs.length})
          </h2>
          {selectedPlan && (
            <button
              type="button"
              onClick={openEditModal}
              className="btn-secondary inline-flex items-center gap-1 px-2.5 py-1 text-[11px] rounded cursor-pointer"
            >
              <Edit3 className="w-3 h-3" /> Correct Fields
            </button>
          )}
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-[12px] text-left">
            <thead className="bg-[#F5F5F5] text-[10px] uppercase tracking-wider text-[#666666] border-b border-[#DDDDDD]">
              <tr>
                <th className="px-5 py-2.5 font-semibold">Field</th>
                <th className="px-4 py-2.5 font-semibold">Current Value</th>
                <th className="px-4 py-2.5 font-semibold">Status</th>
                <th className="px-4 py-2.5 font-semibold text-right">Conf.</th>
                <th className="px-5 py-2.5 font-semibold">Supporting Quote / Audit</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#EEEEEE]">
              {reqs.map((r) => {
                const curStr = displayValue(r.value);
                const aiStr =
                  r.ai_original_value !== undefined && r.ai_original_value !== null
                    ? displayValue(r.ai_original_value)
                    : null;
                const wasEdited = aiStr !== null && aiStr !== curStr;
                return (
                  <tr key={r.id}>
                    <td className="px-5 py-2.5 font-mono text-[#303030] font-medium">{r.field_key}</td>
                    <td className="px-4 py-2.5 text-[#303030] max-w-[230px] break-words">
                      <div className="font-medium">{curStr}</div>
                      {r.temporal_metadata && (r.temporal_metadata.interval_start || r.temporal_metadata.precision) && (
                        <div className="text-[10px] font-mono text-[#666666] mt-0.5">
                          {r.temporal_metadata.interval_start && r.temporal_metadata.interval_end
                            ? `${r.temporal_metadata.interval_start} → ${r.temporal_metadata.interval_end} (${r.temporal_metadata.precision || 'window'})`
                            : `Precision: ${r.temporal_metadata.precision || 'unspecified'}`}
                        </div>
                      )}
                      {wasEdited && (
                        <div className="text-[10px] font-mono text-[#666666] mt-0.5">
                          AI original: {aiStr}
                        </div>
                      )}
                    </td>
                    <td className={`px-4 py-2.5 font-mono font-semibold ${stageToneClass(r.extraction_status)}`}>
                      <div>{r.extraction_status}</div>
                      {r.reconciliation_action && (
                        <div className="text-[10px] font-mono font-normal text-[#666666]">
                          {r.reconciliation_action}
                        </div>
                      )}
                      {r.last_edited_by && (
                        <div className="text-[10px] font-sans font-normal text-[#666666]">
                          by {r.last_edited_by}
                        </div>
                      )}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-[#666666]">
                      {r.confidence_estimate !== null ? `${Math.round(r.confidence_estimate * 100)}%` : '—'}
                    </td>
                    <td className="px-5 py-2.5 font-mono text-[11px] text-[#666666] max-w-md">
                      {r.supporting_quote ? `“${r.supporting_quote}”` : '—'}
                      {r.edit_reason && (
                        <div className="font-sans text-[10px] text-[#A34E00] mt-0.5">
                          Edit reason: {r.edit_reason}
                        </div>
                      )}
                    </td>
                  </tr>
                );
              })}
              {reqs.length === 0 && (
                <tr>
                  <td colSpan={5} className="px-5 py-6 text-[#666666] text-center">
                    No requirements extracted yet.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Expandable Requirement Revision History */}
      {revisions.length > 0 && (
        <section className="relay-card p-5">
          <button
            type="button"
            onClick={() => setShowRevisions((s) => !s)}
            className="w-full flex items-center justify-between text-left cursor-pointer"
          >
            <span className="inline-flex items-center gap-2 font-display text-[14px] font-bold text-[#303030]">
              <History className="w-4 h-4 text-[#A34E00]" />
              Requirement Revision History ({revisions.length})
            </span>
            {showRevisions ? (
              <ChevronDown className="w-4 h-4 text-[#666666]" />
            ) : (
              <ChevronRight className="w-4 h-4 text-[#666666]" />
            )}
          </button>
          {showRevisions && (
            <div className="mt-3 overflow-x-auto border border-[#DDDDDD] rounded">
              <table className="w-full text-[11px] text-left">
                <thead className="bg-[#F5F5F5] text-[#666666] border-b border-[#DDDDDD]">
                  <tr>
                    <th className="px-3 py-2 font-semibold">Timestamp</th>
                    <th className="px-3 py-2 font-semibold">Field</th>
                    <th className="px-3 py-2 font-semibold">Prior → New</th>
                    <th className="px-3 py-2 font-semibold">Source · Reviewer</th>
                    <th className="px-3 py-2 font-semibold">Evidence / Reason</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#EEEEEE]">
                  {revisions.map((rev) => (
                    <tr key={rev.id}>
                      <td className="px-3 py-2 font-mono tabular-nums text-[#666666] whitespace-nowrap">
                        {(rev.created_at || '').slice(0, 16).replace('T', ' ')}
                      </td>
                      <td className="px-3 py-2 font-mono font-semibold text-[#303030]">{rev.field_key}</td>
                      <td className="px-3 py-2 font-mono">
                        <span className="text-[#666666]">
                          {displayValue(rev.previous_value ?? rev.prior_value)}
                        </span>
                        <span className="mx-1 text-[#A34E00]">→</span>
                        <span className="text-[#303030] font-semibold">{displayValue(rev.new_value)}</span>
                      </td>
                      <td className="px-3 py-2 text-[#666666]">
                        <span className="font-mono text-[#303030]">{rev.source_type}</span>
                        {(rev.reviewer_name || rev.changed_by) && (
                          <div>
                            {rev.reviewer_name || rev.changed_by} ({rev.reviewer_role || rev.changed_role || '—'})
                          </div>
                        )}
                      </td>
                      <td className="px-3 py-2 text-[#666666] max-w-xs">
                        {rev.supporting_evidence || rev.evidence_quote || '—'}
                        {rev.reason && <div className="text-[#303030]">{rev.reason}</div>}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* Extracted PDF/OCR pages if any */}
      {data?.extracted_pages && data.extracted_pages.length > 0 && (
        <section className="relay-card p-5">
          <h2 className="font-display text-[15px] font-bold text-[#303030] heading-accent pb-2">
            Extracted Document Pages &amp; OCR Quality ({data.extracted_pages.length})
          </h2>
          <div className="divide-y divide-[#EEEEEE] mt-3">
            {data.extracted_pages.map((pg) => (
              <div key={pg.id} className="py-3 space-y-1.5">
                <div className="flex flex-wrap items-center justify-between gap-2 text-[12px]">
                  <span className="font-mono text-[#303030]">
                    Doc #{pg.document_id} · Page {pg.page_number} · {pg.extraction_method}
                    {pg.model_id ? ` (${pg.model_id})` : ''}
                  </span>
                  <span className={`font-mono font-semibold ${stageToneClass(pg.review_status)}`}>
                    {pg.review_status}
                  </span>
                </div>
                {Array.isArray(pg.warnings) && pg.warnings.length > 0 && (
                  <div className="text-[11px] text-[#B45309]">{pg.warnings.join(' · ')}</div>
                )}
                <pre className="text-[11px] font-mono text-[#303030] bg-[#F5F5F5] p-3 rounded border border-[#DDDDDD] whitespace-pre-wrap max-h-40 overflow-y-auto">
                  {pg.extracted_text || '(No text extracted)'}
                </pre>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Manual Requirement Correction Modal */}
      {showEditModal && selectedPlan && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-[#1A1A1A]/45 p-4"
          role="dialog"
          aria-modal="true"
          aria-label="Edit Requirements"
        >
          <div className="relay-card w-full max-w-3xl max-h-[90vh] flex flex-col overflow-hidden shadow-2xl">
            <div className="px-6 py-4 border-b border-[#DDDDDD] flex items-center justify-between gap-3">
              <div>
                <h2 className="font-display text-[16px] font-bold text-[#303030] heading-accent">
                  Manual Requirement Corrections — Plan v{selectedPlan.version_number}
                </h2>
                <p className="text-[11px] text-[#666666] mt-1">
                  {selectedPlan.status === 'ACTIVE'
                    ? 'Because this plan is ACTIVE, saving creates a new proposed plan version (vN+1) without mutating the live plan.'
                    : 'Every change is logged to the requirement revision audit trail while preserving AI original values.'}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setShowEditModal(false)}
                aria-label="Close correction modal"
                className="text-[#666666] hover:text-[#303030] cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-6 space-y-5 text-[12px]">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                {SCALAR_FIELDS.map((sf) => (
                  <div key={sf.key}>
                    <label className="block text-[10px] font-semibold uppercase tracking-wider text-[#666666] mb-1">
                      {sf.label}
                    </label>
                    <input
                      type={sf.type || 'text'}
                      value={editScalars[sf.key] ?? ''}
                      onChange={(e) => setEditScalars((prev) => ({ ...prev, [sf.key]: e.target.value }))}
                      className="relay-input w-full h-8 text-[12px]"
                    />
                    {editAiOriginals[sf.key] && editAiOriginals[sf.key] !== (editScalars[sf.key] || '—') && (
                      <div className="text-[10px] font-mono text-[#666666] mt-0.5">
                        AI original: {editAiOriginals[sf.key]}
                      </div>
                    )}
                  </div>
                ))}
              </div>

              <div className="space-y-2 pt-3 border-t border-[#DDDDDD]">
                <div className="flex items-center justify-between">
                  <h3 className="text-[11px] font-bold uppercase tracking-wider text-[#303030]">
                    Training Tracks
                  </h3>
                  <button
                    type="button"
                    onClick={() =>
                      setEditTracks((prev) => [...prev, { skill: '', payer: 'UNKNOWN', cert: 'unknown' }])
                    }
                    className="btn-secondary inline-flex items-center gap-1 px-2.5 py-1 text-[11px] rounded cursor-pointer"
                  >
                    <Plus className="w-3 h-3" /> Add Track
                  </button>
                </div>
                <div className="space-y-2">
                  {editTracks.map((tr, idx) => (
                    <div key={`et-${idx}`} className="grid grid-cols-12 gap-2 items-center">
                      <input
                        type="text"
                        value={tr.skill}
                        onChange={(e) =>
                          setEditTracks((prev) =>
                            prev.map((row, i) => (i === idx ? { ...row, skill: e.target.value } : row)),
                          )
                        }
                        placeholder="Skill (e.g. Computer, Business, Logic)"
                        className="relay-input col-span-5 h-8 text-[12px]"
                      />
                      <select
                        value={tr.payer}
                        onChange={(e) =>
                          setEditTracks((prev) =>
                            prev.map((row, i) => (i === idx ? { ...row, payer: e.target.value } : row)),
                          )
                        }
                        className="relay-input col-span-3 h-8 text-[12px] py-0"
                      >
                        <option value="CLIENT">CLIENT</option>
                        <option value="ABC">ABC</option>
                        <option value="TRAINEE">TRAINEE</option>
                        <option value="UNKNOWN">UNKNOWN</option>
                      </select>
                      <select
                        value={tr.cert}
                        onChange={(e) =>
                          setEditTracks((prev) =>
                            prev.map((row, i) =>
                              i === idx ? { ...row, cert: e.target.value as 'yes' | 'no' | 'unknown' } : row,
                            ),
                          )
                        }
                        className="relay-input col-span-3 h-8 text-[12px] py-0"
                      >
                        <option value="yes">Cert: Yes</option>
                        <option value="no">Cert: No</option>
                        <option value="unknown">Cert: Unknown</option>
                      </select>
                      <button
                        type="button"
                        onClick={() => setEditTracks((prev) => prev.filter((_, i) => i !== idx))}
                        aria-label="Remove track"
                        className="col-span-1 p-1.5 text-[#C62828] hover:bg-[#FEF2F2] rounded cursor-pointer flex justify-center"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ))}
                  {editTracks.length === 0 && (
                    <div className="text-[#666666] text-[12px]">No tracks added yet.</div>
                  )}
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-3 border-t border-[#DDDDDD]">
                <div>
                  <label className="block text-[10px] font-semibold uppercase tracking-wider text-[#303030] mb-1">
                    Supporting Evidence (required)
                  </label>
                  <input
                    type="text"
                    value={editEvidence}
                    onChange={(e) => setEditEvidence(e.target.value)}
                    placeholder="e.g. Client email confirmation dated 2026-11-16"
                    className="relay-input w-full h-9 text-[12px]"
                  />
                </div>
                <div>
                  <label className="block text-[10px] font-semibold uppercase tracking-wider text-[#303030] mb-1">
                    Reason for Correction (required)
                  </label>
                  <input
                    type="text"
                    value={editReason}
                    onChange={(e) => setEditReason(e.target.value)}
                    placeholder="e.g. Fixed misread headcount from brief"
                    className="relay-input w-full h-9 text-[12px]"
                  />
                </div>
              </div>
            </div>

            <div className="px-6 py-3.5 border-t border-[#DDDDDD] bg-[#FAFAFA] flex items-center justify-between gap-3">
              <span className="text-[11px] font-mono text-[#666666]">
                Reviewer: {reviewer.name} ({reviewer.role})
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setShowEditModal(false)}
                  className="btn-secondary px-3.5 py-1.5 text-[12px] rounded cursor-pointer"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  disabled={busy || !editEvidence.trim() || !editReason.trim()}
                  onClick={() => void handleSaveCorrections()}
                  className="btn-brand px-4 py-1.5 text-[12px] rounded cursor-pointer"
                >
                  {busy ? 'Saving...' : 'Save Corrections & Re-plan'}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
