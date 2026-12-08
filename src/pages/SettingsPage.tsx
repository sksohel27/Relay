import { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Database,
  HardDrive,
  Play,
  RefreshCw,
  RotateCcw,
  Save,
  ShieldCheck,
} from 'lucide-react';
import { relayApi } from '../services/api';
import type { DiscoveredModel, HealthResponse, ParameterMeta } from '../types/relay';

interface SettingsPageProps {
  health: HealthResponse | null;
  onRefreshGlobal: () => void;
  onNotify: (msg: string, tone?: 'ok' | 'err') => void;
}

const PRESET_CARDS: Array<{ id: string; title: string; subtitle: string; details: string }> = [
  {
    id: 'low_memory',
    title: 'Low Memory (8 GB)',
    subtitle: 'Recommended for 8 GB laptops',
    details: 'Text ctx 2048 · OCR ctx 4096 · 1 loaded model · think=false · low swap risk',
  },
  {
    id: 'balanced',
    title: 'Balanced',
    subtitle: '12–16 GB RAM workstations',
    details: 'Text ctx 4096 · OCR ctx 4096 · max_output 1024 · higher throughput',
  },
  {
    id: 'higher_accuracy',
    title: 'Higher Accuracy',
    subtitle: '16+ GB RAM / GPU systems',
    details: 'Text ctx 8192 · OCR ctx 6144 · generous retries & output tokens',
  },
];

const MODEL_KEYS = new Set([
  'text_model',
  'ocr_model',
  'fallback_model',
  'planner_model',
  'extractor_model',
  'drafter_model',
]);

export function SettingsPage({ health, onRefreshGlobal, onNotify }: SettingsPageProps) {
  const [config, setConfig] = useState<Record<string, unknown>>({});
  const [form, setForm] = useState<Record<string, unknown>>({});
  const [paramMeta, setParamMeta] = useState<Record<string, ParameterMeta>>({});
  const [envOverridden, setEnvOverridden] = useState<string[]>([]);
  const [policy, setPolicy] = useState<Record<string, unknown>>({});
  const [hardware, setHardware] = useState<Record<string, unknown>>({});
  const [activeJobsCount, setActiveJobsCount] = useState(0);

  const [models, setModels] = useState<DiscoveredModel[]>([]);
  const [ollamaStatus, setOllamaStatus] = useState<string>('unknown');
  const [ollamaError, setOllamaError] = useState<string | null>(null);
  const [recoveryHint, setRecoveryHint] = useState<string | null>(null);
  const [gpuOffload, setGpuOffload] = useState(false);
  const [loadingModels, setLoadingModels] = useState(false);
  const [testingModel, setTestingModel] = useState<string | null>(null);
  const [testResults, setTestResults] = useState<Record<string, { ok: boolean; msg: string }>>({});

  const [showAdvanced, setShowAdvanced] = useState(false);
  const [showPolicy, setShowPolicy] = useState(false);
  const [warnings, setWarnings] = useState<string[]>([]);
  const [restartKeys, setRestartKeys] = useState<string[]>([]);

  const [busy, setBusy] = useState(false);
  const [backupInfo, setBackupInfo] = useState<{ filename: string | null; size_bytes: number; created_at: string } | null>(null);
  const [auditResult, setAuditResult] = useState<{
    ok: boolean;
    sqlite_integrity: string[];
    foreign_key_errors: Array<Record<string, unknown>>;
    applied_migrations: string[];
    table_counts: Record<string, number>;
    findings_count: number;
    findings: Array<{ severity: string; check: string; detail: string }>;
    audited_at: string;
  } | null>(null);
  const [resetToken, setResetToken] = useState('');

  const loadSettings = useCallback(async () => {
    try {
      const [sRes, hwRes] = await Promise.all([
        relayApi.getSettings(),
        relayApi.getHardware(false).catch(() => null),
      ]);
      const c = sRes.data?.config || {};
      setConfig(c);
      setForm({ ...c });
      setPolicy(sRes.data?.policy || {});
      setParamMeta(sRes.data?.parameter_metadata || {});
      setEnvOverridden(Array.isArray(sRes.data?.env_overridden_keys) ? sRes.data.env_overridden_keys : []);
      setActiveJobsCount(Number(sRes.data?.active_jobs ?? 0));
      setHardware((hwRes?.data || sRes.data?.hardware || {}) as Record<string, unknown>);
    } catch (e) {
      onNotify((e as Error).message, 'err');
    }
  }, [onNotify]);

  const loadModels = useCallback(async () => {
    setLoadingModels(true);
    try {
      const res = await relayApi.discoverModels(true);
      const d = res.data;
      setOllamaStatus(d?.ollama_status || 'offline');
      setOllamaError(d?.error || null);
      setRecoveryHint(d?.recovery_hint || null);
      setGpuOffload(Boolean(d?.gpu_offload_active));
      setModels(Array.isArray(d?.models) ? d.models : []);
    } catch (e) {
      setOllamaStatus('offline');
      setOllamaError((e as Error).message);
      setModels([]);
    } finally {
      setLoadingModels(false);
    }
  }, []);

  useEffect(() => {
    void loadSettings();
    void loadModels();
  }, [loadSettings, loadModels]);

  const setField = (key: string, value: unknown) => {
    setForm((prev) => ({ ...prev, [key]: value }));
  };

  const handleSave = async (applyOnly: boolean, extraPatch?: Record<string, unknown>) => {
    setBusy(true);
    try {
      const patch: Record<string, unknown> = { apply_only: applyOnly };
      if (extraPatch) {
        Object.assign(patch, extraPatch);
      } else {
        const editableKeys = new Set([
          ...Object.keys(paramMeta),
          'text_model',
          'ocr_model',
          'fallback_model',
          'planner_model',
          'extractor_model',
          'drafter_model',
          'hardware_mode',
          'allow_deterministic_fallback',
          'think_mode',
          'text_context_length',
          'low_memory_context_length',
          'ocr_context_length',
          'ocr_max_output_tokens',
          'max_output_tokens',
          'temperature',
          'max_retries',
          'request_timeout_seconds',
          'ollama_max_loaded_models',
          'ollama_num_parallel',
          'max_concurrent_inference',
        ]);
        for (const key of editableKeys) {
          if (key in form && form[key] !== config[key]) {
            patch[key] = form[key];
          }
        }
      }
      const res = await relayApi.updateSettings(patch);
      setWarnings(Array.isArray(res.warnings) ? res.warnings : []);
      setRestartKeys(Array.isArray(res.restart_required_keys) ? res.restart_required_keys : []);
      const count = Array.isArray(res.changed_keys) ? res.changed_keys.length : 0;
      onNotify(
        applyOnly
          ? `Applied ${count} setting change(s) for this session only.`
          : `Saved and persisted ${count} setting change(s).`,
      );
      await loadSettings();
      onRefreshGlobal();
    } catch (e) {
      onNotify((e as Error).message, 'err');
    } finally {
      setBusy(false);
    }
  };

  const handleApplyPreset = async (presetId: string) => {
    await handleSave(false, { preset: presetId });
  };

  const handleResetRecommended = async () => {
    setBusy(true);
    try {
      await relayApi.resetSettings(true);
      setWarnings([]);
      setRestartKeys([]);
      onNotify('Parameters reset to recommended 8 GB defaults (selected models preserved).');
      await loadSettings();
      onRefreshGlobal();
    } catch (e) {
      onNotify((e as Error).message, 'err');
    } finally {
      setBusy(false);
    }
  };

  const handleTestModel = async (name: string, taskType: 'text' | 'ocr') => {
    setTestingModel(name);
    try {
      const res = await relayApi.testModel(name, taskType);
      const d = res.data || {};
      const ok = Boolean(d.ok ?? true);
      const dur = d.duration_ms !== undefined ? ` (${d.duration_ms} ms)` : '';
      const msg = ok ? `Passed ${taskType} probe${dur}` : String(d.error || 'Probe failed');
      setTestResults((prev) => ({ ...prev, [name]: { ok, msg } }));
      onNotify(`${name}: ${msg}`, ok ? 'ok' : 'err');
    } catch (e) {
      const msg = (e as Error).message;
      setTestResults((prev) => ({ ...prev, [name]: { ok: false, msg } }));
      onNotify(`${name}: ${msg}`, 'err');
    } finally {
      setTestingModel(null);
    }
  };

  const handleUnload = async (modelName?: string) => {
    setBusy(true);
    try {
      await relayApi.unloadModel(modelName);
      onNotify(modelName ? `Unloaded ${modelName} (keep_alive=0).` : 'Requested Ollama keep_alive=0 unload.');
      await loadModels();
      onRefreshGlobal();
    } catch (e) {
      onNotify((e as Error).message, 'err');
    } finally {
      setBusy(false);
    }
  };

  const handleBackup = async () => {
    setBusy(true);
    try {
      const res = await relayApi.createBackup('manual');
      setBackupInfo(res.data);
      onNotify(`Backup created: ${res.data.filename || 'relay backup'}.`);
    } catch (e) {
      onNotify((e as Error).message, 'err');
    } finally {
      setBusy(false);
    }
  };

  const handleAudit = async () => {
    setBusy(true);
    try {
      const res = await relayApi.auditDatabase();
      setAuditResult(res.data);
      onNotify(
        res.data.ok
          ? 'Database integrity audit passed with zero blocking errors.'
          : `Audit completed with ${res.data.findings_count} finding(s).`,
        res.data.ok ? 'ok' : 'err',
      );
    } catch (e) {
      onNotify((e as Error).message, 'err');
    } finally {
      setBusy(false);
    }
  };

  const handleResetDb = async () => {
    setBusy(true);
    try {
      const res = await relayApi.resetDatabase(resetToken.trim());
      setResetToken('');
      setAuditResult(null);
      onNotify(res.message || 'Database reset cleanly.');
      onRefreshGlobal();
    } catch (e) {
      onNotify((e as Error).message, 'err');
    } finally {
      setBusy(false);
    }
  };

  const hw = (hardware.hardware || health?.hardware || hardware) as Record<string, unknown>;
  const totalRam = Number(hw?.total_ram_gb ?? 0);
  const availRam = Number(hw?.available_ram_gb ?? 0);
  const usedRamPct =
    hw?.used_ram_pct !== undefined
      ? Number(hw.used_ram_pct)
      : totalRam > 0
        ? Math.max(0, Math.min(100, ((totalRam - availRam) / totalRam) * 100))
        : 0;

  const textCompatible = models.filter((m) => m.compatible_text);
  const ocrCompatible = models.filter((m) => m.compatible_ocr);
  const activePreset = String(config.resource_preset || config.hardware_mode || 'low_memory');

  const metaEntries = Object.entries(paramMeta).filter(([k]) => !MODEL_KEYS.has(k));
  const basicParams = metaEntries.filter(([, m]) => !m.advanced);
  const advancedParams = metaEntries.filter(([, m]) => m.advanced);

  const renderParamInput = (key: string, meta: ParameterMeta) => {
    const val = form[key];
    const isEnvLocked = envOverridden.includes(key);
    const label = meta.label || key.replace(/_/g, ' ');
    return (
      <div key={key} className="space-y-1">
        <div className="flex items-center justify-between gap-2">
          <label htmlFor={`param-${key}`} className="text-[11px] font-semibold uppercase tracking-wider text-[#303030]">
            {label}
          </label>
          <span className="text-[10px] font-mono text-[#666666]">
            {isEnvLocked && <span className="text-[#B45309] font-semibold">ENV override</span>}
            {(meta.requires_ollama_restart || meta.restart_required) && (
              <span className="ml-1.5 text-[#666666]">restart req.</span>
            )}
          </span>
        </div>
        {meta.type === 'bool' ? (
          <label className="inline-flex items-center gap-2 text-[12px] text-[#303030] cursor-pointer pt-1">
            <input
              id={`param-${key}`}
              type="checkbox"
              checked={Boolean(val)}
              onChange={(e) => setField(key, e.target.checked)}
              className="rounded border-[#DDDDDD]"
            />
            <span>{Boolean(val) ? 'Enabled' : 'Disabled'}</span>
          </label>
        ) : meta.options && meta.options.length > 0 ? (
          <select
            id={`param-${key}`}
            value={String(val ?? '')}
            onChange={(e) => setField(key, e.target.value)}
            className="relay-input w-full h-9 text-[12px] py-0 cursor-pointer"
          >
            {meta.options.map((opt) => (
              <option key={opt} value={opt}>
                {opt}
              </option>
            ))}
          </select>
        ) : meta.type === 'int' || meta.type === 'float' ? (
          <input
            id={`param-${key}`}
            type="number"
            min={meta.min}
            max={meta.max}
            step={meta.step ?? (meta.type === 'float' ? 0.1 : 1)}
            value={val === null || val === undefined ? '' : Number(val)}
            onChange={(e) => {
              const raw = e.target.value;
              if (raw === '') return;
              setField(key, meta.type === 'int' ? parseInt(raw, 10) : parseFloat(raw));
            }}
            className="relay-input w-full h-9 font-mono text-[12px] tabular-nums"
          />
        ) : (
          <input
            id={`param-${key}`}
            type="text"
            value={String(val ?? '')}
            onChange={(e) => setField(key, e.target.value)}
            className="relay-input w-full h-9 font-mono text-[12px]"
          />
        )}
        {meta.description && <p className="text-[11px] text-[#666666]">{meta.description}</p>}
        {meta.low_memory_note && (
          <p className="text-[10px] text-[#A34E00]">{meta.low_memory_note}</p>
        )}
      </div>
    );
  };

  return (
    <div className="space-y-6 max-w-6xl">
      {/* Hardware Monitor */}
      <section className="relay-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#DDDDDD]">
          <div className="flex items-center gap-2">
            <HardDrive className="w-4 h-4 text-[#A34E00]" />
            <h2 className="font-display text-[15px] font-bold text-[#303030] heading-accent">
              Hardware &amp; Local Ollama Runtime
            </h2>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                void loadSettings();
                void loadModels();
                onRefreshGlobal();
              }}
              className="btn-secondary inline-flex items-center gap-1.5 px-3 py-1.5 text-[12px] rounded cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loadingModels ? 'animate-spin' : ''}`} />
              Refresh Status
            </button>
            <button
              type="button"
              disabled={busy || ollamaStatus !== 'online'}
              onClick={() => void handleUnload()}
              className="btn-secondary px-3 py-1.5 text-[12px] rounded cursor-pointer"
            >
              Unload Active Model
            </button>
          </div>
        </div>

        <div className="grid grid-cols-2 lg:grid-cols-5 gap-4 text-[12px]">
          <div>
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">Ollama</div>
            <div
              className={`font-mono font-bold mt-1 ${
                ollamaStatus === 'online' ? 'text-[#16843A]' : 'text-[#B45309]'
              }`}
            >
              {ollamaStatus}
            </div>
            <div className="font-mono text-[10px] text-[#666666] truncate mt-0.5">
              {String(config.ollama_host || 'http://127.0.0.1:11434')}
            </div>
          </div>
          <div>
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">OS / CPU</div>
            <div className="font-mono text-[#303030] mt-1">{String(hw?.cpu_count ?? '—')} cores</div>
            <div className="text-[10px] text-[#666666] truncate mt-0.5">{String(hw?.os || 'Local host')}</div>
          </div>
          <div className="col-span-2 lg:col-span-1">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">System RAM</div>
            <div className="font-mono tabular-nums text-[#303030] mt-1">
              {totalRam > 0 ? `${totalRam.toFixed(1)} GB (${availRam.toFixed(1)} free)` : '—'}
            </div>
            {totalRam > 0 && (
              <div className="h-2 bg-[#EEEEEE] rounded-sm overflow-hidden mt-1.5">
                <div
                  className="h-full"
                  style={{
                    width: `${usedRamPct}%`,
                    backgroundColor: usedRamPct > 85 ? '#C62828' : usedRamPct > 70 ? '#D97706' : '#16843A',
                  }}
                />
              </div>
            )}
          </div>
          <div>
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">GPU / Offload</div>
            <div className="font-mono text-[#303030] mt-1">
              {hw?.gpu_detected ? String(hw.gpu_name || 'GPU detected') : 'CPU only'}
            </div>
            <div className="text-[10px] text-[#666666] mt-0.5">
              VRAM offload: {gpuOffload ? 'active' : 'off'}
            </div>
          </div>
          <div>
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[#666666]">Active Jobs</div>
            <div className="font-mono tabular-nums text-[#303030] font-semibold mt-1">{activeJobsCount}</div>
            <div className="text-[10px] text-[#666666] mt-0.5">
              Cloud: locked off · Auto-send: off
            </div>
          </div>
        </div>

        {ollamaStatus !== 'online' && (ollamaError || recoveryHint || health?.recovery_hint) && (
          <div className="p-3 bg-[#FFF8EB] border border-[#F59E0B] rounded text-[12px] text-[#92400E] flex items-start gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
            <div>
              <div className="font-semibold">Ollama server is unreachable at loopback.</div>
              {ollamaError && <div className="text-[11px] mt-0.5 font-mono">{ollamaError}</div>}
              {(recoveryHint || health?.recovery_hint) && (
                <div className="text-[11px] mt-1">{recoveryHint || health?.recovery_hint}</div>
              )}
            </div>
          </div>
        )}
      </section>

      {/* Installed Ollama Models Discovery */}
      <section className="relay-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#DDDDDD]">
          <div>
            <h2 className="font-display text-[15px] font-bold text-[#303030] heading-accent">
              Installed Ollama Models ({models.length})
            </h2>
            <p className="text-[11px] text-[#666666] mt-1">
              Relay uses only locally installed models and never auto-downloads additional weights.
            </p>
          </div>
          <button
            type="button"
            disabled={loadingModels}
            onClick={() => void loadModels()}
            className="btn-secondary inline-flex items-center gap-1.5 px-3 py-1.5 text-[12px] rounded cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loadingModels ? 'animate-spin' : ''}`} />
            Refresh Models
          </button>
        </div>

        <div className="overflow-x-auto border border-[#DDDDDD] rounded">
          <table className="w-full text-[12px] text-left">
            <thead className="bg-[#F5F5F5] text-[10px] uppercase tracking-wider text-[#666666] border-b border-[#DDDDDD]">
              <tr>
                <th className="px-3 py-2 font-semibold">Model · Digest</th>
                <th className="px-3 py-2 font-semibold text-right">Size</th>
                <th className="px-3 py-2 font-semibold">Family / Quant</th>
                <th className="px-3 py-2 font-semibold">Capabilities</th>
                <th className="px-3 py-2 font-semibold">Compatibility</th>
                <th className="px-3 py-2 font-semibold">State</th>
                <th className="px-3 py-2 font-semibold text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#EEEEEE]">
              {models.map((m) => {
                const tr = testResults[m.name];
                return (
                  <tr key={m.name}>
                    <td className="px-3 py-2.5">
                      <div className="font-mono font-semibold text-[#303030]">{m.name}</div>
                      <div className="font-mono text-[10px] text-[#666666]">
                        {m.digest ? m.digest.slice(0, 12) : '—'}
                      </div>
                      {m.ram_warning && <div className="text-[10px] text-[#B45309] mt-0.5">{m.ram_warning}</div>}
                      {tr && (
                        <div className={`text-[10px] font-mono mt-0.5 ${tr.ok ? 'text-[#16843A]' : 'text-[#C62828]'}`}>
                          {tr.msg}
                        </div>
                      )}
                    </td>
                    <td className="px-3 py-2.5 font-mono tabular-nums text-right text-[#303030]">
                      {m.size_gb} GB
                    </td>
                    <td className="px-3 py-2.5 font-mono text-[11px] text-[#666666]">
                      {[m.family, m.parameter_size, m.quantization_level].filter(Boolean).join(' · ') || '—'}
                    </td>
                    <td className="px-3 py-2.5 text-[11px] text-[#303030]">
                      {[
                        m.supports_thinking && 'thinking',
                        m.supports_vision && 'vision',
                        m.supports_tools && 'tools',
                        m.is_ocr_only && 'ocr',
                        m.is_embedding_only && 'embedding',
                      ]
                        .filter(Boolean)
                        .join(', ') || 'completion'}
                    </td>
                    <td className="px-3 py-2.5 text-[11px] font-mono">
                      <div
                        className={m.compatible_text ? 'text-[#16843A]' : 'text-[#666666]'}
                        title={m.text_incompatibility_reason || ''}
                      >
                        Text: {m.compatible_text ? 'yes' : 'no'}
                      </div>
                      <div
                        className={m.compatible_ocr ? 'text-[#16843A]' : 'text-[#666666]'}
                        title={m.ocr_incompatibility_reason || ''}
                      >
                        OCR: {m.compatible_ocr ? 'yes' : 'no'}
                      </div>
                    </td>
                    <td className="px-3 py-2.5 font-mono text-[11px]">
                      <span className={m.loaded ? 'text-[#16843A] font-semibold' : 'text-[#666666]'}>
                        {m.loaded ? 'loaded' : 'idle'}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 text-right whitespace-nowrap space-x-1.5">
                      <button
                        type="button"
                        disabled={testingModel !== null || (!m.compatible_text && !m.compatible_ocr)}
                        onClick={() =>
                          void handleTestModel(m.name, m.compatible_ocr && !m.compatible_text ? 'ocr' : 'text')
                        }
                        className="btn-secondary inline-flex items-center gap-1 px-2 py-1 text-[11px] rounded cursor-pointer"
                      >
                        <Play className="w-3 h-3" />
                        {testingModel === m.name ? 'Testing...' : 'Test'}
                      </button>
                      {m.loaded && (
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => void handleUnload(m.name)}
                          className="btn-secondary px-2 py-1 text-[11px] rounded cursor-pointer"
                        >
                          Unload
                        </button>
                      )}
                    </td>
                  </tr>
                );
              })}
              {models.length === 0 && (
                <tr>
                  <td colSpan={7} className="px-4 py-6 text-center text-[#666666]">
                    {ollamaStatus === 'online'
                      ? 'No local Ollama models detected. Use `ollama pull qwen3:4b` and `ollama pull glm-ocr:q8_0` if needed.'
                      : 'Ollama is offline — start your local Ollama daemon to discover installed models.'}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        {/* Model Assignments */}
        <div className="pt-2 space-y-3">
          <h3 className="text-[12px] font-bold uppercase tracking-wider text-[#303030]">
            Model Assignments
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-[12px]">
            <div>
              <label htmlFor="assign-text" className="block text-[11px] font-semibold uppercase tracking-wider text-[#666666] mb-1">
                Primary Text Model
              </label>
              <input
                id="assign-text"
                list="relay-text-models"
                type="text"
                value={String(form.text_model ?? 'qwen3:4b')}
                onChange={(e) => setField('text_model', e.target.value)}
                className="relay-input w-full h-9 font-mono text-[12px]"
              />
              <datalist id="relay-text-models">
                {textCompatible.map((m) => (
                  <option key={m.name} value={m.name} />
                ))}
              </datalist>
            </div>
            <div>
              <label htmlFor="assign-ocr" className="block text-[11px] font-semibold uppercase tracking-wider text-[#666666] mb-1">
                OCR / Vision Model
              </label>
              <input
                id="assign-ocr"
                list="relay-ocr-models"
                type="text"
                value={String(form.ocr_model ?? 'glm-ocr:q8_0')}
                onChange={(e) => setField('ocr_model', e.target.value)}
                className="relay-input w-full h-9 font-mono text-[12px]"
              />
              <datalist id="relay-ocr-models">
                {ocrCompatible.map((m) => (
                  <option key={m.name} value={m.name} />
                ))}
              </datalist>
            </div>
            <div>
              <label htmlFor="assign-fallback" className="block text-[11px] font-semibold uppercase tracking-wider text-[#666666] mb-1">
                Fallback Text Model (Optional)
              </label>
              <input
                id="assign-fallback"
                list="relay-text-models"
                type="text"
                value={String(form.fallback_model ?? '')}
                onChange={(e) => setField('fallback_model', e.target.value)}
                placeholder="None (optional)"
                className="relay-input w-full h-9 font-mono text-[12px]"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-[12px] pt-1">
            <div>
              <label htmlFor="assign-planner" className="block text-[11px] uppercase tracking-wider text-[#666666] mb-1">
                Planner Override (optional)
              </label>
              <input
                id="assign-planner"
                list="relay-text-models"
                type="text"
                value={String(form.planner_model ?? '')}
                onChange={(e) => setField('planner_model', e.target.value)}
                placeholder="Inherits primary text model"
                className="relay-input w-full h-8 font-mono text-[12px]"
              />
            </div>
            <div>
              <label htmlFor="assign-extractor" className="block text-[11px] uppercase tracking-wider text-[#666666] mb-1">
                Extractor Override (optional)
              </label>
              <input
                id="assign-extractor"
                list="relay-text-models"
                type="text"
                value={String(form.extractor_model ?? '')}
                onChange={(e) => setField('extractor_model', e.target.value)}
                placeholder="Inherits primary text model"
                className="relay-input w-full h-8 font-mono text-[12px]"
              />
            </div>
            <div>
              <label htmlFor="assign-drafter" className="block text-[11px] uppercase tracking-wider text-[#666666] mb-1">
                Drafter Override (optional)
              </label>
              <input
                id="assign-drafter"
                list="relay-text-models"
                type="text"
                value={String(form.drafter_model ?? '')}
                onChange={(e) => setField('drafter_model', e.target.value)}
                placeholder="Inherits primary text model"
                className="relay-input w-full h-8 font-mono text-[12px]"
              />
            </div>
          </div>
        </div>
      </section>

      {/* Resource Presets */}
      <section className="relay-card p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[#DDDDDD]">
          <h2 className="font-display text-[15px] font-bold text-[#303030] heading-accent">
            Resource Presets
          </h2>
          <span className="text-[11px] text-[#666666]">
            Adjusts performance parameters without changing your selected models.
          </span>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3.5">
          {PRESET_CARDS.map((p) => {
            const isActive = activePreset === p.id;
            return (
              <div
                key={p.id}
                className={`p-4 rounded border transition-colors flex flex-col justify-between gap-3 ${
                  isActive ? 'border-[#FFA500] bg-[#FFF8EB]' : 'border-[#DDDDDD] bg-white'
                }`}
              >
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <div className="font-display text-[14px] font-bold text-[#303030]">{p.title}</div>
                    {isActive && (
                      <span className="font-mono text-[10px] font-bold uppercase text-[#A34E00]">Active</span>
                    )}
                  </div>
                  <div className="text-[11px] text-[#666666] mt-0.5">{p.subtitle}</div>
                  <div className="text-[11px] font-mono text-[#303030] mt-2">{p.details}</div>
                </div>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void handleApplyPreset(p.id)}
                  className={`w-full py-1.5 text-[12px] rounded cursor-pointer ${
                    isActive ? 'btn-secondary' : 'btn-dark'
                  }`}
                >
                  {isActive ? 'Re-apply Preset' : `Apply ${p.title}`}
                </button>
              </div>
            );
          })}
        </div>
      </section>

      {/* Parameter Editor */}
      <section className="relay-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-[#DDDDDD]">
          <h2 className="font-display text-[15px] font-bold text-[#303030] heading-accent">
            Inference &amp; Memory Parameters
          </h2>
          {envOverridden.length > 0 && (
            <span className="text-[11px] text-[#B45309]">
              OS env overrides active on: <span className="font-mono">{envOverridden.join(', ')}</span>
            </span>
          )}
        </div>

        {warnings.length > 0 && (
          <div className="p-3 bg-[#FFF8EB] border border-[#F59E0B] rounded text-[12px] text-[#92400E] space-y-1">
            {warnings.map((w, i) => (
              <div key={`w-${i}`}>· {w}</div>
            ))}
          </div>
        )}
        {restartKeys.length > 0 && (
          <div className="p-3 bg-[#EFF6FF] border border-[#BFDBFE] rounded text-[12px] text-[#1D4ED8]">
            Restart Ollama (`start.ps1 -RestartOllama`) for these server-side changes to take effect:{' '}
            <span className="font-mono font-semibold">{restartKeys.join(', ')}</span>.
          </div>
        )}

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {basicParams.length > 0
            ? basicParams.map(([k, m]) => renderParamInput(k, m))
            : (
                <>
                  {renderParamInput('hardware_mode', {
                    label: 'Hardware Mode',
                    group: 'runtime',
                    type: 'select',
                    options: ['low_memory', 'auto', 'cpu', 'gpu'],
                  })}
                  {renderParamInput('think_mode', {
                    label: 'Qwen3 Thinking Mode',
                    group: 'runtime',
                    type: 'bool',
                    description: 'Keep disabled for fast, low-memory JSON extraction.',
                  })}
                  {renderParamInput('text_context_length', {
                    label: 'Text Context Length',
                    group: 'memory',
                    type: 'int',
                    min: 512,
                    max: 16384,
                    step: 256,
                  })}
                  {renderParamInput('ocr_context_length', {
                    label: 'OCR Context Length',
                    group: 'ocr',
                    type: 'int',
                    min: 1024,
                    max: 16384,
                    step: 512,
                  })}
                  {renderParamInput('ocr_max_output_tokens', {
                    label: 'OCR Max Output Tokens',
                    group: 'ocr',
                    type: 'int',
                    min: 256,
                    max: 8192,
                    step: 256,
                  })}
                  {renderParamInput('allow_deterministic_fallback', {
                    label: 'Deterministic Fallback',
                    group: 'safety',
                    type: 'bool',
                  })}
                </>
              )}
        </div>

        {advancedParams.length > 0 && (
          <div className="pt-2 border-t border-[#EEEEEE]">
            <button
              type="button"
              onClick={() => setShowAdvanced((s) => !s)}
              className="inline-flex items-center gap-1.5 text-[12px] font-semibold text-[#303030] cursor-pointer"
            >
              {showAdvanced ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
              Advanced Parameters ({advancedParams.length})
            </button>
            {showAdvanced && (
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4 mt-4">
                {advancedParams.map(([k, m]) => renderParamInput(k, m))}
              </div>
            )}
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-[#DDDDDD]">
          <button
            type="button"
            disabled={busy}
            onClick={() => void handleResetRecommended()}
            className="btn-secondary inline-flex items-center gap-1.5 px-3 py-1.5 text-[12px] rounded cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset to Recommended (Keep Models)
          </button>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleSave(true)}
              className="btn-secondary px-3.5 py-1.5 text-[12px] rounded cursor-pointer"
            >
              Apply (Session Only)
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleSave(false)}
              className="btn-brand inline-flex items-center gap-1.5 px-4 py-1.5 text-[12px] rounded cursor-pointer"
            >
              <Save className="w-3.5 h-3.5" />
              Save &amp; Persist
            </button>
          </div>
        </div>
      </section>

      {/* Database Administration */}
      <section className="relay-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#DDDDDD]">
          <div className="flex items-center gap-2">
            <Database className="w-4 h-4 text-[#A34E00]" />
            <h2 className="font-display text-[15px] font-bold text-[#303030] heading-accent">
              Database Administration &amp; Integrity
            </h2>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleBackup()}
              className="btn-secondary inline-flex items-center gap-1.5 px-3 py-1.5 text-[12px] rounded cursor-pointer"
            >
              <Database className="w-3.5 h-3.5" /> Create Backup
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleAudit()}
              className="btn-dark inline-flex items-center gap-1.5 px-3.5 py-1.5 text-[12px] rounded cursor-pointer"
            >
              <ShieldCheck className="w-3.5 h-3.5" /> Run Read-Only Integrity Audit
            </button>
          </div>
        </div>

        {backupInfo && (
          <div className="p-3 bg-[#F0FDF4] border border-[#BBF7D0] rounded text-[12px] text-[#16843A] flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 shrink-0" />
            <span>
              Backup saved: <span className="font-mono font-semibold">{backupInfo.filename || 'relay.db.bak'}</span> (
              {(backupInfo.size_bytes / 1024).toFixed(1)} KB) at {backupInfo.created_at.slice(0, 19).replace('T', ' ')}
            </span>
          </div>
        )}

        {auditResult && (
          <div className="p-4 bg-[#FAFAFA] border border-[#DDDDDD] rounded space-y-3 text-[12px]">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <div>
                <div className="text-[10px] uppercase text-[#666666]">SQLite Integrity</div>
                <div
                  className={`font-mono font-semibold mt-0.5 ${
                    auditResult.sqlite_integrity.every((s) => s.toLowerCase() === 'ok')
                      ? 'text-[#16843A]'
                      : 'text-[#C62828]'
                  }`}
                >
                  {auditResult.sqlite_integrity.join(', ') || 'ok'}
                </div>
              </div>
              <div>
                <div className="text-[10px] uppercase text-[#666666]">Foreign Key Errors</div>
                <div
                  className={`font-mono font-semibold tabular-nums mt-0.5 ${
                    auditResult.foreign_key_errors.length === 0 ? 'text-[#16843A]' : 'text-[#C62828]'
                  }`}
                >
                  {auditResult.foreign_key_errors.length}
                </div>
              </div>
              <div>
                <div className="text-[10px] uppercase text-[#666666]">Applied Migrations</div>
                <div className="font-mono text-[#303030] mt-0.5">
                  {auditResult.applied_migrations.join(', ') || '—'}
                </div>
              </div>
              <div>
                <div className="text-[10px] uppercase text-[#666666]">Consistency Findings</div>
                <div
                  className={`font-mono font-semibold tabular-nums mt-0.5 ${
                    auditResult.findings_count === 0 ? 'text-[#16843A]' : 'text-[#B45309]'
                  }`}
                >
                  {auditResult.findings_count}
                </div>
              </div>
            </div>
            {auditResult.findings.length > 0 && (
              <ul className="space-y-1 text-[11px] border-t border-[#DDDDDD] pt-2">
                {auditResult.findings.map((f, idx) => (
                  <li key={`af-${idx}`} className="text-[#303030]">
                    <span className="font-mono font-semibold text-[#B45309]">[{f.severity}]</span>{' '}
                    <span className="font-mono">{f.check}</span>: {f.detail}
                  </li>
                ))}
              </ul>
            )}
            <div className="text-[11px] font-mono text-[#666666] border-t border-[#DDDDDD] pt-2 flex flex-wrap gap-x-4 gap-y-1">
              {Object.entries(auditResult.table_counts || {}).map(([tbl, cnt]) => (
                <span key={tbl}>
                  {tbl}: <span className="text-[#303030] font-semibold">{cnt}</span>
                </span>
              ))}
            </div>
          </div>
        )}

        {/* Active business policy collapsible */}
        <div className="pt-2 border-t border-[#EEEEEE]">
          <button
            type="button"
            onClick={() => setShowPolicy((s) => !s)}
            className="inline-flex items-center gap-1.5 text-[12px] font-semibold text-[#303030] cursor-pointer"
          >
            {showPolicy ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
            Active Business Policy ({String(policy.version_tag || 'default')})
          </button>
          {showPolicy && (
            <pre className="mt-2 p-3 bg-[#F5F5F5] border border-[#DDDDDD] rounded text-[11px] font-mono text-[#303030] overflow-x-auto max-h-60">
              {JSON.stringify(policy, null, 2)}
            </pre>
          )}
        </div>

        {/* Guarded destructive reset */}
        <div className="pt-3 border-t border-[#FECACA] space-y-2">
          <div className="text-[12px] font-bold text-[#C62828]">Reset Local SQLite Database</div>
          <p className="text-[12px] text-[#666666]">
            Automatically writes a timestamped backup before clearing tables and re-running migrations. Original source datasets are untouched. Type{' '}
            <span className="font-mono font-semibold text-[#303030]">RESET_RELAY_DB</span> to confirm.
          </p>
          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              value={resetToken}
              onChange={(e) => setResetToken(e.target.value)}
              placeholder="RESET_RELAY_DB"
              className="relay-input h-9 w-56 font-mono text-[12px]"
            />
            <button
              type="button"
              disabled={busy || resetToken.trim() !== 'RESET_RELAY_DB'}
              onClick={() => void handleResetDb()}
              className="px-3.5 py-2 text-[12px] font-semibold bg-[#C62828] text-white rounded hover:bg-[#A51E1E] disabled:opacity-40 cursor-pointer whitespace-nowrap"
            >
              Reset Database
            </button>
          </div>
        </div>
      </section>
    </div>
  );
}
