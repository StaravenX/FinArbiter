import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  Check,
  CheckCircle2,
  ChevronDown,
  ExternalLink,
  Eye,
  EyeOff,
  Loader2,
  Play,
  RefreshCw,
  RotateCcw,
  Save,
  XCircle,
} from "lucide-react";
import {
  fetchSettingsModels,
  getAutoSettleStatus,
  getSettings,
  listAccounts,
  runAutoSettleNow,
  testSettings,
  updateSettings,
} from "@/api/endpoints";
import type {
  ProbeResultItem,
  SettingsModelsTarget,
  SettingsSnapshotResponse,
  SettingsTestTarget,
} from "@/api/types";
import { ErrorBanner, Select, Spinner, ToggleSwitch } from "@/components/UiPrimitives";
import { SlidingTabs } from "@/components/VisualEffects";
import { formatDateTime } from "@/lib/format";

type SettingsSectionKey = "models" | "data" | "evolution" | "advanced";

const SECTION_KEYS_MAP: Record<SettingsSectionKey, readonly string[]> = {
  models: [
    "OPENAI_API_BASE",
    "OPENAI_API_KEY",
    "QUICK_MODEL_NAME",
    "QUICK_REASONING_EFFORT",
    "DEEP_API_BASE",
    "DEEP_API_KEY",
    "DEEP_MODEL_NAME",
    "DEEP_REASONING_EFFORT",
  ],
  data: [
    "FTSHARE_API_KEY",
    "HITHINK_FINANCE_API_KEY",
    "FTSHARE_BASE_URL",
    "HITHINK_FINANCE_BASE_URL",
  ],
  evolution: [
    "PORTFOLIO_ACCOUNT_ID",
    "MAX_SINGLE_POSITION_PCT",
    "AUTO_SETTLE_ENABLED",
    "AUTO_SETTLE_TIME",
    "AUTO_SETTLE_AUTO_APPROVE",
    "PLAYBOOK_MAX_ACTIVE_RULES",
    "PLAYBOOK_DISTILL_MIN_MEMORIES",
    "PLAYBOOK_DISTILL_MAX_MEMORIES",
    "PLAYBOOK_PROMPT_MAX_CHARS",
    "MEMORY_OBS_DAYS_SHORT",
    "MEMORY_OBS_DAYS_MEDIUM",
    "MEMORY_OBS_DAYS_LONG",
    "MEMORY_RAG_MAX_ITEMS",
  ],
  advanced: [
    "CONTEXT_WINDOW_TOKENS",
    "MAX_DISPATCH_STEPS",
    "EMBEDDING_MODEL_NAME",
    "EMBEDDING_API_BASE",
    "EMBEDDING_API_KEY",
    "SANDBOX_MODE",
    "SANDBOX_DOCKER_IMAGE",
    "SANDBOX_TIMEOUT_SECONDS",
    "SANDBOX_MEMORY_LIMIT",
    "SANDBOX_CPU_LIMIT",
    "SANDBOX_PIDS_LIMIT",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
    "WEB_SEARCH_PROVIDER",
    "WEB_SEARCH_API_KEY",
    "WEB_SEARCH_BASE_URL",
  ],
};

const MODEL_TAB_OPTIONS: Array<{ value: "quick" | "deep"; label: string }> = [
  { value: "quick", label: "普通模型" },
  { value: "deep", label: "深度模型" },
];

const INPUT_CLS = "terminal-input mono w-full rounded-lg py-2 pl-3 text-xs";

function extractFormValues(snapshot: SettingsSnapshotResponse): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, item] of Object.entries(snapshot.items)) {
    out[k] = item.value;
  }
  return out;
}

function FieldInput({
  label,
  envKey,
  value,
  onChange,
  onReset,
  isOverridden = false,
  secret = false,
  placeholder,
  required = false,
  labelExtra,
}: {
  label: string;
  envKey: string;
  value: string;
  onChange: (val: string) => void;
  onReset?: () => void;
  isOverridden?: boolean;
  secret?: boolean;
  placeholder?: string;
  required?: boolean;
  labelExtra?: ReactNode;
}) {
  const [visible, setVisible] = useState(false);

  return (
    <div>
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <label htmlFor={`cfg-${envKey}`} className="text-xs font-medium text-secondary">
            {label}
            {required && <span className="ml-1 text-bull">*</span>}
          </label>
          {labelExtra}
        </div>
        {isOverridden && onReset && (
          <button
            type="button"
            onClick={onReset}
            title="恢复为环境变量或默认值"
            className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap text-xs text-muted transition-colors duration-150 hover:text-accent"
          >
            <RotateCcw className="h-3 w-3" strokeWidth={1.5} />
            <span>重置</span>
          </button>
        )}
      </div>

      <div className="relative">
        <input
          id={`cfg-${envKey}`}
          type={secret && !visible ? "password" : "text"}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder={placeholder}
          autoComplete="off"
          className={`${INPUT_CLS} ${secret ? "pr-9" : "pr-3"}`}
        />
        {secret && (
          <button
            type="button"
            onClick={() => setVisible((prev) => !prev)}
            aria-label={visible ? "隐藏密钥" : "显示密钥"}
            className="absolute top-1/2 right-2.5 -translate-y-1/2 rounded p-0.5 text-muted transition-colors duration-150 hover:bg-hover hover:text-primary"
          >
            {visible ? <EyeOff className="h-3.5 w-3.5" strokeWidth={1.5} /> : <Eye className="h-3.5 w-3.5" strokeWidth={1.5} />}
          </button>
        )}
      </div>
    </div>
  );
}

function ProbeResultsStrip({ results }: { results: ProbeResultItem[] }) {
  const visible = results.filter((r) => r.status !== "skipped");
  if (!visible.length) return null;
  return (
    <div className="mt-3.5 space-y-1.5">
      {visible.map((item) => {
        const ok = item.status === "ok";
        return (
          <div
            key={item.target}
            className={`flex items-center justify-between gap-3 rounded-lg border px-3 py-2 text-xs ${
              ok
                ? "border-bear/30 bg-bear-soft text-bear"
                : "border-bull/30 bg-bull-soft text-bull"
            }`}
          >
            <div className="flex min-w-0 items-center gap-2">
              {ok ? (
                <CheckCircle2 className="h-3.5 w-3.5 shrink-0" strokeWidth={1.5} />
              ) : (
                <XCircle className="h-3.5 w-3.5 shrink-0" strokeWidth={1.5} />
              )}
              <span className="truncate">
                <strong className="font-semibold">{item.name}</strong> · {item.message}
              </span>
            </div>
            {(item.ttft_ms !== null || item.latency_ms !== null) && (
              <span className="mono shrink-0 text-xs font-medium opacity-90">
                {item.ttft_ms !== null ? `首字 ${item.ttft_ms}ms` : `${item.latency_ms}ms`}
              </span>
            )}
          </div>
        );
      })}
    </div>
  );
}

function InlineTestAction({
  loading,
  label = "测试",
  onClick,
}: {
  loading: boolean;
  label?: string;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      disabled={loading}
      onClick={onClick}
      className="btn-secondary inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 py-1 text-xs font-medium hover:border-accent/45 hover:bg-accent-soft hover:text-accent"
    >
      {loading ? (
        <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" strokeWidth={1.5} />
      ) : (
        <Activity className="h-3.5 w-3.5 text-muted" strokeWidth={1.5} />
      )}
      <span>{label}</span>
    </button>
  );
}

interface ModelCatalogState {
  loading: boolean;
  models: string[];
  ok: boolean | null;
  message: string;
}

function ModelSelectInput({
  label,
  envKey,
  value,
  onChange,
  onReset,
  isOverridden = false,
  placeholder,
  required = false,
  catalog,
  canFetch,
  onFetch,
}: {
  label: string;
  envKey: string;
  value: string;
  onChange: (val: string) => void;
  onReset?: () => void;
  isOverridden?: boolean;
  placeholder?: string;
  required?: boolean;
  catalog: ModelCatalogState;
  canFetch: boolean;
  onFetch: (openAfter?: boolean) => void;
}) {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  const filtered = useMemo(() => {
    const q = value.trim().toLowerCase();
    if (!q) return catalog.models;
    const matched = catalog.models.filter((m) => m.toLowerCase().includes(q));
    return matched.length > 0 ? matched : catalog.models;
  }, [catalog.models, value]);

  const handleToggleDropdown = () => {
    if (open) {
      setOpen(false);
      return;
    }
    if (catalog.models.length === 0 && canFetch && !catalog.loading) {
      onFetch(true);
    }
    setOpen(true);
  };

  return (
    <div ref={wrapRef} className="relative">
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <label htmlFor={`cfg-${envKey}`} className="text-xs font-medium text-secondary">
          {label}
          {required && <span className="ml-1 text-bull">*</span>}
        </label>
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            disabled={catalog.loading || !canFetch}
            onClick={() => {
              setOpen(true);
              onFetch(true);
            }}
            title={canFetch ? "根据当前 API 地址与 Key 拉取可用模型列表" : "请先填写 API Key"}
            className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap text-xs font-medium text-accent transition-colors duration-150 hover:text-accent-hover disabled:cursor-not-allowed disabled:opacity-40"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${catalog.loading ? "animate-spin" : ""}`}
              strokeWidth={1.5}
            />
            <span>{catalog.loading ? "拉取中…" : "拉取模型"}</span>
          </button>
          {isOverridden && onReset && (
            <button
              type="button"
              onClick={onReset}
              title="恢复为环境变量或默认值"
              className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap text-xs text-muted transition-colors duration-150 hover:text-accent"
            >
              <RotateCcw className="h-3 w-3" strokeWidth={1.5} />
              <span>重置</span>
            </button>
          )}
        </div>
      </div>

      <div className="relative">
        <input
          id={`cfg-${envKey}`}
          type="text"
          value={value}
          onFocus={() => {
            if (catalog.models.length > 0) setOpen(true);
          }}
          onChange={(e) => {
            onChange(e.target.value);
            if (catalog.models.length > 0) setOpen(true);
          }}
          placeholder={placeholder}
          autoComplete="off"
          className={`${INPUT_CLS} pr-8`}
        />
        <button
          type="button"
          onClick={handleToggleDropdown}
          aria-label="展开模型列表"
          className="absolute top-1/2 right-2 -translate-y-1/2 rounded p-0.5 text-muted transition-colors duration-150 hover:bg-hover hover:text-primary"
        >
          {catalog.loading ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" strokeWidth={1.5} />
          ) : (
            <ChevronDown
              className={`h-3.5 w-3.5 transition-transform duration-150 ${open ? "rotate-180 text-accent" : ""}`}
            strokeWidth={1.5} />
          )}
        </button>

        {open && (
          <div className="absolute right-0 left-0 z-40 mt-1 overflow-hidden rounded-xl border border-strong bg-surface shadow-elevated">
            {catalog.loading && catalog.models.length === 0 ? (
              <div className="flex items-center gap-2 px-3 py-3 text-xs text-muted">
                <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" strokeWidth={1.5} />
                <span>正在拉取可用模型列表…</span>
              </div>
            ) : filtered.length > 0 ? (
              <div className="max-h-56 overflow-y-auto py-1">
                {filtered.map((mid) => {
                  const selected = mid === value.trim();
                  return (
                    <button
                      key={mid}
                      type="button"
                      onClick={() => {
                        onChange(mid);
                        setOpen(false);
                      }}
                      className={`mono flex w-full items-center justify-between gap-2 px-3 py-1.5 text-left text-xs transition-colors ${
                        selected
                          ? "bg-accent-soft font-semibold text-accent"
                          : "text-primary hover:bg-hover"
                      }`}
                    >
                      <span className="truncate">{mid}</span>
                      {selected && <Check className="h-3.5 w-3.5 shrink-0 text-accent" strokeWidth={1.5} />}
                    </button>
                  );
                })}
              </div>
            ) : (
              <div className="px-3 py-2.5 text-xs text-muted">
                {catalog.message || "暂无拉取到的模型，可直接手动输入模型名"}
              </div>
            )}
          </div>
        )}
      </div>

      {catalog.message && (
        <p
          className={`mt-1 truncate text-xs ${
            catalog.ok === false ? "text-bull" : "text-muted"
          }`}
          title={catalog.message}
        >
          {catalog.message}
        </p>
      )}
    </div>
  );
}

export function SettingsPage() {
  const queryClient = useQueryClient();

  const settingsQuery = useQuery({
    queryKey: ["settings"],
    queryFn: getSettings,
  });

  const autoSettleQuery = useQuery({
    queryKey: ["memories", "auto-settle"],
    queryFn: getAutoSettleStatus,
    refetchInterval: 30_000,
    retry: 1,
  });

  const accountsQuery = useQuery({
    queryKey: ["portfolio", "accounts"],
    queryFn: listAccounts,
    retry: 1,
  });

  const runAutoSettleMut = useMutation({
    mutationFn: runAutoSettleNow,
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["memories"] });
      void queryClient.invalidateQueries({ queryKey: ["playbooks"] });
    },
  });

  const snapshot = settingsQuery.data;
  const [form, setForm] = useState<Record<string, string>>({});
  const [baseline, setBaseline] = useState<Record<string, string>>({});
  const [resets, setResets] = useState<Set<string>>(() => new Set());
  const [activeSection, setActiveSection] = useState<SettingsSectionKey>("models");
  const [modelTab, setModelTab] = useState<"quick" | "deep">("quick");
  const [probeMap, setProbeMap] = useState<Partial<Record<SettingsTestTarget, ProbeResultItem>>>({});
  const [probingGroup, setProbingGroup] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<{ type: "ok" | "error"; text: string } | null>(null);
  const [modelCatalogs, setModelCatalogs] = useState<Record<SettingsModelsTarget, ModelCatalogState>>({
    quick: { loading: false, models: [], ok: null, message: "" },
    deep: { loading: false, models: [], ok: null, message: "" },
    embedding: { loading: false, models: [], ok: null, message: "" },
  });
  const formRef = useRef(form);
  const resetsRef = useRef(resets);
  formRef.current = form;
  resetsRef.current = resets;

  const loadModels = useCallback(async (target: SettingsModelsTarget) => {
    setModelCatalogs((prev) => ({
      ...prev,
      [target]: { ...prev[target], loading: true, message: "" },
    }));
    try {
      const overrides: Record<string, string | null> = { ...formRef.current };
      for (const rk of resetsRef.current) overrides[rk] = null;
      const res = await fetchSettingsModels({ target, overrides });
      setModelCatalogs((prev) => ({
        ...prev,
        [target]: {
          loading: false,
          models: res.models,
          ok: res.ok,
          message: res.message,
        },
      }));
    } catch (err) {
      setModelCatalogs((prev) => ({
        ...prev,
        [target]: {
          ...prev[target],
          loading: false,
          ok: false,
          message: err instanceof Error ? err.message : "拉取模型列表失败",
        },
      }));
    }
  }, []);

  // 输入或修改普通模型的 Base URL / API Key 后自动防抖拉取可用模型列表
  const quickCredChanged =
    (form.OPENAI_API_BASE ?? "") !== (baseline.OPENAI_API_BASE ?? "") ||
    (form.OPENAI_API_KEY ?? "") !== (baseline.OPENAI_API_KEY ?? "");
  const quickKeyValue = (form.OPENAI_API_KEY ?? "").trim();
  useEffect(() => {
    if (!quickCredChanged || quickKeyValue.length < 6) return;
    const timer = window.setTimeout(() => {
      void loadModels("quick");
    }, 700);
    return () => window.clearTimeout(timer);
  }, [quickCredChanged, quickKeyValue, form.OPENAI_API_BASE, loadModels]);

  // 输入或修改深度模型的独立 Base URL / API Key 后自动防抖拉取
  const deepCredChanged =
    (form.DEEP_API_BASE ?? "") !== (baseline.DEEP_API_BASE ?? "") ||
    (form.DEEP_API_KEY ?? "") !== (baseline.DEEP_API_KEY ?? "");
  const deepEffectiveKey = ((form.DEEP_API_KEY ?? "").trim() || quickKeyValue);
  useEffect(() => {
    if (!deepCredChanged || deepEffectiveKey.length < 6) return;
    const timer = window.setTimeout(() => {
      void loadModels("deep");
    }, 700);
    return () => window.clearTimeout(timer);
  }, [deepCredChanged, deepEffectiveKey, form.DEEP_API_BASE, loadModels]);

  useEffect(() => {
    if (!snapshot) return;
    const next = extractFormValues(snapshot);
    setForm(next);
    setBaseline(next);
    setResets(new Set());
  }, [snapshot]);

  const dirtyPayload = useMemo(() => {
    const diff: Record<string, string | null> = {};
    for (const key of resets) diff[key] = null;
    for (const [key, val] of Object.entries(form)) {
      if (resets.has(key)) continue;
      if (val !== (baseline[key] ?? "")) diff[key] = val;
    }
    return diff;
  }, [form, baseline, resets]);

  const dirtyCount = Object.keys(dirtyPayload).length;

  const setField = (key: string, val: string) => {
    setForm((prev) => ({ ...prev, [key]: val }));
    setResets((prev) => {
      if (!prev.has(key)) return prev;
      const next = new Set(prev);
      next.delete(key);
      return next;
    });
    setFeedback(null);
  };

  const resetField = (key: string) => {
    setResets((prev) => new Set(prev).add(key));
    setForm((prev) => ({ ...prev, [key]: "" }));
    setFeedback(null);
  };

  const saveMut = useMutation({
    mutationFn: () => updateSettings(dirtyPayload),
    onSuccess: (updated) => {
      queryClient.setQueryData(["settings"], updated);
      void queryClient.invalidateQueries({ queryKey: ["health"] });
      void queryClient.invalidateQueries({ queryKey: ["memories", "auto-settle"] });
      setFeedback({ type: "ok", text: "已保存并热生效" });
    },
    onError: (err: Error) => {
      setFeedback({ type: "error", text: err.message });
    },
  });

  const runProbe = async (groupKey: string, targets?: SettingsTestTarget[]) => {
    setProbingGroup(groupKey);
    setFeedback(null);
    try {
      const overrides: Record<string, string | null> = { ...form };
      for (const rk of resets) overrides[rk] = null;
      const res = await testSettings({ targets, overrides });
      setProbeMap((prev) => {
        const next = { ...prev };
        for (const r of res.results) next[r.target] = r;
        return next;
      });
    } catch (err) {
      setFeedback({
        type: "error",
        text: err instanceof Error ? err.message : "连通性自检失败",
      });
    } finally {
      setProbingGroup(null);
    }
  };

  const getProbeList = (targets: SettingsTestTarget[]): ProbeResultItem[] =>
    targets.map((t) => probeMap[t]).filter((x): x is ProbeResultItem => Boolean(x));

  const advancedReadyCount = useMemo(() => {
    if (!snapshot) return 0;
    return ["embedding", "sandbox", "langfuse", "web_search"].filter(
      (k) => snapshot.modules[k]?.status === "ready",
    ).length;
  }, [snapshot]);

  if (settingsQuery.isLoading) {
    return (
      <div className="mx-auto max-w-[1440px] px-4 py-6 sm:px-8">
        <Spinner label="加载配置中…" />
      </div>
    );
  }

  if (settingsQuery.isError || !snapshot) {
    return (
      <div className="mx-auto max-w-[1440px] px-4 py-6 sm:px-8">
        <ErrorBanner
          message={
            settingsQuery.error instanceof Error
              ? settingsQuery.error.message
              : "无法加载系统配置，请确认后端服务已启动"
          }
          onRetry={() => void settingsQuery.refetch()}
        />
      </div>
    );
  }

  const ftshareDocs = snapshot.links.ftshare_docs || "https://ftai.chat/api-keys";
  const hithinkDocs = snapshot.links.hithink_docs || "https://fuyao.aicubes.cn/admin/";

  const isDb = (key: string) => snapshot.items[key]?.source === "db";
  const dirtyKeys = new Set(Object.keys(dirtyPayload));
  const sectionHasDirty = (sec: SettingsSectionKey) =>
    SECTION_KEYS_MAP[sec].some((k) => dirtyKeys.has(k));

  const navItems: Array<{
    key: SettingsSectionKey;
    label: string;
    meta?: string;
    warn?: boolean;
  }> = [
    { key: "models", label: "模型配置", warn: snapshot.needs_onboarding },
    { key: "data", label: "行情与资讯" },
    { key: "evolution", label: "交易与进化" },
    {
      key: "advanced",
      label: "高级增强",
      meta: advancedReadyCount > 0 ? `${advancedReadyCount}/4` : undefined,
    },
  ];

  return (
    <div className="mx-auto max-w-[1440px] space-y-6 px-4 py-6 sm:px-8">
      {/* 顶栏 */}
      <header className="flex flex-wrap items-end justify-between gap-4 border-b border-subtle pb-4">
        <div>
          <h1 className="editorial-title text-2xl">系统设置</h1>
          <p className="mt-1 text-xs text-muted">修改后即时生效，无需重启服务</p>
        </div>

        <button
          type="button"
          disabled={saveMut.isPending || dirtyCount === 0 || !snapshot.db_configured}
          onClick={() => saveMut.mutate()}
          className="btn-primary inline-flex h-9 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-4 text-xs"
        >
          {saveMut.isPending ? (
            <Loader2 className="h-4 w-4 animate-spin" strokeWidth={1.5} />
          ) : (
            <Save className="h-4 w-4" strokeWidth={1.5} />
          )}
          <span>{dirtyCount > 0 ? `保存更改 (${dirtyCount})` : "已保存"}</span>
        </button>
      </header>

      {!snapshot.db_configured && (
        <ErrorBanner message="未连接 PostgreSQL（DATABASE_URL），当前为只读模式。" />
      )}

      {feedback && (
        <div
          className={`flex items-center gap-2 rounded-xl border px-4 py-3 text-xs font-medium ${
            feedback.type === "ok"
              ? "border-bear/30 bg-bear-soft text-bear"
              : "border-bull/30 bg-bull-soft text-bull"
          }`}
        >
          {feedback.type === "ok" ? (
            <CheckCircle2 className="h-4 w-4 shrink-0" strokeWidth={1.5} />
          ) : (
            <XCircle className="h-4 w-4 shrink-0" strokeWidth={1.5} />
          )}
          <span>{feedback.text}</span>
        </div>
      )}

      {/* 左侧分组目录 + 右侧内容区 */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[224px_minmax(0,1fr)] lg:gap-0">
        <nav
          aria-label="设置分组"
          className="flex gap-1 overflow-x-auto border-b border-subtle pb-3 lg:flex-col lg:overflow-visible lg:border-r lg:border-b-0 lg:pr-6 lg:pb-0"
        >
          {navItems.map((item) => {
            const active = activeSection === item.key;
            const dirty = sectionHasDirty(item.key);
            return (
              <button
                key={item.key}
                type="button"
                onClick={() => setActiveSection(item.key)}
                className={`relative flex h-9 shrink-0 items-center justify-between gap-2 rounded-lg px-3 text-left text-sm transition-colors duration-150 ${
                  active
                    ? "bg-surface-2 font-medium text-primary"
                    : "font-medium text-secondary hover:bg-hover hover:text-primary"
                }`}
              >
                {active && (
                  <span
                    aria-hidden="true"
                    className="hidden lg:block absolute top-2 bottom-2 left-0 w-0.5 rounded-r bg-accent"
                  />
                )}
                <span className="flex items-center gap-2">
                  <span>{item.label}</span>
                  {item.warn && (
                    <span
                      title="尚未配置模型"
                      className="h-1.5 w-1.5 rounded-full bg-bull"
                    />
                  )}
                  {!item.warn && dirty && (
                    <span
                      title="有未保存改动"
                      className="h-1.5 w-1.5 rounded-full bg-accent"
                    />
                  )}
                </span>
                {item.meta && (
                  <span className="mono text-xs text-muted">{item.meta}</span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="min-w-0 lg:pl-8">
          {/* 分组 1：模型配置 */}
          {activeSection === "models" && (
            <section className="space-y-5">
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-subtle pb-4">
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <h2 className="heading-tight text-base font-semibold text-primary">
                      模型配置
                    </h2>
                    <span
                      className={`rounded border px-1.5 py-0.5 text-xs font-semibold leading-none ${
                        modelTab === "quick"
                          ? "border-bull/25 bg-bull-soft text-bull"
                          : "border-subtle bg-surface-2 font-medium text-muted"
                      }`}
                    >
                      {modelTab === "quick" ? "必填" : "可选"}
                    </span>
                  </div>
                  <p className="mt-1 text-xs text-muted">
                    {modelTab === "quick"
                      ? "普通模型：负责日常分析、多空辩论与调度"
                      : "深度模型：负责终审裁决、组合管理与深度复盘，留空自动复用普通模型"}
                  </p>
                </div>

                <div className="flex shrink-0 items-center gap-2">
                  <SlidingTabs
                    ariaLabel="切换普通或深度模型配置"
                    size="sm"
                    value={modelTab}
                    onChange={setModelTab}
                    options={MODEL_TAB_OPTIONS}
                  />
                  <InlineTestAction
                    loading={probingGroup === (modelTab === "quick" ? "llm_quick" : "llm_deep")}
                    label="测速"
                    onClick={() =>
                      void runProbe(
                        modelTab === "quick" ? "llm_quick" : "llm_deep",
                        [modelTab === "quick" ? "llm_quick" : "llm_deep"],
                      )
                    }
                  />
                </div>
              </div>

              {modelTab === "quick" ? (
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <div className="sm:col-span-2">
                    <FieldInput
                      label="API 地址"
                      envKey="OPENAI_API_BASE"
                      value={form.OPENAI_API_BASE ?? ""}
                      onChange={(v) => setField("OPENAI_API_BASE", v)}
                      onReset={() => resetField("OPENAI_API_BASE")}
                      isOverridden={isDb("OPENAI_API_BASE")}
                      placeholder="https://api.openai.com/v1"
                    />
                  </div>

                  <FieldInput
                    label="API Key"
                    envKey="OPENAI_API_KEY"
                    value={form.OPENAI_API_KEY ?? ""}
                    onChange={(v) => setField("OPENAI_API_KEY", v)}
                    onReset={() => resetField("OPENAI_API_KEY")}
                    isOverridden={isDb("OPENAI_API_KEY")}
                    secret
                    required
                    placeholder="sk-..."
                  />

                  <ModelSelectInput
                    label="模型名称"
                    envKey="QUICK_MODEL_NAME"
                    value={form.QUICK_MODEL_NAME ?? ""}
                    onChange={(v) => setField("QUICK_MODEL_NAME", v)}
                    onReset={() => resetField("QUICK_MODEL_NAME")}
                    isOverridden={isDb("QUICK_MODEL_NAME")}
                    required
                    placeholder="输入或点击拉取模型列表"
                    catalog={modelCatalogs.quick}
                    canFetch={Boolean((form.OPENAI_API_KEY ?? "").trim())}
                    onFetch={() => void loadModels("quick")}
                  />

                  <div className="sm:col-span-2">
                    <div className="mb-1.5 flex items-center justify-between gap-2">
                      <label
                        htmlFor="cfg-QUICK_REASONING_EFFORT"
                        className="text-xs font-medium text-secondary"
                      >
                        思考强度（可选）
                      </label>
                      {isDb("QUICK_REASONING_EFFORT") && (
                        <button
                          type="button"
                          onClick={() => resetField("QUICK_REASONING_EFFORT")}
                          title="恢复为环境变量或默认值"
                          className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap text-xs text-muted transition-colors duration-150 hover:text-accent"
                        >
                          <RotateCcw className="h-3 w-3" strokeWidth={1.5} />
                          <span>重置</span>
                        </button>
                      )}
                    </div>
                    <Select
                      id="cfg-QUICK_REASONING_EFFORT"
                      size="sm"
                      value={form.QUICK_REASONING_EFFORT ?? ""}
                      onChange={(v) => setField("QUICK_REASONING_EFFORT", v)}
                      ariaLabel="普通模型思考强度"
                      className="w-full"
                      options={[
                        { value: "", label: "不启用（默认）" },
                        { value: "low", label: "low" },
                        { value: "medium", label: "medium" },
                        { value: "high", label: "high" },
                      ]}
                    />
                  </div>
                </div>
              ) : (
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <div className="sm:col-span-2">
                    <FieldInput
                      label="API 地址"
                      envKey="DEEP_API_BASE"
                      value={form.DEEP_API_BASE ?? ""}
                      onChange={(v) => setField("DEEP_API_BASE", v)}
                      onReset={() => resetField("DEEP_API_BASE")}
                      isOverridden={isDb("DEEP_API_BASE")}
                      placeholder="留空复用普通模型地址"
                    />
                  </div>

                  <FieldInput
                    label="API Key"
                    envKey="DEEP_API_KEY"
                    value={form.DEEP_API_KEY ?? ""}
                    onChange={(v) => setField("DEEP_API_KEY", v)}
                    onReset={() => resetField("DEEP_API_KEY")}
                    isOverridden={isDb("DEEP_API_KEY")}
                    secret
                    placeholder="留空复用普通模型 Key"
                  />

                  <ModelSelectInput
                    label="模型名称"
                    envKey="DEEP_MODEL_NAME"
                    value={form.DEEP_MODEL_NAME ?? ""}
                    onChange={(v) => setField("DEEP_MODEL_NAME", v)}
                    onReset={() => resetField("DEEP_MODEL_NAME")}
                    isOverridden={isDb("DEEP_MODEL_NAME")}
                    placeholder="输入或点击拉取模型列表"
                    catalog={modelCatalogs.deep}
                    canFetch={Boolean(
                      (form.DEEP_API_KEY ?? "").trim() || (form.OPENAI_API_KEY ?? "").trim(),
                    )}
                    onFetch={() => void loadModels("deep")}
                  />

                  <div className="sm:col-span-2">
                    <div className="mb-1.5 flex items-center justify-between gap-2">
                      <label
                        htmlFor="cfg-DEEP_REASONING_EFFORT"
                        className="text-xs font-medium text-secondary"
                      >
                        思考强度（可选）
                      </label>
                      {isDb("DEEP_REASONING_EFFORT") && (
                        <button
                          type="button"
                          onClick={() => resetField("DEEP_REASONING_EFFORT")}
                          title="恢复为环境变量或默认值"
                          className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap text-xs text-muted transition-colors duration-150 hover:text-accent"
                        >
                          <RotateCcw className="h-3 w-3" strokeWidth={1.5} />
                          <span>重置</span>
                        </button>
                      )}
                    </div>
                    <Select
                      id="cfg-DEEP_REASONING_EFFORT"
                      size="sm"
                      value={form.DEEP_REASONING_EFFORT ?? ""}
                      onChange={(v) => setField("DEEP_REASONING_EFFORT", v)}
                      ariaLabel="深度模型思考强度"
                      className="w-full"
                      options={[
                        { value: "", label: "不启用（默认）" },
                        { value: "low", label: "low" },
                        { value: "medium", label: "medium" },
                        { value: "high", label: "high" },
                      ]}
                    />
                  </div>
                </div>
              )}

              <ProbeResultsStrip
                results={getProbeList([modelTab === "quick" ? "llm_quick" : "llm_deep"])}
              />
            </section>
          )}

          {/* 分组 2：行情与资讯 */}
          {activeSection === "data" && (
            <div className="space-y-7">
              <section className="space-y-4">
                <div className="flex items-start justify-between gap-3 border-b border-subtle pb-4">
                  <div>
                    <h2 className="heading-tight text-base font-semibold text-primary">
                      行情与资讯源
                    </h2>
                    <p className="mt-1 text-xs text-muted">
                      留空自动使用内置免费行情与资讯兜底，填入免费 Key 可提升稳定性并解锁历史选股
                    </p>
                  </div>
                  <InlineTestAction
                    loading={probingGroup === "data_sources"}
                    label="测试连通"
                    onClick={() =>
                      void runProbe("data_sources", ["ftshare", "hithink", "free_sources"])
                    }
                  />
                </div>

                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <FieldInput
                    label="FtShare Key"
                    envKey="FTSHARE_API_KEY"
                    value={form.FTSHARE_API_KEY ?? ""}
                    onChange={(v) => setField("FTSHARE_API_KEY", v)}
                    onReset={() => resetField("FTSHARE_API_KEY")}
                    isOverridden={isDb("FTSHARE_API_KEY")}
                    secret
                    placeholder="选填，解锁全维度行情与历史选股"
                    labelExtra={
                      <a
                        href={ftshareDocs}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex shrink-0 items-center gap-0.5 whitespace-nowrap text-xs font-medium text-accent transition-colors duration-150 hover:text-accent-hover hover:underline"
                      >
                        <span>免费注册</span>
                        <ExternalLink className="h-2.5 w-2.5" strokeWidth={1.5} />
                      </a>
                    }
                  />

                  <FieldInput
                    label="同花顺 Key"
                    envKey="HITHINK_FINANCE_API_KEY"
                    value={form.HITHINK_FINANCE_API_KEY ?? ""}
                    onChange={(v) => setField("HITHINK_FINANCE_API_KEY", v)}
                    onReset={() => resetField("HITHINK_FINANCE_API_KEY")}
                    isOverridden={isDb("HITHINK_FINANCE_API_KEY")}
                    secret
                    placeholder="选填，解锁异动归因与权威资讯"
                    labelExtra={
                      <a
                        href={hithinkDocs}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex shrink-0 items-center gap-0.5 whitespace-nowrap text-xs font-medium text-accent transition-colors duration-150 hover:text-accent-hover hover:underline"
                      >
                        <span>免费注册</span>
                        <ExternalLink className="h-2.5 w-2.5" strokeWidth={1.5} />
                      </a>
                    }
                  />
                </div>

                <ProbeResultsStrip
                  results={getProbeList(["ftshare", "hithink", "free_sources"])}
                />
              </section>

              <section className="space-y-3 border-t border-subtle pt-6">
                <div>
                  <h3 className="text-sm font-semibold text-primary">自定义网关地址</h3>
                  <p className="mt-0.5 text-xs text-muted">通常保持默认即可，仅在自建代理时修改</p>
                </div>
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <FieldInput
                    label="FtShare Gateway"
                    envKey="FTSHARE_BASE_URL"
                    value={form.FTSHARE_BASE_URL ?? ""}
                    onChange={(v) => setField("FTSHARE_BASE_URL", v)}
                    onReset={() => resetField("FTSHARE_BASE_URL")}
                    isOverridden={isDb("FTSHARE_BASE_URL")}
                    placeholder="https://market.ft.tech/gateway/"
                  />
                  <FieldInput
                    label="同花顺 Base URL"
                    envKey="HITHINK_FINANCE_BASE_URL"
                    value={form.HITHINK_FINANCE_BASE_URL ?? ""}
                    onChange={(v) => setField("HITHINK_FINANCE_BASE_URL", v)}
                    onReset={() => resetField("HITHINK_FINANCE_BASE_URL")}
                    isOverridden={isDb("HITHINK_FINANCE_BASE_URL")}
                    placeholder="https://fuyao.aicubes.cn"
                  />
                </div>
              </section>
            </div>
          )}

          {/* 分组 3：交易与进化 */}
          {activeSection === "evolution" && (
            <div className="space-y-7">
              {/* 默认账户与仓位约束 */}
              <section className="space-y-4">
                <div className="border-b border-subtle pb-4">
                  <h2 className="heading-tight text-base font-semibold text-primary">
                    默认账户与风控
                  </h2>
                  <p className="mt-1 text-xs text-muted">
                    设定默认关联的持仓账本与组合配置时的单只标的仓位上限
                  </p>
                </div>

                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <div>
                    <div className="mb-1.5 flex items-center justify-between gap-2">
                      <label
                        htmlFor="cfg-PORTFOLIO_ACCOUNT_ID"
                        className="text-xs font-medium text-secondary"
                      >
                        默认关联持仓账户
                      </label>
                      {isDb("PORTFOLIO_ACCOUNT_ID") && (
                        <button
                          type="button"
                          onClick={() => resetField("PORTFOLIO_ACCOUNT_ID")}
                          title="恢复为环境变量或默认值"
                          className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap text-xs text-muted transition-colors duration-150 hover:text-accent"
                        >
                          <RotateCcw className="h-3 w-3" strokeWidth={1.5} />
                          <span>重置</span>
                        </button>
                      )}
                    </div>
                    <Select
                      id="cfg-PORTFOLIO_ACCOUNT_ID"
                      size="sm"
                      value={form.PORTFOLIO_ACCOUNT_ID ?? ""}
                      onChange={(v) => setField("PORTFOLIO_ACCOUNT_ID", v)}
                      ariaLabel="选择默认持仓账户"
                      className="w-full"
                      options={[
                        { value: "", label: "不绑定默认账户（每次对话按需选择）" },
                        ...(accountsQuery.data ?? []).map((acc) => ({
                          value: acc.id,
                          label: acc.name,
                        })),
                      ]}
                    />
                  </div>

                  <FieldInput
                    label="单只标的默认仓位上限 (%)"
                    envKey="MAX_SINGLE_POSITION_PCT"
                    value={form.MAX_SINGLE_POSITION_PCT ?? ""}
                    onChange={(v) => setField("MAX_SINGLE_POSITION_PCT", v)}
                    onReset={() => resetField("MAX_SINGLE_POSITION_PCT")}
                    isOverridden={isDb("MAX_SINGLE_POSITION_PCT")}
                    placeholder="30（范围 5–100）"
                  />
                </div>
              </section>

              {/* 自动进化调度 */}
              <section className="space-y-4 border-t border-subtle pt-6">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h3 className="text-sm font-semibold text-primary">每日自动进化</h3>
                    <p className="mt-1 text-xs text-muted">
                      1. 盘后结算并复盘 → 2. 满 {form.PLAYBOOK_DISTILL_MIN_MEMORIES || "3"} 条新复盘自动提炼准则草案 → 3. 审批或自动启用
                    </p>
                  </div>
                  <button
                    type="button"
                    disabled={runAutoSettleMut.isPending || autoSettleQuery.data?.running}
                    onClick={() => runAutoSettleMut.mutate()}
                    className="btn-secondary inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 py-1.5 text-xs disabled:opacity-50"
                  >
                    {runAutoSettleMut.isPending || autoSettleQuery.data?.running ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" strokeWidth={1.5} />
                    ) : (
                      <Play className="h-3.5 w-3.5 text-muted" strokeWidth={1.5} />
                    )}
                    <span>
                      {runAutoSettleMut.isPending || autoSettleQuery.data?.running
                        ? "执行中…"
                        : "立即执行一轮"}
                    </span>
                  </button>
                </div>

                <div className="space-y-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="min-w-0">
                      <div className="text-xs font-medium text-primary">
                        每日盘后自动执行（第 1、2 步）
                      </div>
                      <div className="mt-0.5 text-xs text-muted">
                        关闭后仅在“记忆与准则”页手动点击“立即结算到期项 / 立即提炼草案”时运行
                      </div>
                    </div>
                    <ToggleSwitch
                      label=""
                      checked={(form.AUTO_SETTLE_ENABLED ?? "true").toLowerCase() !== "false"}
                      onChange={(checked) =>
                        setField("AUTO_SETTLE_ENABLED", checked ? "true" : "false")
                      }
                    />
                  </div>

                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                    <div>
                      <label
                        htmlFor="cfg-AUTO_SETTLE_TIME"
                        className="mb-1.5 block text-xs font-medium text-secondary"
                      >
                        每日执行时间（北京时间）
                      </label>
                      <input
                        id="cfg-AUTO_SETTLE_TIME"
                        type="time"
                        value={form.AUTO_SETTLE_TIME || "15:30"}
                        onChange={(e) => setField("AUTO_SETTLE_TIME", e.target.value)}
                        disabled={(form.AUTO_SETTLE_ENABLED ?? "true").toLowerCase() === "false"}
                        className="terminal-input mono w-full rounded-lg px-3 py-2 text-xs disabled:opacity-50"
                      />
                      <p className="mt-1 text-xs text-muted">
                        仅交易日触发；若当日服务晚于此时刻启动且未运行过，会自动补跑一次
                      </p>
                    </div>

                    <div className="flex items-center justify-between gap-3 py-1">
                      <div className="min-w-0">
                        <div className="text-xs font-medium text-primary">
                          提炼出的准则自动启用（第 3 步）
                        </div>
                        <div className="mt-0.5 text-xs text-muted">
                          关闭时生成待审批草案；开启后无需人工确认直接生效
                        </div>
                      </div>
                      <ToggleSwitch
                        label=""
                        checked={(form.AUTO_SETTLE_AUTO_APPROVE ?? "false").toLowerCase() === "true"}
                        onChange={(checked) =>
                          setField("AUTO_SETTLE_AUTO_APPROVE", checked ? "true" : "false")
                        }
                      />
                    </div>
                  </div>

                  {autoSettleQuery.data?.last_result && (
                    <div
                      className={`border-l-2 py-0.5 pl-3 text-xs ${
                        autoSettleQuery.data.last_result.error
                          ? "border-bull text-bull"
                          : "border-subtle text-secondary"
                      }`}
                    >
                      {autoSettleQuery.data.last_result.error ? (
                        <span>
                          上次运行失败（{formatDateTime(autoSettleQuery.data.last_result.ran_at)}）：
                          {autoSettleQuery.data.last_result.error}
                        </span>
                      ) : (
                        <span className="mono">
                          最近运行：{formatDateTime(autoSettleQuery.data.last_result.ran_at)}（
                          {autoSettleQuery.data.last_result.trigger === "MANUAL" ? "手动" : "定时"}）· 扫描{" "}
                          {autoSettleQuery.data.last_result.scanned_count} 条 · 结算{" "}
                          {autoSettleQuery.data.last_result.settled_count} 条 · 复盘{" "}
                          {autoSettleQuery.data.last_result.reflected_count} 条 · 提炼准则{" "}
                          {autoSettleQuery.data.last_result.distilled_count} 条
                        </span>
                      )}
                    </div>
                  )}
                </div>
              </section>

              {/* 准则与记忆参数 */}
              <section className="space-y-4 border-t border-subtle pt-6">
                <div>
                  <h3 className="text-sm font-semibold text-primary">准则与记忆参数</h3>
                  <p className="mt-0.5 text-xs text-muted">
                    控制全局投资准则容量、提炼触发节奏与各周期默认观察天数
                  </p>
                </div>

                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <FieldInput
                    label="单行情生效准则上限 (条)"
                    envKey="PLAYBOOK_MAX_ACTIVE_RULES"
                    value={form.PLAYBOOK_MAX_ACTIVE_RULES ?? ""}
                    onChange={(v) => setField("PLAYBOOK_MAX_ACTIVE_RULES", v)}
                    onReset={() => resetField("PLAYBOOK_MAX_ACTIVE_RULES")}
                    isOverridden={isDb("PLAYBOOK_MAX_ACTIVE_RULES")}
                    placeholder="8（按全行情/牛/震荡/熊独立计，范围 1–30）"
                  />
                  <FieldInput
                    label="触发提炼最少新复盘 (条)"
                    envKey="PLAYBOOK_DISTILL_MIN_MEMORIES"
                    value={form.PLAYBOOK_DISTILL_MIN_MEMORIES ?? ""}
                    onChange={(v) => setField("PLAYBOOK_DISTILL_MIN_MEMORIES", v)}
                    onReset={() => resetField("PLAYBOOK_DISTILL_MIN_MEMORIES")}
                    isOverridden={isDb("PLAYBOOK_DISTILL_MIN_MEMORIES")}
                    placeholder="3（范围 1–20）"
                  />
                  <FieldInput
                    label="单次提炼最多消费 (条)"
                    envKey="PLAYBOOK_DISTILL_MAX_MEMORIES"
                    value={form.PLAYBOOK_DISTILL_MAX_MEMORIES ?? ""}
                    onChange={(v) => setField("PLAYBOOK_DISTILL_MAX_MEMORIES", v)}
                    onReset={() => resetField("PLAYBOOK_DISTILL_MAX_MEMORIES")}
                    isOverridden={isDb("PLAYBOOK_DISTILL_MAX_MEMORIES")}
                    placeholder="15（范围 1–50）"
                  />
                  <FieldInput
                    label="注入准则字数预算 (字)"
                    envKey="PLAYBOOK_PROMPT_MAX_CHARS"
                    value={form.PLAYBOOK_PROMPT_MAX_CHARS ?? ""}
                    onChange={(v) => setField("PLAYBOOK_PROMPT_MAX_CHARS", v)}
                    onReset={() => resetField("PLAYBOOK_PROMPT_MAX_CHARS")}
                    isOverridden={isDb("PLAYBOOK_PROMPT_MAX_CHARS")}
                    placeholder="1600"
                  />
                  <FieldInput
                    label="短线观察天数 (交易日)"
                    envKey="MEMORY_OBS_DAYS_SHORT"
                    value={form.MEMORY_OBS_DAYS_SHORT ?? ""}
                    onChange={(v) => setField("MEMORY_OBS_DAYS_SHORT", v)}
                    onReset={() => resetField("MEMORY_OBS_DAYS_SHORT")}
                    isOverridden={isDb("MEMORY_OBS_DAYS_SHORT")}
                    placeholder="10"
                  />
                  <FieldInput
                    label="波段中期观察天数 (交易日)"
                    envKey="MEMORY_OBS_DAYS_MEDIUM"
                    value={form.MEMORY_OBS_DAYS_MEDIUM ?? ""}
                    onChange={(v) => setField("MEMORY_OBS_DAYS_MEDIUM", v)}
                    onReset={() => resetField("MEMORY_OBS_DAYS_MEDIUM")}
                    isOverridden={isDb("MEMORY_OBS_DAYS_MEDIUM")}
                    placeholder="30"
                  />
                  <FieldInput
                    label="中长线观察天数 (交易日)"
                    envKey="MEMORY_OBS_DAYS_LONG"
                    value={form.MEMORY_OBS_DAYS_LONG ?? ""}
                    onChange={(v) => setField("MEMORY_OBS_DAYS_LONG", v)}
                    onReset={() => resetField("MEMORY_OBS_DAYS_LONG")}
                    isOverridden={isDb("MEMORY_OBS_DAYS_LONG")}
                    placeholder="60"
                  />
                  <FieldInput
                    label="单次召回情景记忆 (条)"
                    envKey="MEMORY_RAG_MAX_ITEMS"
                    value={form.MEMORY_RAG_MAX_ITEMS ?? ""}
                    onChange={(v) => setField("MEMORY_RAG_MAX_ITEMS", v)}
                    onReset={() => resetField("MEMORY_RAG_MAX_ITEMS")}
                    isOverridden={isDb("MEMORY_RAG_MAX_ITEMS")}
                    placeholder="3（范围 1–10）"
                  />
                </div>
              </section>
            </div>
          )}

          {/* 分组 4：高级增强 */}
          {activeSection === "advanced" && (
            <div className="divide-y divide-subtle">
              {/* 推理与上下文预算 */}
              <section className="pb-6">
                <div className="mb-4">
                  <h2 className="heading-tight text-base font-semibold text-primary">
                    推理与上下文预算
                  </h2>
                  <p className="mt-1 text-xs text-muted">
                    根据所用模型的窗口长度与复杂分析需求调节
                  </p>
                </div>
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <FieldInput
                    label="对话上下文窗口上限 (tokens)"
                    envKey="CONTEXT_WINDOW_TOKENS"
                    value={form.CONTEXT_WINDOW_TOKENS ?? ""}
                    onChange={(v) => setField("CONTEXT_WINDOW_TOKENS", v)}
                    onReset={() => resetField("CONTEXT_WINDOW_TOKENS")}
                    isOverridden={isDb("CONTEXT_WINDOW_TOKENS")}
                    placeholder="128000"
                  />
                  <FieldInput
                    label="单轮最大调度步数"
                    envKey="MAX_DISPATCH_STEPS"
                    value={form.MAX_DISPATCH_STEPS ?? ""}
                    onChange={(v) => setField("MAX_DISPATCH_STEPS", v)}
                    onReset={() => resetField("MAX_DISPATCH_STEPS")}
                    isOverridden={isDb("MAX_DISPATCH_STEPS")}
                    placeholder="8"
                  />
                </div>
              </section>

              {/* Embedding */}
              <section className="py-6">
                <div className="mb-3.5 flex items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-primary">语义向量 (Embedding)</h3>
                    <p className="mt-0.5 text-xs text-muted">留空自动降级为关键词检索</p>
                  </div>
                  <InlineTestAction
                    loading={probingGroup === "embedding"}
                    onClick={() => void runProbe("embedding", ["embedding"])}
                  />
                </div>
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                  <ModelSelectInput
                    label="模型名"
                    envKey="EMBEDDING_MODEL_NAME"
                    value={form.EMBEDDING_MODEL_NAME ?? ""}
                    onChange={(v) => setField("EMBEDDING_MODEL_NAME", v)}
                    onReset={() => resetField("EMBEDDING_MODEL_NAME")}
                    isOverridden={isDb("EMBEDDING_MODEL_NAME")}
                    placeholder="text-embedding-3-small"
                    catalog={modelCatalogs.embedding}
                    canFetch={Boolean(
                      (form.EMBEDDING_API_KEY ?? "").trim() || (form.OPENAI_API_KEY ?? "").trim(),
                    )}
                    onFetch={() => void loadModels("embedding")}
                  />
                  <FieldInput
                    label="API 地址"
                    envKey="EMBEDDING_API_BASE"
                    value={form.EMBEDDING_API_BASE ?? ""}
                    onChange={(v) => setField("EMBEDDING_API_BASE", v)}
                    onReset={() => resetField("EMBEDDING_API_BASE")}
                    isOverridden={isDb("EMBEDDING_API_BASE")}
                    placeholder="留空复用默认"
                  />
                  <FieldInput
                    label="API Key"
                    envKey="EMBEDDING_API_KEY"
                    value={form.EMBEDDING_API_KEY ?? ""}
                    onChange={(v) => setField("EMBEDDING_API_KEY", v)}
                    onReset={() => resetField("EMBEDDING_API_KEY")}
                    isOverridden={isDb("EMBEDDING_API_KEY")}
                    secret
                    placeholder="留空复用默认"
                  />
                </div>
                <ProbeResultsStrip results={getProbeList(["embedding"])} />
              </section>

              {/* 计算与绘图沙箱 */}
              <section className="py-6">
                <div className="mb-3.5 flex items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-primary">计算与绘图沙箱</h3>
                    <p className="mt-0.5 text-xs text-muted">
                      用于隔离执行 Python 量化分析与图表绘制（Docker 强隔离或本地子进程模式）
                    </p>
                  </div>
                  <InlineTestAction
                    loading={probingGroup === "sandbox"}
                    label="检测"
                    onClick={() => void runProbe("sandbox", ["sandbox"])}
                  />
                </div>
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                  <div>
                    <label className="mb-1.5 flex items-center justify-between gap-2 text-xs font-medium text-secondary">
                      <span>执行模式</span>
                      {isDb("SANDBOX_MODE") && (
                        <button
                          type="button"
                          onClick={() => resetField("SANDBOX_MODE")}
                          className="text-xs font-normal text-muted hover:text-accent"
                        >
                          恢复默认
                        </button>
                      )}
                    </label>
                    <Select
                      ariaLabel="沙箱执行模式"
                      value={(form.SANDBOX_MODE || "docker").toLowerCase()}
                      onChange={(v) => setField("SANDBOX_MODE", v)}
                      options={[
                        { value: "docker", label: "Docker 容器隔离（推荐）" },
                        { value: "local", label: "本地子进程（免 Docker）" },
                      ]}
                    />
                  </div>
                  <FieldInput
                    label="超时 (秒)"
                    envKey="SANDBOX_TIMEOUT_SECONDS"
                    value={form.SANDBOX_TIMEOUT_SECONDS ?? ""}
                    onChange={(v) => setField("SANDBOX_TIMEOUT_SECONDS", v)}
                    onReset={() => resetField("SANDBOX_TIMEOUT_SECONDS")}
                    isOverridden={isDb("SANDBOX_TIMEOUT_SECONDS")}
                    placeholder="30"
                  />
                  {(form.SANDBOX_MODE || "docker").toLowerCase() !== "local" && (
                    <>
                      <FieldInput
                        label="镜像名"
                        envKey="SANDBOX_DOCKER_IMAGE"
                        value={form.SANDBOX_DOCKER_IMAGE ?? ""}
                        onChange={(v) => setField("SANDBOX_DOCKER_IMAGE", v)}
                        onReset={() => resetField("SANDBOX_DOCKER_IMAGE")}
                        isOverridden={isDb("SANDBOX_DOCKER_IMAGE")}
                        placeholder="fin-arbiter-sandbox:latest"
                      />
                      <FieldInput
                        label="内存限额"
                        envKey="SANDBOX_MEMORY_LIMIT"
                        value={form.SANDBOX_MEMORY_LIMIT ?? ""}
                        onChange={(v) => setField("SANDBOX_MEMORY_LIMIT", v)}
                        onReset={() => resetField("SANDBOX_MEMORY_LIMIT")}
                        isOverridden={isDb("SANDBOX_MEMORY_LIMIT")}
                        placeholder="512m"
                      />
                      <FieldInput
                        label="CPU 限额"
                        envKey="SANDBOX_CPU_LIMIT"
                        value={form.SANDBOX_CPU_LIMIT ?? ""}
                        onChange={(v) => setField("SANDBOX_CPU_LIMIT", v)}
                        onReset={() => resetField("SANDBOX_CPU_LIMIT")}
                        isOverridden={isDb("SANDBOX_CPU_LIMIT")}
                        placeholder="1.0"
                      />
                      <FieldInput
                        label="最大进程数"
                        envKey="SANDBOX_PIDS_LIMIT"
                        value={form.SANDBOX_PIDS_LIMIT ?? ""}
                        onChange={(v) => setField("SANDBOX_PIDS_LIMIT", v)}
                        onReset={() => resetField("SANDBOX_PIDS_LIMIT")}
                        isOverridden={isDb("SANDBOX_PIDS_LIMIT")}
                        placeholder="64"
                      />
                    </>
                  )}
                </div>
                <ProbeResultsStrip results={getProbeList(["sandbox"])} />
              </section>

              {/* Langfuse */}
              <section className="py-6">
                <div className="mb-3.5 flex items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-primary">Langfuse 链路追踪</h3>
                    <p className="mt-0.5 text-xs text-muted">选配，记录模型调用与延迟追踪</p>
                  </div>
                  <InlineTestAction
                    loading={probingGroup === "langfuse"}
                    onClick={() => void runProbe("langfuse", ["langfuse"])}
                  />
                </div>
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                  <FieldInput
                    label="Public Key"
                    envKey="LANGFUSE_PUBLIC_KEY"
                    value={form.LANGFUSE_PUBLIC_KEY ?? ""}
                    onChange={(v) => setField("LANGFUSE_PUBLIC_KEY", v)}
                    onReset={() => resetField("LANGFUSE_PUBLIC_KEY")}
                    isOverridden={isDb("LANGFUSE_PUBLIC_KEY")}
                    placeholder="pk-lf-..."
                  />
                  <FieldInput
                    label="Secret Key"
                    envKey="LANGFUSE_SECRET_KEY"
                    value={form.LANGFUSE_SECRET_KEY ?? ""}
                    onChange={(v) => setField("LANGFUSE_SECRET_KEY", v)}
                    onReset={() => resetField("LANGFUSE_SECRET_KEY")}
                    isOverridden={isDb("LANGFUSE_SECRET_KEY")}
                    secret
                    placeholder="sk-lf-..."
                  />
                  <FieldInput
                    label="Host"
                    envKey="LANGFUSE_HOST"
                    value={form.LANGFUSE_HOST ?? ""}
                    onChange={(v) => setField("LANGFUSE_HOST", v)}
                    onReset={() => resetField("LANGFUSE_HOST")}
                    isOverridden={isDb("LANGFUSE_HOST")}
                    placeholder="https://cloud.langfuse.com"
                  />
                </div>
                <ProbeResultsStrip results={getProbeList(["langfuse"])} />
              </section>

              {/* 通用全网扩展检索 */}
              <section className="pt-6">
                <div className="mb-3.5 flex items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-primary">全网扩展检索</h3>
                    <p className="mt-0.5 text-xs text-muted">
                      内置已含财经新闻与公告，仅扩展全网搜索时启用
                    </p>
                  </div>
                  <InlineTestAction
                    loading={probingGroup === "web_search"}
                    onClick={() => void runProbe("web_search", ["web_search"])}
                  />
                </div>
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                  <div>
                    <label
                      htmlFor="cfg-WEB_SEARCH_PROVIDER"
                      className="mb-1.5 block text-xs font-medium text-secondary"
                    >
                      搜索引擎
                    </label>
                    <Select
                      id="cfg-WEB_SEARCH_PROVIDER"
                      size="sm"
                      value={form.WEB_SEARCH_PROVIDER ?? ""}
                      onChange={(v) => setField("WEB_SEARCH_PROVIDER", v)}
                      ariaLabel="选择搜索引擎"
                      className="w-full"
                      options={[
                        { value: "", label: "不启用" },
                        { value: "baidu", label: "百度千帆" },
                        { value: "bocha", label: "博查" },
                      ]}
                    />
                  </div>

                  <FieldInput
                    label="API Key"
                    envKey="WEB_SEARCH_API_KEY"
                    value={form.WEB_SEARCH_API_KEY ?? ""}
                    onChange={(v) => setField("WEB_SEARCH_API_KEY", v)}
                    onReset={() => resetField("WEB_SEARCH_API_KEY")}
                    isOverridden={isDb("WEB_SEARCH_API_KEY")}
                    secret
                    placeholder="留空不启用"
                  />

                  <FieldInput
                    label="自定义地址"
                    envKey="WEB_SEARCH_BASE_URL"
                    value={form.WEB_SEARCH_BASE_URL ?? ""}
                    onChange={(v) => setField("WEB_SEARCH_BASE_URL", v)}
                    onReset={() => resetField("WEB_SEARCH_BASE_URL")}
                    isOverridden={isDb("WEB_SEARCH_BASE_URL")}
                    placeholder="留空用默认"
                  />
                </div>
                <ProbeResultsStrip results={getProbeList(["web_search"])} />
              </section>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
