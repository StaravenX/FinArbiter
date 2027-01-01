import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  Check,
  CheckCircle2,
  ChevronDown,
  Eye,
  EyeOff,
  Loader2,
  RefreshCw,
  XCircle,
} from "lucide-react";
import { useNavigate } from "react-router-dom";
import { fetchSettingsModels, testSettings, updateSettings } from "@/api/endpoints";
import type { ProbeResultItem, SettingsSnapshotResponse } from "@/api/types";
import { ErrorBanner, Modal } from "@/components/UiPrimitives";

const FIELD_INPUT_CLS = "terminal-input mono w-full rounded-lg px-3 py-2 text-xs";

export function OnboardingModal({
  open,
  snapshot,
  onDismiss,
}: {
  open: boolean;
  snapshot: SettingsSnapshotResponse;
  onDismiss: () => void;
}) {
  const navigate = useNavigate();
  const queryClient = useQueryClient();

  const [apiBase, setApiBase] = useState(() => snapshot.items.OPENAI_API_BASE?.value ?? "");
  const [apiKey, setApiKey] = useState("");
  const [quickModel, setQuickModel] = useState(() => snapshot.items.QUICK_MODEL_NAME?.value ?? "");
  const [showKey, setShowKey] = useState(false);
  const [probe, setProbe] = useState<ProbeResultItem | null>(null);
  const [formError, setFormError] = useState<string | null>(null);

  const [models, setModels] = useState<string[]>([]);
  const [modelsLoading, setModelsLoading] = useState(false);
  const [modelsMsg, setModelsMsg] = useState("");
  const [modelsOk, setModelsOk] = useState<boolean | null>(null);
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const dropdownRef = useRef<HTMLDivElement | null>(null);

  const effectiveKeyConfigured = Boolean(apiKey.trim()) || Boolean(snapshot.items.OPENAI_API_KEY?.configured);

  useEffect(() => {
    if (!dropdownOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target as Node)) {
        setDropdownOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setDropdownOpen(false);
    };
    document.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [dropdownOpen]);

  const loadModels = useCallback(async () => {
    setModelsLoading(true);
    setModelsMsg("");
    try {
      const overrides: Record<string, string | null> = {
        OPENAI_API_BASE: apiBase.trim(),
      };
      if (apiKey.trim()) overrides.OPENAI_API_KEY = apiKey.trim();
      const res = await fetchSettingsModels({ target: "quick", overrides });
      setModels(res.models);
      setModelsOk(res.ok);
      setModelsMsg(res.message);
    } catch (err) {
      setModelsOk(false);
      setModelsMsg(err instanceof Error ? err.message : "拉取模型列表失败");
    } finally {
      setModelsLoading(false);
    }
  }, [apiBase, apiKey]);

  // 输入 API Key 或修改地址后停顿 0.7 秒自动拉取可用模型列表
  useEffect(() => {
    if (!open || apiKey.trim().length < 6) return;
    const timer = window.setTimeout(() => {
      void loadModels();
    }, 700);
    return () => window.clearTimeout(timer);
  }, [open, apiBase, apiKey, loadModels]);

  const filteredModels = useMemo(() => {
    const q = quickModel.trim().toLowerCase();
    if (!q) return models;
    const matched = models.filter((m) => m.toLowerCase().includes(q));
    return matched.length > 0 ? matched : models;
  }, [models, quickModel]);

  const testMut = useMutation({
    mutationFn: () => {
      const overrides: Record<string, string | null> = {
        OPENAI_API_BASE: apiBase.trim(),
        QUICK_MODEL_NAME: quickModel.trim(),
      };
      if (apiKey.trim()) overrides.OPENAI_API_KEY = apiKey.trim();
      return testSettings({
        targets: ["llm_quick"],
        overrides,
      });
    },
    onSuccess: (res) => {
      setProbe(res.results[0] ?? null);
    },
    onError: (err: Error) => {
      setFormError(err.message);
    },
  });

  const saveMut = useMutation({
    mutationFn: () => {
      const payload: Record<string, string | null> = {
        OPENAI_API_BASE: apiBase.trim(),
        QUICK_MODEL_NAME: quickModel.trim(),
      };
      if (apiKey.trim()) payload.OPENAI_API_KEY = apiKey.trim();
      return updateSettings(payload);
    },
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["settings"] });
      void queryClient.invalidateQueries({ queryKey: ["health"] });
      onDismiss();
    },
    onError: (err: Error) => {
      setFormError(err.message);
    },
  });

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    setFormError(null);
    if (!effectiveKeyConfigured) {
      setFormError("请填写 API Key");
      return;
    }
    if (!quickModel.trim()) {
      setFormError("请选择或输入模型名称");
      return;
    }
    saveMut.mutate();
  };

  return (
    <Modal
      open={open}
      title="配置模型连接"
      subtitle="填入任一 OpenAI 兼容模型 Key 即可开始使用，行情、财报与资讯默认走内置免费源"
      onClose={onDismiss}
      maxWidth="max-w-md"
    >
      <form onSubmit={handleSubmit} className="space-y-4">
        {!snapshot.db_configured && (
          <ErrorBanner message="未连接 PostgreSQL，暂无法保存配置。" />
        )}

        {formError && <ErrorBanner message={formError} />}

        <div className="space-y-3.5">
          <div>
            <label className="mb-1.5 block text-xs font-medium text-secondary">
              API 地址（支持任意 OpenAI 兼容端点）
            </label>
            <input
              type="text"
              value={apiBase}
              onChange={(e) => setApiBase(e.target.value)}
              placeholder="如 https://api.deepseek.com/v1（留空默认 OpenAI）"
              className={FIELD_INPUT_CLS}
            />
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-secondary">
              API Key <span className="text-bull">*</span>
            </label>
            <div className="relative">
              <input
                type={showKey ? "text" : "password"}
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder={
                  snapshot.items.OPENAI_API_KEY?.configured
                    ? "已配置密钥（留空保持不变）"
                    : "粘贴你的 API Key，将自动拉取可用模型"
                }
                autoComplete="off"
                className={`${FIELD_INPUT_CLS} pr-9`}
              />
              <button
                type="button"
                onClick={() => setShowKey((prev) => !prev)}
                aria-label={showKey ? "隐藏密钥" : "显示密钥"}
                className="absolute top-1/2 right-2.5 -translate-y-1/2 rounded p-0.5 text-muted transition-colors duration-150 hover:bg-hover hover:text-primary"
              >
                {showKey ? <EyeOff className="h-3.5 w-3.5" strokeWidth={1.5} /> : <Eye className="h-3.5 w-3.5" strokeWidth={1.5} />}
              </button>
            </div>
          </div>

          <div ref={dropdownRef} className="relative">
            <div className="mb-1.5 flex items-center justify-between gap-2">
              <label className="text-xs font-medium text-secondary">
                模型名称 <span className="text-bull">*</span>
              </label>
              <button
                type="button"
                disabled={modelsLoading || !effectiveKeyConfigured}
                onClick={() => {
                  setDropdownOpen(true);
                  void loadModels();
                }}
                className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap text-xs font-medium text-accent transition-colors duration-150 hover:text-accent-hover disabled:cursor-not-allowed disabled:opacity-40"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${modelsLoading ? "animate-spin" : ""}`}
                  strokeWidth={1.5}
                />
                <span>{modelsLoading ? "拉取中…" : "拉取模型"}</span>
              </button>
            </div>

            <div className="relative">
              <input
                type="text"
                value={quickModel}
                onFocus={() => {
                  if (models.length > 0) setDropdownOpen(true);
                }}
                onChange={(e) => {
                  setQuickModel(e.target.value);
                  if (models.length > 0) setDropdownOpen(true);
                }}
                placeholder="输入关键字搜索或直接填写模型名"
                autoComplete="off"
                className={`${FIELD_INPUT_CLS} pr-8`}
              />
              <button
                type="button"
                onClick={() => {
                  if (dropdownOpen) {
                    setDropdownOpen(false);
                    return;
                  }
                  if (models.length === 0 && effectiveKeyConfigured && !modelsLoading) {
                    void loadModels();
                  }
                  setDropdownOpen(true);
                }}
                aria-label="展开模型列表"
                className="absolute top-1/2 right-2 -translate-y-1/2 rounded p-0.5 text-muted transition-colors duration-150 hover:bg-hover hover:text-primary"
              >
                {modelsLoading ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" strokeWidth={1.5} />
                ) : (
                  <ChevronDown
                    className={`h-3.5 w-3.5 transition-transform duration-150 ${dropdownOpen ? "rotate-180 text-accent" : ""}`}
                  strokeWidth={1.5} />
                )}
              </button>

              {dropdownOpen && (
                <div className="absolute right-0 left-0 z-40 mt-1 overflow-hidden rounded-xl border border-strong bg-surface shadow-elevated">
                  {modelsLoading && models.length === 0 ? (
                    <div className="flex items-center gap-2 px-3 py-3 text-xs text-muted">
                      <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" strokeWidth={1.5} />
                      <span>正在拉取可用模型列表…</span>
                    </div>
                  ) : filteredModels.length > 0 ? (
                    <div className="max-h-52 overflow-y-auto py-1">
                      {filteredModels.map((mid) => {
                        const selected = mid === quickModel.trim();
                        return (
                          <button
                            key={mid}
                            type="button"
                            onClick={() => {
                              setQuickModel(mid);
                              setDropdownOpen(false);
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
                      {modelsMsg || "暂无拉取结果，可直接手动填写模型名"}
                    </div>
                  )}
                </div>
              )}
            </div>

            {modelsMsg && (
              <p
                className={`mt-1 truncate text-xs ${
                  modelsOk === false ? "text-bull" : "text-muted"
                }`}
                title={modelsMsg}
              >
                {modelsMsg}
              </p>
            )}
          </div>
        </div>

        <p className="text-xs leading-relaxed text-muted">
          深度思考模型、免费高速数据源（FtShare / 同花顺）可在稍后进入“系统设置”按需补充。
        </p>

        {probe && (
          <div
            className={`flex items-center justify-between gap-2 rounded-lg border px-3 py-2 text-xs ${
              probe.status === "ok"
                ? "border-bear/30 bg-bear-soft text-bear"
                : "border-bull/30 bg-bull-soft text-bull"
            }`}
          >
            <div className="flex min-w-0 items-center gap-2">
              {probe.status === "ok" ? (
                <CheckCircle2 className="h-3.5 w-3.5 shrink-0" strokeWidth={1.5} />
              ) : (
                <XCircle className="h-3.5 w-3.5 shrink-0" strokeWidth={1.5} />
              )}
              <span className="truncate">{probe.message}</span>
            </div>
            {(probe.ttft_ms !== null || probe.latency_ms !== null) && (
              <span className="mono shrink-0 text-xs font-medium opacity-90">
                {probe.ttft_ms !== null ? `首字 ${probe.ttft_ms}ms` : `${probe.latency_ms}ms`}
              </span>
            )}
          </div>
        )}

        <div className="flex items-center justify-between gap-2 border-t border-subtle pt-3.5">
          <button
            type="button"
            onClick={() => {
              onDismiss();
              navigate("/settings");
            }}
            className="whitespace-nowrap text-xs font-medium text-muted transition-colors duration-150 hover:text-accent"
          >
            完整设置
          </button>

          <div className="flex shrink-0 items-center gap-2">
            <button
              type="button"
              disabled={testMut.isPending || !effectiveKeyConfigured || !quickModel.trim()}
              onClick={() => {
                setFormError(null);
                setProbe(null);
                testMut.mutate();
              }}
              className="btn-secondary inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-medium disabled:opacity-45"
            >
              {testMut.isPending ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" strokeWidth={1.5} />
              ) : (
                <Activity className="h-3.5 w-3.5 text-muted" strokeWidth={1.5} />
              )}
              <span>测速</span>
            </button>

            <button
              type="submit"
              disabled={saveMut.isPending || !snapshot.db_configured}
              className="btn-primary inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-4 py-1.5 text-xs"
            >
              {saveMut.isPending && <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={1.5} />}
              <span>保存并开始</span>
            </button>
          </div>
        </div>
      </form>
    </Modal>
  );
}
