import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ArrowUpRight,
  Check,
  Clock,
  Compass,
  Pencil,
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  X,
} from "lucide-react";
import {
  approvePlaybook,
  createPlaybook,
  deleteMemory,
  deletePlaybook,
  distillPlaybook,
  feedbackPlaybook,
  getAutoSettleStatus,
  listMemories,
  listPlaybooks,
  reflectMemory,
  retirePlaybook,
  rollbackPlaybook,
  searchMemories,
  settleDueMemories,
  updateMemory,
  updatePlaybook,
} from "@/api/endpoints";
import type {
  AgentMemoryResponse,
  PlaybookRegime,
  PlaybookRuleResponse,
  PlaybookStatus,
} from "@/api/types";
import { MemoryStatusBadge, PlaybookStatusBadge, RatingBadge } from "@/components/Badges";
import { EmptyState, ErrorBanner, Modal, Select, Spinner } from "@/components/UiPrimitives";
import { SlidingTabs } from "@/components/VisualEffects";
import { formatDateShort, formatPct } from "@/lib/format";

const FIELD_CLS = "terminal-input w-full rounded-lg px-3 py-2 text-xs";

const RULE_LEFT_BAR: Record<PlaybookStatus, string> = {
  ACTIVE: "border-l-accent",
  DRAFT: "border-l-gold",
  RETIRED: "border-l-strong",
};

const ADVICE_OUTCOME_META: Record<string, { label: string; cls: string }> = {
  PROFIT: { label: "盈利达标", cls: "text-bull" },
  LOSS: { label: "出现亏损", cls: "text-bear" },
  BREAK_EVEN: { label: "窄幅持平", cls: "text-secondary" },
  WATCH_OBSERVED: { label: "空仓观望达标", cls: "text-accent" },
  MISSED_OPPORTUNITY: { label: "踏空错过", cls: "text-amber" },
  UNEXECUTED: { label: "未触发成交", cls: "text-muted" },
  INSUFFICIENT_DATA: { label: "行情数据不足", cls: "text-amber" },
};

const PROCESS_QUALITY_META: Record<string, { label: string; cls: string }> = {
  SOUND: { label: "决策过程严谨", cls: "border-bear/30 bg-bear-soft text-bear" },
  FLAWED: { label: "决策存在瑕疵", cls: "border-amber/30 bg-amber-soft text-amber" },
  INCONCLUSIVE: { label: "过程暂难定论", cls: "border-subtle bg-surface-2 text-muted" },
};

const VERDICT_META: Record<string, { label: string; cls: string }> = {
  FULFILLED: { label: "已兑现", cls: "border-bull/30 bg-bull-soft text-bull" },
  FALSIFIED: { label: "已证伪", cls: "border-bear/30 bg-bear-soft text-bear" },
  UNVERIFIABLE: { label: "待验证", cls: "border-subtle bg-surface-2 text-muted" },
};

const CAUSAL_CATEGORY_LABEL: Record<string, string> = {
  ANALYTICAL_JUDGMENT: "研判逻辑",
  INFORMATION_GAP: "信息缺口",
  EXECUTION_DEVIATION: "执行偏差",
  MARKET_CHANCE: "市场波动",
  UNATTRIBUTED: "暂难归因",
};

const CONFIDENCE_LABEL: Record<string, string> = {
  HIGH: "高置信",
  MEDIUM: "中置信",
  LOW: "低置信",
};

const TRIGGER_LABEL: Record<string, string> = {
  MATURITY: "观察期满结算",
  ACTUAL_LIQUIDATION: "实际清仓结算",
  STRATEGY_EXIT: "策略信号离场",
  STOP_LOSS_HIT: "触发止损结算",
  TARGET_PROFIT_HIT: "触达目标止盈",
};

type MemoryViewFilter = "ANALYZED" | "SETTLED" | "PENDING" | "ALL";

function formatAdviceOutcome(outcome: string | null | undefined): { label: string; cls: string } {
  if (!outcome) return { label: "未知", cls: "text-muted" };
  return (
    ADVICE_OUTCOME_META[outcome.toUpperCase()] ?? {
      label: outcome,
      cls: "text-secondary",
    }
  );
}

function cleanMetaTag(val: string | null | undefined): string {
  const s = (val ?? "").trim();
  if (!s || s.toUpperCase() === "UNKNOWN") return "";
  return s;
}

function extractMemoryPreview(m: AgentMemoryResponse): string {
  const outcomeNarrative = m.structured_analysis?.outcome_evaluation?.narrative?.trim();
  if (outcomeNarrative) return outcomeNarrative;
  const adviceNarrative = m.advice_result?.narrative?.trim();
  if (adviceNarrative) return adviceNarrative;
  if (m.summary) {
    return m.summary.replace(/^【[^】]+】[^\n]*\n?/, "").trim() || m.summary;
  }
  return `观察期 ${m.start_date} → ${m.due_date}（${m.observation_days} 交易日）`;
}

function returnTextColor(val: number | string | null | undefined): string {
  if (val === null || val === undefined || val === "") return "text-muted";
  const num = typeof val === "number" ? val : Number(val);
  if (!Number.isFinite(num) || num === 0) return "text-secondary";
  return num > 0 ? "text-bull" : "text-bear";
}

const REGIME_META: Record<PlaybookRegime, { label: string; cls: string }> = {
  ALL: { label: "全行情", cls: "border-subtle bg-surface-2 text-secondary" },
  BULLISH: { label: "牛市", cls: "border-bull/30 bg-bull-soft text-bull" },
  NEUTRAL: { label: "震荡", cls: "border-amber/30 bg-amber-soft text-amber" },
  BEARISH: { label: "熊市", cls: "border-bear/30 bg-bear-soft text-bear" },
};

function formatRuleScope(scope: string): string {
  const s = scope.trim();
  if (!s || s.toUpperCase() === "ALL") return "通用（全部标的）";
  return s;
}

function PlaybookCharterCard({
  rule,
  busy,
  onApprove,
  onRetire,
  onRollback,
  onFeedback,
  onEdit,
  onDelete,
}: {
  rule: PlaybookRuleResponse;
  busy: boolean;
  onApprove: () => void;
  onRetire: () => void;
  onRollback: () => void;
  onFeedback: (helpful: boolean) => void;
  onEdit: () => void;
  onDelete: () => void;
}) {
  const totalFeedback = rule.helpful_count + rule.contradicted_count;
  const helpfulRatio =
    totalFeedback > 0 ? Math.round((rule.helpful_count / totalFeedback) * 100) : 0;
  const contradictedRatio = totalFeedback > 0 ? 100 - helpfulRatio : 0;
  const isRetired = rule.status === "RETIRED";

  return (
    <article
      className={`flex flex-col justify-between border-b border-subtle border-l-2 pb-5 pl-4 transition-opacity duration-150 ${RULE_LEFT_BAR[rule.status]} ${
        isRetired ? "opacity-70 hover:opacity-100" : ""
      }`}
    >
      <div className="flex flex-1 flex-col justify-between">
        <div>
          {/* 准则头部：编号、版本、状态与操作 */}
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="mono text-sm font-semibold text-accent">{rule.rule_id}</span>
              <span className="mono text-xs font-medium text-muted">v{rule.version}</span>
              <PlaybookStatusBadge status={rule.status} />
            </div>

            <div className="flex flex-wrap items-center gap-1 text-xs">
              {rule.status === "DRAFT" && (
                <button
                  type="button"
                  disabled={busy}
                  onClick={onApprove}
                  className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md border border-bear/35 bg-bear-soft px-2 py-0.5 font-medium text-bear transition-colors duration-150 hover:border-bear/65 disabled:opacity-50"
                >
                  <Check className="h-3 w-3" strokeWidth={1.5} />
                  <span>审批启用</span>
                </button>
              )}

              {rule.status === "ACTIVE" && (
                <button
                  type="button"
                  disabled={busy}
                  onClick={onRetire}
                  className="shrink-0 whitespace-nowrap rounded-md px-2 py-0.5 font-medium text-amber transition-colors duration-150 hover:bg-amber-soft disabled:opacity-50"
                >
                  淘汰
                </button>
              )}

              <button
                type="button"
                disabled={busy}
                onClick={onRollback}
                title="回滚至上一版本"
                className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-md px-2 py-0.5 text-muted transition-colors duration-150 hover:bg-hover hover:text-primary disabled:opacity-50"
              >
                <RotateCcw className="h-3 w-3" strokeWidth={1.5} />
                <span>回滚</span>
              </button>

              <button
                type="button"
                onClick={onEdit}
                title="编辑准则"
                aria-label="编辑准则"
                className="rounded-md p-1 text-muted transition-colors duration-150 hover:bg-hover hover:text-primary"
              >
                <Pencil className="h-3.5 w-3.5" strokeWidth={1.5} />
              </button>

              <button
                type="button"
                disabled={busy}
                onClick={onDelete}
                title="删除准则"
                aria-label="删除准则"
                className="rounded-md p-1 text-muted transition-colors duration-150 hover:bg-bull-soft hover:text-bull disabled:opacity-50"
              >
                <Trash2 className="h-3.5 w-3.5" strokeWidth={1.5} />
              </button>
            </div>
          </div>

          {/* 适用行情与范围 */}
          <div className="mt-2 flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs">
            {(() => {
              const regime = REGIME_META[rule.applicable_regime] ?? REGIME_META.ALL;
              return (
                <span
                  className={`inline-flex items-center rounded-md border px-2 py-0.5 text-xs font-medium ${regime.cls}`}
                >
                  {regime.label}
                </span>
              );
            })()}
            <span className="inline-flex items-center gap-1 text-secondary">
              <Compass className="h-3.5 w-3.5 text-muted" strokeWidth={1.5} />
              <span>{formatRuleScope(rule.applicable_scope)}</span>
            </span>
            {rule.source_memory_ids.length > 0 && (
              <span className="mono text-xs text-muted">
                · 溯源 {rule.source_memory_ids.length} 条记忆
              </span>
            )}
          </div>

          {/* 准则正文 */}
          <p className="selectable mt-3 text-sm leading-[1.72] font-medium text-primary">
            {rule.rule_text}
          </p>

          {/* 推导依据与失效条件 */}
          {(rule.rationale || rule.invalidation_conditions.length > 0) && (
            <div className="mt-2.5 space-y-1 text-xs leading-relaxed text-secondary">
              {rule.rationale && (
                <p className="selectable">
                  <span className="font-medium text-muted">依据：</span>
                  {rule.rationale}
                </p>
              )}
              {rule.invalidation_conditions.length > 0 && (
                <p>
                  <span className="font-medium text-gold">失效边界：</span>
                  {rule.invalidation_conditions.join("；")}
                </p>
              )}
            </div>
          )}
        </div>

        {/* 底部双色有效/证伪进度条与行内反馈 */}
        <div className="mt-4 space-y-2 pt-2 text-xs">
          <div className="flex items-center justify-between gap-2 text-xs">
            {totalFeedback > 0 ? (
              <span className="mono text-secondary">
                有效 <strong className="font-semibold text-bear">{rule.helpful_count}</strong>
                <span className="mx-1.5 text-muted">/</span>
                证伪 <strong className="font-semibold text-bull">{rule.contradicted_count}</strong>
                <span className="ml-1.5 text-muted">({helpfulRatio}%)</span>
              </span>
            ) : (
              <span className="text-muted">待实盘验证</span>
            )}

            <span className="mono text-muted">
              {rule.effective_at
                ? `生效 ${formatDateShort(rule.effective_at)}`
                : `更新 ${formatDateShort(rule.updated_at)}`}
            </span>
          </div>

          <div className="flex items-center justify-between gap-3">
            <div
              className="flex h-1.5 flex-1 overflow-hidden rounded-full bg-surface-2"
              title={
                totalFeedback > 0
                  ? `有效 ${rule.helpful_count} 次 (${helpfulRatio}%) / 证伪 ${rule.contradicted_count} 次`
                  : "暂无实盘验证反馈"
              }
            >
              {totalFeedback > 0 && (
                <>
                  <div
                    className="h-full bg-bear"
                    style={{ width: `${helpfulRatio}%` }}
                  />
                  <div
                    className="h-full bg-bull"
                    style={{ width: `${contradictedRatio}%` }}
                  />
                </>
              )}
            </div>

            {rule.status === "ACTIVE" && (
              <div className="flex shrink-0 items-center gap-1.5">
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => onFeedback(true)}
                  className="inline-flex items-center gap-1 whitespace-nowrap rounded-md border border-subtle bg-surface px-2 py-0.5 text-xs font-medium text-secondary transition-colors duration-150 hover:border-bear/45 hover:bg-bear-soft hover:text-bear disabled:opacity-50"
                >
                  <ThumbsUp className="h-3 w-3" strokeWidth={1.5} />
                  <span>有效</span>
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => onFeedback(false)}
                  className="inline-flex items-center gap-1 whitespace-nowrap rounded-md border border-subtle bg-surface px-2 py-0.5 text-xs font-medium text-secondary transition-colors duration-150 hover:border-bull/45 hover:bg-bull-soft hover:text-bull disabled:opacity-50"
                >
                  <ThumbsDown className="h-3 w-3" strokeWidth={1.5} />
                  <span>证伪</span>
                </button>
              </div>
            )}
          </div>
        </div>
      </div>
    </article>
  );
}

export function MemoryPage() {
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [tab, setTab] = useState<"memory" | "playbook">("memory");

  const [memView, setMemView] = useState<MemoryViewFilter>("ANALYZED");
  const [didInitView, setDidInitView] = useState(false);
  const [selectedMemoryId, setSelectedMemoryId] = useState<string | null>(null);
  const [memSearchText, setMemSearchText] = useState("");
  const [editingMem, setEditingMem] = useState<AgentMemoryResponse | null>(null);
  const [memSummaryDraft, setMemSummaryDraft] = useState("");
  const [memNotice, setMemNotice] = useState<{
    tone: "info" | "success" | "warn";
    text: string;
  } | null>(null);

  const trimmedSearch = memSearchText.trim();
  const isCodeQuery = /^\d{1,6}$/.test(trimmedSearch);

  const memListQuery = useQuery({
    queryKey: ["memories", "list", "all"],
    queryFn: () => listMemories({ limit: 200, offset: 0 }),
    enabled: tab === "memory",
  });

  const memSearchQuery = useQuery({
    queryKey: ["memories", "search", trimmedSearch],
    queryFn: () => searchMemories({ q: trimmedSearch, limit: 20 }),
    enabled: tab === "memory" && Boolean(trimmedSearch) && !isCodeQuery,
  });

  const autoSettleStatusQuery = useQuery({
    queryKey: ["memories", "auto-settle"],
    queryFn: getAutoSettleStatus,
    retry: 1,
  });

  const batchSettleMut = useMutation({
    mutationFn: () =>
      settleDueMemories({
        limit: 50,
        auto_reflect: true,
        auto_approve_playbook: autoSettleStatusQuery.data?.auto_approve_playbook ?? false,
      }),
    onSuccess: (res) => {
      void queryClient.invalidateQueries({ queryKey: ["memories"] });
      void queryClient.invalidateQueries({ queryKey: ["playbooks"] });
      if (res.settled_count > 0) {
        const distillText =
          res.distilled_playbook_rule_ids.length > 0
            ? `，提炼准则 ${res.distilled_playbook_rule_ids.length} 条`
            : "";
        setMemNotice({
          tone: "success",
          text: `共扫描 ${res.scanned_count} 条，完成结算 ${res.settled_count} 条，生成深度复盘 ${res.reflected_memory_ids.length} 条${distillText}。`,
        });
      } else if (res.skipped_not_due > 0) {
        setMemNotice({
          tone: "info",
          text: `已扫描 ${res.scanned_count} 条观察中记录，当前均未到期且未触发止损/止盈或清仓条件。`,
        });
      } else {
        setMemNotice({
          tone: "info",
          text: "当前暂无待结算的观察记录。",
        });
      }
    },
  });

  const settleOneMut = useMutation({
    mutationFn: (mem: AgentMemoryResponse) =>
      settleDueMemories({
        memory_id: mem.id,
        limit: 1,
        auto_reflect: true,
        auto_distill: false,
      }).then((res) => ({
        mem,
        res,
      })),
    onSuccess: ({ mem, res }) => {
      void queryClient.invalidateQueries({ queryKey: ["memories"] });
      if (res.settled_count > 0) {
        const reflected = res.reflected_memory_ids.includes(mem.id);
        setMemNotice({
          tone: "success",
          text: `${mem.stock_code} 已满足结算条件并完成结算${reflected ? "与深度复盘" : ""}。`,
        });
      } else if (res.skipped_not_due > 0) {
        setMemNotice({
          tone: "info",
          text: `${mem.stock_code} 观察期至 ${mem.due_date}，当前未触发止损/止盈或实际清仓条件，继续观察。`,
        });
      } else if (res.insufficient_data_count > 0) {
        setMemNotice({
          tone: "warn",
          text: `${mem.stock_code} 观察期行情数据暂不足，未能完成结算。`,
        });
      } else {
        setMemNotice({
          tone: "info",
          text: `${mem.stock_code} 当前已非观察中状态，无需重复结算。`,
        });
      }
    },
  });

  const reflectOneMut = useMutation({
    mutationFn: (id: string) => reflectMemory(id),
    onSuccess: () => {
      setMemNotice({ tone: "success", text: "已完成深度复盘生成。" });
      void queryClient.invalidateQueries({ queryKey: ["memories"] });
    },
  });

  const updateMemMut = useMutation({
    mutationFn: () => updateMemory(editingMem!.id, { summary: memSummaryDraft }),
    onSuccess: () => {
      setEditingMem(null);
      setMemNotice({ tone: "success", text: "反思摘要纠偏已保存。" });
      void queryClient.invalidateQueries({ queryKey: ["memories"] });
    },
  });

  const deleteMemMut = useMutation({
    mutationFn: (id: string) => deleteMemory(id),
    onSuccess: () => {
      setMemNotice({ tone: "info", text: "已删除该条反思记忆。" });
      void queryClient.invalidateQueries({ queryKey: ["memories"] });
    },
  });

  const [pbStatusFilter, setPbStatusFilter] = useState<PlaybookStatus | "">("");
  const [pbAsOf, setPbAsOf] = useState("");
  const [pbModalOpen, setPbModalOpen] = useState(false);
  const [editingPb, setEditingPb] = useState<PlaybookRuleResponse | null>(null);
  const [pbText, setPbText] = useState("");
  const [pbScope, setPbScope] = useState("ALL");
  const [pbRegime, setPbRegime] = useState<PlaybookRegime>("ALL");
  const [pbInvalidation, setPbInvalidation] = useState("");
  const [pbRationale, setPbRationale] = useState("");

  const pbListQuery = useQuery({
    queryKey: ["playbooks", "list", pbStatusFilter, pbAsOf],
    queryFn: () =>
      listPlaybooks({
        status: pbStatusFilter || undefined,
        as_of: pbAsOf ? new Date(pbAsOf).toISOString() : undefined,
      }),
    enabled: tab === "playbook",
  });

  const distillMut = useMutation({
    mutationFn: () => distillPlaybook({ auto_approve: false }),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: ["playbooks"] }),
  });

  const savePbMut = useMutation({
    mutationFn: () => {
      const invalidationList = pbInvalidation
        .split(/[\n；;]+/)
        .map((s) => s.trim())
        .filter(Boolean);
      return editingPb
        ? updatePlaybook(editingPb.id, {
            rule_text: pbText,
            applicable_scope: pbScope,
            applicable_regime: pbRegime,
            invalidation_conditions: invalidationList,
            rationale: pbRationale || undefined,
          })
        : createPlaybook({
            rule_text: pbText,
            applicable_scope: pbScope,
            applicable_regime: pbRegime,
            invalidation_conditions: invalidationList,
            rationale: pbRationale || undefined,
          });
    },
    onSuccess: () => {
      setPbModalOpen(false);
      setEditingPb(null);
      setPbText("");
      setPbRegime("ALL");
      setPbInvalidation("");
      setPbRationale("");
      void queryClient.invalidateQueries({ queryKey: ["playbooks"] });
    },
  });

  const pbActionMut = useMutation({
    mutationFn: async (act: {
      kind: "approve" | "retire" | "rollback" | "delete" | "up" | "down";
      id: string;
    }) => {
      if (act.kind === "approve") return approvePlaybook(act.id);
      if (act.kind === "retire") return retirePlaybook(act.id);
      if (act.kind === "rollback") return rollbackPlaybook(act.id);
      if (act.kind === "up") return feedbackPlaybook(act.id, true);
      if (act.kind === "down") return feedbackPlaybook(act.id, false);
      return deletePlaybook(act.id);
    },
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: ["playbooks"] }),
  });

  const searchMatchMap = useMemo(() => {
    const map = new Map<string, string[]>();
    for (const item of memSearchQuery.data?.items ?? []) {
      map.set(item.memory.id, item.match_reasons);
    }
    return map;
  }, [memSearchQuery.data]);

  const allMemories = memListQuery.data ?? [];

  const memCounts = useMemo(() => {
    let analyzed = 0;
    let settled = 0;
    let pending = 0;
    for (const m of allMemories) {
      if (m.status === "SETTLED") {
        settled += 1;
        if (m.reflection_type === "ANALYZED") analyzed += 1;
      } else if (m.status === "PENDING") {
        pending += 1;
      }
    }
    return { analyzed, settled, pending, total: allMemories.length };
  }, [allMemories]);

  // 首次加载时若尚无深度复盘记录，自动回退到已结算或全部视图
  useEffect(() => {
    if (didInitView || memListQuery.isLoading || !memListQuery.data) return;
    setDidInitView(true);
    if (memCounts.analyzed === 0) {
      setMemView(memCounts.settled > 0 ? "SETTLED" : "ALL");
    }
  }, [didInitView, memListQuery.isLoading, memListQuery.data, memCounts]);

  const displayedMemories: AgentMemoryResponse[] = useMemo(() => {
    if (trimmedSearch && !isCodeQuery) {
      return (memSearchQuery.data?.items ?? []).map((i) => i.memory);
    }
    let list = allMemories;
    if (memView === "ANALYZED") {
      list = list.filter((m) => m.status === "SETTLED" && m.reflection_type === "ANALYZED");
    } else if (memView === "SETTLED") {
      list = list.filter((m) => m.status === "SETTLED");
    } else if (memView === "PENDING") {
      list = list.filter((m) => m.status === "PENDING");
    }
    if (isCodeQuery && trimmedSearch) {
      list = list.filter((m) => m.stock_code.includes(trimmedSearch));
    }
    return list;
  }, [allMemories, memView, trimmedSearch, isCodeQuery, memSearchQuery.data]);

  const selectedMemory = useMemo(() => {
    if (displayedMemories.length === 0) return null;
    if (selectedMemoryId) {
      const found = displayedMemories.find((m) => m.id === selectedMemoryId);
      if (found) return found;
    }
    return displayedMemories[0];
  }, [displayedMemories, selectedMemoryId]);

  const playbookStats = useMemo(() => {
    const list = pbListQuery.data ?? [];
    let active = 0;
    let draft = 0;
    for (const r of list) {
      if (r.status === "ACTIVE") active += 1;
      else if (r.status === "DRAFT") draft += 1;
    }
    return { total: list.length, active, draft };
  }, [pbListQuery.data]);

  const memoryError = (memListQuery.error ??
    memSearchQuery.error ??
    batchSettleMut.error ??
    settleOneMut.error ??
    reflectOneMut.error ??
    updateMemMut.error ??
    deleteMemMut.error) as Error | null;

  return (
    <div className="mx-auto max-w-[1440px] space-y-6 px-4 py-6 sm:px-8">
      {/* 页头 */}
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="editorial-title text-2xl">记忆与准则</h1>
          <p className="mt-1 text-xs text-muted">
            追踪历史研判的到期复盘，沉淀经实盘验证的个人投资准则
          </p>
        </div>

        <SlidingTabs
          ariaLabel="记忆与准则切换"
          variant="brass"
          value={tab}
          onChange={setTab}
          options={[
            { value: "memory", label: "反思记忆" },
            { value: "playbook", label: "投资准则" },
          ]}
        />
      </header>

      {/* 反思记忆：左列表 + 右详情主从分栏 */}
      {tab === "memory" && (
        <div className="space-y-4">
          {/* 顶部紧凑视图切换与搜索条 */}
          <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-subtle pb-3">
            <div className="flex w-full flex-wrap items-center gap-2 sm:w-auto">
              <div
                role="tablist"
                aria-label="记忆分组视图"
                className="inline-flex items-center gap-1 rounded-lg bg-surface-2/80 p-0.5 text-xs"
              >
                {(
                  [
                    { key: "ANALYZED", label: "深度复盘", count: memCounts.analyzed },
                    { key: "SETTLED", label: "已结算", count: memCounts.settled },
                    { key: "PENDING", label: "观察中", count: memCounts.pending },
                    { key: "ALL", label: "全部", count: memCounts.total },
                  ] as const
                ).map((item) => {
                  const active = memView === item.key && !(trimmedSearch && !isCodeQuery);
                  return (
                    <button
                      key={item.key}
                      type="button"
                      role="tab"
                      aria-selected={active}
                      onClick={() => {
                        setMemView(item.key);
                        if (trimmedSearch && !isCodeQuery) setMemSearchText("");
                      }}
                      className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 font-medium transition-colors duration-150 ${
                        active
                          ? "bg-surface text-primary shadow-card"
                          : "text-muted hover:text-primary"
                      }`}
                    >
                      <span>{item.label}</span>
                      <span
                        className={`mono text-xs ${active ? "text-accent" : "text-muted"}`}
                      >
                        {item.count}
                      </span>
                    </button>
                  );
                })}
              </div>

              <div className="flex h-8 w-full items-center gap-2 rounded-lg border border-strong bg-input px-3 transition-[border-color,box-shadow] duration-150 hover:border-accent/40 focus-within:border-accent focus-within:ring-2 focus-within:ring-accent/15 sm:w-64">
                <Search className="h-4 w-4 shrink-0 text-muted" strokeWidth={1.5} />
                <input
                  type="text"
                  value={memSearchText}
                  onChange={(e) => setMemSearchText(e.target.value)}
                  placeholder="代码或关键词检索"
                  className="w-full min-w-0 bg-transparent text-xs text-primary placeholder:text-muted focus:outline-none"
                />
                {memSearchText && (
                  <button
                    type="button"
                    onClick={() => setMemSearchText("")}
                    aria-label="清除搜索"
                    className="rounded p-0.5 text-muted transition-colors duration-150 hover:bg-hover hover:text-primary"
                  >
                    <X className="h-3.5 w-3.5" strokeWidth={1.5} />
                  </button>
                )}
              </div>
            </div>

            <button
              type="button"
              onClick={() => batchSettleMut.mutate()}
              disabled={batchSettleMut.isPending}
              title="立即手动扫描一次到期或触线的观察记录（日常盘后也会按设置自动执行）"
              className="btn-secondary inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-medium"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 text-muted ${batchSettleMut.isPending ? "animate-spin text-accent" : ""}`}
              strokeWidth={1.5} />
              <span>{batchSettleMut.isPending ? "结算中…" : "立即结算到期项"}</span>
            </button>
          </div>

          {memNotice && (
            <div
              className={`flex items-center justify-between gap-3 rounded-xl border px-4 py-2.5 text-xs font-medium ${
                memNotice.tone === "success"
                  ? "border-bear/30 bg-bear-soft text-bear"
                  : memNotice.tone === "warn"
                    ? "border-amber/35 bg-amber-soft text-amber"
                    : "border-accent/25 bg-accent-soft text-accent"
              }`}
            >
              <span>{memNotice.text}</span>
              <button
                type="button"
                onClick={() => setMemNotice(null)}
                aria-label="关闭提示"
                className="rounded p-0.5 opacity-75 transition-opacity hover:opacity-100"
              >
                <X className="h-3.5 w-3.5" strokeWidth={1.5} />
              </button>
            </div>
          )}

          {memoryError && <ErrorBanner message={memoryError.message} />}
          {(memListQuery.isLoading || memSearchQuery.isLoading) && (
            <Spinner label="加载反思记录…" />
          )}

          {!memListQuery.isLoading && !memSearchQuery.isLoading && displayedMemories.length === 0 ? (
            <EmptyState
              title="暂无匹配的反思记忆"
              description="切换分组标签或调整搜索关键词查看历史复盘记录"
            />
          ) : (
            <div className="grid grid-cols-1 gap-6 lg:h-[calc(100vh-216px)] lg:min-h-[540px] lg:grid-cols-[344px_minmax(0,1fr)] lg:gap-0">
              {/* 左侧紧凑主列表 */}
              <aside className="flex flex-col overflow-hidden lg:border-r lg:border-subtle lg:pr-4">
                <div className="max-h-[420px] divide-y divide-subtle/65 overflow-y-auto pr-1 lg:max-h-none lg:flex-1">
                  {displayedMemories.map((m) => {
                    const isSelected = selectedMemory?.id === m.id;
                    const retNum =
                      m.advice_result?.simulated_return_pct != null
                        ? Number(m.advice_result.simulated_return_pct)
                        : null;
                    const industry = cleanMetaTag(m.industry);
                    const outcome = m.advice_result
                      ? formatAdviceOutcome(m.advice_result.outcome)
                      : null;

                    return (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => setSelectedMemoryId(m.id)}
                        className={`group relative flex w-full flex-col gap-1.5 px-3 py-3 text-left transition-colors duration-150 ${
                          isSelected
                            ? "bg-accent-soft/55"
                            : "hover:bg-hover/55"
                        }`}
                      >
                        {isSelected && (
                          <span
                            aria-hidden="true"
                            className="absolute inset-y-2 left-0 w-0.5 rounded-r bg-accent"
                          />
                        )}

                        {/* 第一行：代码 + 行业 + 涨跌收益 */}
                        <div className="flex items-baseline justify-between gap-2">
                          <div className="flex min-w-0 items-baseline gap-2">
                            <span className="mono text-sm font-semibold text-primary">
                              {m.stock_code}
                            </span>
                            {industry && (
                              <span className="truncate text-xs text-muted">{industry}</span>
                            )}
                          </div>

                          {m.status === "PENDING" ? (
                            <span className="shrink-0 text-xs font-medium text-accent">
                              观察中
                            </span>
                          ) : retNum !== null && Number.isFinite(retNum) ? (
                            <span
                              className={`mono shrink-0 text-xs font-semibold ${returnTextColor(retNum)}`}
                            >
                              {formatPct(retNum, true)}
                            </span>
                          ) : (
                            <span className="shrink-0 text-xs text-muted">—</span>
                          )}
                        </div>

                        {/* 第二行：评级 + 判定/类型 + 日期 */}
                        <div className="flex items-center justify-between gap-2 text-xs">
                          <div className="flex min-w-0 items-center gap-1.5">
                            {m.rating && <RatingBadge rating={m.rating} />}
                            {m.reflection_type === "ANALYZED" && (
                              <span className="font-medium text-gold">深度</span>
                            )}
                            {m.status !== "PENDING" && outcome && (
                              <span className={`truncate font-medium ${outcome.cls}`}>
                                {outcome.label}
                              </span>
                            )}
                          </div>
                          <span className="mono shrink-0 text-muted">{m.start_date}</span>
                        </div>

                        {/* 第三行：1 行精简摘要 */}
                        <p className="line-clamp-1 text-xs leading-snug text-muted">
                          {extractMemoryPreview(m)}
                        </p>
                      </button>
                    );
                  })}
                </div>
              </aside>

              {/* 右侧无框平铺详情阅读区 */}
              <section className="min-w-0 lg:overflow-y-auto lg:pl-8 lg:pr-4">
                {selectedMemory && (() => {
                  const m = selectedMemory;
                  const matchReasons = searchMatchMap.get(m.id);
                  const sa = m.structured_analysis;
                  const lessons = sa?.reusable_lessons ?? [];
                  const reviews = sa?.judgment_reviews ?? [];
                  const hypotheses = sa?.causal_hypotheses ?? [];
                  const limitations = m.evidence_limitations.length > 0
                    ? m.evidence_limitations
                    : (sa?.evidence_limitations ?? []);
                  const retNum =
                    m.advice_result?.simulated_return_pct != null
                      ? Number(m.advice_result.simulated_return_pct)
                      : null;
                  const excessNum =
                    m.advice_result?.excess_return_pct != null
                      ? Number(m.advice_result.excess_return_pct)
                      : null;
                  const ddNum =
                    m.advice_result?.max_drawdown_pct != null
                      ? Number(m.advice_result.max_drawdown_pct)
                      : null;
                  const outcome = m.advice_result
                    ? formatAdviceOutcome(m.advice_result.outcome)
                    : null;
                  const procMeta = sa?.process_evaluation?.process_quality
                    ? PROCESS_QUALITY_META[sa.process_evaluation.process_quality.toUpperCase()]
                    : null;
                  const triggerLabel =
                    m.status !== "PENDING" && m.advice_result?.settlement_trigger
                      ? (TRIGGER_LABEL[m.advice_result.settlement_trigger.toUpperCase()] ??
                        m.advice_result.settlement_trigger)
                      : null;
                  const metaParts = [
                    cleanMetaTag(m.industry),
                    cleanMetaTag(m.strategy),
                    `${m.start_date} → ${m.due_date}（${m.observation_days} 交易日）`,
                    triggerLabel,
                  ].filter(Boolean);

                  return (
                    <article className="space-y-6 pb-8">
                      {/* 详情页头：第一行固定左标题+右操作栏，第二行通栏元信息 */}
                      <header className="space-y-2 border-b border-subtle pb-4">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-2">
                            <h2 className="mono text-xl leading-none font-semibold text-primary">
                              {m.stock_code}
                            </h2>
                            {m.rating && <RatingBadge rating={m.rating} />}
                            <MemoryStatusBadge status={m.status} />
                            {m.reflection_type === "ANALYZED" && (
                              <span className="rounded-md border border-gold/30 bg-gold-soft px-2 py-1 text-xs font-medium leading-none text-gold">
                                深度复盘
                              </span>
                            )}
                          </div>

                          {/* 固定右上角操作栏 */}
                          <div className="flex shrink-0 items-center gap-1.5 text-xs">
                            {m.decision_id && (
                              <button
                                type="button"
                                onClick={() => navigate(`/reports/${m.decision_id}`)}
                                className="inline-flex items-center gap-1 whitespace-nowrap rounded-md px-2 py-1 font-medium text-accent transition-colors duration-150 hover:bg-accent-soft"
                              >
                                <span>原报告</span>
                                <ArrowUpRight className="h-3.5 w-3.5" strokeWidth={1.5} />
                              </button>
                            )}
                            {m.status === "PENDING" && (() => {
                              const isDue = new Date(m.due_at).getTime() <= Date.now();
                              return (
                                <button
                                  type="button"
                                  disabled={settleOneMut.isPending}
                                  onClick={() => settleOneMut.mutate(m)}
                                  title={
                                    isDue
                                      ? "观察期已满，拉取行情执行结算"
                                      : `观察期至 ${m.due_date}，检查当前是否已触发止损/止盈或实际清仓条件（未触发则继续观察）`
                                  }
                                  className="whitespace-nowrap rounded-md border border-accent/35 bg-accent-soft px-2.5 py-1 font-medium text-accent transition-colors duration-150 hover:border-accent/65 disabled:opacity-50"
                                >
                                  {settleOneMut.isPending
                                    ? "检查中…"
                                    : isDue
                                      ? "立即结算"
                                      : "检查触发条件"}
                                </button>
                              );
                            })()}
                            {m.status === "SETTLED" && m.decision_id && m.reflection_type !== "ANALYZED" && (
                              <button
                                type="button"
                                disabled={reflectOneMut.isPending}
                                onClick={() => reflectOneMut.mutate(m.id)}
                                title="对未自动触发深度复盘阈值的单条结算记录手动补写深度复盘"
                                className="whitespace-nowrap rounded-md border border-gold/40 bg-gold-soft px-2.5 py-1 font-medium text-gold transition-colors duration-150 hover:border-gold/75 disabled:opacity-50"
                              >
                                {reflectOneMut.isPending ? "生成中…" : "补充深度复盘"}
                              </button>
                            )}
                            <button
                              type="button"
                              onClick={() => {
                                setEditingMem(m);
                                setMemSummaryDraft(m.summary ?? "");
                              }}
                              title="人工纠偏反思摘要"
                              className="inline-flex items-center gap-1 whitespace-nowrap rounded-md px-2 py-1 text-muted transition-colors duration-150 hover:bg-hover hover:text-primary"
                            >
                              <Pencil className="h-3.5 w-3.5" strokeWidth={1.5} />
                              <span>纠偏</span>
                            </button>
                            <button
                              type="button"
                              disabled={deleteMemMut.isPending}
                              onClick={() => deleteMemMut.mutate(m.id)}
                              title="删除该条记忆"
                              className="inline-flex items-center gap-1 whitespace-nowrap rounded-md px-2 py-1 text-muted transition-colors duration-150 hover:bg-bull-soft hover:text-bull disabled:opacity-50"
                            >
                              <Trash2 className="h-3.5 w-3.5" strokeWidth={1.5} />
                              <span>删除</span>
                            </button>
                          </div>
                        </div>

                        <p className="text-xs text-muted">{metaParts.join(" · ")}</p>
                      </header>

                      {/* 语义检索命中依据 */}
                      {matchReasons && matchReasons.length > 0 && (
                        <div className="flex flex-wrap items-center gap-1.5 text-xs">
                          <span className="text-muted">检索命中：</span>
                          {matchReasons.map((reason, idx) => (
                            <span
                              key={idx}
                              className="rounded-md border border-accent/25 bg-accent-soft px-2 py-0.5 text-accent"
                            >
                              {reason}
                            </span>
                          ))}
                        </div>
                      )}

                      {/* 观察期核心表现指标（已结算条目） */}
                      {m.status !== "PENDING" && m.advice_result && (
                        <div className="grid grid-cols-2 gap-y-4 border-b border-subtle pb-5 sm:grid-cols-4 sm:gap-x-6">
                          <div>
                            <div className="text-xs text-muted">观察期收益</div>
                            <div
                              className={`mono mt-1 text-xl font-semibold ${returnTextColor(retNum)}`}
                            >
                              {retNum !== null && Number.isFinite(retNum)
                                ? formatPct(retNum, true)
                                : "—"}
                            </div>
                          </div>

                          <div>
                            <div className="text-xs text-muted">相对超额（vs 沪深300）</div>
                            <div
                              className={`mono mt-1 text-xl font-semibold ${returnTextColor(excessNum)}`}
                            >
                              {excessNum !== null && Number.isFinite(excessNum)
                                ? formatPct(excessNum, true)
                                : "—"}
                            </div>
                          </div>

                          <div>
                            <div className="text-xs text-muted">观察期最大回撤</div>
                            <div className="mono mt-1 text-xl font-semibold text-secondary">
                              {ddNum !== null && Number.isFinite(ddNum) ? formatPct(ddNum) : "—"}
                            </div>
                          </div>

                          <div>
                            <div className="text-xs text-muted">结果判定</div>
                            <div
                              className={`mt-1.5 text-sm font-semibold ${outcome?.cls ?? "text-primary"}`}
                            >
                              {outcome?.label ?? "—"}
                            </div>
                          </div>
                        </div>
                      )}

                      {/* 待结算观察态 */}
                      {m.status === "PENDING" && (
                        <div className="space-y-3 py-2">
                          <div className="inline-flex items-center gap-2 text-xs font-medium text-accent">
                            <Clock className="h-4 w-4" strokeWidth={1.5} />
                            <span>
                              观察跟踪中：{m.start_date} 至 {m.due_date}（共 {m.observation_days} 个交易日）
                            </span>
                          </div>
                          <p className="text-sm leading-[1.7] text-secondary">
                            该研判尚未到达观察期截止日，系统会在盘后自动检测到期或提前触发止损/止盈条件，并生成收益结算与复盘结论。你也可以点击右上角“立即结算”手动核验当前阶段表现。
                          </p>
                        </div>
                      )}

                      {/* 深度复盘结构化正文 */}
                      {sa ? (
                        <div className="space-y-6">
                          {/* 结果与过程复盘 */}
                          <section className="space-y-3">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <h3 className="text-sm font-semibold text-primary">复盘结论</h3>
                              {procMeta && (
                                <span
                                  className={`rounded-md border px-2 py-0.5 text-xs font-medium ${procMeta.cls}`}
                                >
                                  {procMeta.label}
                                </span>
                              )}
                            </div>

                            {sa.outcome_evaluation?.narrative && (
                              <p className="selectable text-sm leading-[1.78] text-primary">
                                {sa.outcome_evaluation.narrative}
                              </p>
                            )}
                            {sa.process_evaluation?.narrative && (
                              <p className="selectable text-sm leading-[1.75] text-secondary">
                                {sa.process_evaluation.narrative}
                              </p>
                            )}
                          </section>

                          {/* 可复用经验教训 */}
                          {lessons.length > 0 && (
                            <section className="space-y-3 border-t border-subtle pt-5">
                              <h3 className="text-sm font-semibold text-primary">
                                可复用经验（{lessons.length}）
                              </h3>
                              <ul className="space-y-3.5">
                                {lessons.map((item, idx) => {
                                  const confLabel =
                                    CONFIDENCE_LABEL[(item.confidence ?? "").toUpperCase()] ??
                                    item.confidence;
                                  return (
                                    <li
                                      key={idx}
                                      className="border-l-2 border-gold/60 pl-3.5"
                                    >
                                      <p className="selectable text-sm leading-[1.7] font-medium text-primary">
                                        {item.lesson}
                                      </p>
                                      <div className="mt-1.5 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
                                        {confLabel && (
                                          <span className="font-medium text-gold">{confLabel}</span>
                                        )}
                                        {item.applicability_conditions.length > 0 && (
                                          <span>
                                            适用：{item.applicability_conditions.join("；")}
                                          </span>
                                        )}
                                        {item.invalidation_conditions.length > 0 && (
                                          <span>
                                            失效：{item.invalidation_conditions.join("；")}
                                          </span>
                                        )}
                                      </div>
                                    </li>
                                  );
                                })}
                              </ul>
                            </section>
                          )}

                          {/* 原判断逐项复核 */}
                          {reviews.length > 0 && (
                            <section className="space-y-3 border-t border-subtle pt-5">
                              <h3 className="text-sm font-semibold text-primary">
                                原判断复核（{reviews.length}）
                              </h3>
                              <ul className="divide-y divide-subtle/60">
                                {reviews.map((rev, idx) => {
                                  const vMeta =
                                    VERDICT_META[(rev.verdict ?? "").toUpperCase()] ??
                                    VERDICT_META.UNVERIFIABLE;
                                  return (
                                    <li key={idx} className="space-y-1 py-2.5 first:pt-0">
                                      <div className="flex flex-wrap items-center gap-2">
                                        <span
                                          className={`shrink-0 rounded border px-1.5 py-0.5 text-xs font-medium ${vMeta.cls}`}
                                        >
                                          {vMeta.label}
                                        </span>
                                        <span className="selectable text-sm font-medium text-primary">
                                          {rev.statement}
                                        </span>
                                      </div>
                                      {rev.reasoning && (
                                        <p className="selectable pl-1 text-xs leading-relaxed text-secondary">
                                          {rev.reasoning}
                                        </p>
                                      )}
                                    </li>
                                  );
                                })}
                              </ul>
                            </section>
                          )}

                          {/* 得失归因 */}
                          {hypotheses.length > 0 && (
                            <section className="space-y-2.5 border-t border-subtle pt-5">
                              <h3 className="text-sm font-semibold text-primary">得失归因</h3>
                              <ul className="space-y-2 text-sm leading-relaxed text-secondary">
                                {hypotheses.map((h, idx) => {
                                  const catLabel =
                                    CAUSAL_CATEGORY_LABEL[(h.category ?? "").toUpperCase()] ??
                                    h.category;
                                  return (
                                    <li key={idx} className="selectable">
                                      <span className="mr-2 font-semibold text-primary">
                                        [{catLabel}]
                                      </span>
                                      <span>{h.hypothesis}</span>
                                    </li>
                                  );
                                })}
                              </ul>
                            </section>
                          )}
                        </div>
                      ) : (
                        /* 普通客观结算事实 */
                        m.status !== "PENDING" && (
                          <section className="space-y-3">
                            <h3 className="text-sm font-semibold text-primary">结算事实记录</h3>
                            <p className="selectable text-sm leading-[1.78] text-primary">
                              {m.summary || m.advice_result?.narrative || "暂无复盘摘要。"}
                            </p>
                            {m.actual_result?.has_linked_trades && m.actual_result.narrative && (
                              <p className="selectable text-sm leading-relaxed text-secondary">
                                实际成交侧：{m.actual_result.narrative}
                              </p>
                            )}
                            <p className="text-xs text-muted">
                              该条记录属于常规观察期客观结算事实，未触发显著盈亏或踏空深度复盘阈值。
                            </p>
                          </section>
                        )
                      )}

                      {/* 证据局限提示 */}
                      {limitations.length > 0 && (
                        <section className="border-t border-subtle pt-4 text-xs text-muted">
                          <span className="font-medium text-secondary">数据与证据局限：</span>
                          {limitations.join("；")}
                        </section>
                      )}
                    </article>
                  );
                })()}
              </section>
            </div>
          )}
        </div>
      )}

      {/* 投资准则卡片网格 */}
      {tab === "playbook" && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-subtle pb-4">
            <div className="flex w-full flex-wrap items-center gap-2 sm:w-auto">
              <Select
                size="sm"
                value={pbStatusFilter}
                onChange={(v) => setPbStatusFilter(v as PlaybookStatus | "")}
                ariaLabel="按准则状态筛选"
                className="min-w-[112px]"
                options={[
                  { value: "", label: "全部状态" },
                  { value: "ACTIVE", label: "生效中" },
                  { value: "DRAFT", label: "草案" },
                  { value: "RETIRED", label: "已淘汰" },
                ]}
              />

              <div className="flex min-w-0 max-w-full items-center gap-1.5 rounded-lg border border-strong bg-input px-2.5 py-1 transition-[border-color,box-shadow] duration-150 focus-within:border-accent focus-within:ring-2 focus-within:ring-accent/15">
                <Clock className="h-3.5 w-3.5 shrink-0 text-muted" strokeWidth={1.5} />
                <input
                  type="datetime-local"
                  value={pbAsOf}
                  onChange={(e) => setPbAsOf(e.target.value)}
                  title="按历史时间查看当时生效的准则"
                  aria-label="按历史时间查看"
                  className="mono min-w-0 max-w-full bg-transparent text-xs text-primary focus:outline-none"
                />
                {pbAsOf && (
                  <button
                    type="button"
                    onClick={() => setPbAsOf("")}
                    aria-label="清除时间回溯"
                    className="rounded p-0.5 text-muted hover:bg-hover hover:text-primary"
                  >
                    <X className="h-3 w-3" strokeWidth={1.5} />
                  </button>
                )}
              </div>

              {pbListQuery.data && (
                <span className="mono hidden rounded-md border border-subtle bg-surface-2 px-2.5 py-1 text-xs text-secondary sm:inline-block">
                  共 {playbookStats.total} 条 · 生效{" "}
                  <strong className="text-bear">{playbookStats.active}</strong> · 草案{" "}
                  <strong className="text-gold">{playbookStats.draft}</strong>
                </span>
              )}
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => distillMut.mutate()}
                disabled={distillMut.isPending}
                title="按当前尚未归纳的深度复盘立即提炼一轮准则草案（日常盘后满门槛时也会自动执行）"
                className="btn-secondary inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-medium"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 text-muted ${distillMut.isPending ? "animate-spin text-accent" : ""}`}
                strokeWidth={1.5} />
                <span>{distillMut.isPending ? "提炼中…" : "立即提炼草案"}</span>
              </button>

              <button
                type="button"
                onClick={() => {
                  setEditingPb(null);
                  setPbText("");
                  setPbScope("ALL");
                  setPbRegime("ALL");
                  setPbInvalidation("");
                  setPbRationale("");
                  setPbModalOpen(true);
                }}
                className="btn-primary inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-lg px-3.5 py-1.5 text-xs"
              >
                <Plus className="h-3.5 w-3.5" strokeWidth={1.5} />
                <span>新建准则</span>
              </button>
            </div>
          </div>

          {distillMut.data && (
            <div className="rounded-xl border border-gold/35 bg-gold-soft px-4 py-2.5 text-xs font-medium text-gold">
              {distillMut.data.triggered
                ? `已从 ${distillMut.data.consumed_memory_ids.length} 条复盘记录提炼出 ${distillMut.data.draft_rules.length} 条草案。`
                : `暂无需提炼：${distillMut.data.skipped_reason ?? "暂无新增可总结的复盘记录"}`}
            </div>
          )}

          {pbListQuery.error && <ErrorBanner message={(pbListQuery.error as Error).message} />}
          {pbListQuery.isLoading && <Spinner label="加载投资准则…" />}

          {!pbListQuery.isLoading && (pbListQuery.data ?? []).length === 0 ? (
            <EmptyState
              title="暂无投资准则"
              description="新增深度复盘满门槛后会自动提炼准则草案，也可手动新建个人交易纪律"
            />
          ) : (
            <div className="grid grid-cols-1 gap-x-8 gap-y-6 pt-1 lg:grid-cols-2">
              {(pbListQuery.data ?? []).map((rule) => (
                <PlaybookCharterCard
                  key={rule.id}
                  rule={rule}
                  busy={pbActionMut.isPending}
                  onApprove={() => pbActionMut.mutate({ kind: "approve", id: rule.id })}
                  onRetire={() => pbActionMut.mutate({ kind: "retire", id: rule.id })}
                  onRollback={() => pbActionMut.mutate({ kind: "rollback", id: rule.id })}
                  onFeedback={(helpful) =>
                    pbActionMut.mutate({ kind: helpful ? "up" : "down", id: rule.id })
                  }
                  onEdit={() => {
                    setEditingPb(rule);
                    setPbText(rule.rule_text);
                    setPbScope(rule.applicable_scope);
                    setPbRegime(rule.applicable_regime ?? "ALL");
                    setPbInvalidation((rule.invalidation_conditions ?? []).join("\n"));
                    setPbRationale(rule.rationale ?? "");
                    setPbModalOpen(true);
                  }}
                  onDelete={() => pbActionMut.mutate({ kind: "delete", id: rule.id })}
                />
              ))}
            </div>
          )}
        </div>
      )}

      {/* 人工纠偏反思摘要弹窗 */}
      <Modal
        open={Boolean(editingMem)}
        title="人工纠偏记忆反思摘要"
        onClose={() => setEditingMem(null)}
      >
        <div className="space-y-3.5 text-xs">
          <div>
            <label className="mb-1.5 block font-medium text-secondary">反思摘要内容</label>
            <textarea
              rows={5}
              value={memSummaryDraft}
              onChange={(e) => setMemSummaryDraft(e.target.value)}
              className={`${FIELD_CLS} leading-relaxed`}
            />
          </div>
          <div className="flex justify-end gap-2 border-t border-subtle pt-3">
            <button
              type="button"
              onClick={() => setEditingMem(null)}
              className="btn-secondary rounded-lg px-3.5 py-1.5"
            >
              取消
            </button>
            <button
              type="button"
              disabled={updateMemMut.isPending}
              onClick={() => updateMemMut.mutate()}
              className="btn-primary rounded-lg px-4 py-1.5"
            >
              {updateMemMut.isPending ? "保存中…" : "保存纠偏"}
            </button>
          </div>
        </div>
      </Modal>

      {/* 新建 / 编辑投资准则弹窗 */}
      <Modal
        open={pbModalOpen}
        title={editingPb ? "修改投资准则" : "新建投资准则"}
        onClose={() => setPbModalOpen(false)}
      >
        <form
          onSubmit={(e) => {
            e.preventDefault();
            savePbMut.mutate();
          }}
          className="space-y-3.5 text-xs"
        >
          <div>
            <label className="mb-1.5 block font-medium text-secondary">
              准则正文 <span className="text-bull">*</span>
            </label>
            <textarea
              rows={4}
              required
              value={pbText}
              onChange={(e) => setPbText(e.target.value)}
              placeholder="明确表述触发条件与交易纪律约束"
              className={`${FIELD_CLS} leading-relaxed`}
            />
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1.5 block font-medium text-secondary">
                适用范围（如 ALL、高波动成长股）
              </label>
              <input
                type="text"
                value={pbScope}
                onChange={(e) => setPbScope(e.target.value)}
                className={FIELD_CLS}
              />
            </div>

            <div>
              <label className="mb-1.5 block font-medium text-secondary">适用行情</label>
              <Select
                value={pbRegime}
                onChange={(v) => setPbRegime(v as PlaybookRegime)}
                ariaLabel="选择适用行情"
                className="w-full"
                options={[
                  { value: "ALL", label: "全行情（通用）" },
                  { value: "BULLISH", label: "牛市（多头趋势）" },
                  { value: "NEUTRAL", label: "震荡（结构轮动）" },
                  { value: "BEARISH", label: "熊市（弱势防御）" },
                ]}
              />
            </div>
          </div>

          <div>
            <label className="mb-1.5 block font-medium text-secondary">
              失效条件（每行一条或用分号分隔，可选）
            </label>
            <textarea
              rows={2}
              value={pbInvalidation}
              onChange={(e) => setPbInvalidation(e.target.value)}
              placeholder="例如：收盘放量跌破 MA20 且跌幅超 5%，或基本面逻辑变化"
              className={`${FIELD_CLS} leading-relaxed`}
            />
          </div>

          <div>
            <label className="mb-1.5 block font-medium text-secondary">推导依据（可选）</label>
            <input
              type="text"
              value={pbRationale}
              onChange={(e) => setPbRationale(e.target.value)}
              placeholder="记录触发该准则的历史复盘案例或逻辑"
              className={FIELD_CLS}
            />
          </div>

          <div className="flex justify-end gap-2 border-t border-subtle pt-3">
            <button
              type="button"
              onClick={() => setPbModalOpen(false)}
              className="btn-secondary rounded-lg px-3.5 py-1.5"
            >
              取消
            </button>
            <button
              type="submit"
              disabled={savePbMut.isPending}
              className="btn-primary rounded-lg px-4 py-1.5"
            >
              {savePbMut.isPending ? "保存中…" : "保存准则"}
            </button>
          </div>
        </form>
      </Modal>
    </div>
  );
}
