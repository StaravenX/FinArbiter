import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type ClipboardEvent,
  type DragEvent,
  type FormEvent,
  type KeyboardEvent,
  type ReactNode,
} from "react";
import { useLocation, useNavigate, useSearchParams, Link } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  ArrowRight,
  ArrowUp,
  Check,
  Copy,
  Filter,
  GitCompareArrows,
  Loader2,
  PanelRightClose,
  PanelRightOpen,
  Plus,
  ReceiptText,
  RotateCcw,
  Scale,
  ShieldAlert,
  SlidersHorizontal,
  Square,
  X,
} from "lucide-react";
import {
  cancelTask,
  createTask,
  getSettings,
  getTask,
  getTaskResult,
  getThreadMessages,
  listAccounts,
  listDecisionArchives,
  listTasks,
  truncateThread,
  uploadDispatchAttachment,
} from "@/api/endpoints";
import { subscribeTaskEvents, type SseBusinessFrame } from "@/api/sse";
import type {
  AccountResponse,
  ArbitrationResult,
  DispatchResponse,
  ScreeningCandidate,
  TaskDetailResponse,
  TaskEventItem,
  TaskStatus,
  TaskSummaryResponse,
  ThreadMessageItem,
  ThreadMessagesResponse,
} from "@/api/types";
import { RatingBadge } from "@/components/Badges";
import { MarkdownContent } from "@/components/MarkdownContent";
import { PriceLadderSvg } from "@/components/PriceLadderSvg";
import { ErrorBanner, Select, ToggleSwitch } from "@/components/UiPrimitives";
import { useResearchPreferences, type ResearchPreferences } from "@/lib/preferences";
import {
  extractClipboardImages,
  prepareImageFile,
  type PreparedImage,
} from "@/lib/imageUpload";
import { useResizableSidebar } from "@/lib/useResizableSidebar";
import { NumberTicker } from "@/components/VisualEffects";
import {
  ExecutionTracePanel,
  HistoricalTurnTrace,
  SandboxChartGallery,
  hasTraceContent,
  type HistoricalToolStep,
} from "@/features/workbench/ExecutionTracePanel";
import type { PortfolioPrefillEntry } from "@/features/portfolio/PortfolioPage";
import { ContextWindowPopover } from "@/features/workbench/ContextWindowPopover";
import {
  ACCOUNT_MODE_LABEL,
  formatDateShort,
  formatDateTime,
  formatHoldingHorizon,
  formatNumber,
  loadThreadTitles,
  saveThreadTitle,
} from "@/lib/format";

const TERMINAL_STATUSES = new Set<TaskStatus>(["SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED"]);
const RIGHT_SIDEBAR_WIDTH_KEY = "finarbiter-right-sidebar-width";
const RIGHT_SIDEBAR_DEFAULT_WIDTH = 360;
const RIGHT_SIDEBAR_MIN_WIDTH = 300;
const RIGHT_SIDEBAR_MAX_WIDTH = 600;
const RIGHT_SIDEBAR_COLLAPSE_THRESHOLD = 120;
const RIGHT_SIDEBAR_EXPAND_THRESHOLD = 132;

const VERDICT_SPINE: Record<string, string> = {
  STRONG_BUY: "bg-bull",
  BUY: "bg-bull",
  HOLD: "bg-gold",
  WATCH: "bg-muted",
  REDUCE: "bg-bear",
  HIGH_RISK_AVOID: "bg-amber",
};

const SAMPLE_PROMPTS = [
  {
    category: "个股深度仲裁",
    subtitle: "四维分析 · 多空辩论 · 价位方案",
    query: "结合当前账户持仓深度研判 600519 贵州茅台",
    icon: Scale,
  },
  {
    category: "多维量化选股",
    subtitle: "基本面因子 · 趋势过滤候选池",
    query: "筛选 PE 低于 25 且趋势企稳的高股息标的",
    icon: Filter,
  },
  {
    category: "持仓风险诊断",
    subtitle: "结合账户仓位评估回撤与敞口",
    query: "结合当前账户持仓分析 300750 的风险敞口",
    icon: ShieldAlert,
  },
  {
    category: "同业横向对比",
    subtitle: "双标的估值分位与安全边际对照",
    query: "对比 600519 与 000858 的估值与盈利",
    icon: GitCompareArrows,
  },
] as const;

function signedTrendClass(val: number | null | undefined): string {
  if (val == null || !Number.isFinite(val) || val === 0) return "text-muted";
  return val > 0 ? "text-bull" : "text-bear";
}

interface ConversationTurn {
  userContent: string;
  userImages: string[];
  toolSteps: HistoricalToolStep[];
  finalAnswer: string;
}

function parseConversationTurns(messages: ThreadMessageItem[]): ConversationTurn[] {
  const turns: ConversationTurn[] = [];
  let current: ConversationTurn | null = null;
  const callOutputLookup = new Map<
    string,
    HistoricalToolStep["calls"][number]
  >();

  for (const msg of messages) {
    if (msg.role === "user") {
      current = {
        userContent: msg.content,
        userImages: Array.isArray(msg.images) ? msg.images : [],
        toolSteps: [],
        finalAnswer: "",
      };
      turns.push(current);
      callOutputLookup.clear();
      continue;
    }
    if (!current) continue;

    if (msg.role === "assistant") {
      const toolCalls = Array.isArray(msg.tool_calls) ? msg.tool_calls : [];
      if (toolCalls.length > 0) {
        const calls = toolCalls.map((raw, idx) => {
          const tc = raw as Record<string, unknown>;
          const id = typeof tc.id === "string" && tc.id ? tc.id : `call-${idx}`;
          const name = typeof tc.name === "string" ? tc.name : "tool";
          const args =
            tc.args && typeof tc.args === "object" && !Array.isArray(tc.args)
              ? (tc.args as Record<string, unknown>)
              : {};
          const item = { id, name, args, output: "" };
          if (typeof tc.id === "string" && tc.id) {
            callOutputLookup.set(tc.id, item);
          }
          return item;
        });
        current.toolSteps.push({
          planText: (msg.content || "").trim(),
          calls,
        });
      } else if (msg.content && msg.content.trim()) {
        current.finalAnswer = msg.content;
      }
      continue;
    }

    if (msg.role === "tool" && msg.tool_call_id) {
      const matched = callOutputLookup.get(msg.tool_call_id);
      if (matched && msg.content) {
        matched.output = msg.content;
      }
    }
  }

  return turns;
}

/** 决策摘要卡片（右侧栏主卡片）。 */
function VerdictDossierCard({
  report,
  decisionId,
  onOpenReport,
  onRecordToPortfolio,
}: {
  report: ArbitrationResult;
  decisionId?: string;
  onOpenReport: (report: ArbitrationResult, decisionId?: string) => void;
  onRecordToPortfolio: (report: ArbitrationResult, decisionId?: string) => void;
}) {
  const [showExtra, setShowExtra] = useState(false);
  const { decision, debate_record, stage_elapsed, total_elapsed } = report;

  const isBuy = decision.rating === "BUY" || decision.rating === "STRONG_BUY";
  const isReduce = decision.rating === "REDUCE";
  const rangeText = isReduce
    ? `${formatNumber(decision.exit_price_low)}–${formatNumber(decision.exit_price_high)}`
    : isBuy
      ? `${formatNumber(decision.entry_price_low)}–${formatNumber(decision.entry_price_high)}`
      : "—";

  const dataDate =
    report.bundle.technical_fact?.trade_date ??
    report.bundle.news_fact?.as_of_date ??
    formatDateShort(decision.timestamp);

  const triggers = debate_record?.memo?.invalidation_triggers ?? [];
  const spineClass = VERDICT_SPINE[decision.rating] ?? "bg-accent";

  let priceGuidance: { text: string; tone: "warn" | "ok" } | null = null;
  if (isBuy && decision.entry_price_low != null && decision.entry_price_high != null) {
    const low = Math.min(decision.entry_price_low, decision.entry_price_high);
    const high = Math.max(decision.entry_price_low, decision.entry_price_high);
    if (decision.current_price > high && high > 0) {
      const pct = ((decision.current_price - high) / high) * 100;
      priceGuidance = {
        text: `现价高于建仓上沿 +${pct.toFixed(1)}%，建议等待回踩`,
        tone: "warn",
      };
    } else if (decision.current_price < low && low > 0) {
      const pct = ((low - decision.current_price) / low) * 100;
      priceGuidance = {
        text: `现价低于建仓下沿 -${pct.toFixed(1)}%，注意核实破位风险`,
        tone: "warn",
      };
    } else {
      priceGuidance = {
        text: "现价位于建议建仓区间内",
        tone: "ok",
      };
    }
  } else if (isReduce && decision.exit_price_low != null) {
    if (decision.current_price >= decision.exit_price_low) {
      priceGuidance = { text: "现价已触及建议减仓区间", tone: "ok" };
    } else if (decision.current_price > 0) {
      const pct = ((decision.exit_price_low - decision.current_price) / decision.current_price) * 100;
      priceGuidance = {
        text: `现价距减仓触发下沿还有 +${pct.toFixed(1)}%`,
        tone: "warn",
      };
    }
  }

  return (
    <article className="verdict-dossier flex shrink-0 flex-col gap-3 p-4 pl-5">
      <span
        aria-hidden="true"
        className={`absolute inset-y-0 left-0 w-0.5 ${spineClass}`}
      />

      {/* 裁决头部 */}
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="mono text-xl font-semibold leading-none text-primary">
            {decision.stock_code}
          </div>
          <div className="mono mt-1.5 whitespace-nowrap text-xs text-muted">
            {dataDate} · {formatHoldingHorizon(decision.holding_horizon)}
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          <RatingBadge rating={decision.rating} />
          <span className="mono text-xs font-medium text-secondary">
            {decision.confidence_score}分
          </span>
        </div>
      </div>

      {/* 紧凑价格阶梯 */}
      <PriceLadderSvg decision={decision} compact />

      {/* 价位状态提示 */}
      {priceGuidance && (
        <div
          className={`rounded-lg border-l-2 px-3 py-1.5 text-xs font-medium ${
            priceGuidance.tone === "warn"
              ? "border-l-amber bg-amber-soft text-amber"
              : "border-l-bear bg-bear-soft text-bear"
          }`}
        >
          {priceGuidance.text}
        </div>
      )}

      {/* 2x2 关键执行参数矩阵 */}
      <div className="grid shrink-0 grid-cols-2 gap-px overflow-hidden rounded-lg border border-subtle bg-subtle">
        <div className="bg-surface px-3 py-2">
          <div className="text-xs text-muted">{isReduce ? "减仓区间" : "建仓区间"}</div>
          <div className="mt-1 text-sm font-semibold text-primary">
            <NumberTicker value={rangeText} />
          </div>
        </div>
        <div className="bg-surface px-3 py-2">
          <div className="text-xs text-muted">止损防线</div>
          <div className="mt-1 text-sm font-semibold text-bear">
            <NumberTicker
              value={decision.stop_loss_price != null ? formatNumber(decision.stop_loss_price) : "—"}
            />
          </div>
        </div>
        <div className="bg-surface px-3 py-2">
          <div className="flex items-center gap-1.5 text-xs text-muted">
            <span>建议仓位</span>
            {decision.pm_action && decision.pm_action !== decision.rating && (
              <span
                title={decision.position_sizing_rationale || undefined}
                className="rounded bg-accent-soft px-1.5 py-0.5 text-[10px] font-medium text-accent"
              >
                PM {decision.pm_action === "REDUCE" ? "减仓" : decision.pm_action === "SKIP" ? "暂缓" : decision.pm_action === "SELL" ? "清仓" : decision.pm_action === "HOLD" ? "维持" : "配权"}
              </span>
            )}
          </div>
          <div className="mt-1 text-sm font-semibold text-primary">
            <NumberTicker
              value={
                decision.recommended_position_pct != null
                  ? `${decision.recommended_position_pct}%`
                  : "0%"
              }
            />
          </div>
        </div>
        <div className="bg-surface px-3 py-2">
          <div className="text-xs text-muted">预期盈亏比</div>
          <div className="mt-1 text-sm font-semibold text-primary">
            <NumberTicker
              value={decision.risk_reward_ratio != null ? decision.risk_reward_ratio.toFixed(2) : "—"}
            />
          </div>
        </div>
      </div>

      {/* 核心摘要 */}
      <p
        className={`m-0 text-xs leading-[1.68] text-secondary ${
          showExtra ? "" : "line-clamp-3"
        }`}
      >
        {decision.executive_summary}
      </p>

      {/* 证伪离场触发器 */}
      {triggers.length > 0 && (
        <div className="rounded-lg border-l-2 border-bear bg-surface-2 px-3 py-2 text-xs leading-relaxed text-primary">
          <div className="mb-1 font-medium text-bear">证伪条件 · 触发即离场</div>
          <div className={`text-secondary ${showExtra ? "" : "line-clamp-2"}`}>
            {triggers.join("；")}
          </div>
        </div>
      )}

      {/* 展开详情区 */}
      {showExtra && (
        <div className="space-y-2 border-t border-subtle pt-3 text-xs leading-relaxed text-secondary">
          {decision.position_sizing_rationale && (
            <div>
              <strong className="font-medium text-primary">仓位说明：</strong>
              {decision.position_sizing_rationale}
            </div>
          )}
          {decision.review_conditions.length > 0 && (
            <div>
              <strong className="font-medium text-primary">复核条件：</strong>
              {decision.review_conditions.join("；")}
            </div>
          )}
          <div className="mono text-xs text-muted">
            总耗时 {total_elapsed.toFixed(1)}s · 分析 {(stage_elapsed.analysts ?? 0).toFixed(1)}s ·
            辩论 {(stage_elapsed.debate ?? 0).toFixed(1)}s · 裁决{" "}
            {(stage_elapsed.judgement ?? 0).toFixed(1)}s
          </div>
        </div>
      )}

      {/* 底部操作按钮 */}
      <div className="grid grid-cols-[1fr_auto_auto] gap-2 pt-1">
        <button
          type="button"
          onClick={() => onOpenReport(report, decisionId)}
          className="btn-primary rounded-lg px-3 py-2 text-xs"
        >
          查看完整报告
        </button>
        <button
          type="button"
          onClick={() => onRecordToPortfolio(report, decisionId)}
          title="按建议参数记入持仓账本"
          className="btn-secondary inline-flex items-center gap-1 rounded-lg px-3 py-2 text-xs font-medium"
        >
          <ReceiptText className="h-3.5 w-3.5 text-muted" strokeWidth={1.5} />
          <span>记账</span>
        </button>
        <button
          type="button"
          onClick={() => setShowExtra((v) => !v)}
          className="btn-secondary rounded-lg px-3 py-2 text-xs font-medium"
        >
          {showExtra ? "收起" : "详情"}
        </button>
      </div>
    </article>
  );
}

/** 选股候选池右侧产物卡。 */
function ScreenerCandidatesPanel({
  candidates,
  summary,
  onArbitrateStock,
}: {
  candidates: ScreeningCandidate[];
  summary?: string;
  onArbitrateStock: (stockCode: string, stockName: string) => void;
}) {
  return (
    <div className="shrink-0 space-y-3">
      <div className="flex items-center justify-between gap-2 border-b border-subtle pb-2 text-xs">
        <span className="flex items-center gap-2 font-medium text-primary">
          <Filter className="h-4 w-4 text-muted" strokeWidth={1.5} />
          <span>选股候选池</span>
        </span>
        <span className="mono text-muted">命中 {candidates.length} 只</span>
      </div>

      <div className="divide-y divide-subtle rounded-xl border border-subtle bg-surface">
        {candidates.map((row) => (
          <div
            key={row.stock_code}
            className="flex items-center justify-between gap-3 px-3 py-3 transition-colors duration-150 hover:bg-hover"
          >
            <div className="min-w-0">
              <div className="flex items-center gap-2 text-sm font-medium text-primary">
                <span className="mono text-accent">{row.stock_code}</span>
                <span className="truncate">{row.stock_name}</span>
              </div>
              <div className="mono mt-1 flex flex-wrap gap-x-3 text-xs text-muted">
                <span className="font-medium text-primary">¥{formatNumber(row.current_price)}</span>
                <span className={signedTrendClass(row.pct_change_1d)}>
                  {row.pct_change_1d != null
                    ? `${row.pct_change_1d > 0 ? "+" : ""}${row.pct_change_1d.toFixed(2)}%`
                    : "—"}
                </span>
                {row.pe_ttm != null && <span>PE {formatNumber(row.pe_ttm, 1)}</span>}
              </div>
              {row.selection_rationale && (
                <div className="mt-1 line-clamp-1 text-xs text-secondary">
                  {row.selection_rationale}
                </div>
              )}
            </div>
            <button
              type="button"
              onClick={() => onArbitrateStock(row.stock_code, row.stock_name)}
              className="btn-secondary shrink-0 rounded-lg px-2.5 py-1.5 text-xs font-medium hover:border-accent/40 hover:text-accent"
            >
              发起仲裁
            </button>
          </div>
        ))}
      </div>

      {summary && (
        <div className="surface-card rounded-xl p-3 text-xs leading-relaxed text-secondary">
          {summary}
        </div>
      )}
    </div>
  );
}

function stabilizeStreamingMarkdown(partial: string): string {
  // 若截断落在未闭合的围栏代码块内，临时补齐闭合标记防止整段样式抖动
  const fences = partial.match(/```/g);
  if (fences && fences.length % 2 === 1) {
    return `${partial}\n\`\`\``;
  }
  return partial;
}

function AssistantReplyCard({
  trace,
  content,
  charts,
  isTyping = false,
  onRegenerate,
  regenerateDisabled = false,
}: {
  trace?: ReactNode;
  content?: string;
  charts?: Array<{ filename: string; label?: string }>;
  isTyping?: boolean;
  onRegenerate?: () => void;
  regenerateDisabled?: boolean;
}) {
  const [copied, setCopied] = useState(false);
  const hasCharts = Boolean(charts && charts.length > 0);
  const renderedContent = isTyping && content ? stabilizeStreamingMarkdown(content) : content;
  const fallbackCharts = useMemo(() => {
    if (!charts || charts.length === 0) return [];
    const text = content || "";
    return charts.filter((ch) => {
      const fname = ch.filename;
      if (!fname) return false;
      const encoded = encodeURIComponent(fname);
      return !text.includes(fname) && !text.includes(encoded);
    });
  }, [charts, content]);
  const hasFallbackCharts = fallbackCharts.length > 0;

  if (!trace && !content && !hasCharts) return null;

  const handleCopy = async () => {
    if (!content) return;
    try {
      await navigator.clipboard.writeText(content);
    } catch {
      const textarea = document.createElement("textarea");
      textarea.value = content;
      textarea.style.position = "fixed";
      textarea.style.opacity = "0";
      document.body.appendChild(textarea);
      textarea.select();
      document.execCommand("copy");
      document.body.removeChild(textarea);
    }
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="group/msg space-y-3">
      {trace}
      {(renderedContent || (hasFallbackCharts && !isTyping)) && (
        <div className="space-y-4 px-0.5">
          {renderedContent && <MarkdownContent content={renderedContent} />}
          {hasFallbackCharts && !isTyping && <SandboxChartGallery charts={fallbackCharts} />}
        </div>
      )}
      {content && !isTyping && (
        <div
          className={`flex items-center gap-1 pt-0.5 transition-opacity duration-150 ${
            copied
              ? "opacity-100"
              : "opacity-0 group-hover/msg:opacity-100 focus-within:opacity-100"
          }`}
        >
          <button
            type="button"
            onClick={() => void handleCopy()}
            className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium text-muted transition-[background-color,color] duration-150 hover:bg-hover hover:text-primary"
          >
            {copied ? (
              <>
                <Check className="h-3.5 w-3.5 text-bear" strokeWidth={1.5} />
                <span className="text-bear">已复制</span>
              </>
            ) : (
              <>
                <Copy className="h-3.5 w-3.5" strokeWidth={1.5} />
                <span>复制</span>
              </>
            )}
          </button>

          {onRegenerate && (
            <button
              type="button"
              disabled={regenerateDisabled}
              onClick={onRegenerate}
              className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium text-muted transition-[background-color,color] duration-150 hover:bg-hover hover:text-primary disabled:cursor-not-allowed disabled:opacity-45"
            >
              <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.5} />
              <span>重新生成</span>
            </button>
          )}
        </div>
      )}
    </div>
  );
}

function ComposerPreferencesPopover({
  prefs,
  onUpdate,
  accounts,
  selectedAccountId,
  placement,
}: {
  prefs: ResearchPreferences;
  onUpdate: (patch: Partial<ResearchPreferences>) => void;
  accounts: AccountResponse[];
  selectedAccountId: string;
  placement: "up" | "down";
}) {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const hasAccounts = accounts.length > 0;

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: MouseEvent) => {
      const target = e.target as HTMLElement | null;
      if (target?.closest?.('[role="listbox"]')) return;
      if (wrapRef.current && target && !wrapRef.current.contains(target)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e: globalThis.KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  const enabledCount =
    Number(prefs.useAccount && hasAccounts) + Number(prefs.useMemory) + Number(prefs.archive);

  return (
    <div ref={wrapRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-label="展开投研偏好设置"
        title="投研选项（结合持仓 / 经验记忆 / 自动归档）"
        className={`inline-flex h-8 items-center gap-1.5 rounded-lg border px-2.5 text-xs font-medium transition-[background-color,border-color,color] duration-150 ${
          open
            ? "border-accent/45 bg-accent-soft text-accent"
            : "border-transparent bg-transparent text-muted hover:border-subtle hover:bg-hover hover:text-primary"
        }`}
      >
        <SlidersHorizontal className="h-4 w-4" strokeWidth={1.5} />
        <span>投研选项</span>
        {enabledCount > 0 && (
          <span className="mono text-xs text-accent">{enabledCount}</span>
        )}
      </button>

      {open && (
        <div
          className={`popover-surface absolute left-0 z-50 w-80 rounded-xl p-4 ${
            placement === "up" ? "bottom-full mb-2" : "top-full mt-2"
          }`}
        >
          <div className="mb-2 flex items-center justify-between border-b border-subtle pb-2">
            <span className="text-xs font-semibold text-primary">投研选项</span>
            <span className="text-xs text-muted">即时生效</span>
          </div>

          <div className="divide-y divide-subtle">
            <div className="py-2 first:pt-1 last:pb-0">
              <div className="flex items-center justify-between gap-3">
                <div className="min-w-0">
                  <div className="text-xs font-medium text-primary">结合持仓</div>
                  <div className="mt-0.5 text-xs text-muted">
                    {hasAccounts
                      ? "注入所选账本资金与持仓风控约束"
                      : "需先在持仓账本创建账户"}
                  </div>
                </div>
                <ToggleSwitch
                  label=""
                  checked={prefs.useAccount && hasAccounts}
                  disabled={!hasAccounts}
                  onChange={(checked) => onUpdate({ useAccount: checked })}
                />
              </div>

              {prefs.useAccount && hasAccounts && (
                <div className="mt-2">
                  <Select
                    size="sm"
                    value={selectedAccountId}
                    onChange={(v) => onUpdate({ accountId: v })}
                    ariaLabel="选择结合持仓的账户"
                    className="w-full"
                    options={accounts.map((acc) => ({
                      value: acc.id,
                      label: `${acc.name}（${ACCOUNT_MODE_LABEL[acc.mode]}）`,
                    }))}
                  />
                </div>
              )}
            </div>

            <div className="flex items-center justify-between gap-3 py-2 first:pt-1 last:pb-0">
              <div className="min-w-0">
                <div className="text-xs font-medium text-primary">经验记忆</div>
                <div className="mt-0.5 text-xs text-muted">参考历史复盘案例与投资准则</div>
              </div>
              <ToggleSwitch
                label=""
                checked={prefs.useMemory}
                onChange={(checked) => onUpdate({ useMemory: checked })}
              />
            </div>

            <div className="flex items-center justify-between gap-3 py-2 first:pt-1 last:pb-0">
              <div className="min-w-0">
                <div className="text-xs font-medium text-primary">自动归档</div>
                <div className="mt-0.5 text-xs text-muted">保存深度研报至投研档案并建立观察期</div>
              </div>
              <ToggleSwitch
                label=""
                checked={prefs.archive}
                onChange={(checked) => onUpdate({ archive: checked })}
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export function WorkbenchPage() {
  const navigate = useNavigate();
  const location = useLocation();
  const queryClient = useQueryClient();
  const [searchParams, setSearchParams] = useSearchParams();
  const urlThreadId = searchParams.get("thread");
  const newChatNonce = (location.state as { newChatNonce?: number } | null)?.newChatNonce ?? null;

  const [threadTitles, setThreadTitles] = useState<Record<string, string>>(() => loadThreadTitles());
  const [draftThreadId, setDraftThreadId] = useState<string>(() => crypto.randomUUID());
  const [selectedThreadId, setSelectedThreadId] = useState<string | null>(() => urlThreadId);
  const [activeTaskId, setActiveTaskId] = useState<string | null>(null);

  const [isDesktop, setIsDesktop] = useState<boolean>(() =>
    typeof window !== "undefined" ? window.innerWidth >= 1024 : true,
  );
  const [rightOverride, setRightOverride] = useState<boolean | null>(null);
  const [pendingTurn, setPendingTurn] = useState<{
    query: string;
    images: string[];
    expectedTurns: number;
  } | null>(null);
  const pendingQuery = pendingTurn?.query ?? null;
  const [draftImages, setDraftImages] = useState<PreparedImage[]>([]);
  const [previewImageUrl, setPreviewImageUrl] = useState<string | null>(null);
  const [dragOverComposer, setDragOverComposer] = useState(false);
  const composerFileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return;
    const mq = window.matchMedia("(min-width: 1024px)");
    const handleChange = (e: MediaQueryListEvent) => {
      setIsDesktop(e.matches);
      if (!e.matches) {
        setRightOverride(false);
      }
    };
    mq.addEventListener("change", handleChange);
    return () => mq.removeEventListener("change", handleChange);
  }, []);

  const { prefs, updatePrefs } = useResearchPreferences();
  const [queryInput, setQueryInput] = useState(() => searchParams.get("q") ?? "");
  const [submitting, setSubmitting] = useState(false);
  const [regenerating, setRegenerating] = useState(false);
  const [cancellingTaskId, setCancellingTaskId] = useState<string | null>(null);
  const [submitError, setSubmitError] = useState<string | null>(null);

  const [liveEvents, setLiveEvents] = useState<TaskEventItem[]>([]);
  const [liveStatus, setLiveStatus] = useState<TaskStatus | null>(null);
  const [sseError, setSseError] = useState<string | null>(null);
  const [typingTaskId, setTypingTaskId] = useState<string | null>(null);
  const [typedCount, setTypedCount] = useState<number>(0);
  const typedFloatRef = useRef<number>(0);
  const sseAbortRef = useRef<AbortController | null>(null);
  const justCreatedThreadRef = useRef<string | null>(null);
  const submittingRef = useRef(false);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const shouldStickBottomRef = useRef(true);

  useEffect(() => {
    const qParam = searchParams.get("q");
    if (qParam) {
      setQueryInput(qParam);
      const next = new URLSearchParams(searchParams);
      next.delete("q");
      setSearchParams(next, { replace: true });
    }
  }, [searchParams, setSearchParams]);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 136)}px`;
  }, [queryInput]);

  const settingsQuery = useQuery({
    queryKey: ["settings"],
    queryFn: getSettings,
    staleTime: 60_000,
    retry: 1,
  });
  const needsModelSetup = Boolean(settingsQuery.data?.needs_onboarding);

  const accountsQuery = useQuery({
    queryKey: ["portfolio", "accounts"],
    queryFn: listAccounts,
    retry: 1,
    staleTime: 30_000,
  });

  const accounts = accountsQuery.data ?? [];
  const hasAccounts = accounts.length > 0;
  const effectiveAccountId =
    prefs.accountId && accounts.some((a) => a.id === prefs.accountId)
      ? prefs.accountId
      : (accounts[0]?.id ?? "");

  const recentDecisionsQuery = useQuery({
    queryKey: ["archives", "decisions", "recent"],
    queryFn: () => listDecisionArchives({ limit: 5, offset: 0 }),
    retry: 1,
    staleTime: 30_000,
  });

  const tasksQuery = useQuery({
    queryKey: ["tasks", "list"],
    queryFn: () => listTasks({ limit: 50, offset: 0 }),
    refetchInterval: 5000,
  });

  const threadList = useMemo(() => {
    const map = new Map<string, { task: TaskSummaryResponse; firstQuery: string | null }>();
    for (const item of tasksQuery.data?.items ?? []) {
      const tid = item.thread_id || item.id;
      const existing = map.get(tid);
      if (!existing) {
        map.set(tid, { task: item, firstQuery: item.query ?? null });
      } else if (item.query) {
        existing.firstQuery = item.query;
      }
    }
    return Array.from(map.entries()).map(([tid, info]) => ({
      threadId: tid,
      task: info.task,
      firstQuery: info.firstQuery,
    }));
  }, [tasksQuery.data]);

  const currentThreadId = selectedThreadId ?? draftThreadId;

  const currentThreadTask = useMemo(() => {
    if (activeTaskId) {
      const matched = (tasksQuery.data?.items ?? []).find((t) => t.id === activeTaskId);
      if (matched) return matched;
    }
    return threadList.find((t) => t.threadId === currentThreadId)?.task ?? null;
  }, [activeTaskId, tasksQuery.data?.items, threadList, currentThreadId]);

  const targetTaskId = activeTaskId ?? (regenerating ? null : currentThreadTask?.id ?? null);

  const taskDetailQuery = useQuery({
    queryKey: ["tasks", "detail", targetTaskId],
    queryFn: () => getTask(targetTaskId!),
    enabled: Boolean(targetTaskId),
    refetchInterval: (q) => {
      const st = q.state.data?.status;
      return st && !TERMINAL_STATUSES.has(st) ? 2500 : false;
    },
  });

  const resolvedStatus = liveStatus ?? taskDetailQuery.data?.status ?? currentThreadTask?.status ?? null;
  const isTerminal = resolvedStatus ? TERMINAL_STATUSES.has(resolvedStatus) : false;

  const taskResultQuery = useQuery({
    queryKey: ["tasks", "result", targetTaskId],
    queryFn: () => getTaskResult(targetTaskId!),
    enabled: Boolean(targetTaskId && isTerminal),
    retry: 1,
  });

  const threadMessagesQuery = useQuery({
    queryKey: ["threads", "messages", currentThreadId],
    queryFn: () => getThreadMessages(currentThreadId),
    enabled: Boolean(selectedThreadId),
  });

  useEffect(() => {
    if (!selectedThreadId) return;
    const firstUserMsg = threadMessagesQuery.data?.messages.find(
      (m) => m.role === "user" && m.content.trim(),
    );
    if (!firstUserMsg) return;
    const clean = firstUserMsg.content.trim().slice(0, 36);
    if (clean && threadTitles[selectedThreadId] !== clean) {
      setThreadTitles(saveThreadTitle(selectedThreadId, clean, { overwrite: true }));
    }
  }, [selectedThreadId, threadMessagesQuery.data?.messages, threadTitles]);

  useEffect(() => {
    if (!selectedThreadId || resolvedStatus !== "SUCCEEDED") return;
    void queryClient.invalidateQueries({ queryKey: ["threads", "messages", selectedThreadId] });
  }, [queryClient, resolvedStatus, selectedThreadId, targetTaskId]);

  useEffect(() => {
    return () => {
      sseAbortRef.current?.abort();
    };
  }, []);

  const startSseSubscription = (taskId: string, initialSeq = 0) => {
    sseAbortRef.current?.abort();
    const controller = new AbortController();
    sseAbortRef.current = controller;
    setSseError(null);

    void subscribeTaskEvents({
      taskId,
      initialSeq,
      signal: controller.signal,
      onEvent: (frame: SseBusinessFrame) => {
        setLiveEvents((prev) => {
          if (frame.seq !== null && prev.some((e) => e.seq === frame.seq)) {
            return prev;
          }
          return [
            ...prev,
            {
              seq: frame.seq ?? prev.length + 1,
              stage: frame.stage,
              event: frame.event,
              message: frame.message,
              payload: frame.data,
              created_at: new Date().toISOString(),
            },
          ];
        });
      },
      onTaskStatus: (statusFrame) => {
        setLiveStatus(statusFrame.status);
        void queryClient.invalidateQueries({ queryKey: ["tasks"] });
        if (TERMINAL_STATUSES.has(statusFrame.status)) {
          void queryClient.invalidateQueries({ queryKey: ["tasks", "detail", taskId] });
          void queryClient.invalidateQueries({ queryKey: ["tasks", "result", taskId] });
          if (statusFrame.status !== "SUCCEEDED") {
            void queryClient.invalidateQueries({ queryKey: ["threads", "messages", currentThreadId] });
          }
        }
      },
      onError: (err, willRetry) => {
        setSseError(willRetry ? `${err.message}（正在自动恢复连接…）` : err.message);
      },
    });
  };

  useEffect(() => {
    const detail = taskDetailQuery.data;
    if (!detail) return;
    if (!TERMINAL_STATUSES.has(detail.status) && activeTaskId !== detail.id) {
      setActiveTaskId(detail.id);
      setTypingTaskId(detail.id);
      setTypedCount(0);
      typedFloatRef.current = 0;
      setLiveEvents(detail.events);
      const maxExisting = detail.events.reduce((m, e) => Math.max(m, e.seq), 0);
      setLiveStatus(detail.status);
      startSseSubscription(detail.id, maxExisting);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [taskDetailQuery.data?.id, taskDetailQuery.data?.status]);

  const scrollToBottom = (smooth = false) => {
    const el = scrollContainerRef.current;
    if (!el) return;
    el.scrollTo({
      top: el.scrollHeight,
      behavior: smooth ? "smooth" : "auto",
    });
  };

  // 同步左侧全局导航栏触发的会话切换或新对话重置
  useEffect(() => {
    if (urlThreadId) {
      if (justCreatedThreadRef.current === urlThreadId) {
        justCreatedThreadRef.current = null;
        return;
      }
      if (selectedThreadId !== urlThreadId) {
        sseAbortRef.current?.abort();
        shouldStickBottomRef.current = true;
        setSelectedThreadId(urlThreadId);
        setActiveTaskId(null);
        setTypingTaskId(null);
        setTypedCount(0);
        typedFloatRef.current = 0;
        setPendingTurn(null);
        setRightOverride(null);
        setLiveEvents([]);
        setLiveStatus(null);
        setSseError(null);
        setSubmitError(null);
        requestAnimationFrame(() => scrollToBottom(false));
      }
      return;
    }

    if (selectedThreadId !== null || newChatNonce !== null) {
      sseAbortRef.current?.abort();
      shouldStickBottomRef.current = true;
      setDraftThreadId(crypto.randomUUID());
      setSelectedThreadId(null);
      setActiveTaskId(null);
      setTypingTaskId(null);
      setTypedCount(0);
      typedFloatRef.current = 0;
      setPendingTurn(null);
      setRightOverride(null);
      setLiveEvents([]);
      setLiveStatus(null);
      setSseError(null);
      setSubmitError(null);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [urlThreadId, newChatNonce]);

  const handleRegenerateTurn = async (
    turnIndex: number,
    query: string,
    turnImages: string[] = [],
  ) => {
    const cleanQuery = query.trim();
    if (!cleanQuery || submitting || isRunning || regenerating) return;

    const tid = selectedThreadId ?? currentThreadId;
    sseAbortRef.current?.abort();
    setRegenerating(true);
    setSubmitError(null);
    setSseError(null);
    setActiveTaskId(null);
    setLiveEvents([]);
    setLiveStatus("PENDING");
    setPendingTurn({ query: cleanQuery, images: turnImages, expectedTurns: turnIndex + 1 });

    // 乐观截断前端缓存消息，立即移除待重生成的旧回复及其后续轮次
    queryClient.setQueryData<ThreadMessagesResponse | undefined>(
      ["threads", "messages", tid],
      (prev) => {
        if (!prev) return prev;
        let seenUsers = 0;
        let cutIdx = prev.messages.length;
        for (let i = 0; i < prev.messages.length; i += 1) {
          if (prev.messages[i].role === "user") {
            if (seenUsers === turnIndex) {
              cutIdx = i;
              break;
            }
            seenUsers += 1;
          }
        }
        return {
          ...prev,
          messages: prev.messages.slice(0, cutIdx),
          context_window: null,
        };
      },
    );

    const preservedFilenames = turnImages
      .map((u) => {
        const m = u.match(/\/api\/v1\/dispatch\/attachments\/([^/?#]+)$/);
        return m ? decodeURIComponent(m[1]) : "";
      })
      .filter(Boolean);

    try {
      if (selectedThreadId) {
        await truncateThread(selectedThreadId, turnIndex);
      }
      await submitTaskQuery(cleanQuery, tid, true, turnIndex + 1, preservedFilenames, turnImages);
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : "重新生成失败");
      setLiveStatus(null);
      setPendingTurn(null);
      if (selectedThreadId) {
        void queryClient.invalidateQueries({ queryKey: ["threads", "messages", selectedThreadId] });
      }
    } finally {
      setRegenerating(false);
    }
  };

  const appendDraftImages = async (files: File[]) => {
    if (files.length === 0) return;
    setSubmitError(null);
    const remain = Math.max(0, 4 - draftImages.length);
    if (remain === 0) {
      setSubmitError("单次提问最多附带 4 张图片");
      return;
    }
    try {
      const prepared = await Promise.all(files.slice(0, remain).map((f) => prepareImageFile(f)));
      setDraftImages((prev) => [...prev, ...prepared].slice(0, 4));
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : "图片处理失败");
    }
  };

  const handleComposerPaste = (e: ClipboardEvent<HTMLTextAreaElement>) => {
    const imgs = extractClipboardImages(e);
    if (imgs.length > 0) {
      e.preventDefault();
      void appendDraftImages(imgs);
    }
  };

  const handleComposerDrop = (e: DragEvent<HTMLFormElement>) => {
    e.preventDefault();
    setDragOverComposer(false);
    const files = Array.from(e.dataTransfer.files ?? []).filter((f) =>
      f.type.startsWith("image/"),
    );
    if (files.length > 0) {
      void appendDraftImages(files);
    }
  };

  const submitTaskQuery = async (
    overrideQuery?: string,
    overrideThreadId?: string,
    bypassRunningCheck = false,
    expectedTurnsOverride?: number,
    overrideImageFilenames?: string[],
    overrideImagePreviewUrls?: string[],
  ) => {
    const rawQuery = (overrideQuery ?? queryInput).trim();
    const imagesToUpload = overrideQuery === undefined ? draftImages : [];
    const hasAttachedImages =
      imagesToUpload.length > 0 || (overrideImageFilenames?.length ?? 0) > 0;
    const query = rawQuery || (hasAttachedImages ? "请结合上传的图片进行投研分析" : "");
    if (!query || submitting || submittingRef.current || (!bypassRunningCheck && isRunning)) return;

    const tid = overrideThreadId ?? currentThreadId;
    const isNewThread = overrideThreadId != null && overrideThreadId !== selectedThreadId;
    const expectedTurns =
      expectedTurnsOverride ?? (isNewThread ? 1 : conversationTurns.length + 1);

    submittingRef.current = true;
    setSubmitting(true);
    shouldStickBottomRef.current = true;
    const initialPreviewUrls =
      overrideImagePreviewUrls ?? imagesToUpload.map((img) => img.dataUrl);
    setPendingTurn({ query, images: initialPreviewUrls, expectedTurns });
    setRightOverride(null);
    setSubmitError(null);
    setSseError(null);
    setLiveEvents([]);
    setLiveStatus("PENDING");
    requestAnimationFrame(() => scrollToBottom(true));

    try {
      let imageFilenames = overrideImageFilenames ?? [];
      if (imagesToUpload.length > 0) {
        const uploaded = await Promise.all(
          imagesToUpload.map((img) => uploadDispatchAttachment(img.dataUrl)),
        );
        imageFilenames = uploaded.map((u) => u.filename);
        setPendingTurn({ query, images: uploaded.map((u) => u.url), expectedTurns });
      }

      const created = await createTask({
        query,
        images: imageFilenames.length > 0 ? imageFilenames : undefined,
        idempotency_key: crypto.randomUUID(),
        thread_id: tid,
        use_account: prefs.useAccount && hasAccounts,
        account_id: prefs.useAccount && effectiveAccountId ? effectiveAccountId : undefined,
        use_memory: prefs.useMemory,
        archive: prefs.archive,
      });
      const finalTid = created.thread_id || tid;
      const isContinuingExisting = !isNewThread && Boolean(selectedThreadId && finalTid === selectedThreadId);
      const firstTitleSeed = isContinuingExisting
        ? threadTitles[finalTid] ||
          threadMessagesQuery.data?.messages.find((m) => m.role === "user" && m.content.trim())
            ?.content ||
          currentThreadEntry?.firstQuery ||
          query
        : query;
      setThreadTitles(saveThreadTitle(finalTid, firstTitleSeed));
      justCreatedThreadRef.current = finalTid;
      setSelectedThreadId(finalTid);
      setActiveTaskId(created.task_id);
      setTypingTaskId(created.task_id);
      setTypedCount(0);
      typedFloatRef.current = 0;
      setLiveStatus(created.status);
      setSearchParams({ thread: finalTid }, { replace: true });
      if (overrideQuery === undefined) {
        setQueryInput("");
        setDraftImages([]);
      }
      await queryClient.invalidateQueries({ queryKey: ["tasks"] });
      startSseSubscription(created.task_id, 0);
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : "提交任务失败");
      setLiveStatus(null);
      setPendingTurn(null);
      if (selectedThreadId) {
        void queryClient.invalidateQueries({ queryKey: ["threads", "messages", selectedThreadId] });
      }
    } finally {
      submittingRef.current = false;
      setSubmitting(false);
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void submitTaskQuery();
  };

  const handleComposerKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      if (!isRunning) {
        void submitTaskQuery();
      }
    }
  };

  const handleCancel = async () => {
    if (!targetTaskId || submitting || stopping) return;
    setCancellingTaskId(targetTaskId);
    try {
      const detail = await cancelTask(targetTaskId);
      setLiveStatus(detail.status);
      await queryClient.invalidateQueries({ queryKey: ["tasks"] });
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : "取消任务失败");
    } finally {
      setCancellingTaskId(null);
    }
  };

  const handleOpenReport = (report: ArbitrationResult, decisionId?: string) => {
    if (decisionId) {
      navigate(`/reports/${decisionId}`);
    } else {
      navigate("/reports/preview", { state: { report } });
    }
  };

  const handleRecordToPortfolio = (report: ArbitrationResult, decisionId?: string) => {
    const dec = report.decision;
    const isSellLike = dec.rating === "REDUCE" || dec.rating === "HIGH_RISK_AVOID";
    const refPrice = isSellLike
      ? (dec.exit_price_low ?? dec.current_price)
      : (dec.entry_price_high ?? dec.current_price);
    const prefillEntry: PortfolioPrefillEntry = {
      kind: isSellLike ? "SELL" : "BUY",
      stock_code: dec.stock_code,
      price: refPrice,
      recommended_position_pct: isSellLike ? null : dec.recommended_position_pct,
      decision_id: decisionId ?? null,
      note: `来自工作台裁决 ${dec.stock_code}（${dec.rating}）`,
    };
    navigate("/portfolio", { state: { prefillEntry } });
  };

  const handleArbitrateCandidate = (stockCode: string, stockName: string) => {
    const nextTid = crypto.randomUUID();
    setDraftThreadId(nextTid);
    setSelectedThreadId(null);
    setActiveTaskId(null);
    void submitTaskQuery(`深度仲裁 ${stockCode} ${stockName} 的配置价值与操作区间`, nextTid);
  };

  const handlePickSample = (sample: string) => {
    setQueryInput(sample);
    requestAnimationFrame(() => textareaRef.current?.focus());
  };

  const displayEvents: TaskEventItem[] = useMemo(() => {
    if (liveEvents.length > 0) return liveEvents;
    return taskDetailQuery.data?.events ?? [];
  }, [liveEvents, taskDetailQuery.data?.events]);

  const dispatchResult = useMemo(() => {
    const raw = taskResultQuery.data?.result;
    if (!raw || typeof raw !== "object" || !("artifacts" in raw)) return null;
    return raw as DispatchResponse;
  }, [taskResultQuery.data?.result]);

  const activeTaskMeta: TaskDetailResponse | TaskSummaryResponse | null =
    taskDetailQuery.data ?? currentThreadTask;
  const contextWindow = selectedThreadId
    ? (dispatchResult?.context_window ?? threadMessagesQuery.data?.context_window ?? null)
    : null;

  const isRunning =
    resolvedStatus === "PENDING" || resolvedStatus === "RUNNING" || resolvedStatus === "CANCELLING";
  const stopping =
    resolvedStatus === "CANCELLING" || (targetTaskId !== null && cancellingTaskId === targetTaskId);

  const primaryArbitration = dispatchResult?.artifacts.arbitration_reports?.[0] ?? null;
  const primaryDecisionId = dispatchResult?.archive?.decision_ids?.[0];
  const screenCandidates = dispatchResult?.artifacts.screening_candidates ?? [];
  const activeSandboxCharts = useMemo(() => {
    const list: Array<{ filename: string; label?: string }> = [];
    for (const item of dispatchResult?.artifacts.analysis_results ?? []) {
      for (const ch of item.charts ?? []) {
        const fname = ch.filename || ch.path.split(/[/\\]/).pop() || "";
        if (fname) list.push({ filename: fname, label: item.title || fname });
      }
    }
    return list;
  }, [dispatchResult?.artifacts.analysis_results]);

  const hasArbitration = Boolean(primaryArbitration);
  const hasToolsResult =
    screenCandidates.length > 0 ||
    (dispatchResult?.artifacts.web_search_results.length ?? 0) > 0 ||
    (dispatchResult?.artifacts.analysis_results.length ?? 0) > 0;

  const conversationTurns = useMemo(
    () => parseConversationTurns(threadMessagesQuery.data?.messages ?? []),
    [threadMessagesQuery.data?.messages],
  );

  const rawPayloadQuery = (activeTaskMeta as TaskDetailResponse | null)?.request_payload?.query;
  const activeTaskQuery =
    pendingQuery || (typeof rawPayloadQuery === "string" ? rawPayloadQuery : "");

  const pendingTurnPersisted = Boolean(
    pendingTurn &&
      conversationTurns.length >= pendingTurn.expectedTurns &&
      conversationTurns[conversationTurns.length - 1]?.userContent.trim() ===
        pendingTurn.query.trim(),
  );

  useEffect(() => {
    if (pendingTurnPersisted) {
      setPendingTurn(null);
    }
  }, [pendingTurnPersisted]);

  const hasUnpersistedActiveTurn =
    Boolean(pendingTurn && !pendingTurnPersisted) ||
    (Boolean(targetTaskId) && conversationTurns.length === 0);

  // 仅对本轮新生成且已完成的最新回复播放前端打字机动画（历史会话切换直接完整展示）
  const activeTypingFullText = useMemo(() => {
    if (!typingTaskId || typingTaskId !== targetTaskId || !isTerminal) return "";
    if (hasUnpersistedActiveTurn) {
      return dispatchResult?.answer ?? "";
    }
    const lastTurn = conversationTurns[conversationTurns.length - 1];
    return lastTurn?.finalAnswer || dispatchResult?.answer || "";
  }, [
    typingTaskId,
    targetTaskId,
    isTerminal,
    hasUnpersistedActiveTurn,
    conversationTurns,
    dispatchResult?.answer,
  ]);

  const activeTypingChars = useMemo(
    () => (activeTypingFullText ? Array.from(activeTypingFullText) : []),
    [activeTypingFullText],
  );

  useEffect(() => {
    if (!typingTaskId || typingTaskId !== targetTaskId || activeTypingChars.length === 0) return;

    const total = activeTypingChars.length;
    if (typedFloatRef.current >= total) {
      setTypingTaskId(null);
      return;
    }

    // 自适应流速：短回复约 52 字/秒，长研报最高 220 字/秒（约 7~10 秒输出完毕）
    const charsPerSec = Math.min(220, Math.max(52, Math.ceil(total / 7.5)));
    let rafId = 0;
    let prevTs = performance.now();
    let lastCommitTs = 0;

    const step = (now: number) => {
      const dt = Math.min(0.08, Math.max(0, (now - prevTs) / 1000));
      prevTs = now;
      typedFloatRef.current = Math.min(total, typedFloatRef.current + dt * charsPerSec);
      const nextCount = Math.floor(typedFloatRef.current);

      if (nextCount >= total) {
        setTypedCount(total);
        setTypingTaskId(null);
        if (shouldStickBottomRef.current) {
          requestAnimationFrame(() => scrollToBottom(false));
        }
        return;
      }

      if (now - lastCommitTs >= 32) {
        lastCommitTs = now;
        setTypedCount(nextCount);
        if (shouldStickBottomRef.current) {
          scrollToBottom(false);
        }
      }
      rafId = window.requestAnimationFrame(step);
    };

    rafId = window.requestAnimationFrame(step);
    return () => window.cancelAnimationFrame(rafId);
  }, [typingTaskId, targetTaskId, activeTypingChars]);

  const isTypingActiveReply =
    Boolean(typingTaskId) &&
    typingTaskId === targetTaskId &&
    activeTypingChars.length > 0 &&
    typedCount < activeTypingChars.length;

  const typedActiveReplyText = useMemo(() => {
    if (!isTypingActiveReply) return activeTypingFullText;
    return activeTypingChars.slice(0, Math.max(1, typedCount)).join("");
  }, [isTypingActiveReply, activeTypingFullText, activeTypingChars, typedCount]);

  const isEmptyConversation =
    !targetTaskId &&
    !pendingQuery &&
    conversationTurns.length === 0 &&
    displayEvents.length === 0 &&
    !dispatchResult;

  useEffect(() => {
    if (isEmptyConversation) {
      scrollContainerRef.current?.scrollTo({ top: 0, behavior: "auto" });
      return;
    }
    if (!shouldStickBottomRef.current) return;
    const raf = requestAnimationFrame(() => scrollToBottom(false));
    return () => cancelAnimationFrame(raf);
  }, [
    isEmptyConversation,
    selectedThreadId,
    targetTaskId,
    threadMessagesQuery.dataUpdatedAt,
    conversationTurns.length,
    displayEvents.length,
    dispatchResult?.answer,
    pendingQuery,
  ]);

  const autoRightOpen = isDesktop && (hasArbitration || screenCandidates.length > 0);
  const rightOpen = rightOverride ?? autoRightOpen;

  const {
    width: rightSidebarWidth,
    resizing: rightSidebarResizing,
    handlePointerDown: handleRightResizeStart,
    resetWidth: resetRightWidth,
  } = useResizableSidebar({
    storageKey: RIGHT_SIDEBAR_WIDTH_KEY,
    defaultWidth: RIGHT_SIDEBAR_DEFAULT_WIDTH,
    minWidth: RIGHT_SIDEBAR_MIN_WIDTH,
    maxWidth: RIGHT_SIDEBAR_MAX_WIDTH,
    side: "right",
    minCenterWidth: 560,
    collapsed: !rightOpen,
    collapsedWidth: 0,
    collapseThreshold: RIGHT_SIDEBAR_COLLAPSE_THRESHOLD,
    expandThreshold: RIGHT_SIDEBAR_EXPAND_THRESHOLD,
    onAutoCollapse: () => setRightOverride(false),
    onAutoExpand: () => setRightOverride(true),
  });

  const currentThreadEntry = threadList.find(
    (t) => t.threadId === (selectedThreadId ?? currentThreadId),
  );
  const currentSessionTitle = selectedThreadId
    ? threadTitles[selectedThreadId] ||
      currentThreadEntry?.firstQuery ||
      (currentThreadTask
        ? `对话记录 · ${formatDateTime(currentThreadTask.created_at).slice(5, 16)}`
        : "历史对话")
    : "新建投研会话";

  const recentDecisions = recentDecisionsQuery.data ?? [];

  const canSend =
    !submitting && !stopping && Boolean(queryInput.trim() || draftImages.length > 0);

  const renderComposerForm = (variant: "hero" | "dock") => (
    <form
      onSubmit={handleSubmit}
      onDragOver={(e) => {
        e.preventDefault();
        if (!dragOverComposer) setDragOverComposer(true);
      }}
      onDragLeave={() => setDragOverComposer(false)}
      onDrop={handleComposerDrop}
      className={`rounded-xl border bg-surface shadow-card transition-[border-color,box-shadow] duration-150 focus-within:border-accent focus-within:ring-2 focus-within:ring-accent/15 ${
        dragOverComposer ? "border-accent ring-2 ring-accent/20" : "border-strong"
      } ${variant === "hero" ? "p-4 sm:px-5 sm:py-4" : "px-4 py-3"}`}
    >
      {draftImages.length > 0 && (
        <div className="mb-2 flex flex-wrap gap-2">
          {draftImages.map((img) => (
            <div
              key={img.id}
              className="group relative h-14 w-16 overflow-hidden rounded-lg border border-strong bg-surface-2"
            >
              <button
                type="button"
                onClick={() => setPreviewImageUrl(img.dataUrl)}
                className="block h-full w-full cursor-zoom-in"
              >
                <img src={img.dataUrl} alt={img.name} className="h-full w-full object-cover" />
              </button>
              <button
                type="button"
                onClick={() =>
                  setDraftImages((prev) => prev.filter((item) => item.id !== img.id))
                }
                aria-label="移除图片"
                className="absolute top-1 right-1 grid h-4 w-4 place-items-center rounded-full bg-black/70 text-white hover:bg-bull"
              >
                <X className="h-3 w-3" strokeWidth={1.5} />
              </button>
            </div>
          ))}
        </div>
      )}

      <div>
        <textarea
          ref={textareaRef}
          rows={variant === "hero" ? 2 : 1}
          value={queryInput}
          onPaste={handleComposerPaste}
          onChange={(e) => setQueryInput(e.target.value)}
          onKeyDown={handleComposerKeyDown}
          placeholder="输入 6 位标的代码、选股条件或持仓风险问题"
          className={`block max-h-36 w-full resize-none bg-transparent px-0.5 py-1 leading-relaxed text-primary placeholder:text-muted focus:outline-none ${
            variant === "hero" ? "min-h-14 text-sm" : "min-h-10 text-sm"
          }`}
        />
      </div>

      {/* 底部提交栏 */}
      <div className="mt-2 flex items-center justify-between gap-2">
        <div className="flex items-center gap-1">
          <button
            type="button"
            disabled={draftImages.length >= 4 || submitting}
            onClick={() => composerFileInputRef.current?.click()}
            title="上传图片（支持 Ctrl+V 粘贴或拖拽，最多 4 张）"
            aria-label="上传图片"
            className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-transparent text-muted transition-[background-color,border-color,color] duration-150 hover:border-subtle hover:bg-hover hover:text-primary disabled:opacity-40"
          >
            <Plus className="h-4 w-4" strokeWidth={1.5} />
          </button>
          <input
            ref={composerFileInputRef}
            type="file"
            accept="image/*"
            multiple
            className="hidden"
            onChange={(e) => {
              const list = Array.from(e.target.files ?? []);
              e.target.value = "";
              void appendDraftImages(list);
            }}
          />

          <ComposerPreferencesPopover
            prefs={prefs}
            onUpdate={updatePrefs}
            accounts={accounts}
            selectedAccountId={effectiveAccountId}
            placement={variant === "hero" ? "down" : "up"}
          />
        </div>

        <div className="flex items-center gap-2">
          {variant === "hero" && (
            <span className="hidden items-center gap-1 text-xs text-muted sm:inline-flex">
              <kbd className="kbd-key">Enter</kbd>
              <span>发送</span>
            </span>
          )}

          {!isEmptyConversation && <ContextWindowPopover contextWindow={contextWindow} />}

          <button
            type={isRunning ? "button" : "submit"}
            onClick={isRunning ? handleCancel : undefined}
            disabled={
              submitting ||
              stopping ||
              (isRunning ? !targetTaskId : !queryInput.trim() && draftImages.length === 0)
            }
            title={isRunning ? "停止任务" : "发送"}
            aria-label={isRunning ? "停止任务" : "发送"}
            className={`grid h-8 w-8 shrink-0 place-items-center rounded-lg transition-[background-color,border-color,color,transform,opacity] duration-150 disabled:cursor-not-allowed disabled:opacity-45 ${
              isRunning
                ? "btn-danger"
                : canSend
                  ? "btn-primary"
                  : "border border-subtle bg-surface-2 text-muted"
            }`}
          >
            {submitting || stopping ? (
              <Loader2 className="h-4 w-4 animate-spin" strokeWidth={1.5} />
            ) : isRunning ? (
              <Square className="h-3 w-3 fill-current" strokeWidth={1.5} />
            ) : (
              <ArrowUp className="h-4 w-4" strokeWidth={1.5} />
            )}
          </button>
        </div>
      </div>
    </form>
  );

  return (
    <div className="relative flex h-full min-h-0 overflow-hidden bg-canvas">
      {/* 窄屏右侧栏遮罩层 */}
      {!isDesktop && rightOpen && (
        <div
          aria-hidden="true"
          onClick={() => setRightOverride(false)}
          className="absolute inset-0 z-20 bg-[var(--scrim-bg)] lg:hidden"
        />
      )}

      {/* 中间主区域 */}
      <section className="relative flex min-w-0 flex-1 flex-col overflow-hidden bg-canvas">
        {/* 顶栏 */}
        <header className="relative z-10 flex h-14 shrink-0 items-center justify-between gap-3 px-4 sm:px-6">
          <div className="flex min-w-0 items-center gap-2">
            {!isEmptyConversation && (
              <h1
                className="heading-tight truncate text-sm font-semibold text-primary"
                title={currentSessionTitle}
              >
                {currentSessionTitle}
              </h1>
            )}
          </div>

          <div className="flex shrink-0 items-center gap-2">
            <button
              type="button"
              onClick={() => setRightOverride(!rightOpen)}
              className={`inline-flex h-8 items-center gap-1.5 rounded-lg border px-3 text-xs font-medium transition-[background-color,border-color,color] duration-150 ${
                rightOpen
                  ? "border-accent/35 bg-accent-soft text-accent"
                  : "border-subtle bg-surface text-secondary hover:border-strong hover:bg-hover hover:text-primary"
              }`}
            >
              {rightOpen ? (
                <PanelRightClose className="h-4 w-4" strokeWidth={1.5} />
              ) : (
                <PanelRightOpen className="h-4 w-4" strokeWidth={1.5} />
              )}
              <span>{hasToolsResult && !hasArbitration ? "候选池" : "结果栏"}</span>
            </button>
          </div>
        </header>

        {/* 对话流主内容区 */}
        <div
          ref={scrollContainerRef}
          onScroll={(e) => {
            const el = e.currentTarget;
            shouldStickBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 120;
          }}
          className="relative z-10 flex-1 overflow-y-auto px-4 py-4 sm:px-6 sm:py-6"
        >
          <div
            className={
              isEmptyConversation
                ? "mx-auto flex min-h-full w-full max-w-[840px] flex-col space-y-6"
                : "mx-auto w-full max-w-[840px] space-y-6"
            }
          >
            {needsModelSetup && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber/30 bg-amber-soft px-4 py-3 text-xs text-amber">
                <span className="font-medium">
                  尚未配置模型 API Key，配置后即可开始投研分析（行情与财报默认走内置免费源）
                </span>
                <Link
                  to="/settings"
                  className="shrink-0 rounded-lg border border-amber/35 bg-surface px-3 py-1 text-xs font-medium text-primary transition-colors hover:bg-hover"
                >
                  前往配置
                </Link>
              </div>
            )}
            {submitError && <ErrorBanner message={submitError} />}
            {sseError && <ErrorBanner message={sseError} />}

            {/* 空态工作台 */}
            {isEmptyConversation && (
              <div className="my-auto flex w-full flex-col items-center py-4 sm:py-8">
                <h2 className="editorial-title text-center text-2xl font-medium tracking-tight sm:text-[28px]">
                  今天想研究哪只股票？
                </h2>

                {/* 居中命令输入框 */}
                <div className="mt-6 w-full max-w-[760px]">{renderComposerForm("hero")}</div>

                {/* 4 张中性投研场景模板卡 */}
                <div className="mt-6 grid w-full max-w-[760px] grid-cols-1 gap-3 text-left sm:grid-cols-2">
                  {SAMPLE_PROMPTS.map((item) => {
                    const Icon = item.icon;
                    return (
                      <button
                        key={item.category}
                        type="button"
                        onClick={() => handlePickSample(item.query)}
                        className="surface-card surface-card-interactive group flex items-start gap-3 rounded-xl p-4 text-left"
                      >
                        <span className="mt-0.5 grid h-8 w-8 shrink-0 place-items-center rounded-lg border border-subtle bg-surface-2 text-muted transition-colors duration-150 group-hover:text-primary">
                          <Icon className="h-4 w-4" strokeWidth={1.5} />
                        </span>
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-xs font-medium text-secondary">
                              {item.category}
                            </span>
                            <ArrowRight
                              className="h-3.5 w-3.5 text-muted transition-[transform,color] duration-150 group-hover:translate-x-0.5 group-hover:text-accent"
                              strokeWidth={1.5}
                            />
                          </div>
                          <p className="mt-1 mb-0 line-clamp-2 text-sm leading-relaxed text-primary">
                            {item.query}
                          </p>
                          <div className="mt-1.5 text-xs text-muted">{item.subtitle}</div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {/* 多轮对话流 */}
            {conversationTurns.map((turn, idx) => {
              const isLastTurn = idx === conversationTurns.length - 1;
              const attachLiveTaskToLast =
                isLastTurn && !hasUnpersistedActiveTurn && Boolean(targetTaskId);
              const replyContent =
                turn.finalAnswer ||
                (attachLiveTaskToLast && isTerminal && dispatchResult?.answer
                  ? dispatchResult.answer
                  : "");
              const showLiveTrace =
                attachLiveTaskToLast && hasTraceContent(displayEvents, isRunning);
              const hasHistoricalTrace = turn.toolSteps.some((s) => s.calls.length > 0);
              const traceNode = showLiveTrace ? (
                <ExecutionTracePanel
                  taskId={targetTaskId}
                  events={displayEvents}
                  status={resolvedStatus}
                  dispatchResult={dispatchResult}
                  hasFinalReply={Boolean(replyContent)}
                />
              ) : hasHistoricalTrace ? (
                <HistoricalTurnTrace
                  steps={turn.toolSteps}
                  hasFinalReply={Boolean(replyContent)}
                />
              ) : null;

              return (
                <div key={idx} className="space-y-4">
                  <div className="flex flex-col items-end gap-2">
                    {turn.userImages.length > 0 && (
                      <div className="flex max-w-[80%] flex-wrap justify-end gap-2">
                        {turn.userImages.map((imgUrl, iIdx) => (
                          <button
                            key={`${imgUrl}-${iIdx}`}
                            type="button"
                            onClick={() => setPreviewImageUrl(imgUrl)}
                            className="overflow-hidden rounded-xl border border-strong bg-surface transition-colors duration-150 hover:border-accent"
                          >
                            <img
                              src={imgUrl}
                              alt={`上传图片 ${iIdx + 1}`}
                              loading="lazy"
                              className="max-h-36 max-w-[200px] object-cover"
                            />
                          </button>
                        ))}
                      </div>
                    )}
                    <div className="selectable max-w-[80%] rounded-xl rounded-br-sm border border-accent/25 bg-accent-soft px-4 py-3 text-sm leading-relaxed font-medium text-primary">
                      {turn.userContent}
                    </div>
                  </div>

                  <AssistantReplyCard
                    trace={traceNode}
                    content={
                      attachLiveTaskToLast && isTypingActiveReply
                        ? typedActiveReplyText
                        : replyContent
                    }
                    isTyping={attachLiveTaskToLast && isTypingActiveReply}
                    charts={attachLiveTaskToLast ? activeSandboxCharts : undefined}
                    onRegenerate={
                      turn.userContent.trim()
                        ? () => void handleRegenerateTurn(idx, turn.userContent, turn.userImages)
                        : undefined
                    }
                    regenerateDisabled={isRunning || submitting || regenerating}
                  />
                </div>
              );
            })}

            {/* 当前活跃轮次 */}
            {hasUnpersistedActiveTurn && (() => {
              const activeReply = isTerminal && dispatchResult?.answer ? dispatchResult.answer : "";
              const activeTrace = hasTraceContent(displayEvents, isRunning) ? (
                <ExecutionTracePanel
                  taskId={targetTaskId}
                  events={displayEvents}
                  status={resolvedStatus}
                  dispatchResult={dispatchResult}
                  hasFinalReply={Boolean(activeReply)}
                />
              ) : null;
              const activeImages = pendingTurn?.images ?? [];

              return (
                <div className="space-y-4">
                  {(activeTaskQuery || activeImages.length > 0) && (
                    <div className="flex flex-col items-end gap-2">
                      {activeImages.length > 0 && (
                        <div className="flex max-w-[80%] flex-wrap justify-end gap-2">
                          {activeImages.map((imgUrl, iIdx) => (
                            <button
                              key={`${imgUrl}-${iIdx}`}
                              type="button"
                              onClick={() => setPreviewImageUrl(imgUrl)}
                              className="overflow-hidden rounded-xl border border-strong bg-surface transition-colors duration-150 hover:border-accent"
                            >
                              <img
                                src={imgUrl}
                                alt={`上传图片 ${iIdx + 1}`}
                                className="max-h-36 max-w-[200px] object-cover"
                              />
                            </button>
                          ))}
                        </div>
                      )}
                      {activeTaskQuery && (
                        <div className="selectable max-w-[80%] rounded-xl rounded-br-sm border border-accent/25 bg-accent-soft px-4 py-3 text-sm leading-relaxed font-medium text-primary">
                          {activeTaskQuery}
                        </div>
                      )}
                    </div>
                  )}

                  <AssistantReplyCard
                    trace={activeTrace}
                    content={isTypingActiveReply ? typedActiveReplyText : activeReply}
                    isTyping={isTypingActiveReply}
                    charts={isTerminal ? activeSandboxCharts : undefined}
                    onRegenerate={
                      activeTaskQuery.trim()
                        ? () =>
                            void handleRegenerateTurn(
                              conversationTurns.length,
                              activeTaskQuery,
                              activeImages,
                            )
                        : undefined
                    }
                    regenerateDisabled={isRunning || submitting || regenerating}
                  />
                </div>
              );
            })()}

            {/* 暂停提示 */}
            {resolvedStatus === "INTERRUPTED" && (
              <div className="flex items-center gap-2.5 rounded-xl border border-amber/35 bg-amber-soft px-4 py-3 text-xs text-amber">
                <AlertTriangle className="h-4 w-4 shrink-0" strokeWidth={1.5} />
                <span>
                  任务因步数或预算限制已暂停（{activeTaskMeta?.stop_reason ?? "INTERRUPTED"}），可直接继续发送指令衔接进度。
                </span>
              </div>
            )}

            {/* 选股失败提示 */}
            {dispatchResult?.artifacts.screener_failure && (
              <ErrorBanner message={`选股受阻：${dispatchResult.artifacts.screener_failure.message}`} />
            )}

            {resolvedStatus === "FAILED" && activeTaskMeta?.error_message && (
              <ErrorBanner message={`任务失败：${activeTaskMeta.error_message}`} />
            )}
          </div>
        </div>

        {/* 会话进行中底部输入框 */}
        {!isEmptyConversation && (
          <footer className="relative z-10 bg-transparent px-4 pt-1 pb-4 sm:px-6 sm:pb-5">
            <div className="mx-auto w-full max-w-[840px]">{renderComposerForm("dock")}</div>
          </footer>
        )}
      </section>

      {/* 右侧栏收起态边缘拖拽展开热区 */}
      {!rightOpen && isDesktop && (
        <div
          role="separator"
          aria-orientation="vertical"
          aria-label="向左拖动展开结果栏"
          title="向左拖动或双击展开结果栏"
          onPointerDown={handleRightResizeStart}
          onDoubleClick={() => setRightOverride(true)}
          className="group relative z-30 hidden w-1.5 shrink-0 cursor-col-resize select-none lg:block"
        >
          <span
            aria-hidden="true"
            className={`pointer-events-none absolute inset-y-0 right-0 w-0.5 transition-colors duration-150 ${
              rightSidebarResizing ? "bg-accent" : "bg-transparent group-hover:bg-accent/60"
            }`}
          />
        </div>
      )}

      {/* 右侧裁决摘要与候选池栏 */}
      {rightOpen && (
        <aside
          style={isDesktop ? { width: `${rightSidebarWidth}px` } : undefined}
          className="absolute inset-y-0 right-0 z-30 flex min-h-0 w-[360px] max-w-[92%] shrink-0 border-l border-subtle bg-sidebar shadow-elevated lg:relative lg:z-auto lg:max-w-none lg:shadow-none"
        >
          {isDesktop && (
            <div
              role="separator"
              aria-orientation="vertical"
              aria-label="调整右侧边栏宽度"
              title="拖动调整宽度（双击还原默认）"
              onPointerDown={handleRightResizeStart}
              onDoubleClick={resetRightWidth}
              className="group absolute inset-y-0 left-0 z-40 w-2 -translate-x-1/2 cursor-col-resize select-none"
            >
              <span
                aria-hidden="true"
                className={`pointer-events-none absolute inset-y-0 left-1/2 w-0.5 -translate-x-1/2 transition-colors duration-150 ${
                  rightSidebarResizing ? "bg-accent" : "bg-transparent group-hover:bg-accent/60"
                }`}
              />
            </div>
          )}

          <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto p-4">
            {screenCandidates.length > 0 && !primaryArbitration ? (
              <ScreenerCandidatesPanel
                candidates={screenCandidates}
                summary={dispatchResult?.artifacts.screening_summaries[0]}
                onArbitrateStock={handleArbitrateCandidate}
              />
            ) : (
              <>
                {primaryArbitration && (
                  <VerdictDossierCard
                    report={primaryArbitration}
                    decisionId={primaryDecisionId}
                    onOpenReport={handleOpenReport}
                    onRecordToPortfolio={handleRecordToPortfolio}
                  />
                )}

                <div className="shrink-0 space-y-2">
                  <div className="flex items-center justify-between px-0.5 text-xs">
                    <span className="font-medium text-secondary">近期决策记录</span>
                    <Link
                      to="/archives"
                      className="text-xs font-medium text-accent transition-colors duration-150 hover:text-accent-hover"
                    >
                      全部档案 →
                    </Link>
                  </div>

                  {recentDecisions.length > 0 ? (
                    <div className="divide-y divide-subtle rounded-xl border border-subtle bg-surface">
                      {recentDecisions.map((item) => (
                        <button
                          key={item.id}
                          type="button"
                          onClick={() => navigate(`/reports/${item.id}`)}
                          className="flex w-full items-center justify-between gap-2 px-3 py-2.5 text-left transition-colors duration-150 hover:bg-hover"
                        >
                          <div>
                            <div className="mono text-sm font-medium text-primary">
                              {item.stock_code}
                            </div>
                            <div className="mono mt-0.5 text-xs text-muted">
                              {formatDateShort(item.completed_at)}
                            </div>
                          </div>
                          <RatingBadge rating={item.rating} />
                        </button>
                      ))}
                    </div>
                  ) : (
                    <div className="rounded-xl border border-dashed border-strong bg-surface-2/50 px-4 py-5 text-center text-xs leading-relaxed text-muted">
                      完成单股分析并开启“自动归档”后，决策记录将显示在此处。
                    </div>
                  )}
                </div>
              </>
            )}
          </div>
        </aside>
      )}
      {/* 图片大图预览灯箱 */}
      {previewImageUrl && (
        <div
          role="dialog"
          aria-modal="true"
          onClick={() => setPreviewImageUrl(null)}
          className="fixed inset-0 z-[120] flex items-center justify-center bg-[var(--scrim-bg)] p-4"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="popover-surface relative max-h-[90vh] max-w-[92vw] overflow-hidden rounded-xl"
          >
            <button
              type="button"
              onClick={() => setPreviewImageUrl(null)}
              aria-label="关闭预览"
              className="absolute top-3 right-3 z-10 grid h-8 w-8 place-items-center rounded-lg bg-black/65 text-white hover:bg-black/80"
            >
              <X className="h-4 w-4" strokeWidth={1.5} />
            </button>
            <img
              src={previewImageUrl}
              alt="上传截图预览"
              className="max-h-[88vh] max-w-[90vw] object-contain"
            />
          </div>
        </div>
      )}
    </div>
  );
}
