import { useState } from "react";
import { useLocation, useNavigate, useParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  ArrowLeft,
  Download,
  Link2,
  ReceiptText,
  ShieldCheck,
  TrendingDown,
  TrendingUp,
} from "lucide-react";
import { getDecisionArchive, getDecisionTrades } from "@/api/endpoints";
import type { ArbitrationResult, TechnicalFact, TechnicalInterpretation } from "@/api/types";
import { ExecutionCheckBadge, LedgerKindBadge, RatingBadge } from "@/components/Badges";
import { MarkdownContent } from "@/components/MarkdownContent";
import { PriceLadderSvg } from "@/components/PriceLadderSvg";
import { EmptyState, ErrorBanner, Modal, Spinner } from "@/components/UiPrimitives";
import { NumberTicker, SlidingTabs } from "@/components/VisualEffects";
import {
  formatDateTime,
  formatHoldingHorizon,
  formatMoney,
  formatNumber,
  formatPct,
} from "@/lib/format";
import type { PortfolioPrefillEntry } from "@/features/portfolio/PortfolioPage";
import { getChartPalette, useTheme } from "@/lib/theme";

type AnalystTab = "technical" | "fundamental" | "news" | "sentiment";

function formatDeltaVsCurrent(price: number, currentPrice: number): string {
  if (!Number.isFinite(currentPrice) || currentPrice <= 0) return "—";
  const pct = ((price - currentPrice) / currentPrice) * 100;
  const sign = pct > 0 ? "+" : "";
  return `${sign}${pct.toFixed(2)}%`;
}

function signedTrendClass(val: number | null | undefined): string {
  if (val == null || !Number.isFinite(val) || val === 0) return "text-muted";
  return val > 0 ? "text-bull" : "text-bear";
}

function TechnicalLevelsPanel({
  fact,
  report,
}: {
  fact: TechnicalFact;
  report: TechnicalInterpretation | null;
}) {
  const { theme, isDark } = useTheme();
  const palette = getChartPalette(theme);

  const maRows = [
    { label: "MA5", val: fact.ma5, dot: palette.gold },
    { label: "MA10", val: fact.ma10, dot: isDark ? "#38BDF8" : "#0284C7" },
    { label: "MA20", val: fact.ma20, dot: palette.amber },
    { label: "MA60", val: fact.ma60, dot: palette.accent },
  ];
  const resistances = report?.key_resistances ?? [];
  const supports = report?.key_supports ?? [];

  return (
    <div className="space-y-4 border-b border-subtle pb-4 lg:border-r lg:border-b-0 lg:pr-6 lg:pb-0">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="font-semibold text-primary">均线与关键价位结构</span>
        <span className="mono text-muted">{fact.trade_date}</span>
      </div>

      {/* 顶部核心状态细线带 */}
      <div className="grid grid-cols-2 gap-x-5 gap-y-3 border-y border-subtle py-3 sm:grid-cols-4">
        <div>
          <div className="text-xs text-muted">参考现价</div>
          <div className="mono mt-1 text-base font-semibold text-primary">
            ¥{formatNumber(fact.current_price)}
          </div>
        </div>
        <div>
          <div className="text-xs text-muted">近 20 日区间</div>
          <div className="mono mt-1 text-sm font-medium text-secondary">
            {fact.recent_20d_low != null && fact.recent_20d_high != null
              ? `${formatNumber(fact.recent_20d_low)} ~ ${formatNumber(fact.recent_20d_high)}`
              : "—"}
          </div>
        </div>
        <div>
          <div className="text-xs text-muted">均线形态</div>
          <div className="mt-1 text-sm font-medium text-primary">{fact.ma_trend}</div>
        </div>
        <div>
          <div className="text-xs text-muted">MA20 乖离率</div>
          <div className={`mono mt-1 text-sm font-medium ${signedTrendClass(fact.bias_ma20)}`}>
            {fact.bias_ma20 != null ? formatPct(fact.bias_ma20, true) : "—"}
          </div>
        </div>
      </div>

      {/* 四条均线对比带 */}
      <div className="grid grid-cols-2 gap-x-5 gap-y-3 sm:grid-cols-4">
        {maRows.map((m) => (
          <div key={m.label}>
            <div className="flex items-center gap-1.5 text-xs text-muted">
              <span className="h-2 w-2 rounded-full" style={{ backgroundColor: m.dot }} />
              <span className="mono font-medium">{m.label}</span>
            </div>
            <div className="mono mt-1 text-sm font-semibold text-primary">
              {m.val != null ? formatNumber(m.val) : "—"}
            </div>
            {m.val != null && (
              <div className="mono mt-0.5 text-xs text-muted">
                较现价 {formatDeltaVsCurrent(m.val, fact.current_price)}
              </div>
            )}
          </div>
        ))}
      </div>

      {/* 关键阻力、支撑与破位警戒 */}
      <div className="space-y-2.5 border-t border-subtle pt-3 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <span className="w-20 shrink-0 font-medium text-muted">关键阻力位</span>
          {resistances.length > 0 ? (
            resistances.map((r, idx) => (
              <span
                key={`res-${idx}`}
                className="mono rounded-md border border-bull/30 bg-bull-soft px-2.5 py-1 font-medium text-bull"
              >
                {formatNumber(r)} ({formatDeltaVsCurrent(r, fact.current_price)})
              </span>
            ))
          ) : (
            <span className="text-muted">暂无识别</span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="w-20 shrink-0 font-medium text-muted">关键支撑位</span>
          {supports.length > 0 ? (
            supports.map((s, idx) => (
              <span
                key={`sup-${idx}`}
                className="mono rounded-md border border-bear/30 bg-bear-soft px-2.5 py-1 font-medium text-bear"
              >
                {formatNumber(s)} ({formatDeltaVsCurrent(s, fact.current_price)})
              </span>
            ))
          ) : (
            <span className="text-muted">暂无识别</span>
          )}
        </div>

        {report?.breakdown_level != null && (
          <div className="flex flex-wrap items-center gap-2">
            <span className="w-20 shrink-0 font-medium text-muted">破位警戒位</span>
            <span className="mono rounded-md border border-amber/35 bg-amber-soft px-2.5 py-1 font-medium text-amber">
              {formatNumber(report.breakdown_level)} (
              {formatDeltaVsCurrent(report.breakdown_level, fact.current_price)})
            </span>
          </div>
        )}

        {fact.chart_path && (
          <div className="mono pt-0.5 text-xs text-muted">本地图表：{fact.chart_path}</div>
        )}
      </div>
    </div>
  );
}

function DominantSideLabel({ side }: { side: string }) {
  if (side === "BULL_DOMINANT") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-md border border-bull/30 bg-bull-soft px-2 py-1 text-xs font-medium leading-none text-bull">
        <span className="h-1.5 w-1.5 rounded-full bg-bull" />
        多方占优
      </span>
    );
  }
  if (side === "BEAR_DOMINANT") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-md border border-bear/30 bg-bear-soft px-2 py-1 text-xs font-medium leading-none text-bear">
        <span className="h-1.5 w-1.5 rounded-full bg-bear" />
        空方占优
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 rounded-md border border-gold/30 bg-gold-soft px-2 py-1 text-xs font-medium leading-none text-gold">
      <span className="h-1.5 w-1.5 rounded-full bg-gold" />
      势均力敌
    </span>
  );
}

export function ReportPage() {
  const { decisionId } = useParams<{ decisionId: string }>();
  const location = useLocation();
  const navigate = useNavigate();
  const { theme, isDark } = useTheme();
  const palette = getChartPalette(theme);

  const [activeTab, setActiveTab] = useState<AnalystTab>("technical");
  const [tradesModalOpen, setTradesModalOpen] = useState(false);

  const previewReport = (location.state as { report?: ArbitrationResult } | null)?.report;
  const isPreview = decisionId === "preview" && Boolean(previewReport);

  const detailQuery = useQuery({
    queryKey: ["archives", "decision", decisionId],
    queryFn: () => getDecisionArchive(decisionId!),
    enabled: Boolean(decisionId && !isPreview),
  });

  const tradesQuery = useQuery({
    queryKey: ["archives", "decision-trades", decisionId],
    queryFn: () => getDecisionTrades(decisionId!),
    enabled: Boolean(decisionId && !isPreview),
  });

  if (!isPreview && detailQuery.isLoading) {
    return (
      <div className="p-6">
        <Spinner label="正在加载仲裁报告…" />
      </div>
    );
  }

  if (!isPreview && detailQuery.error) {
    return (
      <div className="p-6">
        <ErrorBanner
          message={(detailQuery.error as Error).message}
          onRetry={() => void detailQuery.refetch()}
        />
      </div>
    );
  }

  const archiveMeta = detailQuery.data;
  const report: ArbitrationResult | undefined = isPreview
    ? previewReport
    : archiveMeta?.report_payload;

  if (!report) {
    return (
      <div className="p-6">
        <EmptyState title="未找到仲裁报告数据" />
      </div>
    );
  }

  const { decision, bundle, debate_record, execution_check, holding_context } = report;
  const memo = debate_record.memo;
  const trades = tradesQuery.data ?? [];
  const dataDate =
    bundle.technical_fact?.trade_date ??
    archiveMeta?.dates.trade_date ??
    decision.timestamp?.slice(0, 10) ??
    "未知";

  const handleExportJson = () => {
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `FinArbiter_${decision.stock_code}_${dataDate}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const stageItems = [
    {
      key: "analysts",
      label: "四维分析",
      color: palette.accent,
      sec: report.stage_elapsed.analysts ?? bundle.total_elapsed ?? 0,
    },
    {
      key: "debate",
      label: "多空辩论",
      color: palette.textSecondary,
      sec: report.stage_elapsed.debate ?? 0,
    },
    {
      key: "judgement",
      label: "终审裁决",
      color: palette.textMuted,
      sec: report.stage_elapsed.judgement ?? 0,
    },
  ];
  const sumStageSec = stageItems.reduce((acc, s) => acc + s.sec, 0) || report.total_elapsed || 1;

  const confScore = Math.max(0, Math.min(100, decision.confidence_score));
  const confRadius = 35;
  const confCirc = 2 * Math.PI * confRadius;
  const confOffset = confCirc * (1 - confScore / 100);
  const confTrack = isDark ? "rgba(255, 255, 255, 0.12)" : "rgba(15, 23, 42, 0.09)";
  const confStroke =
    decision.rating === "REDUCE"
      ? palette.bear
      : decision.rating === "BUY" || decision.rating === "STRONG_BUY"
        ? palette.bull
        : palette.gold;
  const dossierSpine =
    decision.rating === "REDUCE"
      ? "bg-bear"
      : decision.rating === "BUY" || decision.rating === "STRONG_BUY"
        ? "bg-bull"
        : decision.rating === "HIGH_RISK_AVOID"
          ? "bg-amber"
          : decision.rating === "HOLD"
            ? "bg-gold"
            : "bg-accent";

  return (
    <div className="mx-auto max-w-[1440px] space-y-6 px-4 py-6 sm:px-8">
      {/* 顶部报告工具栏 */}
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-subtle pb-4">
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => navigate("/archives")}
            className="btn-secondary inline-flex h-8 items-center gap-1.5 rounded-lg px-3 text-xs font-medium"
          >
            <ArrowLeft className="h-4 w-4" strokeWidth={1.5} />
            <span>返回档案</span>
          </button>
          <div className="mono flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted">
            <span>数据基准日 {dataDate}</span>
            <span className="text-strong">|</span>
            <span>裁决时间 {formatDateTime(archiveMeta?.completed_at ?? decision.timestamp)}</span>
            {holding_context && (
              <>
                <span className="text-strong">|</span>
                <span className="text-secondary">
                  {holding_context.source === "ACCOUNT"
                    ? `结合持仓：${holding_context.holding_shares} 股`
                    : "独立个股研判"}
                </span>
              </>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {!isPreview && (
            <button
              type="button"
              onClick={() => setTradesModalOpen(true)}
              className="btn-secondary mono inline-flex h-8 items-center gap-1.5 rounded-lg px-3 text-xs font-medium"
            >
              <Link2 className="h-4 w-4 text-muted" strokeWidth={1.5} />
              <span>关联成交 ({trades.length})</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => {
              const isSellLike =
                decision.rating === "REDUCE" || decision.rating === "HIGH_RISK_AVOID";
              const refPrice = isSellLike
                ? (decision.exit_price_low ?? decision.current_price)
                : (decision.entry_price_high ?? decision.current_price);
              const prefillEntry: PortfolioPrefillEntry = {
                kind: isSellLike ? "SELL" : "BUY",
                stock_code: decision.stock_code,
                price: refPrice,
                recommended_position_pct: isSellLike ? null : decision.recommended_position_pct,
                decision_id: !isPreview && decisionId ? decisionId : null,
                note: `来自裁决报告 ${decision.stock_code}（${decision.rating}）`,
              };
              navigate("/portfolio", { state: { prefillEntry } });
            }}
            className="btn-secondary inline-flex h-8 items-center gap-1.5 rounded-lg px-3 text-xs font-medium"
          >
            <ReceiptText className="h-4 w-4 text-muted" strokeWidth={1.5} />
            <span>记入账本</span>
          </button>
          <button
            type="button"
            onClick={handleExportJson}
            className="btn-primary inline-flex h-8 items-center gap-1.5 rounded-lg px-3 text-xs"
          >
            <Download className="h-4 w-4" strokeWidth={1.5} />
            <span>导出 JSON</span>
          </button>
        </div>
      </header>

      {/* 裁决报告概览 */}
      <section className="verdict-dossier p-5 pl-6 sm:p-6 sm:pl-7">
        <span aria-hidden="true" className={`absolute inset-y-0 left-0 w-0.5 ${dossierSpine}`} />
        <div className="space-y-5">
            {/* 报告标题栏 */}
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-subtle pb-4">
              <div className="flex flex-wrap items-center gap-3">
                <div className="flex flex-wrap items-baseline gap-3">
                  <h1 className="mono text-2xl font-semibold leading-none text-primary sm:text-3xl">
                    {decision.stock_code}
                  </h1>
                  <span className="text-lg font-medium text-secondary">裁决报告</span>
                </div>
                <RatingBadge rating={decision.rating} size="lg" />
              </div>

              <div className="mono flex flex-wrap items-center gap-3 text-xs text-muted">
                <span>原时点 {dataDate} 裁决</span>
                <span>总耗时 {report.total_elapsed.toFixed(1)}s</span>
              </div>
            </div>

            {/* 核心执行区：无外框细线分栏 */}
            <div className="grid grid-cols-1 gap-6 border-y border-subtle py-5 lg:grid-cols-[116px_1fr_296px] lg:items-center">
              {/* 置信度圆环 */}
              <div className="flex flex-col items-center justify-center gap-1.5 lg:border-r lg:border-subtle lg:pr-5">
                <svg width="88" height="88" viewBox="0 0 88 88" aria-label={`置信度 ${confScore} 分`}>
                  <circle
                    cx="44"
                    cy="44"
                    r={confRadius}
                    fill="none"
                    stroke={confTrack}
                    strokeWidth="6.5"
                  />
                  <circle
                    cx="44"
                    cy="44"
                    r={confRadius}
                    fill="none"
                    stroke={confStroke}
                    strokeWidth="6.5"
                    strokeDasharray={confCirc}
                    strokeDashoffset={confOffset}
                    strokeLinecap="round"
                    transform="rotate(-90 44 44)"
                  />
                  <text
                    x="44"
                    y="46"
                    textAnchor="middle"
                    fill={palette.textPrimary}
                    fontSize="20"
                    fontWeight="700"
                    className="mono"
                  >
                    {decision.confidence_score}
                  </text>
                  <text
                    x="44"
                    y="59"
                    textAnchor="middle"
                    fill={palette.textMuted}
                    fontSize="9.5"
                    className="mono"
                  >
                    / 100
                  </text>
                </svg>
                <span className="text-xs font-medium text-muted">裁决置信度</span>
              </div>

              {/* 4 格平铺执行参数 */}
              <div className="grid grid-cols-2 gap-x-5 gap-y-4 sm:grid-cols-4">
                <div className="flex flex-col justify-center">
                  <div className="text-xs font-medium text-muted">当前最新价</div>
                  <div className="mt-1.5 text-xl font-semibold text-primary">
                    <NumberTicker value={`¥${formatNumber(decision.current_price)}`} />
                  </div>
                  <div className="mono mt-1 text-xs text-muted">基准日收盘参考</div>
                </div>
                <div className="flex flex-col justify-center">
                  <div className="text-xs font-medium text-muted">持有周期</div>
                  <div className="mt-1.5 text-base font-semibold text-primary">
                    {formatHoldingHorizon(decision.holding_horizon)}
                  </div>
                  <div className="mt-1 text-xs text-muted">策略预期窗口</div>
                </div>
                <div className="flex flex-col justify-center">
                  <div className="flex items-center gap-1.5 text-xs font-medium text-muted">
                    <span>建议仓位</span>
                    {decision.pm_action && (
                      <span
                        title={decision.position_sizing_rationale || undefined}
                        className="rounded bg-accent-soft px-1.5 py-0.5 text-[10px] font-medium text-accent"
                      >
                        PM{" "}
                        {decision.pm_action === "REDUCE"
                          ? "减仓"
                          : decision.pm_action === "SKIP"
                            ? "暂缓"
                            : decision.pm_action === "SELL"
                              ? "清仓"
                              : decision.pm_action === "HOLD"
                                ? "维持"
                                : "配权"}
                      </span>
                    )}
                  </div>
                  <div className="mt-1.5 text-xl font-semibold text-gold">
                    <NumberTicker
                      value={
                        decision.recommended_position_pct != null
                          ? `${decision.recommended_position_pct}%`
                          : "0%"
                      }
                    />
                  </div>
                  <div className="mt-1 text-xs text-muted">
                    {decision.pm_action ? "组合管理师配权目标" : "单标的上限建议"}
                  </div>
                </div>
                <div className="flex flex-col justify-center">
                  <div className="text-xs font-medium text-muted">预期盈亏比</div>
                  <div className="mt-1.5 text-xl font-semibold text-accent">
                    {decision.risk_reward_ratio != null ? (
                      <NumberTicker value={decision.risk_reward_ratio.toFixed(2)} />
                    ) : (
                      <span className="mono">—</span>
                    )}
                  </div>
                  {decision.entry_reference_basis && (
                    <div className="mono mt-1 truncate text-xs text-muted">
                      {decision.entry_reference_basis} {formatNumber(decision.entry_reference_price)}
                    </div>
                  )}
                </div>
              </div>

              {/* 右侧账户执行校验 */}
              <div className="flex flex-col justify-between gap-2.5 border-t border-subtle pt-4 lg:border-t-0 lg:border-l lg:pt-0 lg:pl-6">
                <div className="flex items-center justify-between gap-2 border-b border-subtle pb-2">
                  <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-primary">
                    <ShieldCheck className="h-4 w-4 text-muted" strokeWidth={1.5} />
                    <span>账户执行校验</span>
                  </span>
                  {execution_check?.account_version_at_check != null && (
                    <span className="mono text-xs text-muted">
                      v{execution_check.account_version_at_check}
                    </span>
                  )}
                </div>

                <ExecutionCheckBadge
                  check={execution_check}
                  holdingSource={holding_context?.source}
                  showReasons
                />

                <div className="mono space-y-1 border-t border-subtle pt-2 text-xs text-secondary">
                  <div>
                    研判模式：
                    <span className="font-medium text-primary">
                      {holding_context?.source === "ACCOUNT"
                        ? `已结合账户（持仓 ${holding_context.holding_shares} 股）`
                        : "独立个股研判"}
                    </span>
                  </div>
                  {execution_check?.required_cash != null && (
                    <div className="text-muted">
                      所需资金 {formatMoney(execution_check.required_cash, 0)} · 可用{" "}
                      {formatMoney(execution_check.available_cash, 0)}
                    </div>
                  )}
                  {execution_check?.required_reduction_shares != null && (
                    <div className="text-muted">
                      建议减仓 {execution_check.required_reduction_shares} 股 · 可卖{" "}
                      {execution_check.sellable_shares ?? 0} 股
                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* 关键价位与执行区间 */}
            <div className="space-y-2.5 border-t border-subtle pt-4">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-primary">关键价位与执行区间</span>
                <span className="text-xs text-muted">结构化风控参考价位</span>
              </div>
              <PriceLadderSvg decision={decision} />
            </div>

            {/* 裁决摘要与仓位/重估条件 */}
            <div className="space-y-3 border-t border-subtle pt-4 text-sm leading-[1.72]">
              <div>
                <div className="mb-1.5 text-xs font-semibold text-accent">核心裁决摘要</div>
                <MarkdownContent
                  content={decision.executive_summary}
                  className="max-w-[78ch] text-sm leading-[1.75] text-primary"
                />
              </div>

              {decision.position_sizing_rationale && (
                <div className="selectable border-t border-subtle/70 pt-2.5 text-xs leading-relaxed text-secondary">
                  <strong className="font-semibold text-primary">仓位说明：</strong>
                  {decision.position_sizing_rationale}
                </div>
              )}

              {decision.review_conditions.length > 0 && (
                <div className="selectable border-l-2 border-gold py-1 pl-3 text-xs leading-relaxed text-primary">
                  <strong className="font-semibold text-gold">观察重估条件：</strong>
                  <span className="text-secondary">{decision.review_conditions.join("；")}</span>
                </div>
              )}
            </div>
          </div>
        </section>

      {/* 四维分析师底稿：通栏研报排版 */}
      <section className="space-y-4 border-t border-subtle pt-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="heading-tight text-base font-semibold text-primary">四维分析师底稿</h2>
            <p className="mt-0.5 mb-0 text-xs text-muted">
              独立采掘技术面、基本面、消息面与资金情绪四维结构化证据
            </p>
          </div>
          <SlidingTabs
            ariaLabel="四维分析师视角"
            variant="brass"
            value={activeTab}
            onChange={setActiveTab}
            options={[
              { value: "technical", label: "技术面分析" },
              { value: "fundamental", label: "基本面分析" },
              { value: "news", label: "消息面分析" },
              { value: "sentiment", label: "资金与情绪面" },
            ]}
          />
        </div>

        {activeTab === "technical" &&
          (bundle.technical_fact ? (
            <div className="space-y-5">
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-[1fr_320px]">
                <TechnicalLevelsPanel
                  fact={bundle.technical_fact}
                  report={bundle.technical_report}
                />
                <div className="grid grid-cols-2 gap-x-5 gap-y-4">
                  <div>
                    <div className="text-xs text-muted">RSI14 强弱指标</div>
                    <div className="mono mt-1.5 text-xl font-semibold text-primary">
                      {bundle.technical_fact.rsi_14.toFixed(1)}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-muted">MACD 信号</div>
                    <div className="mt-1.5 text-base font-semibold text-primary">
                      {bundle.technical_fact.macd_signal}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-muted">ATR14 波动率</div>
                    <div className="mono mt-1.5 text-xl font-semibold text-primary">
                      {formatPct(bundle.technical_fact.atr_14_pct)}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-muted">5 日量比</div>
                    <div className="mono mt-1.5 text-xl font-semibold text-primary">
                      {formatNumber(bundle.technical_fact.vol_ratio_5d)}
                    </div>
                  </div>
                </div>
              </div>

              {bundle.technical_report && (
                <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
                  <div className="space-y-2 border-l-2 border-bull/70 pl-4 text-sm">
                    <div className="font-semibold text-bull">
                      技术面偏多信号（{bundle.technical_report.trend_state}）
                    </div>
                    <ul className="selectable list-disc space-y-1.5 pl-4 leading-relaxed text-secondary">
                      {bundle.technical_report.bullish_signals.map((s, i) => (
                        <li key={i}>{s}</li>
                      ))}
                    </ul>
                  </div>
                  <div className="space-y-2 border-l-2 border-bear/70 pl-4 text-sm">
                    <div className="font-semibold text-bear">技术面风险特征</div>
                    <ul className="selectable list-disc space-y-1.5 pl-4 leading-relaxed text-secondary">
                      {bundle.technical_report.bearish_signals.map((s, i) => (
                        <li key={i}>{s}</li>
                      ))}
                    </ul>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <EmptyState title="本次未采掘技术面底稿" />
          ))}

        {activeTab === "fundamental" &&
          (bundle.fundamental_fact ? (
            <div className="space-y-5">
              <div className="grid grid-cols-2 gap-x-5 gap-y-3 border-b border-subtle pb-4 sm:grid-cols-3 lg:grid-cols-6">
                {[
                  ["报告期", bundle.fundamental_fact.report_period ?? "—"],
                  ["PE(TTM)", formatNumber(bundle.fundamental_fact.pe_ttm)],
                  ["5年PE分位", formatPct(bundle.fundamental_fact.pe_percentile_5y)],
                  ["PB", formatNumber(bundle.fundamental_fact.pb)],
                  ["ROE", formatPct(bundle.fundamental_fact.roe)],
                  ["毛利率", formatPct(bundle.fundamental_fact.gross_margin)],
                ].map(([k, v]) => (
                  <div key={k}>
                    <div className="text-xs text-muted">{k}</div>
                    <div className="mono mt-1 text-base font-semibold text-primary">{v}</div>
                  </div>
                ))}
              </div>
              {bundle.fundamental_report && (
                <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
                  <div className="space-y-2 text-sm leading-[1.75]">
                    <div className="font-semibold text-primary">估值与盈利能力</div>
                    <p className="selectable text-secondary">
                      {bundle.fundamental_report.valuation_assessment}
                    </p>
                    <p className="selectable text-secondary">
                      {bundle.fundamental_report.profitability_analysis}
                    </p>
                  </div>
                  <div className="space-y-2 border-subtle md:border-l md:pl-6 text-sm leading-[1.75]">
                    <div className="font-semibold text-primary">成长、现金流与偿债</div>
                    <p className="selectable text-secondary">
                      {bundle.fundamental_report.growth_and_cash_flow}
                    </p>
                    <p className="selectable text-secondary">
                      {bundle.fundamental_report.solvency_and_debt}
                    </p>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <EmptyState title="本次未采掘基本面底稿" />
          ))}

        {activeTab === "news" &&
          (bundle.news_fact ? (
            <div className="space-y-4">
              <div className="mono text-xs text-muted">基准日：{bundle.news_fact.as_of_date}</div>
              <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
                <div className="space-y-2 text-sm">
                  <div className="font-semibold text-primary">核心新闻与官方公告</div>
                  <ul className="selectable list-disc space-y-1.5 pl-4 leading-relaxed text-secondary">
                    {[
                      ...bundle.news_fact.headline_summaries,
                      ...bundle.news_fact.official_announcements,
                    ].map((item, i) => (
                      <li key={i}>{item}</li>
                    ))}
                  </ul>
                </div>
                {bundle.news_report && (
                  <div className="space-y-2 border-subtle md:border-l md:pl-6 text-sm leading-[1.75]">
                    <div className="font-semibold text-primary">政策与公告实质影响</div>
                    <p className="selectable text-secondary">
                      {bundle.news_report.macro_policy_impact}
                    </p>
                    <p className="selectable text-secondary">
                      {bundle.news_report.company_announcement_impact}
                    </p>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <EmptyState title="本次未采掘消息面底稿" />
          ))}

        {activeTab === "sentiment" &&
          (bundle.sentiment_fact ? (
            <div className="space-y-5">
              <div className="grid grid-cols-2 gap-x-5 gap-y-3 border-b border-subtle pb-4 sm:grid-cols-4">
                {[
                  ["当日主力净流入(万)", formatNumber(bundle.sentiment_fact.main_net_inflow_1d)],
                  ["3日主力净流入(万)", formatNumber(bundle.sentiment_fact.main_net_inflow_3d)],
                  [
                    "人气排名",
                    bundle.sentiment_fact.hot_rank != null
                      ? `#${bundle.sentiment_fact.hot_rank}`
                      : "—",
                  ],
                  ["大盘情绪", bundle.sentiment_fact.market_sentiment],
                ].map(([k, v]) => (
                  <div key={k}>
                    <div className="text-xs text-muted">{k}</div>
                    <div className="mono mt-1 text-base font-semibold text-primary">{v}</div>
                  </div>
                ))}
              </div>
              {bundle.sentiment_report && (
                <div className="space-y-2 text-sm leading-[1.75]">
                  <div className="font-semibold text-primary">资金意图与散户博弈</div>
                  <p className="selectable text-secondary">
                    {bundle.sentiment_report.main_force_intent}
                  </p>
                  <p className="selectable text-secondary">
                    {bundle.sentiment_report.retail_divergence}
                  </p>
                </div>
              )}
            </div>
          ) : (
            <EmptyState title="本次未采掘资金与情绪面底稿" />
          ))}
      </section>

      {/* 多空对抗辩论实录 */}
      <section className="space-y-5 border-t border-subtle pt-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="heading-tight text-base font-semibold text-primary">
              多空对抗辩论实录
            </h2>
            <p className="mt-0.5 mb-0 text-xs text-muted">
              左栏多方阵营立论 · 右栏空方阵营质询
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <DominantSideLabel side={memo.dominant_side} />
            <span className="mono text-xs text-muted">
              支撑 {memo.supporting_evidence.length} 条 · 风险 {memo.risk_evidence.length} 条
            </span>
          </div>
        </div>

        <div className="divide-y divide-subtle">
          {debate_record.rounds.map((r) => (
            <div key={r.round_num} className="space-y-3.5 py-5 first:pt-1 last:pb-1">
              <div className="flex items-center justify-between text-xs">
                <span className="mono font-semibold text-primary">第 {r.round_num} 轮交锋</span>
                <div className="flex items-center gap-2 text-xs font-medium">
                  <span className="text-bull">多方阵营</span>
                  <span className="mono text-xs font-medium text-muted">VS</span>
                  <span className="text-bear">空方阵营</span>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
                {/* 左栏：多方阵营 */}
                <div className="space-y-2 border-l-2 border-bull/75 pl-4">
                  <div className="flex items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-bull">
                      <TrendingUp className="h-3.5 w-3.5" strokeWidth={1.5} />
                      <span>多方阵营 · 支撑论据</span>
                    </span>
                  </div>
                  <MarkdownContent
                    content={r.bull_statement}
                    className="text-sm leading-[1.75] text-primary"
                  />
                </div>

                {/* 右栏：空方阵营 */}
                <div className="space-y-2 border-l-2 border-bear/75 pl-4">
                  <div className="flex items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-bear">
                      <TrendingDown className="h-3.5 w-3.5" strokeWidth={1.5} />
                      <span>空方阵营 · 风险质询</span>
                    </span>
                  </div>
                  <MarkdownContent
                    content={r.bear_statement}
                    className="text-sm leading-[1.75] text-primary"
                  />
                </div>
              </div>
            </div>
          ))}
        </div>

        {/* 四栏裁决备忘录 */}
        <div className="grid grid-cols-1 gap-6 border-t border-subtle pt-5 md:grid-cols-2 lg:grid-cols-4">
          {[
            { title: "共识优势", items: memo.consensus_strengths, accent: "bg-bull" },
            { title: "共识风险", items: memo.consensus_risk_factors, accent: "bg-bear" },
            { title: "核心分歧", items: memo.key_disagreements, accent: "bg-gold" },
            { title: "证伪条件", items: memo.invalidation_triggers, accent: "bg-amber" },
          ].map((col) => (
            <div key={col.title} className="text-xs">
              <div className="mb-2 flex items-center gap-2 font-semibold text-primary">
                <span className={`h-2 w-2 rounded-full ${col.accent}`} />
                <span>{col.title}</span>
              </div>
              {col.items.length === 0 ? (
                <div className="text-muted">无</div>
              ) : (
                <ul className="selectable list-disc space-y-1.5 pl-4 leading-relaxed text-secondary">
                  {col.items.map((line, i) => (
                    <li key={i}>{line}</li>
                  ))}
                </ul>
              )}
            </div>
          ))}
        </div>
      </section>

      {/* 阶段耗时与反思记忆溯源 */}
      <section className="grid grid-cols-1 gap-8 border-t border-subtle pt-6 lg:grid-cols-[1.2fr_1fr]">
        <div className="space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-primary">阶段耗时分布</h3>
            <span className="mono text-xs font-semibold text-accent">
              总计 {report.total_elapsed.toFixed(1)}s
            </span>
          </div>
          <div className="my-2 flex h-2 overflow-hidden rounded-full bg-surface-2">
            {stageItems.map((s) => (
              <div
                key={s.key}
                style={{ width: `${(s.sec / sumStageSec) * 100}%`, backgroundColor: s.color }}
                title={`${s.label} ${s.sec.toFixed(1)}s`}
              />
            ))}
          </div>
          <div className="mono flex flex-wrap gap-5 text-xs text-secondary">
            {stageItems.map((s) => (
              <span key={s.key} className="flex items-center gap-1.5">
                <span
                  className="inline-block h-2 w-2 rounded-xs"
                  style={{ backgroundColor: s.color }}
                />
                <span>{s.label}</span>
                <span className="font-semibold text-primary">{s.sec.toFixed(1)}s</span>
              </span>
            ))}
          </div>
          {Object.keys(bundle.elapsed_times).length > 0 && (
            <div className="mono pt-1 text-xs text-muted">
              分析师并发：
              {Object.entries(bundle.elapsed_times)
                .map(([k, v]) => `${k} ${v.toFixed(1)}s`)
                .join(" · ")}
            </div>
          )}
        </div>

        <div className="space-y-2.5 border-subtle lg:border-l lg:pl-8">
          <h3 className="text-sm font-semibold text-primary">反思记忆溯源</h3>
          {report.memory_provenance ? (
            <div className="space-y-2.5 text-xs">
              <div className="mono flex items-center justify-between text-muted">
                <span>
                  状态：
                  {({
                    HIT: "已命中参考",
                    EMPTY: "无匹配记录",
                    DISABLED: "未启用",
                    UNAVAILABLE: "暂不可用",
                  } as Record<string, string>)[
                    String((report.memory_provenance as Record<string, unknown>).status ?? "")
                  ] ?? String((report.memory_provenance as Record<string, unknown>).status ?? "—")}
                </span>
                <span className="font-semibold text-gold">
                  命中{" "}
                  {Array.isArray((report.memory_provenance as Record<string, unknown>).hit_memory_ids)
                    ? (
                        (report.memory_provenance as Record<string, unknown>)
                          .hit_memory_ids as unknown[]
                      ).length
                    : 0}{" "}
                  条记忆
                </span>
              </div>
              {typeof (report.memory_provenance as Record<string, unknown>).injected_text_snapshot ===
                "string" && (
                <div className="max-h-36 overflow-y-auto border-l-2 border-subtle pl-3 text-secondary">
                  <MarkdownContent
                    content={String(
                      (report.memory_provenance as Record<string, unknown>).injected_text_snapshot,
                    )}
                    className="text-xs text-secondary"
                  />
                </div>
              )}
            </div>
          ) : (
            <div className="text-xs text-muted">本次仲裁未启用或未命中历史反思记忆。</div>
          )}
        </div>
      </section>

      {/* 关联成交弹窗 */}
      <Modal
        open={tradesModalOpen}
        title={`关联实际成交记录（${trades.length}）`}
        onClose={() => setTradesModalOpen(false)}
        maxWidth="max-w-3xl"
      >
        {trades.length === 0 ? (
          <EmptyState
            title="暂无关联成交记录"
            description="在持仓账本登记流水时填写该裁决 ID 即可关联核对。"
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="data-table text-xs">
              <thead>
                <tr>
                  <th>序号</th>
                  <th>类型</th>
                  <th>代码</th>
                  <th className="text-right">股数</th>
                  <th className="text-right">成交价</th>
                  <th className="text-right">费用</th>
                  <th>时间</th>
                  <th>状态</th>
                </tr>
              </thead>
              <tbody>
                {trades.map((t) => (
                  <tr key={t.id}>
                    <td className="mono text-muted">#{t.sequence}</td>
                    <td>
                      <LedgerKindBadge kind={t.kind} />
                    </td>
                    <td className="mono font-medium text-primary">{t.stock_code}</td>
                    <td className="mono text-right text-primary">{t.quantity}</td>
                    <td className="mono text-right text-primary">
                      {formatNumber(t.price)}
                    </td>
                    <td className="mono text-right text-secondary">
                      {formatMoney(t.fees)}
                    </td>
                    <td className="mono text-muted">{formatDateTime(t.occurred_at)}</td>
                    <td>
                      {t.is_reversed ? (
                        <span className="font-medium text-amber">已被冲正</span>
                      ) : (
                        <span className="font-medium text-bear">有效</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Modal>
    </div>
  );
}
