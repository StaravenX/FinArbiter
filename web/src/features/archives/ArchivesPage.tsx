import { useEffect, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  ArrowUpRight,
  ChevronLeft,
  ChevronRight,
  FileText,
  RotateCcw,
  Search,
  X,
} from "lucide-react";
import {
  getArchiveStats,
  getResearchArchive,
  listDecisionArchives,
  listResearchArchives,
} from "@/api/endpoints";
import type { RatingAction } from "@/api/types";
import { RatingBadge } from "@/components/Badges";
import { MarkdownContent } from "@/components/MarkdownContent";
import { EmptyState, ErrorBanner, Modal, Select, Spinner } from "@/components/UiPrimitives";
import { SlidingTabs } from "@/components/VisualEffects";
import { RATING_META, formatContextSource, formatDateShort, formatDateTime } from "@/lib/format";

const PAGE_SIZE = 20;

const RATING_SPINE_COLOR: Record<string, string> = {
  STRONG_BUY: "bg-bull",
  BUY: "bg-bull/80",
  HOLD: "bg-gold",
  WATCH: "bg-muted/70",
  REDUCE: "bg-bear",
  HIGH_RISK_AVOID: "bg-amber",
};

const DATE_INPUT_CLS =
  "terminal-input mono h-8 min-w-0 flex-1 rounded-lg px-2.5 text-xs sm:w-36 sm:flex-none";

function formatModelInfo(info: Record<string, unknown> | null | undefined): string {
  if (!info || Object.keys(info).length === 0) return "默认配置";
  return Object.entries(info)
    .filter(([, v]) => v !== null && v !== undefined && v !== "")
    .map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : String(v)}`)
    .join(" · ");
}

export function ArchivesPage() {
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();

  const [tab, setTab] = useState<"decisions" | "research">("decisions");
  const [stockCode, setStockCode] = useState(() => searchParams.get("code") ?? "");
  const [rating, setRating] = useState("");
  const [fromDate, setFromDate] = useState("");
  const [toDate, setToDate] = useState("");
  const [offset, setOffset] = useState(0);
  const [selectedResearchId, setSelectedResearchId] = useState<string | null>(null);

  useEffect(() => {
    const c = searchParams.get("code");
    if (c) {
      setStockCode(c);
      setOffset(0);
    }
  }, [searchParams]);

  const completedFrom = fromDate ? new Date(`${fromDate}T00:00:00`).toISOString() : undefined;
  const completedTo = toDate ? new Date(`${toDate}T23:59:59`).toISOString() : undefined;

  const decisionsQuery = useQuery({
    queryKey: ["archives", "decisions", stockCode, rating, completedFrom, completedTo, offset],
    queryFn: () =>
      listDecisionArchives({
        limit: PAGE_SIZE,
        offset,
        stock_code: stockCode.trim() || undefined,
        rating: rating || undefined,
        completed_from: completedFrom,
        completed_to: completedTo,
      }),
    enabled: tab === "decisions",
  });

  const researchesQuery = useQuery({
    queryKey: ["archives", "research", stockCode, completedFrom, completedTo, offset],
    queryFn: () =>
      listResearchArchives({
        limit: PAGE_SIZE,
        offset,
        stock_code: stockCode.trim() || undefined,
        completed_from: completedFrom,
        completed_to: completedTo,
      }),
    enabled: tab === "research",
  });

  const statsQuery = useQuery({
    queryKey: ["archives", "stats", stockCode, rating, completedFrom, completedTo],
    queryFn: () =>
      getArchiveStats({
        stock_code: stockCode.trim() || undefined,
        rating: rating || undefined,
        completed_from: completedFrom,
        completed_to: completedTo,
      }),
  });

  const researchDetailQuery = useQuery({
    queryKey: ["archives", "research-detail", selectedResearchId],
    queryFn: () => getResearchArchive(selectedResearchId!),
    enabled: Boolean(selectedResearchId),
  });

  const stats = statsQuery.data;
  const hasActiveFilters = Boolean(stockCode.trim() || rating || fromDate || toDate);
  const currentList = tab === "decisions" ? decisionsQuery.data : researchesQuery.data;
  const currentCount = currentList?.length ?? 0;
  const activeTotal =
    tab === "decisions"
      ? (stats?.decision_total ?? currentCount)
      : (stats?.research_total ?? currentCount);
  const currentPage = Math.floor(offset / PAGE_SIZE) + 1;
  const totalPages = Math.max(1, Math.ceil(activeTotal / PAGE_SIZE));
  const canGoNext = stats ? offset + PAGE_SIZE < activeTotal : currentCount >= PAGE_SIZE;

  const handleResetFilters = () => {
    setStockCode("");
    setRating("");
    setFromDate("");
    setToDate("");
    setOffset(0);
    setSearchParams({});
  };

  return (
    <div className="mx-auto max-w-[1440px] space-y-6 px-4 py-6 sm:px-8">
      {/* 页头 */}
      <header className="flex flex-wrap items-center justify-between gap-4">
        <h1 className="editorial-title text-2xl">投研档案</h1>

        <SlidingTabs
          ariaLabel="档案分类"
          variant="brass"
          value={tab}
          onChange={(next) => {
            setTab(next);
            setOffset(0);
          }}
          options={[
            { value: "decisions", label: "决策档案" },
            { value: "research", label: "研究档案" },
          ]}
        />
      </header>

      {/* 紧凑 4 项平铺统计概览条 */}
      {tab === "decisions" ? (
        <div className="grid grid-cols-2 gap-x-6 gap-y-4 border-y border-subtle py-4 lg:grid-cols-4">
          <div>
            <div className="text-xs font-medium text-muted">决策档案总数</div>
            <div className="mono mt-2 text-2xl font-semibold leading-none text-primary">
              {statsQuery.isLoading ? "—" : (stats?.decision_total ?? 0)}
            </div>
            <div className="mt-1.5 text-xs text-muted">
              {hasActiveFilters ? "当前筛选全部台账" : "全部归档台账"}
            </div>
          </div>

          <div>
            <div className="text-xs font-medium text-muted">看多 / 买入</div>
            <div className="mono mt-2 text-2xl font-semibold leading-none text-bull">
              {statsQuery.isLoading ? "—" : (stats?.decision_bullish ?? 0)}
            </div>
            <div className="mt-1.5 text-xs text-muted">强烈买入与买入建议</div>
          </div>

          <div>
            <div className="text-xs font-medium text-muted">持有 / 观望</div>
            <div className="mono mt-2 text-2xl font-semibold leading-none text-gold">
              {statsQuery.isLoading ? "—" : (stats?.decision_watch ?? 0)}
            </div>
            <div className="mt-1.5 text-xs text-muted">中性持有与持续跟踪</div>
          </div>

          <div>
            <div className="text-xs font-medium text-muted">高风险排雷</div>
            <div className="mono mt-2 text-2xl font-semibold leading-none text-amber">
              {statsQuery.isLoading ? "—" : (stats?.decision_high_risk ?? 0)}
            </div>
            <div className="mt-1.5 text-xs text-muted">高风险回避与减仓警示</div>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-2 gap-x-6 gap-y-4 border-y border-subtle py-4 lg:grid-cols-4">
          <div>
            <div className="text-xs font-medium text-muted">研究档案总数</div>
            <div className="mono mt-2 text-2xl font-semibold leading-none text-primary">
              {statsQuery.isLoading ? "—" : (stats?.research_total ?? 0)}
            </div>
            <div className="mt-1.5 text-xs text-muted">
              {hasActiveFilters ? "当前筛选全部研究" : "全部专题研究"}
            </div>
          </div>

          <div>
            <div className="text-xs font-medium text-muted">涉及标的</div>
            <div className="mono mt-2 text-2xl font-semibold leading-none text-primary">
              {statsQuery.isLoading ? "—" : (stats?.research_unique_stocks ?? 0)}
            </div>
            <div className="mt-1.5 text-xs text-muted">去重标的代码数</div>
          </div>

          <div>
            <div className="text-xs font-medium text-muted">关联裁决</div>
            <div className="mono mt-2 text-2xl font-semibold leading-none text-accent">
              {statsQuery.isLoading ? "—" : (stats?.research_linked_decisions ?? 0)}
            </div>
            <div className="mt-1.5 text-xs text-muted">可跳转深度终审报告</div>
          </div>

          <div>
            <div className="text-xs font-medium text-muted">最近归档</div>
            <div className="mono mt-2 text-xl font-semibold leading-6 text-primary">
              {statsQuery.isLoading
                ? "—"
                : stats?.research_latest_at
                  ? formatDateShort(stats.research_latest_at)
                  : "—"}
            </div>
            <div className="mt-1.5 text-xs text-muted">当前筛选最新记录</div>
          </div>
        </div>
      )}

      {/* 紧凑筛选工具条 */}
      <div className="flex flex-wrap items-center gap-3 border-b border-subtle pb-4">
        <form
          onSubmit={(e) => e.preventDefault()}
          className="flex h-8 w-full items-center gap-2 rounded-lg border border-strong bg-input px-3 transition-[border-color,box-shadow] duration-150 hover:border-accent/40 focus-within:border-accent focus-within:ring-2 focus-within:ring-accent/15 sm:w-72"
        >
          <Search className="h-4 w-4 shrink-0 text-muted" strokeWidth={1.5} />
          <input
            type="text"
            value={stockCode}
            onChange={(e) => {
              setStockCode(e.target.value);
              setOffset(0);
            }}
            placeholder="搜索 6 位股票代码"
            className="mono w-full min-w-0 bg-transparent text-xs text-primary placeholder:text-muted focus:outline-none"
          />
          {stockCode && (
            <button
              type="button"
              onClick={() => {
                setStockCode("");
                setOffset(0);
              }}
              aria-label="清除搜索代码"
              className="rounded p-0.5 text-muted transition-colors duration-150 hover:bg-hover hover:text-primary"
            >
              <X className="h-3.5 w-3.5" strokeWidth={1.5} />
            </button>
          )}
        </form>

        <div className="flex w-full flex-wrap items-center gap-2 text-xs sm:w-auto">
          {tab === "decisions" && (
            <Select
              size="sm"
              value={rating}
              onChange={(v) => {
                setRating(v);
                setOffset(0);
              }}
              ariaLabel="按评级筛选"
              className="min-w-32 flex-1 sm:flex-none"
              options={[
                { value: "", label: "全部评级" },
                ...(
                  ["STRONG_BUY", "BUY", "HOLD", "WATCH", "REDUCE", "HIGH_RISK_AVOID"] as RatingAction[]
                ).map((r) => ({ value: r, label: RATING_META[r].label })),
              ]}
            />
          )}

          <div className="flex w-full min-w-0 items-center gap-2 sm:w-auto">
            <input
              type="date"
              value={fromDate}
              onChange={(e) => {
                setFromDate(e.target.value);
                setOffset(0);
              }}
              aria-label="起始日期"
              className={DATE_INPUT_CLS}
            />
            <span className="shrink-0 text-muted">至</span>
            <input
              type="date"
              value={toDate}
              onChange={(e) => {
                setToDate(e.target.value);
                setOffset(0);
              }}
              aria-label="结束日期"
              className={DATE_INPUT_CLS}
            />
          </div>

          <button
            type="button"
            onClick={handleResetFilters}
            disabled={!hasActiveFilters}
            className="btn-secondary inline-flex h-8 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg px-3 text-xs"
          >
            <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.5} />
            <span>重置</span>
          </button>
        </div>
      </div>

      {/* 决策档案列表（无外框平铺） */}
      {tab === "decisions" && (
        <section>
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-subtle pb-2.5">
            <h2 className="heading-tight text-sm font-semibold text-primary">历史评估裁决档案</h2>
            <span className="mono text-xs text-muted">
              {decisionsQuery.data ? `本页 ${decisionsQuery.data.length} 条记录` : "保留原数据基准日"}
            </span>
          </div>

          {decisionsQuery.isLoading && <Spinner label="加载决策档案…" />}
          {decisionsQuery.error && (
            <div className="p-4">
              <ErrorBanner message={(decisionsQuery.error as Error).message} />
            </div>
          )}
          {decisionsQuery.data && decisionsQuery.data.length === 0 && (
            <div className="p-5">
              <EmptyState
                title="未检索到符合条件的决策档案"
                description={hasActiveFilters ? "可尝试清空代码、评级或日期筛选条件" : undefined}
              />
            </div>
          )}

          {decisionsQuery.data && decisionsQuery.data.length > 0 && (
            <>
              <div className="hidden overflow-x-auto md:block">
                <table className="data-table text-xs">
                  <thead>
                    <tr>
                      <th className="pl-5">标的</th>
                      <th>终审评级</th>
                      <th>原时点基准日</th>
                      <th>财报期</th>
                      <th>上下文来源</th>
                      <th>归档时间</th>
                      <th className="pr-5 text-right">操作</th>
                    </tr>
                  </thead>
                  <tbody>
                    {decisionsQuery.data.map((d) => {
                      const spineColor = RATING_SPINE_COLOR[d.rating] ?? "bg-muted/60";
                      return (
                        <tr
                          key={d.id}
                          onClick={() => navigate(`/reports/${d.id}`)}
                          className="group cursor-pointer"
                        >
                          <td className="relative pl-5">
                            <span
                              aria-hidden="true"
                              className={`absolute top-2 bottom-2 left-0 w-0.5 rounded-r opacity-85 transition-opacity duration-150 group-hover:opacity-100 ${spineColor}`}
                            />
                            <span className="mono text-sm font-medium text-primary transition-colors duration-150 group-hover:text-accent">
                              {d.stock_code}
                            </span>
                          </td>
                          <td>
                            <RatingBadge rating={d.rating} />
                          </td>
                          <td className="mono text-secondary">{d.dates.trade_date ?? "未知"}</td>
                          <td className="mono text-muted">{d.dates.report_period ?? "—"}</td>
                          <td className="text-secondary">
                            <span>{formatContextSource(d.context_source)}</span>
                            {d.account_version != null && (
                              <span className="mono ml-1.5 text-xs text-muted">
                                v{d.account_version}
                              </span>
                            )}
                          </td>
                          <td className="mono text-muted">{formatDateTime(d.completed_at)}</td>
                          <td className="pr-5 text-right">
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                navigate(`/reports/${d.id}`);
                              }}
                              className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-lg border border-subtle bg-surface px-2.5 py-1 text-xs font-medium text-secondary transition-[border-color,background-color,color] duration-150 group-hover:border-accent/45 group-hover:bg-accent-soft group-hover:text-accent"
                            >
                              <span>打开报告</span>
                              <ArrowUpRight className="h-3.5 w-3.5 transition-transform duration-150 group-hover:translate-x-0.5 group-hover:-translate-y-0.5" strokeWidth={1.5} />
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div className="divide-y divide-subtle md:hidden">
                {decisionsQuery.data.map((d) => {
                  const spineColor = RATING_SPINE_COLOR[d.rating] ?? "bg-muted/60";
                  return (
                    <div
                      key={d.id}
                      onClick={() => navigate(`/reports/${d.id}`)}
                      className="relative cursor-pointer px-4 py-3.5 transition-colors duration-150 hover:bg-hover"
                    >
                      <span
                        aria-hidden="true"
                        className={`absolute top-2.5 bottom-2.5 left-0 w-0.5 rounded-r ${spineColor}`}
                      />
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <span className="mono rounded-md border border-subtle bg-surface-2 px-2 py-0.5 text-xs font-semibold text-primary">
                            {d.stock_code}
                          </span>
                          <RatingBadge rating={d.rating} />
                        </div>
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            navigate(`/reports/${d.id}`);
                          }}
                          className="inline-flex shrink-0 items-center gap-0.5 whitespace-nowrap text-xs font-medium text-accent"
                        >
                          <span>打开</span>
                          <ArrowUpRight className="h-3.5 w-3.5" strokeWidth={1.5} />
                        </button>
                      </div>
                      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted">
                        <span className="mono font-medium text-secondary">
                          基准日 {d.dates.trade_date ?? "未知"}
                        </span>
                        <span className="mono">财报 {d.dates.report_period ?? "—"}</span>
                        <span>
                          {formatContextSource(d.context_source)}
                          {d.account_version != null ? ` v${d.account_version}` : ""}
                        </span>
                      </div>
                      <div className="mono mt-1 text-xs text-muted">
                        {formatDateTime(d.completed_at)}
                      </div>
                    </div>
                  );
                })}
              </div>
            </>
          )}
        </section>
      )}

      {/* 研究档案列表（无外框平铺） */}
      {tab === "research" && (
        <section>
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-subtle pb-2.5">
            <h2 className="heading-tight text-sm font-semibold text-primary">历史研究任务归档</h2>
            <span className="mono text-xs text-muted">
              {researchesQuery.data ? `本页 ${researchesQuery.data.length} 条记录` : "专题研究与多标的问答"}
            </span>
          </div>

          {researchesQuery.isLoading && <Spinner label="加载研究档案…" />}
          {researchesQuery.error && (
            <div className="p-4">
              <ErrorBanner message={(researchesQuery.error as Error).message} />
            </div>
          )}
          {researchesQuery.data && researchesQuery.data.length === 0 && (
            <div className="p-5">
              <EmptyState
                title="未检索到符合条件的研究档案"
                description={hasActiveFilters ? "可尝试清空代码或日期筛选条件" : undefined}
              />
            </div>
          )}

          {researchesQuery.data && researchesQuery.data.length > 0 && (
            <>
              <div className="hidden overflow-x-auto md:block">
                <table className="data-table text-xs">
                  <thead>
                    <tr>
                      <th className="pl-5">研究问句</th>
                      <th>涉及标的</th>
                      <th>关联裁决</th>
                      <th>归档时间</th>
                      <th className="pr-5 text-right">操作</th>
                    </tr>
                  </thead>
                  <tbody>
                    {researchesQuery.data.map((r) => (
                      <tr
                        key={r.id}
                        onClick={() => setSelectedResearchId(r.id)}
                        className="group cursor-pointer"
                      >
                        <td className="max-w-lg pl-5">
                          <div
                            className="truncate text-sm font-medium text-primary transition-colors duration-150 group-hover:text-accent"
                            title={r.query}
                          >
                            {r.query}
                          </div>
                        </td>
                        <td>
                          {r.stock_codes.length > 0 ? (
                            <div className="flex flex-wrap items-center gap-1">
                              {r.stock_codes.slice(0, 3).map((code) => (
                                <span
                                  key={code}
                                  className="mono rounded border border-subtle bg-surface-2 px-1.5 py-0.5 text-xs font-semibold text-primary"
                                >
                                  {code}
                                </span>
                              ))}
                              {r.stock_codes.length > 3 && (
                                <span className="mono text-xs text-muted">
                                  +{r.stock_codes.length - 3}
                                </span>
                              )}
                            </div>
                          ) : (
                            <span className="text-muted">—</span>
                          )}
                        </td>
                        <td>
                          <span
                            className={`mono inline-flex items-center rounded-md border px-2 py-0.5 text-xs font-medium ${
                              r.decision_ids.length > 0
                                ? "border-accent/25 bg-accent-soft text-accent"
                                : "border-subtle bg-surface-2 text-muted"
                            }`}
                          >
                            {r.decision_ids.length} 份
                          </span>
                        </td>
                        <td className="mono text-muted">{formatDateTime(r.completed_at)}</td>
                        <td className="pr-5 text-right">
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              setSelectedResearchId(r.id);
                            }}
                            className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-lg border border-subtle bg-surface px-2.5 py-1 text-xs font-medium text-secondary transition-[border-color,background-color,color] duration-150 group-hover:border-accent/45 group-hover:bg-accent-soft group-hover:text-accent"
                          >
                            <FileText className="h-3.5 w-3.5" strokeWidth={1.5} />
                            <span>查看详情</span>
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="divide-y divide-subtle md:hidden">
                {researchesQuery.data.map((r) => (
                  <div
                    key={r.id}
                    onClick={() => setSelectedResearchId(r.id)}
                    className="cursor-pointer px-4 py-3.5 transition-colors duration-150 hover:bg-hover"
                  >
                    <div className="line-clamp-2 text-sm font-medium text-primary">
                      {r.query}
                    </div>
                    <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs text-muted">
                      <span className="mono font-semibold text-accent">
                        {r.stock_codes.join(" · ") || "无指定标的"}
                      </span>
                      <span className="mono">
                        {r.decision_ids.length} 份裁决 · {formatDateTime(r.completed_at)}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </>
          )}
        </section>
      )}

      {/* 分页条 */}
      <div className="flex items-center justify-between gap-3 pt-1 text-xs text-muted">
        <span className="mono">
          第 {currentPage} / {totalPages} 页 · 共 {activeTotal} 条
        </span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={offset === 0}
            onClick={() => setOffset((o) => Math.max(0, o - PAGE_SIZE))}
            className="btn-secondary inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-lg px-3 py-1.5"
          >
            <ChevronLeft className="h-3.5 w-3.5" strokeWidth={1.5} />
            <span>上一页</span>
          </button>
          <button
            type="button"
            disabled={!canGoNext}
            onClick={() => setOffset((o) => o + PAGE_SIZE)}
            className="btn-secondary inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-lg px-3 py-1.5"
          >
            <span>下一页</span>
            <ChevronRight className="h-3.5 w-3.5" strokeWidth={1.5} />
          </button>
        </div>
      </div>

      {/* 研究档案详情视图 */}
      <Modal
        open={Boolean(selectedResearchId)}
        title="研究档案实录"
        subtitle="保留原始研究问句、最终回答与关联终审裁决"
        onClose={() => setSelectedResearchId(null)}
        maxWidth="max-w-3xl"
      >
        {researchDetailQuery.isLoading && <Spinner label="读取研究实录…" />}
        {researchDetailQuery.error && (
          <ErrorBanner message={(researchDetailQuery.error as Error).message} />
        )}
        {researchDetailQuery.data && (
          <div className="space-y-4 text-xs">
            <div className="rounded-xl border border-subtle bg-surface-2/75 p-4">
              <div className="border-l-2 border-accent pl-3">
                <div className="selectable text-sm leading-relaxed font-semibold text-primary">
                  {researchDetailQuery.data.query}
                </div>
                <div className="mono mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted">
                  <span>归档：{formatDateTime(researchDetailQuery.data.completed_at)}</span>
                  <span>模型：{formatModelInfo(researchDetailQuery.data.model_info)}</span>
                </div>
              </div>
            </div>

            {typeof (researchDetailQuery.data.response_payload as Record<string, unknown>).answer ===
              "string" && (
              <div className="selectable max-h-[48vh] overflow-y-auto rounded-xl border border-subtle bg-surface p-5 text-sm leading-relaxed text-primary shadow-card">
                <MarkdownContent
                  content={String(
                    (researchDetailQuery.data.response_payload as Record<string, unknown>).answer,
                  )}
                />
              </div>
            )}

            {researchDetailQuery.data.decisions.length > 0 && (
              <div className="border-t border-subtle pt-4">
                <div className="mb-2.5 text-xs font-semibold text-primary">
                  关联终审裁决（{researchDetailQuery.data.decisions.length}）
                </div>
                <div className="flex flex-wrap gap-2">
                  {researchDetailQuery.data.decisions.map((dec) => (
                    <button
                      key={dec.id}
                      type="button"
                      onClick={() => {
                        setSelectedResearchId(null);
                        navigate(`/reports/${dec.id}`);
                      }}
                      className="group inline-flex items-center gap-2 rounded-lg border border-subtle bg-surface px-3 py-1.5 shadow-card transition-[border-color,background-color] duration-150 hover:border-accent/50 hover:bg-accent-soft"
                    >
                      <span className="mono font-semibold text-primary group-hover:text-accent">
                        {dec.stock_code}
                      </span>
                      <RatingBadge rating={dec.rating} />
                      <ArrowUpRight className="h-3.5 w-3.5 text-muted transition-transform duration-150 group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-accent" strokeWidth={1.5} />
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </Modal>
    </div>
  );
}
