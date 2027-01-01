import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Check,
  ChevronRight,
  Code2,
  ExternalLink,
  Filter,
  Globe,
  History,
  Layers,
  Loader2,
  Scale,
  Search,
  Terminal,
  Wallet,
  X,
} from "lucide-react";
import type {
  ArbitrationResult,
  DispatchResponse,
  TaskEventItem,
  TaskStatus,
} from "@/api/types";
import { MarkdownContent } from "@/components/MarkdownContent";
import { RATING_META, formatNumber } from "@/lib/format";

const TOOL_LABELS: Record<string, string> = {
  resolve_stock_code: "识别标的代码",
  get_account_positions: "读取账户持仓",
  arbitrate_stock: "综合评估分析",
  run_analysts: "四维分析",
  web_search: "联网检索",
  run_python_analysis: "Python 量化计算",
  filter_stocks: "量化选股",
  search_historical_memories: "历史案例检索",
};

function getToolLabel(name: string): string {
  return TOOL_LABELS[name] || name;
}

function ToolGlyph({ name, className }: { name: string; className: string }) {
  switch (name) {
    case "resolve_stock_code":
      return <Search className={className} strokeWidth={1.5} />;
    case "get_account_positions":
      return <Wallet className={className} strokeWidth={1.5} />;
    case "arbitrate_stock":
      return <Scale className={className} strokeWidth={1.5} />;
    case "run_analysts":
      return <Layers className={className} strokeWidth={1.5} />;
    case "web_search":
      return <Globe className={className} strokeWidth={1.5} />;
    case "run_python_analysis":
      return <Code2 className={className} strokeWidth={1.5} />;
    case "filter_stocks":
      return <Filter className={className} strokeWidth={1.5} />;
    case "search_historical_memories":
      return <History className={className} strokeWidth={1.5} />;
    default:
      return <Terminal className={className} strokeWidth={1.5} />;
  }
}

const TRANSIENT_THINK_PATTERNS = [
  /^正在分析问题[:：]/,
  /^正在结合绑定账户持仓与市场状态/,
  /^已完成综合推理，正在汇总结论/,
];

function isTransientStatusMessage(msg: string): boolean {
  const trimmed = msg.trim();
  return TRANSIENT_THINK_PATTERNS.some((re) => re.test(trimmed));
}

function summarizeToolArgs(name: string, args?: Record<string, unknown>): string {
  if (!args) return "";
  if (name === "resolve_stock_code" && typeof args.keyword === "string") {
    return args.keyword;
  }
  if ((name === "arbitrate_stock" || name === "run_analysts") && typeof args.stock_code === "string") {
    return args.stock_code;
  }
  if ((name === "web_search" || name === "filter_stocks") && typeof args.query === "string") {
    return args.query;
  }
  if (name === "run_python_analysis") {
    const title = typeof args.title === "string" ? args.title : "";
    const codes = Array.isArray(args.stock_codes) ? args.stock_codes.join(", ") : "";
    return [title, codes].filter(Boolean).join(" · ");
  }
  if (name === "search_historical_memories") {
    const parts = [args.stock_code, args.industry, args.query]
      .filter((v): v is string => typeof v === "string" && v.trim().length > 0);
    return parts.join(" · ");
  }
  return "";
}

function asRecord(val: unknown): Record<string, unknown> | null {
  return val && typeof val === "object" && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : null;
}

function getString(obj: Record<string, unknown> | null, key: string): string {
  const v = obj?.[key];
  return typeof v === "string" ? v : "";
}

function isRedundantStdout(stdout: string, structuredOutput: unknown): boolean {
  const trimmed = stdout.trim();
  if (!trimmed) return true;
  if (structuredOutput == null) return false;
  return trimmed.startsWith("{") || trimmed.startsWith("[");
}

function buildFallbackCard(
  toolName: string,
  dispatchResult: DispatchResponse | null,
  counters: Record<string, number>,
): Record<string, unknown> | null {
  if (!dispatchResult) return null;
  const idx = counters[toolName] ?? 0;
  counters[toolName] = idx + 1;

  const artifacts = dispatchResult.artifacts;
  if (toolName === "web_search") {
    const item = artifacts.web_search_results[idx];
    if (!item) return null;
    return {
      type: "web_search_facts",
      query: item.query,
      provider: item.provider,
      facts: item.facts,
    };
  }
  if (toolName === "run_python_analysis") {
    const item = artifacts.analysis_results[idx];
    if (!item) return null;
    return {
      type: "python_analysis",
      title: item.title,
      code: item.code ?? "",
      status: item.status,
      stdout: item.stdout,
      structured_output: item.structured_output,
      charts: item.charts,
      warnings: item.warnings,
    };
  }
  if (toolName === "arbitrate_stock") {
    const report: ArbitrationResult | undefined = artifacts.arbitration_reports[idx];
    if (!report) return null;
    const dec = report.decision;
    const memo = report.debate_record?.memo;
    const analysts = [
      { dimension: "technical", label: "技术面分析", elapsed: report.bundle.elapsed_times?.technical, summary: report.bundle.technical_report?.summary ?? "" },
      { dimension: "fundamental", label: "基本面分析", elapsed: report.bundle.elapsed_times?.fundamental, summary: report.bundle.fundamental_report?.summary ?? "" },
      { dimension: "sentiment", label: "资金与情绪面", elapsed: report.bundle.elapsed_times?.sentiment, summary: report.bundle.sentiment_report?.summary ?? "" },
      { dimension: "news", label: "消息面分析", elapsed: report.bundle.elapsed_times?.news, summary: report.bundle.news_report?.summary ?? "" },
    ].filter((a) => a.summary);
    return {
      type: "arbitration_summary",
      stock_code: report.stock_code,
      rating: dec.rating,
      confidence_score: dec.confidence_score,
      current_price: dec.current_price,
      dominant_side: memo?.dominant_side ?? "",
      debate_verdict: memo?.debate_verdict ?? "",
      bullish_arguments: memo?.bullish_arguments ?? [],
      bearish_arguments: memo?.bearish_arguments ?? [],
      stage_elapsed: report.stage_elapsed,
      total_elapsed: report.total_elapsed,
      executive_summary: dec.executive_summary,
      execution_check: report.execution_check
        ? { status: report.execution_check.status, reasons: report.execution_check.reasons }
        : null,
      analysts,
    };
  }
  if (toolName === "run_analysts") {
    const bundle = artifacts.analyst_bundles[idx];
    if (!bundle) return null;
    const analysts = [
      { dimension: "technical", label: "技术面分析", elapsed: bundle.elapsed_times?.technical, summary: bundle.technical_report?.summary ?? "" },
      { dimension: "fundamental", label: "基本面分析", elapsed: bundle.elapsed_times?.fundamental, summary: bundle.fundamental_report?.summary ?? "" },
      { dimension: "sentiment", label: "资金与情绪面", elapsed: bundle.elapsed_times?.sentiment, summary: bundle.sentiment_report?.summary ?? "" },
      { dimension: "news", label: "消息面分析", elapsed: bundle.elapsed_times?.news, summary: bundle.news_report?.summary ?? "" },
    ].filter((a) => a.summary);
    return {
      type: "analysts_summary",
      stock_code: bundle.stock_code,
      elapsed_times: bundle.elapsed_times,
      total_elapsed: bundle.total_elapsed,
      analysts,
    };
  }
  return null;
}

interface TraceToolEntry {
  kind: "tool";
  key: string;
  toolCallId: string;
  toolName: string;
  args?: Record<string, unknown>;
  status: "running" | "done" | "error";
  elapsed?: number;
  summary: string;
  card: Record<string, unknown> | null;
  subSteps: TaskEventItem[];
}

interface TraceNoteEntry {
  kind: "think" | "error";
  key: string;
  stage: string;
  message: string;
  reasoning?: string;
}

type TraceEntry = TraceToolEntry | TraceNoteEntry;

function buildTraceEntries(
  events: TaskEventItem[],
  dispatchResult: DispatchResponse | null,
  isRunning: boolean,
): TraceEntry[] {
  const entries: TraceEntry[] = [];
  const toolByCallId = new Map<string, TraceToolEntry>();
  const runningQueue: TraceToolEntry[] = [];
  const fallbackCounters: Record<string, number> = {};

  for (let i = 0; i < events.length; i += 1) {
    const ev = events[i];
    if (ev.event === "complete") continue;
    const payload = asRecord(ev.payload);

    if (ev.event === "think") {
      const reasoning = getString(payload, "reasoning");
      if (!ev.message && !reasoning) continue;
      entries.push({
        kind: "think",
        key: `think-${ev.seq}-${i}`,
        stage: ev.stage || "推理规划",
        message: ev.message,
        reasoning: reasoning || undefined,
      });
      continue;
    }

    if (ev.event === "error") {
      entries.push({
        kind: "error",
        key: `err-${ev.seq}-${i}`,
        stage: ev.stage || "执行异常",
        message: ev.message || "步骤执行异常",
      });
      continue;
    }

    if (ev.event === "tool_start") {
      const tcId = getString(payload, "tool_call_id");
      const tcName = getString(payload, "tool_name") || ev.stage || "tool";
      const args = asRecord(payload?.arguments) ?? undefined;
      const startCard = asRecord(payload?.card);
      const entry: TraceToolEntry = {
        kind: "tool",
        key: tcId ? `tool-${tcId}` : `tool-${ev.seq}-${i}`,
        toolCallId: tcId,
        toolName: tcName,
        args,
        status: isRunning ? "running" : "done",
        summary: "",
        card: startCard,
        subSteps: [],
      };
      entries.push(entry);
      if (tcId) toolByCallId.set(tcId, entry);
      runningQueue.push(entry);
      continue;
    }

    if (ev.event === "tool_progress") {
      const parentId = getString(payload, "parent_tool_call_id");
      let target = parentId ? toolByCallId.get(parentId) : undefined;
      if (!target && runningQueue.length > 0) {
        target = runningQueue[runningQueue.length - 1];
      }
      if (target) {
        target.subSteps.push(ev);
      } else {
        entries.push({
          kind: "think",
          key: `prog-${ev.seq}-${i}`,
          stage: ev.stage || "子进度",
          message: ev.message,
        });
      }
      continue;
    }

    if (ev.event === "tool_done") {
      const tcId = getString(payload, "tool_call_id");
      const tcName = getString(payload, "tool_name");
      let target = tcId ? toolByCallId.get(tcId) : undefined;
      if (!target) {
        const matchIdx = runningQueue.findIndex(
          (item) => item.status !== "done" && (!tcName || item.toolName === tcName),
        );
        if (matchIdx >= 0) {
          target = runningQueue[matchIdx];
        }
      }

      const rawElapsed = payload?.elapsed;
      const elapsed = typeof rawElapsed === "number" ? rawElapsed : undefined;
      const summary = getString(payload, "summary");
      const doneCard =
        asRecord(payload?.card) ??
        buildFallbackCard(tcName || target?.toolName || "", dispatchResult, fallbackCounters);

      if (target) {
        target.status = "done";
        if (elapsed !== undefined) target.elapsed = elapsed;
        if (summary) target.summary = summary;
        if (doneCard) target.card = doneCard;
        const idx = runningQueue.indexOf(target);
        if (idx >= 0) runningQueue.splice(idx, 1);
      } else {
        const entry: TraceToolEntry = {
          kind: "tool",
          key: tcId ? `tool-${tcId}` : `tool-${ev.seq}-${i}`,
          toolCallId: tcId,
          toolName: tcName || ev.stage || "tool",
          status: "done",
          elapsed,
          summary,
          card: doneCard,
          subSteps: [],
        };
        entries.push(entry);
      }
    }
  }

  return entries;
}

function WebSearchCardBody({ card }: { card: Record<string, unknown> }) {
  const query = getString(card, "query");
  const provider = getString(card, "provider");
  const facts = Array.isArray(card.facts) ? card.facts : [];
  const limitations = Array.isArray(card.limitations) ? card.limitations : [];

  return (
    <div className="space-y-2.5 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-subtle pb-2 text-secondary">
        <div className="flex min-w-0 items-center gap-2">
          <Globe className="h-3.5 w-3.5 shrink-0 text-muted" strokeWidth={1.5} />
          {query && <span className="truncate font-medium text-primary">{query}</span>}
        </div>
        <div className="mono flex shrink-0 items-center gap-2 text-xs">
          {provider && <span className="text-muted">{provider}</span>}
          <span className="font-medium text-primary">命中 {facts.length} 条</span>
        </div>
      </div>

      {facts.length > 0 && (
        <div className="max-h-60 divide-y divide-subtle overflow-y-auto pr-1">
          {facts.map((raw, idx) => {
            const f = asRecord(raw);
            if (!f) return null;
            return (
              <div
                key={idx}
                className="selectable py-2 text-xs leading-relaxed text-secondary first:pt-1 last:pb-1"
              >
                {getString(f, "event_date") && (
                  <span className="mono mr-2 text-xs font-medium text-muted">
                    {getString(f, "event_date")}
                  </span>
                )}
                <span className="text-primary">{getString(f, "fact")}</span>
                {getString(f, "source") && (
                  <span className="ml-1.5 text-xs text-muted">· {getString(f, "source")}</span>
                )}
              </div>
            );
          })}
        </div>
      )}

      {limitations.length > 0 && (
        <div className="border-t border-subtle pt-2 text-xs text-muted">
          说明：{limitations.filter((x): x is string => typeof x === "string").join("；")}
        </div>
      )}
    </div>
  );
}

function extractChartFilename(raw: Record<string, unknown> | null): string {
  if (!raw) return "";
  const direct = getString(raw, "filename").trim();
  if (direct) return direct;
  const pathStr = getString(raw, "path").trim();
  if (!pathStr) return "";
  const parts = pathStr.split(/[/\\]/);
  return parts[parts.length - 1] ?? "";
}

export function getSandboxChartUrl(filename: string): string {
  return `/api/v1/dispatch/sandbox-charts/${encodeURIComponent(filename)}`;
}

export function SandboxChartGallery({
  charts,
}: {
  charts: Array<{ filename: string; label?: string }>;
}) {
  const [preview, setPreview] = useState<{ url: string; label: string } | null>(null);
  const valid = charts.filter((c) => Boolean(c.filename));
  if (valid.length === 0) return null;

  return (
    <>
      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
        {valid.map((item, idx) => {
          const url = getSandboxChartUrl(item.filename);
          const label = item.label || item.filename;
          return (
            <figure
              key={`${item.filename}-${idx}`}
              className="group overflow-hidden rounded-xl border border-subtle bg-surface"
            >
              <button
                type="button"
                onClick={() => setPreview({ url, label })}
                className="block w-full cursor-zoom-in overflow-hidden bg-surface-2/50"
              >
                <img
                  src={url}
                  alt={label}
                  loading="lazy"
                  className="max-h-72 w-full object-contain"
                />
              </button>
              <figcaption className="flex items-center justify-between gap-2 border-t border-subtle px-3 py-2 text-xs text-muted">
                <span className="truncate">{label}</span>
                <a
                  href={url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex shrink-0 items-center gap-1 text-accent hover:text-accent-hover"
                >
                  <span>原图</span>
                  <ExternalLink className="h-3.5 w-3.5" strokeWidth={1.5} />
                </a>
              </figcaption>
            </figure>
          );
        })}
      </div>

      {preview && (
        <div
          role="dialog"
          aria-modal="true"
          onClick={() => setPreview(null)}
          className="fixed inset-0 z-[120] flex items-center justify-center bg-[var(--scrim-bg)] p-4"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="popover-surface relative max-h-[90vh] max-w-[92vw] overflow-hidden rounded-xl"
          >
            <div className="flex items-center justify-between gap-4 border-b border-subtle px-4 py-3 text-xs">
              <span className="truncate font-medium text-primary">{preview.label}</span>
              <div className="flex items-center gap-2">
                <a
                  href={preview.url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-accent hover:bg-hover"
                >
                  <span>新窗口打开</span>
                  <ExternalLink className="h-3.5 w-3.5" strokeWidth={1.5} />
                </a>
                <button
                  type="button"
                  onClick={() => setPreview(null)}
                  aria-label="关闭大图预览"
                  className="grid h-8 w-8 place-items-center rounded-lg text-muted hover:bg-hover hover:text-primary"
                >
                  <X className="h-4 w-4" strokeWidth={1.5} />
                </button>
              </div>
            </div>
            <div className="max-h-[calc(90vh-48px)] overflow-auto bg-surface-2 p-3">
              <img
                src={preview.url}
                alt={preview.label}
                className="mx-auto max-h-[82vh] max-w-full object-contain"
              />
            </div>
          </div>
        </div>
      )}
    </>
  );
}

function PythonCardBody({ card }: { card: Record<string, unknown> }) {
  const code = getString(card, "code");
  const stdout = getString(card, "stdout");
  const structuredOutput = card.structured_output;
  const charts = Array.isArray(card.charts) ? card.charts : [];
  const hasStructured = structuredOutput !== undefined && structuredOutput !== null;
  const showStdout = Boolean(stdout.trim()) && !isRedundantStdout(stdout, structuredOutput);
  const hasResult = hasStructured || showStdout || charts.length > 0;

  const [tab, setTab] = useState<"code" | "result">(hasResult ? "result" : "code");

  return (
    <div className="space-y-2.5 text-xs">
      <div className="flex items-center justify-between gap-2">
        <div className="inline-flex items-center rounded-lg border border-subtle bg-surface p-0.5">
          {hasResult && (
            <button
              type="button"
              onClick={() => setTab("result")}
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors duration-150 ${
                tab === "result"
                  ? "bg-bear-soft text-bear"
                  : "text-muted hover:text-primary"
              }`}
            >
              <Terminal className="h-3.5 w-3.5" strokeWidth={1.5} />
              <span>计算结果</span>
            </button>
          )}
          {code && (
            <button
              type="button"
              onClick={() => setTab("code")}
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors duration-150 ${
                tab === "code"
                  ? "bg-accent-soft text-accent"
                  : "text-muted hover:text-primary"
              }`}
            >
              <Code2 className="h-3.5 w-3.5" strokeWidth={1.5} />
              <span>Python 代码</span>
            </button>
          )}
        </div>
        {getString(card, "title") && (
          <span className="truncate text-xs text-muted">{getString(card, "title")}</span>
        )}
      </div>

      {tab === "code" && code && (
        <pre className="selectable font-mono max-h-64 overflow-auto rounded-lg border border-subtle bg-surface-2 p-3 text-xs leading-relaxed text-primary">
          {code}
        </pre>
      )}

      {tab === "result" && hasResult && (
        <div className="space-y-2">
          {hasStructured && (
            <pre className="selectable font-mono max-h-72 overflow-auto rounded-lg border border-subtle bg-surface-2 p-3 text-xs leading-relaxed text-bear">
              {JSON.stringify(structuredOutput, null, 2)}
            </pre>
          )}
          {showStdout && (
            <pre className="selectable font-mono max-h-56 overflow-auto rounded-lg border border-subtle bg-surface-2 p-3 text-xs leading-relaxed text-secondary">
              {stdout}
            </pre>
          )}
          {charts.length > 0 && (
            <SandboxChartGallery
              charts={charts
                .map((c) => {
                  const rec = asRecord(c);
                  const filename = extractChartFilename(rec);
                  return { filename, label: getString(card, "title") || filename };
                })
                .filter((c) => Boolean(c.filename))}
            />
          )}
        </div>
      )}
    </div>
  );
}

function ArbitrationSummaryBody({ card }: { card: Record<string, unknown> }) {
  const rating = getString(card, "rating");
  const ratingLabel = (RATING_META as Record<string, { label: string }>)[rating]?.label ?? rating;
  const analysts = Array.isArray(card.analysts) ? card.analysts : [];
  const bulls = Array.isArray(card.bullish_arguments)
    ? card.bullish_arguments.filter((x): x is string => typeof x === "string")
    : [];
  const bears = Array.isArray(card.bearish_arguments)
    ? card.bearish_arguments.filter((x): x is string => typeof x === "string")
    : [];
  const verdict = getString(card, "debate_verdict");

  return (
    <div className="space-y-3 text-xs">
      {(rating || card.current_price != null) && (
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-subtle pb-2 text-secondary">
          {rating && (
            <span className="font-semibold text-gold">终审评级：{ratingLabel}</span>
          )}
          {typeof card.confidence_score === "number" && (
            <span className="mono text-secondary">置信度 {card.confidence_score} 分</span>
          )}
          {typeof card.current_price === "number" && (
            <span className="mono text-muted">参考价 ¥{formatNumber(card.current_price)}</span>
          )}
        </div>
      )}

      {analysts.length > 0 && (
        <div className="grid grid-cols-1 gap-px overflow-hidden rounded-lg border border-subtle bg-subtle sm:grid-cols-2">
          {analysts.map((raw, idx) => {
            const a = asRecord(raw);
            if (!a) return null;
            return (
              <div key={idx} className="bg-surface p-2.5 leading-relaxed">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-primary">{getString(a, "label")}</span>
                  {typeof a.elapsed === "number" && (
                    <span className="mono text-muted">{a.elapsed.toFixed(1)}s</span>
                  )}
                </div>
                <div className="mt-1">
                  <MarkdownContent content={getString(a, "summary")} size="xs" />
                </div>
              </div>
            );
          })}
        </div>
      )}

      {(bulls.length > 0 || bears.length > 0 || verdict) && (
        <div className="selectable space-y-1.5 rounded-lg border border-subtle bg-surface p-3">
          {verdict && <div className="font-medium text-primary">多空结论：{verdict}</div>}
          {bulls.length > 0 && (
            <div className="border-l-2 border-bull pl-2.5 text-bull">
              支撑要点：{bulls.join("；")}
            </div>
          )}
          {bears.length > 0 && (
            <div className="border-l-2 border-bear pl-2.5 text-bear">
              风险要点：{bears.join("；")}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function NestedSubSteps({
  subSteps,
  hideDimChips = false,
}: {
  subSteps: TaskEventItem[];
  hideDimChips?: boolean;
}) {
  const [openSearchIdx, setOpenSearchIdx] = useState<Record<number, boolean>>({});
  if (subSteps.length === 0) return null;

  const dimChips: Array<{ dim: string; label: string; elapsed?: number }> = [];
  const otherSteps: Array<{ ev: TaskEventItem; idx: number }> = [];

  subSteps.forEach((ev, idx) => {
    const p = asRecord(ev.payload);
    const subStage = getString(p, "sub_stage");
    if (subStage === "analyst_done" || subStage === "analyst_cached") {
      const dim = getString(p, "dimension");
      const label = getString(p, "label") || dim;
      const elapsed = typeof p?.elapsed === "number" ? p.elapsed : undefined;
      if (dim && !dimChips.some((c) => c.dim === dim)) {
        dimChips.push({ dim, label, elapsed });
      }
      return;
    }
    otherSteps.push({ ev, idx });
  });

  const visibleChips = hideDimChips ? [] : dimChips;
  if (visibleChips.length === 0 && otherSteps.length === 0) return null;

  return (
    <div className="mt-2 space-y-2 border-l border-subtle pl-3.5">
      {visibleChips.length > 0 && (
        <div className="flex flex-wrap gap-1.5">
          {visibleChips.map((chip) => (
            <span
              key={chip.dim}
              className="inline-flex items-center gap-1.5 rounded-md border border-bear/30 bg-bear-soft px-2 py-0.5 text-xs font-medium text-bear"
            >
              <Check className="h-3 w-3 shrink-0" strokeWidth={1.5} />
              <span>{chip.label}</span>
              {chip.elapsed != null && (
                <span className="mono text-xs opacity-80">
                  {chip.elapsed > 0 ? `${chip.elapsed.toFixed(1)}s` : "缓存"}
                </span>
              )}
            </span>
          ))}
        </div>
      )}

      {otherSteps.map(({ ev, idx }) => {
        const p = asRecord(ev.payload);
        const card = asRecord(p?.card);
        const isNestedSearch = getString(card, "type") === "web_search_facts";
        const searchOpen = Boolean(openSearchIdx[idx]);
        return (
          <div key={`${ev.seq}-${idx}`} className="text-xs text-secondary">
            <div className="flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5">
                {isNestedSearch ? (
                  <Globe className="h-3 w-3 text-accent" strokeWidth={1.5} />
                ) : (
                  <span className="h-1.5 w-1.5 rounded-full bg-accent/75" />
                )}
                <span>{ev.message || ev.stage}</span>
              </span>
              {isNestedSearch && card && (
                <button
                  type="button"
                  onClick={() =>
                    setOpenSearchIdx((prev) => ({ ...prev, [idx]: !prev[idx] }))
                  }
                  className="shrink-0 text-xs font-medium text-accent transition-[color] duration-150 hover:text-accent-hover"
                >
                  {searchOpen ? "收起结果" : "查看结果"}
                </button>
              )}
            </div>
            {isNestedSearch && searchOpen && card && (
              <div className="mt-2 rounded-xl border border-subtle bg-surface p-3">
                <WebSearchCardBody card={card} />
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

function TraceToolRow({
  entry,
  parentRunning,
}: {
  entry: TraceToolEntry;
  parentRunning: boolean;
}) {
  const [detailOpen, setDetailOpen] = useState(false);
  const cardType = getString(entry.card, "type");
  const argsHint = summarizeToolArgs(entry.toolName, entry.args);
  const hasDetail = Boolean(entry.card) || entry.summary.trim().length > 0;
  const isNodeRunning = entry.status === "running" && parentRunning;
  const showLiveSubSteps = entry.subSteps.length > 0 && (isNodeRunning || detailOpen);

  const rowHeaderContent = (
    <>
      <span className="flex min-w-0 items-center gap-2">
        {isNodeRunning ? (
          <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-accent" strokeWidth={1.5} />
        ) : entry.status === "error" ? (
          <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-bull" strokeWidth={1.5} />
        ) : (
          <ToolGlyph name={entry.toolName} className="h-3.5 w-3.5 shrink-0 text-muted" />
        )}
        <span className="shrink-0 font-medium text-primary">{getToolLabel(entry.toolName)}</span>
        {argsHint && (
          <span className="mono truncate text-xs text-muted" title={argsHint}>
            {argsHint}
          </span>
        )}
      </span>

      <span className="flex shrink-0 items-center gap-2">
        {entry.elapsed !== undefined && (
          <span className="mono text-xs text-muted">{entry.elapsed.toFixed(1)}s</span>
        )}
        {hasDetail && (
          <ChevronRight
            className={`h-3.5 w-3.5 text-muted transition-transform duration-150 ${
              detailOpen ? "rotate-90 text-primary" : ""
            }`}
            strokeWidth={1.5}
          />
        )}
      </span>
    </>
  );

  return (
    <div className="text-xs">
      {hasDetail ? (
        <button
          type="button"
          onClick={() => setDetailOpen((v) => !v)}
          aria-expanded={detailOpen}
          className={`flex w-full items-center justify-between gap-3 rounded-lg border px-3 py-2 text-left transition-colors duration-150 ${
            detailOpen
              ? "border-strong bg-surface-2"
              : "border-subtle bg-surface-2/50 hover:border-strong hover:bg-hover/70"
          }`}
        >
          {rowHeaderContent}
        </button>
      ) : (
        <div className="flex w-full items-center justify-between gap-3 rounded-lg border border-subtle bg-surface-2/50 px-3 py-2">
          {rowHeaderContent}
        </div>
      )}

      {showLiveSubSteps && (
        <NestedSubSteps
          subSteps={entry.subSteps}
          hideDimChips={
            !isNodeRunning &&
            detailOpen &&
            (cardType === "analysts_summary" || cardType === "arbitration_summary")
          }
        />
      )}

      {detailOpen && (
        <div className="mt-2 rounded-xl border border-subtle bg-surface p-3">
          {cardType === "web_search_facts" && entry.card && (
            <WebSearchCardBody card={entry.card} />
          )}
          {(cardType === "python_analysis" || cardType === "python_analysis_code") && entry.card && (
            <PythonCardBody card={entry.card} />
          )}
          {(cardType === "arbitration_summary" || cardType === "analysts_summary") && entry.card && (
            <ArbitrationSummaryBody card={entry.card} />
          )}
          {cardType === "screener_summary" && entry.card && (
            <div className="space-y-1 text-xs text-secondary">
              <div className="font-medium text-primary">
                命中 {String(entry.card.candidate_count ?? 0)} 只候选标的
              </div>
              {getString(entry.card, "summary") && (
                <div className="text-xs text-muted">{getString(entry.card, "summary")}</div>
              )}
            </div>
          )}
          {!cardType && entry.summary && (
            <pre className="selectable font-mono max-h-56 overflow-auto whitespace-pre-wrap rounded-lg border border-subtle bg-surface-2 p-2.5 text-xs leading-relaxed text-primary">
              {entry.summary}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}

function TraceNoteRow({
  entry,
  parentRunning,
}: {
  entry: TraceNoteEntry;
  parentRunning: boolean;
}) {
  const [openReasoning, setOpenReasoning] = useState(false);

  if (entry.kind === "error") {
    return (
      <div className="flex items-start gap-2 rounded-lg border border-bull/25 bg-bull-soft px-3 py-2 text-xs text-bull">
        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" strokeWidth={1.5} />
        <span className="leading-relaxed font-medium">{entry.message}</span>
      </div>
    );
  }

  const isTransient = isTransientStatusMessage(entry.message);
  const displayMessage = !parentRunning && isTransient ? "" : entry.message;

  return (
    <div className="px-0.5 py-0.5 text-xs">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        {displayMessage ? (
          <div className="min-w-0 flex-1 text-secondary">
            <MarkdownContent content={displayMessage} size="sm" />
          </div>
        ) : (
          <span className="text-xs text-muted">阶段推理</span>
        )}
        {entry.reasoning && (
          <button
            type="button"
            onClick={() => setOpenReasoning((v) => !v)}
            aria-expanded={openReasoning}
            className="inline-flex shrink-0 items-center gap-0.5 rounded px-1.5 py-0.5 text-xs text-muted transition-colors duration-150 hover:bg-hover hover:text-primary"
          >
            <span>{openReasoning ? "收起思考" : "思考过程"}</span>
            <ChevronRight
              className={`h-3 w-3 transition-transform duration-150 ${openReasoning ? "rotate-90" : ""}`}
              strokeWidth={1.5}
            />
          </button>
        )}
      </div>
      {entry.reasoning && openReasoning && (
        <div className="mt-2 border-l-2 border-strong pl-3 text-muted">
          <MarkdownContent content={entry.reasoning} size="xs" className="text-muted" />
        </div>
      )}
    </div>
  );
}

export function hasTraceContent(events: TaskEventItem[], isRunning: boolean): boolean {
  if (isRunning) return true;
  return events.some((ev) => {
    if (ev.event === "complete") return false;
    if (ev.event === "think") {
      const payload = asRecord(ev.payload);
      return Boolean(ev.message || getString(payload, "reasoning"));
    }
    return true;
  });
}

export function ExecutionTracePanel({
  taskId,
  events,
  status,
  dispatchResult,
  hasFinalReply,
}: {
  taskId: string | null;
  events: TaskEventItem[];
  status: TaskStatus | null;
  dispatchResult: DispatchResponse | null;
  hasFinalReply: boolean;
}) {
  const isRunning = status === "PENDING" || status === "RUNNING" || status === "CANCELLING";
  const [manualOpen, setManualOpen] = useState<boolean | null>(null);

  useEffect(() => {
    setManualOpen(null);
  }, [taskId]);

  const entries = useMemo(
    () => buildTraceEntries(events, dispatchResult, isRunning),
    [events, dispatchResult, isRunning],
  );

  const visibleEntries = useMemo(() => {
    if (isRunning) return entries;
    const filtered = entries.filter((entry) => {
      if (entry.kind !== "think") return true;
      if (entry.reasoning) return true;
      return !isTransientStatusMessage(entry.message);
    });
    return filtered.length > 0 ? filtered : entries;
  }, [entries, isRunning]);

  if (entries.length === 0 && !isRunning) return null;

  const toolEntries = entries.filter((e): e is TraceToolEntry => e.kind === "tool");
  const totalElapsed = dispatchResult?.total_elapsed;
  const activeTool = [...toolEntries].reverse().find((t) => t.status === "running");

  const defaultExpanded = isRunning || !hasFinalReply;
  const expanded = manualOpen ?? defaultExpanded;

  const summaryText = isRunning
    ? activeTool
      ? `正在研究 · ${getToolLabel(activeTool.toolName)}`
      : "正在研究…"
    : status === "FAILED"
      ? typeof totalElapsed === "number" && totalElapsed > 0
        ? `研究异常 · ${totalElapsed.toFixed(1)}s`
        : "研究异常"
      : [
          "已完成研究",
          toolEntries.length > 0 ? `${toolEntries.length} 步` : "",
          typeof totalElapsed === "number" && totalElapsed > 0
            ? `${totalElapsed.toFixed(1)}s`
            : "",
        ]
          .filter(Boolean)
          .join(" · ");

  return (
    <div>
      <button
        type="button"
        onClick={() => setManualOpen(!expanded)}
        aria-expanded={expanded}
        className="group -ml-1.5 inline-flex max-w-full items-center gap-1.5 rounded-lg px-2 py-1 text-left text-xs transition-colors duration-150 hover:bg-hover"
      >
        {isRunning ? (
          <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-accent" strokeWidth={1.5} />
        ) : status === "FAILED" ? (
          <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-bull" strokeWidth={1.5} />
        ) : (
          <Check className="h-3.5 w-3.5 shrink-0 text-bear" strokeWidth={1.5} />
        )}
        <span
          className={`mono truncate font-medium ${
            isRunning
              ? "text-primary"
              : "text-muted transition-colors duration-150 group-hover:text-primary"
          }`}
        >
          {summaryText}
        </span>
        <ChevronRight
          className={`h-3.5 w-3.5 shrink-0 text-muted transition-transform duration-150 group-hover:text-primary ${
            expanded ? "rotate-90" : ""
          }`}
          strokeWidth={1.5}
        />
      </button>

      {expanded && (
        <div className="mt-2 space-y-2 border-l border-subtle pl-4 py-1">
          {visibleEntries.length === 0 ? (
            <div className="text-xs text-muted">任务已受理，正在启动研究流程…</div>
          ) : (
            visibleEntries.map((entry) =>
              entry.kind === "tool" ? (
                <TraceToolRow key={entry.key} entry={entry} parentRunning={isRunning} />
              ) : (
                <TraceNoteRow key={entry.key} entry={entry} parentRunning={isRunning} />
              ),
            )
          )}
        </div>
      )}
    </div>
  );
}

export interface HistoricalToolStep {
  planText: string;
  calls: Array<{
    id: string;
    name: string;
    args: Record<string, unknown>;
    output: string;
  }>;
}

function HistoricalCallRow({
  call,
}: {
  call: { id: string; name: string; args: Record<string, unknown>; output: string };
}) {
  const [open, setOpen] = useState(false);
  const argsHint = summarizeToolArgs(call.name, call.args);
  const code =
    call.name === "run_python_analysis" && typeof call.args.code === "string"
      ? call.args.code
      : "";
  const hasDetail = Boolean(code || call.output.trim());

  const rowHeaderContent = (
    <>
      <span className="flex min-w-0 items-center gap-2">
        <ToolGlyph name={call.name} className="h-3.5 w-3.5 shrink-0 text-muted" />
        <span className="shrink-0 font-medium text-primary">{getToolLabel(call.name)}</span>
        {argsHint && (
          <span className="mono truncate text-xs text-muted" title={argsHint}>
            {argsHint}
          </span>
        )}
      </span>
      {hasDetail && (
        <ChevronRight
          className={`h-3.5 w-3.5 shrink-0 text-muted transition-transform duration-150 ${
            open ? "rotate-90 text-primary" : ""
          }`}
          strokeWidth={1.5}
        />
      )}
    </>
  );

  return (
    <div className="text-xs">
      {hasDetail ? (
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          aria-expanded={open}
          className={`flex w-full items-center justify-between gap-3 rounded-lg border px-3 py-2 text-left transition-colors duration-150 ${
            open
              ? "border-strong bg-surface-2"
              : "border-subtle bg-surface-2/50 hover:border-strong hover:bg-hover/70"
          }`}
        >
          {rowHeaderContent}
        </button>
      ) : (
        <div className="flex w-full items-center justify-between gap-3 rounded-lg border border-subtle bg-surface-2/50 px-3 py-2">
          {rowHeaderContent}
        </div>
      )}

      {open && (
        <div className="mt-2 space-y-2 rounded-xl border border-subtle bg-surface p-3">
          {code && (
            <pre className="selectable font-mono max-h-60 overflow-auto rounded-lg border border-subtle bg-surface-2 p-3 text-xs leading-relaxed text-primary">
              {code}
            </pre>
          )}
          {call.output.trim() && (
            <pre className="selectable font-mono max-h-56 overflow-auto whitespace-pre-wrap rounded-lg border border-subtle bg-surface-2 p-3 text-xs leading-relaxed text-secondary">
              {call.output}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}

export function HistoricalTurnTrace({
  steps,
}: {
  steps: HistoricalToolStep[];
  hasFinalReply?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const totalCalls = steps.reduce((sum, s) => sum + s.calls.length, 0);
  if (totalCalls === 0) return null;

  const flatItems: Array<
    | { kind: "plan"; key: string; text: string }
    | { kind: "call"; key: string; call: HistoricalToolStep["calls"][number] }
  > = [];
  steps.forEach((step, sIdx) => {
    if (step.planText) {
      flatItems.push({ kind: "plan", key: `plan-${sIdx}`, text: step.planText });
    }
    step.calls.forEach((call, cIdx) => {
      flatItems.push({ kind: "call", key: `${call.id}-${sIdx}-${cIdx}`, call });
    });
  });

  return (
    <div>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="group -ml-1.5 inline-flex max-w-full items-center gap-1.5 rounded-lg px-2 py-1 text-left text-xs transition-colors duration-150 hover:bg-hover"
      >
        <Check className="h-3.5 w-3.5 shrink-0 text-bear" strokeWidth={1.5} />
        <span className="mono truncate font-medium text-muted transition-colors duration-150 group-hover:text-primary">
          已完成研究 · {totalCalls} 步
        </span>
        <ChevronRight
          className={`h-3.5 w-3.5 shrink-0 text-muted transition-transform duration-150 group-hover:text-primary ${
            open ? "rotate-90" : ""
          }`}
          strokeWidth={1.5}
        />
      </button>

      {open && (
        <div className="mt-2 space-y-2 border-l border-subtle pl-4 py-1">
          {flatItems.map((item) => {
            if (item.kind === "plan") {
              return (
                <div key={item.key} className="px-0.5 py-0.5 text-xs text-secondary">
                  <MarkdownContent content={item.text} size="sm" />
                </div>
              );
            }
            return <HistoricalCallRow key={item.key} call={item.call} />;
          })}
        </div>
      )}
    </div>
  );
}
