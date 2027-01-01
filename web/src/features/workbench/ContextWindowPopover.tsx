import { useEffect, useMemo, useRef, useState } from "react";
import { Gauge } from "lucide-react";
import type { ContextBreakdownItem, ContextWindowSnapshot } from "@/api/types";
import { getChartPalette, useTheme, type ChartPalette } from "@/lib/theme";

type ViewMode = "pie" | "bar" | "list";
type ValueMode = "percent" | "tokens" | "both";

function getItemColor(key: string, index: number, palette: ChartPalette, isDark: boolean): string {
  const neutralSteps = isDark
    ? ["#3B82F6", "#A1A1A6", "#787880", "#585860", "#424248", "#323236", "#27272B"]
    : ["#2563EB", "#525252", "#737373", "#8E8E93", "#A1A1AA", "#B8B8BF", "#D4D4D8"];
  const map: Record<string, string> = {
    tool_results: palette.accent,
    assistant_reply: neutralSteps[1],
    user_messages: neutralSteps[2],
    system_prompt: neutralSteps[3],
    tool_definitions: neutralSteps[4],
    anchors_and_summary: neutralSteps[5],
    assistant_thinking: neutralSteps[6],
    legacy_total: palette.accent,
  };
  return map[key] ?? neutralSteps[index % neutralSteps.length];
}

function formatCompactTokens(tokens: number): string {
  if (tokens >= 1_000_000) {
    return `${(tokens / 1_000_000).toFixed(tokens >= 10_000_000 ? 0 : 1).replace(/\.0$/, "")}M`;
  }
  if (tokens >= 1_000) {
    return `${(tokens / 1_000).toFixed(tokens >= 100_000 ? 0 : 1).replace(/\.0$/, "")}K`;
  }
  return tokens.toLocaleString("zh-CN");
}

function formatPercentLabel(tokens: number, limit: number): string {
  if (tokens <= 0 || limit <= 0) return "0%";
  const pct = (tokens * 100) / limit;
  if (pct < 1) return "<1%";
  return `${Math.round(pct)}%`;
}

function formatItemValue(tokens: number, limit: number, mode: ValueMode): string {
  const tokStr = formatCompactTokens(tokens);
  const pctStr = formatPercentLabel(tokens, limit);
  if (mode === "percent") return pctStr;
  if (mode === "tokens") return tokStr;
  return `${tokStr} · ${pctStr}`;
}

function SegmentedSwitch<T extends string>({
  options,
  value,
  onChange,
  ariaLabel,
}: {
  options: ReadonlyArray<{ value: T; label: string }>;
  value: T;
  onChange: (val: T) => void;
  ariaLabel: string;
}) {
  return (
    <div
      role="group"
      aria-label={ariaLabel}
      className="inline-flex items-center rounded-lg border border-subtle bg-surface-2 p-1"
    >
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            onClick={() => onChange(opt.value)}
            className={`rounded px-2.5 py-0.5 text-xs font-medium transition-[background-color,border-color,color] duration-150 ${
              active
                ? "border border-subtle bg-surface text-accent"
                : "border border-transparent text-muted hover:text-primary"
            }`}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}

export function ContextWindowPopover({
  contextWindow,
}: {
  contextWindow: ContextWindowSnapshot | null | undefined;
}) {
  const { theme, isDark } = useTheme();
  const palette = getChartPalette(theme);

  const [open, setOpen] = useState(false);
  const [viewMode, setViewMode] = useState<ViewMode>("pie");
  const [valueMode, setValueMode] = useState<ValueMode>("both");
  const [hoveredKey, setHoveredKey] = useState<string | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const handlePointerDown = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const handleKeyDown = (e: globalThis.KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [open]);

  const used = contextWindow?.estimated_input_tokens ?? 0;
  const limit = contextWindow?.input_limit_tokens ?? 0;
  const remaining = Math.max(0, limit - used);
  const contextPercent = limit > 0 ? Math.round((100 * used) / limit) : 0;
  const ringPercent = Math.min(contextPercent, 100);
  const ringColor =
    ringPercent >= 95 ? palette.bull : ringPercent >= 85 ? palette.amber : palette.accent;
  const ringTrack = isDark ? "rgba(255, 255, 255, 0.12)" : "rgba(15, 23, 42, 0.1)";

  const items: ContextBreakdownItem[] = useMemo(() => {
    if (!contextWindow || used <= 0) return [];
    const raw = contextWindow.by_category ?? [];
    if (raw.length > 0) return raw;
    return [{ key: "legacy_total", label: "会话上下文", tokens: used, count: 0 }];
  }, [contextWindow, used]);

  const sortedItems = useMemo(
    () => [...items].sort((a, b) => b.tokens - a.tokens),
    [items],
  );

  // 环形仪表盘弧段计算
  const donutSegments = useMemo(() => {
    const r = 50;
    const circumference = 2 * Math.PI * r;
    const denom = Math.max(limit, used, 1);
    let offset = 0;
    return items.map((item, idx) => {
      const length = (item.tokens / denom) * circumference;
      const seg = {
        ...item,
        color: getItemColor(item.key, idx, palette, isDark),
        length,
        offset,
      };
      offset += length;
      return seg;
    });
  }, [items, limit, used, palette, isDark]);

  const hoveredItem = hoveredKey
    ? items.find((it) => it.key === hoveredKey) ?? null
    : null;

  const softLimitPct =
    contextWindow?.soft_limit_tokens && limit > 0
      ? Math.min(100, Math.round((contextWindow.soft_limit_tokens * 100) / limit))
      : null;

  const turnCount = contextWindow?.turn_count ?? 0;
  const toolCount = contextWindow?.tool_call_count ?? 0;
  const foldedGroups = contextWindow?.folded_tool_groups ?? 0;
  const compactionCount = contextWindow?.compaction_count ?? 0;
  const savedTokens = contextWindow?.saved_input_tokens ?? 0;
  const cacheHitRate = contextWindow?.cache_hit_rate;
  const totalModelCalls = contextWindow?.total_model_calls ?? 0;

  const miniR = 5.5;
  const miniCirc = 2 * Math.PI * miniR;
  const miniOffset = miniCirc * (1 - ringPercent / 100);

  return (
    <div ref={containerRef} className="relative flex shrink-0 items-center">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-haspopup="dialog"
        title={
          contextWindow
            ? `上下文窗口 ${contextPercent}%（点击查看构成明细）`
            : "新会话 · 上下文待发起后计量"
        }
        className={`flex shrink-0 items-center gap-1.5 rounded-lg border px-2.5 py-1 transition-[background-color,border-color,color] duration-150 ${
          open
            ? "border-accent/40 bg-accent-soft text-accent"
            : "border-subtle bg-surface-2 text-secondary hover:border-strong hover:bg-hover hover:text-primary"
        }`}
      >
        <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true" className="-rotate-90">
          <circle
            cx="8"
            cy="8"
            r={miniR}
            fill="none"
            stroke={ringTrack}
            strokeWidth="2"
          />
          {ringPercent > 0 && (
            <circle
              cx="8"
              cy="8"
              r={miniR}
              fill="none"
              stroke={ringColor}
              strokeWidth="2"
              strokeLinecap="round"
              strokeDasharray={miniCirc}
              strokeDashoffset={miniOffset}
            />
          )}
        </svg>
        <span className="mono text-xs font-medium leading-none">{contextPercent}%</span>
      </button>

      {open && (
        <div
          role="dialog"
          aria-label="上下文窗口详情"
          className="popover-surface absolute right-0 bottom-full z-40 mb-3 w-[400px] max-w-[calc(100vw-2rem)] rounded-xl p-4 text-xs text-primary"
        >
          {/* 顶部栏 */}
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs font-semibold text-primary">
              <Gauge className="h-4 w-4 text-muted" strokeWidth={1.5} />
              <span>上下文窗口仪表</span>
            </div>
            {contextWindow?.model_name && (
              <span className="mono max-w-[200px] truncate rounded-md border border-subtle bg-surface-2 px-2 py-0.5 text-xs text-secondary">
                {contextWindow.model_name}
              </span>
            )}
          </div>

          {!contextWindow ? (
            <div className="mt-4 rounded-lg border border-dashed border-strong bg-surface-2/60 px-4 py-6 text-center text-xs leading-relaxed text-muted">
              新会话 · 发起首轮提问后将自动计量各模块上下文构成与治理统计
            </div>
          ) : (
            <>
              {/* 主水位与警戒刻度条 */}
              <div className="mt-3 rounded-lg border border-subtle bg-surface-2/70 px-4 py-3">
                <div className="flex items-baseline justify-between gap-2">
                  <div className="flex items-baseline gap-2">
                    <span
                      className={`mono text-2xl font-semibold leading-none ${
                        ringPercent >= 95
                          ? "text-bull"
                          : ringPercent >= 85
                            ? "text-amber"
                            : "text-primary"
                      }`}
                    >
                      {contextPercent}%
                    </span>
                    <span className="text-xs font-medium text-muted">已占窗口</span>
                  </div>
                  <span className="mono text-xs text-secondary">
                    {formatCompactTokens(used)} / {formatCompactTokens(limit)}
                    <span className="text-muted"> · 剩 {formatCompactTokens(remaining)}</span>
                  </span>
                </div>

                {/* 细刻度总容量条 */}
                <div className="relative mt-3 h-1.5 w-full overflow-hidden rounded-full bg-hover">
                  <div
                    className="h-full origin-left rounded-full transition-transform duration-200"
                    style={{
                      transform: `scaleX(${Math.max(ringPercent, used > 0 ? 2 : 0) / 100})`,
                      backgroundColor: ringColor,
                    }}
                  />
                  {softLimitPct !== null && softLimitPct < 100 && (
                    <span
                      title={`软警戒线 (${softLimitPct}%)`}
                      style={{ left: `${softLimitPct}%` }}
                      className="absolute top-0 bottom-0 w-px bg-amber"
                    />
                  )}
                </div>

                {/* 治理摘要细行 */}
                <div className="mono mt-2.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted">
                  <span>{turnCount} 轮对话</span>
                  <span>{toolCount} 次工具</span>
                  {foldedGroups > 0 && <span>折叠 {foldedGroups} 组</span>}
                  {compactionCount > 0 && (
                    <span className="text-gold">压缩 {compactionCount} 次</span>
                  )}
                  {savedTokens > 0 && (
                    <span className="text-bear">节省 {formatCompactTokens(savedTokens)}</span>
                  )}
                  {foldedGroups === 0 && compactionCount === 0 && contextWindow.soft_limit_tokens && (
                    <span>软警戒 {formatCompactTokens(contextWindow.soft_limit_tokens)}</span>
                  )}
                </div>
              </div>

              {/* 显示模式控制栏 */}
              <div className="mt-4 flex flex-col gap-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-medium text-primary">输入构成分布</span>
                  <SegmentedSwitch
                    ariaLabel="视图模式"
                    value={viewMode}
                    onChange={setViewMode}
                    options={[
                      { value: "pie", label: "环图" },
                      { value: "bar", label: "条形" },
                      { value: "list", label: "清单" },
                    ]}
                  />
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs text-muted">实时估算当前对话上下文占用</span>
                  <SegmentedSwitch
                    ariaLabel="数值格式"
                    value={valueMode}
                    onChange={setValueMode}
                    options={[
                      { value: "percent", label: "百分比" },
                      { value: "tokens", label: "Token" },
                      { value: "both", label: "两者" },
                    ]}
                  />
                </div>
              </div>

              {/* 主体可视化 */}
              {viewMode === "pie" && (
                <div className="mt-4 flex flex-col items-center">
                  <div className="relative flex h-36 w-36 items-center justify-center">
                    <svg viewBox="0 0 128 128" className="h-full w-full -rotate-90">
                      <circle
                        cx="64"
                        cy="64"
                        r="50"
                        fill="none"
                        stroke={ringTrack}
                        strokeWidth="13"
                      />
                      {donutSegments.map((seg) => {
                        const r = 50;
                        const circumference = 2 * Math.PI * r;
                        const isHovered = hoveredKey === seg.key;
                        const dimmed = hoveredKey !== null && !isHovered;
                        return (
                          <circle
                            key={seg.key}
                            cx="64"
                            cy="64"
                            r={r}
                            fill="none"
                            stroke={seg.color}
                            strokeWidth={isHovered ? 16 : 13}
                            strokeDasharray={`${seg.length} ${circumference}`}
                            strokeDashoffset={-seg.offset}
                            opacity={dimmed ? 0.3 : 1}
                            className="cursor-pointer transition-[stroke-width,opacity] duration-150"
                            onMouseEnter={() => setHoveredKey(seg.key)}
                            onMouseLeave={() => setHoveredKey(null)}
                          />
                        );
                      })}
                    </svg>
                    <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center px-4 text-center">
                      {hoveredItem ? (
                        <>
                          <span className="max-w-20 truncate text-xs text-secondary">
                            {hoveredItem.label}
                          </span>
                          <span className="mono mt-0.5 text-base font-semibold leading-none text-primary">
                            {formatPercentLabel(hoveredItem.tokens, limit)}
                          </span>
                          <span className="mono mt-0.5 text-xs text-muted">
                            {formatCompactTokens(hoveredItem.tokens)}
                          </span>
                        </>
                      ) : (
                        <>
                          <span className="mono text-xl font-semibold leading-none text-primary">
                            {contextPercent}%
                          </span>
                          <span className="mono mt-1 text-xs text-muted">
                            剩 {formatCompactTokens(remaining)}
                          </span>
                        </>
                      )}
                    </div>
                  </div>

                  {/* 两列图例 */}
                  <div className="mt-4 grid w-full grid-cols-2 gap-x-3 gap-y-1">
                    {items.map((item, idx) => {
                      const color = getItemColor(item.key, idx, palette, isDark);
                      const isHovered = hoveredKey === item.key;
                      return (
                        <div
                          key={item.key}
                          onMouseEnter={() => setHoveredKey(item.key)}
                          onMouseLeave={() => setHoveredKey(null)}
                          className={`flex items-center justify-between gap-2 rounded-md px-2 py-1 transition-colors duration-150 ${
                            isHovered ? "bg-hover" : ""
                          }`}
                        >
                          <div className="flex min-w-0 items-center gap-1.5">
                            <span
                              className="h-2 w-2 shrink-0 rounded-xs"
                              style={{ backgroundColor: color }}
                            />
                            <span className="truncate text-xs text-secondary">
                              {item.label}
                            </span>
                          </div>
                          <span className="mono shrink-0 text-xs font-medium text-primary">
                            {formatItemValue(item.tokens, limit, valueMode)}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {viewMode === "bar" && (
                <div className="mt-4 space-y-3">
                  <div className="relative h-2.5 w-full overflow-hidden rounded-full bg-hover">
                    <div className="flex h-full w-full">
                      {items.map((item, idx) => {
                        const denom = Math.max(limit, used, 1);
                        const widthPct = (item.tokens * 100) / denom;
                        return (
                          <div
                            key={item.key}
                            style={{
                              width: `${widthPct}%`,
                              backgroundColor: getItemColor(item.key, idx, palette, isDark),
                            }}
                            title={`${item.label}: ${formatItemValue(item.tokens, limit, "both")}`}
                            className="h-full"
                          />
                        );
                      })}
                    </div>
                    {softLimitPct !== null && softLimitPct < 100 && (
                      <span
                        title={`软警戒线 (${softLimitPct}%)`}
                        style={{ left: `${softLimitPct}%` }}
                        className="absolute top-0 bottom-0 w-px bg-amber"
                      />
                    )}
                  </div>
                  <div className="space-y-2">
                    {sortedItems.map((item, idx) => {
                      const pct = limit > 0 ? Math.min(100, (item.tokens * 100) / limit) : 0;
                      const color = getItemColor(item.key, idx, palette, isDark);
                      return (
                        <div key={item.key} className="space-y-1">
                          <div className="flex items-center justify-between text-xs">
                            <div className="flex items-center gap-1.5 text-secondary">
                              <span
                                className="h-2 w-2 rounded-full"
                                style={{ backgroundColor: color }}
                              />
                              <span>{item.label}</span>
                            </div>
                            <span className="mono text-xs font-medium text-primary">
                              {formatItemValue(item.tokens, limit, valueMode)}
                            </span>
                          </div>
                          <div className="h-1.5 w-full overflow-hidden rounded-full bg-hover">
                            <div
                              className="h-full rounded-full"
                              style={{ width: `${Math.max(pct, 1.5)}%`, backgroundColor: color }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {viewMode === "list" && (
                <div className="mt-3 max-h-56 divide-y divide-subtle overflow-y-auto rounded-lg border border-subtle bg-surface-2/60">
                  {sortedItems.map((item, idx) => {
                    const color = getItemColor(item.key, idx, palette, isDark);
                    return (
                      <div
                        key={item.key}
                        className="flex items-center justify-between gap-2 px-3 py-2 transition-colors duration-150 hover:bg-hover"
                      >
                        <div className="flex min-w-0 items-center gap-2">
                          <span
                            className="h-2 w-2 shrink-0 rounded-xs"
                            style={{ backgroundColor: color }}
                          />
                          <span className="truncate text-xs text-primary">{item.label}</span>
                          {typeof item.count === "number" && item.count > 0 && (
                            <span className="mono shrink-0 text-xs text-muted">
                              {item.count} 项
                            </span>
                          )}
                        </div>
                        <span className="mono shrink-0 text-xs font-medium text-primary">
                          {formatItemValue(item.tokens, limit, valueMode)}
                        </span>
                      </div>
                    );
                  })}
                </div>
              )}

              {/* 底部遥测汇总栏 */}
              <div className="mt-4 grid grid-cols-3 divide-x divide-subtle border-t border-subtle pt-3">
                <div className="pr-2">
                  <div className="text-xs text-muted">缓存命中率</div>
                  <div className="mono mt-0.5 text-xs font-semibold text-primary">
                    {cacheHitRate != null ? `${(cacheHitRate * 100).toFixed(1)}%` : "—"}
                  </div>
                </div>
                <div className="px-3">
                  <div className="text-xs text-muted">本轮调用</div>
                  <div className="mono mt-0.5 text-xs font-semibold text-primary">
                    {totalModelCalls} 次
                  </div>
                </div>
                <div className="pl-3 text-right">
                  <div className="text-xs text-muted">输入构成</div>
                  <div className="mono mt-0.5 text-xs font-semibold text-accent">
                    {formatCompactTokens(used)}
                  </div>
                </div>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}
