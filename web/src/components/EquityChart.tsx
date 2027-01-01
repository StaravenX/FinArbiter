import { useEffect, useMemo, useRef, useState } from "react";
import * as echarts from "echarts";
import type { DailyEquityPoint } from "@/api/types";
import { SlidingTabs } from "@/components/VisualEffects";
import { getChartPalette, useTheme } from "@/lib/theme";

type ChartMode = "nav" | "return" | "equity";

interface EquityChartProps {
  points: DailyEquityPoint[];
  height?: number;
  initialEquity?: number | string | null;
  showControls?: boolean;
  benchmarkReturns?: Array<number | null>;
  benchmarkLabel?: string;
  defaultMode?: ChartMode;
}

const CHART_FONT =
  '"JetBrains Mono", "Inter", "Noto Sans SC", "PingFang SC", "Microsoft YaHei", sans-serif';

const MODE_OPTIONS = [
  { value: "nav" as const, label: "单位净值" },
  { value: "return" as const, label: "累计收益" },
  { value: "equity" as const, label: "总权益" },
];

function toNum(v: string | number | null | undefined): number | null {
  if (v === null || v === undefined || v === "") return null;
  const n = typeof v === "number" ? v : Number(v);
  return Number.isFinite(n) ? n : null;
}

function fmtMoneyCompact(val: number): string {
  const abs = Math.abs(val);
  if (abs >= 1e8) return `¥${(val / 1e8).toFixed(2)}亿`;
  if (abs >= 1e4) return `¥${(val / 1e4).toFixed(1)}万`;
  return `¥${val.toLocaleString("zh-CN", { maximumFractionDigits: 0 })}`;
}

function fmtMoneyFull(val: number | null): string {
  if (val === null) return "—";
  return `¥${val.toLocaleString("zh-CN", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

function fmtSignedPct(val: number | null): string {
  if (val === null) return "—";
  const sign = val > 0 ? "+" : "";
  return `${sign}${val.toFixed(2)}%`;
}

export function EquityChart({
  points,
  height = 320,
  initialEquity,
  showControls = true,
  benchmarkReturns,
  benchmarkLabel = "比较基准",
  defaultMode = "return",
}: EquityChartProps) {
  const { theme, isDark } = useTheme();
  const palette = useMemo(() => getChartPalette(theme), [theme]);

  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);
  const [mode, setMode] = useState<ChartMode>(defaultMode);
  const [showDrawdown, setShowDrawdown] = useState(true);

  const derived = useMemo(() => {
    const dates: string[] = [];
    const navs: Array<number | null> = [];
    const cumRets: Array<number | null> = [];
    const equities: Array<number | null> = [];
    const underwater: Array<number | null> = [];

    let runningPeakNav = 0;
    let firstValidEquity: number | null = null;
    let maxNav = -Infinity;
    let minNav = Infinity;
    let worstUnderwater = 0;
    let latestPoint: DailyEquityPoint | null = null;

    for (const pt of points) {
      dates.push(pt.trade_date);
      const nav = toNum(pt.nav);
      const cum = toNum(pt.cumulative_return);
      const eq = toNum(pt.total_equity);

      navs.push(nav);
      cumRets.push(cum !== null ? cum * 100 : nav !== null ? (nav - 1) * 100 : null);
      equities.push(eq);

      if (eq !== null && firstValidEquity === null) {
        firstValidEquity = eq;
      }

      if (nav !== null) {
        if (nav > maxNav) maxNav = nav;
        if (nav < minNav) minNav = nav;
        if (nav > runningPeakNav) runningPeakNav = nav;
        const dd = runningPeakNav > 0 ? ((nav - runningPeakNav) / runningPeakNav) * 100 : 0;
        underwater.push(Number(dd.toFixed(4)));
        if (dd < worstUnderwater) worstUnderwater = dd;
        latestPoint = pt;
      } else {
        const fallbackDd = toNum(pt.max_drawdown);
        underwater.push(fallbackDd !== null ? -Math.abs(fallbackDd) * 100 : null);
      }
    }

    const baseEquity = toNum(initialEquity) ?? firstValidEquity;
    const latestNav = toNum(latestPoint?.nav);
    const latestCum = toNum(latestPoint?.cumulative_return);

    return {
      dates,
      navs,
      cumRets,
      equities,
      underwater,
      baseEquity,
      maxNav: Number.isFinite(maxNav) ? maxNav : null,
      minNav: Number.isFinite(minNav) ? minNav : null,
      worstUnderwater,
      latestNav,
      latestCumPct: latestCum !== null ? latestCum * 100 : null,
      hasDrawdownData: underwater.some((v) => v !== null && v < 0),
    };
  }, [points, initialEquity]);

  const hasPoints = points.length > 0;
  const effectiveShowDrawdown = showDrawdown && points.length >= 2 && derived.hasDrawdownData;
  const showZoomSlider = points.length > 24;

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !hasPoints) return;

    const chart = echarts.init(el, undefined, { renderer: "canvas" });
    chartRef.current = chart;

    let rafId = 0;
    const handleResize = () => {
      cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(() => {
        chart.resize();
      });
    };

    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(handleResize) : null;
    ro?.observe(el);
    window.addEventListener("resize", handleResize);

    return () => {
      cancelAnimationFrame(rafId);
      ro?.disconnect();
      window.removeEventListener("resize", handleResize);
      chart.dispose();
      chartRef.current = null;
    };
  }, [hasPoints]);

  useEffect(() => {
    const chart = chartRef.current;
    if (!chart || points.length === 0) return;

    const semanticHex = (val: number | null) => {
      if (val === null || val === 0) return palette.tooltipText;
      return val > 0 ? palette.bull : palette.bear;
    };

    const pointMap = new Map(points.map((p, idx) => [p.trade_date, { pt: p, idx }]));
    const primaryData =
      mode === "nav" ? derived.navs : mode === "return" ? derived.cumRets : derived.equities;
    const primaryName =
      mode === "nav" ? "单位净值" : mode === "return" ? "累计收益率" : "账户总权益";
    const baselineValue =
      mode === "nav" ? 1 : mode === "return" ? 0 : derived.baseEquity;
    const baselineLabel =
      mode === "nav"
        ? "基准 1.000"
        : mode === "return"
          ? "盈亏平衡 0%"
          : baselineValue !== null
            ? `期初 ${fmtMoneyCompact(baselineValue)}`
            : "";

    const bottomReserve = showZoomSlider ? 42 : 24;
    const mainBottom = effectiveShowDrawdown ? (showZoomSlider ? "34%" : "29%") : bottomReserve;
    const ddTop = effectiveShowDrawdown ? (showZoomSlider ? "70%" : "75%") : "100%";

    const areaTop = isDark ? "rgba(59, 130, 246, 0.16)" : "rgba(37, 99, 235, 0.10)";
    const areaBottom = isDark ? "rgba(59, 130, 246, 0.0)" : "rgba(37, 99, 235, 0.0)";
    const pointerColor = palette.axisLine;
    const baselineStroke = palette.axisLine;
    const ddAreaTop = isDark ? "rgba(76, 195, 138, 0.03)" : "rgba(22, 163, 74, 0.03)";
    const ddAreaBottom = isDark ? "rgba(76, 195, 138, 0.16)" : "rgba(22, 163, 74, 0.12)";
    const tooltipShadow = isDark
      ? "0 12px 32px rgba(0, 0, 0, 0.45)"
      : "0 8px 24px rgba(0, 0, 0, 0.08)";

    const grids: echarts.GridComponentOption[] = [
      {
        left: 64,
        right: 16,
        top: 16,
        bottom: mainBottom,
      },
    ];

    const xAxes: echarts.XAXisComponentOption[] = [
      {
        type: "category",
        gridIndex: 0,
        boundaryGap: false,
        data: derived.dates,
        axisLine: { lineStyle: { color: palette.axisLine } },
        axisTick: { show: false },
        axisLabel: {
          show: !effectiveShowDrawdown,
          color: palette.textMuted,
          fontSize: 12,
          fontFamily: CHART_FONT,
          margin: 10,
        },
        axisPointer: {
          lineStyle: {
            color: pointerColor,
            width: 1,
            type: "dashed",
          },
        },
      },
    ];

    const yAxes: echarts.YAXisComponentOption[] = [
      {
        type: "value",
        gridIndex: 0,
        scale: true,
        splitNumber: 4,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: {
          color: palette.textMuted,
          fontSize: 12,
          fontFamily: CHART_FONT,
          formatter: (val: number) => {
            if (mode === "nav") return val.toFixed(3);
            if (mode === "return") return `${val > 0 ? "+" : ""}${val.toFixed(1)}%`;
            return fmtMoneyCompact(val);
          },
        },
        splitLine: {
          lineStyle: {
            color: palette.gridLine,
            type: "dashed",
          },
        },
      },
    ];

    const series: echarts.SeriesOption[] = [
      {
        name: primaryName,
        type: "line",
        xAxisIndex: 0,
        yAxisIndex: 0,
        smooth: 0.18,
        connectNulls: true,
        showSymbol: points.length <= 2,
        symbol: "circle",
        symbolSize: 6,
        data: primaryData,
        itemStyle: {
          color: palette.accent,
          borderColor: palette.background,
          borderWidth: 2,
        },
        lineStyle: {
          color: palette.accent,
          width: 2,
        },
        areaStyle: {
          color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
            { offset: 0, color: areaTop },
            { offset: 1, color: areaBottom },
          ]),
        },
        emphasis: {
          focus: "none",
          scale: false,
        },
        markLine:
          baselineValue !== null
            ? {
                silent: true,
                symbol: ["none", "none"],
                animation: false,
                lineStyle: {
                  color: baselineStroke,
                  width: 1,
                  type: [4, 4],
                },
                label: {
                  show: true,
                  position: "insideEndTop",
                  formatter: baselineLabel,
                  color: palette.textSecondary,
                  fontSize: 11,
                  fontFamily: CHART_FONT,
                  backgroundColor: palette.surface,
                  borderColor: palette.axisLine,
                  borderWidth: 1,
                  padding: [2, 6],
                  borderRadius: 4,
                },
                data: [{ yAxis: baselineValue }],
              }
            : undefined,
      },
    ];

    if (
      (mode === "return" || mode === "nav") &&
      benchmarkReturns &&
      benchmarkReturns.length === derived.dates.length &&
      benchmarkReturns.some((v) => v !== null)
    ) {
      const benchData =
        mode === "nav"
          ? benchmarkReturns.map((v) => (v !== null ? Number((1 + v / 100).toFixed(4)) : null))
          : benchmarkReturns;
      series.push({
        name: benchmarkLabel,
        type: "line",
        xAxisIndex: 0,
        yAxisIndex: 0,
        smooth: false,
        connectNulls: true,
        showSymbol: false,
        data: benchData,
        itemStyle: { color: palette.textMuted },
        lineStyle: {
          color: palette.textMuted,
          width: 1.5,
          type: "dashed",
        },
      });
    }

    if (effectiveShowDrawdown) {
      grids.push({
        left: 64,
        right: 16,
        top: ddTop,
        bottom: bottomReserve,
      });

      xAxes.push({
        type: "category",
        gridIndex: 1,
        boundaryGap: false,
        data: derived.dates,
        axisLine: { lineStyle: { color: palette.axisLine } },
        axisTick: { show: false },
        axisLabel: {
          color: palette.textMuted,
          fontSize: 12,
          fontFamily: CHART_FONT,
          margin: 8,
        },
        axisPointer: {
          lineStyle: {
            color: pointerColor,
            width: 1,
            type: "dashed",
          },
        },
      });

      yAxes.push({
        type: "value",
        gridIndex: 1,
        max: 0,
        splitNumber: 2,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: {
          color: palette.textMuted,
          fontSize: 11,
          fontFamily: CHART_FONT,
          formatter: (val: number) => (val === 0 ? "0%" : `${val.toFixed(1)}%`),
        },
        splitLine: {
          lineStyle: {
            color: palette.gridLine,
            type: "dashed",
          },
        },
      });

      series.push({
        name: "动态回撤",
        type: "line",
        xAxisIndex: 1,
        yAxisIndex: 1,
        smooth: 0.12,
        connectNulls: true,
        showSymbol: false,
        data: derived.underwater,
        itemStyle: { color: palette.bear },
        lineStyle: { color: palette.bear, width: 1.25 },
        areaStyle: {
          origin: "start",
          color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
            { offset: 0, color: ddAreaTop },
            { offset: 1, color: ddAreaBottom },
          ]),
        },
      });
    }

    const xAxisIndices = effectiveShowDrawdown ? [0, 1] : [0];
    const dataZoom: echarts.DataZoomComponentOption[] = showZoomSlider
      ? [
          {
            type: "slider",
            xAxisIndex: xAxisIndices,
            bottom: 4,
            height: 18,
            borderColor: palette.axisLine,
            backgroundColor: palette.surface,
            fillerColor: palette.accentSoft,
            handleSize: "90%",
            handleStyle: {
              color: palette.accent,
              borderColor: palette.background,
              borderWidth: 1.5,
            },
            moveHandleSize: 0,
            dataBackground: {
              lineStyle: { color: palette.axisLine, width: 1 },
              areaStyle: { color: palette.gridLine },
            },
            selectedDataBackground: {
              lineStyle: { color: palette.accent, width: 1 },
              areaStyle: { color: palette.accentSoft },
            },
            textStyle: {
              color: palette.textMuted,
              fontSize: 11,
              fontFamily: CHART_FONT,
            },
          },
        ]
      : [];

    const option: echarts.EChartsOption = {
      backgroundColor: "transparent",
      animationDuration: 320,
      animationEasing: "cubicOut",
      axisPointer: {
        link: effectiveShowDrawdown ? [{ xAxisIndex: "all" }] : undefined,
      },
      tooltip: {
        trigger: "axis",
        confine: true,
        backgroundColor: palette.tooltipBg,
        borderColor: palette.tooltipBorder,
        borderWidth: 1,
        padding: [10, 12],
        textStyle: {
          color: palette.tooltipText,
          fontSize: 12,
        },
        extraCssText: `border-radius: 8px; box-shadow: ${tooltipShadow}; min-width: 216px;`,
        formatter: (params: unknown) => {
          const list = Array.isArray(params) ? params : [];
          const first = list[0] as { axisValue?: string } | undefined;
          const dateStr = first?.axisValue ?? "";
          const entry = pointMap.get(dateStr);
          if (!entry) return dateStr;

          const { pt, idx } = entry;
          const nav = toNum(pt.nav);
          const cumPct = toNum(pt.cumulative_return);
          const cumPctVal = cumPct !== null ? cumPct * 100 : null;
          const dailyPct = toNum(pt.daily_return);
          const dailyPctVal = dailyPct !== null ? dailyPct * 100 : null;
          const ddVal = derived.underwater[idx];
          const maxDd = toNum(pt.max_drawdown);
          const eq = toNum(pt.total_equity);
          const mv = toNum(pt.total_market_value);
          const cash = toNum(pt.cash);
          const unreal = toNum(pt.unrealized_pnl);
          const benchVal = benchmarkReturns?.[idx] ?? null;
          const excessVsBench =
            cumPctVal !== null && benchVal !== null
              ? Number((cumPctVal - benchVal).toFixed(2))
              : null;

          const row = (
            label: string,
            value: string,
            color = palette.tooltipText,
            bold = false,
          ) =>
            `<div style="display:flex;align-items:center;justify-content:space-between;gap:16px;padding:2px 0;">
              <span style="color:${palette.textMuted};font-size:12px;">${label}</span>
              <span style="font-family:${CHART_FONT};font-variant-numeric:tabular-nums;font-size:12px;color:${color};font-weight:${bold ? 600 : 500};">${value}</span>
            </div>`;

          const gapTag = pt.has_valuation_gap
            ? `<span style="font-size:11px;color:${palette.amber};background:${palette.goldSoft};border:1px solid ${palette.amber};border-radius:4px;padding:0 6px;">估值缺口</span>`
            : "";

          return [
            `<div style="min-width:210px;">`,
            `<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;padding-bottom:6px;margin-bottom:6px;border-bottom:1px solid ${palette.gridLine};">`,
            `<span style="font-family:${CHART_FONT};font-size:12px;font-weight:600;color:${palette.tooltipText};">${dateStr}</span>`,
            gapTag,
            `</div>`,
            row("单位净值", nav !== null ? nav.toFixed(4) : "—", palette.accent, true),
            row("累计收益", fmtSignedPct(cumPctVal), semanticHex(cumPctVal), true),
            benchVal !== null
              ? row("比较基准", fmtSignedPct(benchVal), semanticHex(benchVal))
              : "",
            excessVsBench !== null
              ? row("超额收益", fmtSignedPct(excessVsBench), semanticHex(excessVsBench))
              : "",
            dailyPctVal !== null
              ? row("当日涨跌", fmtSignedPct(dailyPctVal), semanticHex(dailyPctVal))
              : "",
            row(
              "动态回撤",
              ddVal !== null
                ? `${ddVal.toFixed(2)}%`
                : maxDd !== null
                  ? `-${(Math.abs(maxDd) * 100).toFixed(2)}%`
                  : "—",
              ddVal !== null && ddVal < 0 ? palette.bear : palette.textSecondary,
            ),
            `<div style="height:1px;background:${palette.gridLine};margin:6px 0;"></div>`,
            row("总权益", fmtMoneyFull(eq), palette.tooltipText, true),
            mv !== null ? row("持仓市值", fmtMoneyFull(mv), palette.textSecondary) : "",
            row("可用现金", fmtMoneyFull(cash), palette.textSecondary),
            unreal !== null
              ? row(
                  "浮动盈亏",
                  `${unreal > 0 ? "+" : ""}${fmtMoneyFull(unreal)}`,
                  semanticHex(unreal),
                )
              : "",
            `</div>`,
          ].join("");
        },
      },
      grid: grids,
      xAxis: xAxes,
      yAxis: yAxes,
      dataZoom,
      series,
    };

    chart.setOption(option, { notMerge: true });
    chart.resize();
  }, [points, derived, mode, benchmarkReturns, benchmarkLabel, effectiveShowDrawdown, showZoomSlider, palette, isDark]);

  if (points.length === 0) {
    return (
      <div
        style={{ height: `${height}px` }}
        className="flex w-full items-center justify-center rounded-lg border border-dashed border-strong bg-surface-2/50 text-xs text-muted"
      >
        暂无净值序列数据
      </div>
    );
  }

  return (
    <div className="w-full space-y-3">
      {showControls && (
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-xs">
            <span className="inline-flex items-center gap-1.5 text-muted">
              <span className="h-2 w-2 rounded-full bg-accent" />
              <span>最新净值</span>
              <span className="mono font-medium text-primary">
                {derived.latestNav !== null ? derived.latestNav.toFixed(4) : "—"}
              </span>
            </span>
            <span className="inline-flex items-center gap-1.5 text-muted">
              <span>区间高 / 低</span>
              <span className="mono text-secondary">
                {derived.maxNav !== null ? derived.maxNav.toFixed(3) : "—"} /{" "}
                {derived.minNav !== null ? derived.minNav.toFixed(3) : "—"}
              </span>
            </span>
            {derived.hasDrawdownData && (
              <span className="inline-flex items-center gap-1.5 text-muted">
                <span className="h-2 w-2 rounded-full bg-bear" />
                <span>最大水下回撤</span>
                <span className="mono font-medium text-bear">
                  {derived.worstUnderwater.toFixed(2)}%
                </span>
              </span>
            )}
          </div>

          <div className="flex items-center gap-2">
            {derived.hasDrawdownData && points.length >= 2 && (
              <button
                type="button"
                role="switch"
                aria-checked={showDrawdown}
                onClick={() => setShowDrawdown((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1 text-xs font-medium transition-colors duration-150 ${
                  showDrawdown
                    ? "border-bear/30 bg-bear-soft text-bear"
                    : "border-strong bg-surface-2 text-muted hover:text-primary"
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    showDrawdown ? "bg-bear" : "bg-muted"
                  }`}
                />
                <span>回撤子图</span>
              </button>
            )}
            <SlidingTabs
              options={MODE_OPTIONS}
              value={mode}
              onChange={setMode}
              size="sm"
              ariaLabel="切换净值图表指标"
            />
          </div>
        </div>
      )}

      <div ref={containerRef} style={{ height: `${height}px` }} className="w-full" />
    </div>
  );
}
