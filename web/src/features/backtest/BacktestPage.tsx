import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import * as echarts from "echarts";
import {
  AlertTriangle,
  BarChart3,
  Calendar,
  Check,
  ChevronDown,
  ChevronRight,
  Loader2,
  Pause,
  Play,
  Plus,
  RotateCcw,
  Square,
  Terminal,
  Trash2,
} from "lucide-react";
import {
  cancelPitBacktestRun,
  createPitBacktestRun,
  deletePitBacktestRun,
  getPitBacktestRun,
  getPitBenchmarkSeries,
  listPitBacktestRuns,
  resumePitBacktestRun,
} from "@/api/endpoints";
import type {
  PitArmSummary,
  PitBacktestRunDetail,
  PitBenchmarkKey,
  PitEquityPoint,
  PitRunStatus,
  PitTradeRecord,
} from "@/api/types";
import { EmptyState, ErrorBanner, Modal, Select, Spinner, ToggleSwitch } from "@/components/UiPrimitives";
import { NumberTicker, SlidingTabs } from "@/components/VisualEffects";
import { BENCHMARK_OPTIONS, formatDateTime, formatMoney, formatNumber } from "@/lib/format";
import { getChartPalette, useTheme } from "@/lib/theme";

const CHART_FONT =
  '"JetBrains Mono", "Inter", "Noto Sans SC", "PingFang SC", "Microsoft YaHei", sans-serif';

const BENCHMARK_KEY_SET = new Set<string>(BENCHMARK_OPTIONS.map((b) => b.value));

function isBenchmarkArm(arm: string): arm is PitBenchmarkKey {
  return BENCHMARK_KEY_SET.has(arm);
}

const ARM_META: Record<string, { label: string; short: string; colorLight: string; colorDark: string; dashed?: boolean }> = {
  full_memory_on: {
    label: "FinArbiter 完全体（含记忆反思）",
    short: "完全体·含记忆",
    colorLight: "#2563EB",
    colorDark: "#3B82F6",
  },
  full_memory_off: {
    label: "FinArbiter 完全体（无记忆）",
    short: "完全体·无记忆",
    colorLight: "#525252",
    colorDark: "#A1A1A6",
  },
  baseline_b_analysts_only: {
    label: "对照组 B（仅四维分析师）",
    short: "仅分析师",
    colorLight: "#A16207",
    colorDark: "#D4A154",
  },
  baseline_a_single_llm: {
    label: "对照组 A（单模型直判）",
    short: "单模型",
    colorLight: "#0E7490",
    colorDark: "#5EEAD4",
  },
  quant_only: {
    label: "纯选股基线（等权）",
    short: "纯选股",
    colorLight: "#737373",
    colorDark: "#71717A",
  },
  csi300: {
    label: "沪深 300 基准",
    short: "沪深300",
    colorLight: "#737373",
    colorDark: "#8E8E93",
    dashed: true,
  },
  sse: {
    label: "上证指数基准",
    short: "上证指数",
    colorLight: "#737373",
    colorDark: "#8E8E93",
    dashed: true,
  },
  szse: {
    label: "深证成指基准",
    short: "深证成指",
    colorLight: "#737373",
    colorDark: "#8E8E93",
    dashed: true,
  },
  chinext: {
    label: "创业板指基准",
    short: "创业板指",
    colorLight: "#737373",
    colorDark: "#8E8E93",
    dashed: true,
  },
  csi500: {
    label: "中证 500 基准",
    short: "中证500",
    colorLight: "#737373",
    colorDark: "#8E8E93",
    dashed: true,
  },
  star50: {
    label: "科创 50 基准",
    short: "科创50",
    colorLight: "#737373",
    colorDark: "#8E8E93",
    dashed: true,
  },
};

const SELECTABLE_ARMS = [
  { id: "full_memory_on", label: "FinArbiter 完全体（含反思记忆）", hint: "推荐 · 完整深度研判 + 经验记忆" },
  { id: "full_memory_off", label: "FinArbiter 完全体（关闭记忆）", hint: "用于对比开启/关闭经验记忆的效果差异" },
  { id: "quant_only", label: "纯选股基线（等权）", hint: "复用同套选股打分等权买入前 N 只 + 固定止损止盈（跳过单股研判）" },
  { id: "baseline_a_single_llm", label: "对照组 A（单模型直判）", hint: "单次 AI 直接判断基线" },
  { id: "baseline_b_analysts_only", label: "对照组 B（仅四维分析师）", hint: "无辩论仲裁环节基线" },
] as const;

const STATUS_BADGE: Record<PitRunStatus, { label: string; cls: string }> = {
  RUNNING: { label: "运行中", cls: "border-accent/35 bg-accent-soft text-accent" },
  SUCCEEDED: { label: "已完成", cls: "border-bear/35 bg-bear-soft text-bear" },
  CANCELLED: { label: "已停止", cls: "border-amber/35 bg-amber-soft text-amber" },
  FAILED: { label: "失败", cls: "border-bull/35 bg-bull-soft text-bull" },
};

const ARM_DISPLAY_ORDER: readonly string[] = [
  "full_memory_on",
  "full_memory_off",
  "baseline_b_analysts_only",
  "baseline_a_single_llm",
  "quant_only",
  "csi300",
  "sse",
  "szse",
  "chinext",
  "csi500",
  "star50",
];

function getArmOrderIndex(arm: string): number {
  const idx = ARM_DISPLAY_ORDER.indexOf(arm);
  return idx === -1 ? ARM_DISPLAY_ORDER.length : idx;
}

function getArmLabel(arm: string, compact = false): string {
  const m = ARM_META[arm];
  if (!m) return arm;
  return compact ? m.short : m.label;
}

function signedColor(val: number | null | undefined): string {
  if (val == null || !Number.isFinite(val) || val === 0) return "text-primary";
  return val > 0 ? "text-bull" : "text-bear";
}

function formatSignedPct(val: number | null | undefined): string {
  if (val == null || !Number.isFinite(val)) return "—";
  return `${val > 0 ? "+" : ""}${val.toFixed(2)}%`;
}

function estimateWeeks(startStr: string, endStr: string, rebalanceEvery: number): number {
  const s = new Date(startStr);
  const e = new Date(endStr);
  if (Number.isNaN(s.getTime()) || Number.isNaN(e.getTime()) || e <= s) return 0;
  const calDays = Math.round((e.getTime() - s.getTime()) / 86_400_000);
  const tradingDays = Math.max(1, Math.round(calDays * 0.68));
  return Math.max(1, Math.ceil(tradingDays / Math.max(1, rebalanceEvery)));
}

const REPLAY_SPEED_DAYS_PER_SEC: Record<0.5 | 1 | 2 | 4, number> = {
  0.5: 1.2,
  1: 2.2,
  2: 4.5,
  4: 9.0,
};

function PitMultiArmChart({
  curves,
  arms,
  primaryArm,
  viewMode,
  visibleDays,
  isAnimating,
  speedDaysPerSec,
  seekToken,
  onCursorDayChange,
  onPlaybackEnd,
}: {
  curves: PitEquityPoint[];
  arms: string[];
  primaryArm: string | null;
  viewMode: "nav" | "return";
  visibleDays: number;
  isAnimating: boolean;
  speedDaysPerSec: number;
  seekToken: number;
  onCursorDayChange: (day: number) => void;
  onPlaybackEnd: () => void;
}) {
  const { theme } = useTheme();
  const palette = useMemo(() => getChartPalette(theme), [theme]);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);

  const cursorRef = useRef<number>(Math.max(0, visibleDays - 1));
  const lastReportedDayRef = useRef<number>(visibleDays);
  const lastSeekTokenRef = useRef<number>(seekToken);
  const speedRef = useRef<number>(speedDaysPerSec);
  const curvesRef = useRef<PitEquityPoint[]>(curves);
  const activeArmsRef = useRef<string[]>([]);
  const onDayChangeRef = useRef(onCursorDayChange);
  const onPlaybackEndRef = useRef(onPlaybackEnd);

  speedRef.current = speedDaysPerSec;
  curvesRef.current = curves;
  onDayChangeRef.current = onCursorDayChange;
  onPlaybackEndRef.current = onPlaybackEnd;

  const activeArms = useMemo(
    () => arms.filter((a) => curves.some((p) => p.values[a] !== undefined)),
    [arms, curves],
  );
  activeArmsRef.current = activeArms;

  // 预先按全周期数值计算各臂序列与固定 Y 轴范围，避免回放时坐标轴抖动
  const prepared = useMemo(() => {
    const baseline = viewMode === "return" ? 0 : 1;
    let minVal = baseline;
    let maxVal = baseline;
    const seriesValues: Record<string, Array<number | null>> = {};

    for (const arm of activeArms) {
      const arr: Array<number | null> = new Array(curves.length);
      for (let i = 0; i < curves.length; i += 1) {
        const nav = curves[i].values[arm];
        if (nav === undefined || !Number.isFinite(nav)) {
          arr[i] = null;
          continue;
        }
        const v = viewMode === "return" ? (nav - 1) * 100 : nav;
        arr[i] = v;
        if (v < minVal) minVal = v;
        if (v > maxVal) maxVal = v;
      }
      seriesValues[arm] = arr;
    }

    const rawSpan = Math.max(maxVal - minVal, viewMode === "return" ? 4 : 0.04);
    const steps =
      viewMode === "return"
        ? [1, 2, 5, 10, 20, 25, 50, 100]
        : [0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1];
    const targetStep = rawSpan / 4;
    const step = steps.find((s) => s >= targetStep) ?? steps[steps.length - 1];
    const yMin = Number((Math.floor((minVal - step * 0.2) / step) * step).toFixed(4));
    const yMax = Number((Math.ceil((maxVal + step * 0.2) / step) * step).toFixed(4));
    return {
      seriesValues,
      baseline,
      yMin,
      yMax,
      yInterval: step,
    };
  }, [curves, activeArms, viewMode]);

  const computeFrameData = useCallback(
    (cursor: number, showPlayhead: boolean) => {
      const total = curves.length;
      const lines: Record<string, Array<[number, number]>> = {};
      const playhead: Array<[number, number]> = [];
      if (total === 0) {
        return { lines, playhead, clamped: 0, showPlayhead: false };
      }

      const clamped = Math.max(0, Math.min(cursor, total - 1));
      const baseIdx = Math.floor(clamped);
      const nextIdx = Math.min(total - 1, baseIdx + 1);
      const frac = clamped - baseIdx;

      for (const arm of activeArms) {
        const vals = prepared.seriesValues[arm] ?? [];
        const pts: Array<[number, number]> = [];
        for (let i = 0; i <= baseIdx; i += 1) {
          const v = vals[i];
          if (v !== null) pts.push([i, v]);
        }
        if (frac > 1e-4 && nextIdx > baseIdx) {
          const v0 = vals[baseIdx];
          const v1 = vals[nextIdx];
          if (v0 !== null && v1 !== null) {
            pts.push([clamped, v0 + (v1 - v0) * frac]);
          }
        }
        lines[arm] = pts;
      }

      if (showPlayhead && primaryArm) {
        const vals = prepared.seriesValues[primaryArm] ?? [];
        const v0 = vals[baseIdx];
        const v1 = vals[nextIdx];
        if (v0 !== null) {
          const yHead =
            frac > 1e-4 && nextIdx > baseIdx && v1 !== null ? v0 + (v1 - v0) * frac : v0;
          playhead.push([clamped, yHead]);
        }
      }

      return { lines, playhead, clamped, showPlayhead };
    },
    [curves.length, activeArms, prepared.seriesValues, primaryArm],
  );

  const buildPrimaryMarkLine = useCallback(
    (clamped: number, showPlayhead: boolean) => ({
      silent: true,
      symbol: ["none", "none"] as [string, string],
      animation: false,
      label: { show: false },
      data: [
        {
          yAxis: prepared.baseline,
          lineStyle: { color: palette.gridLine, width: 1, type: "dotted" as const },
        },
        ...(showPlayhead
          ? [
              {
                xAxis: clamped,
                lineStyle: {
                  color: theme === "dark" ? "rgba(59,130,246,0.45)" : "rgba(37,99,235,0.35)",
                  width: 1,
                  type: "dashed" as const,
                },
              },
            ]
          : []),
      ],
    }),
    [prepared.baseline, palette.gridLine, theme],
  );

  const buildDynamicSeries = useCallback(
    (cursor: number, showPlayhead: boolean): echarts.SeriesOption[] => {
      const frame = computeFrameData(cursor, showPlayhead);
      const patches: echarts.SeriesOption[] = activeArms.map((arm) => ({
        id: `arm-${arm}`,
        type: "line",
        data: frame.lines[arm] ?? [],
        markLine: arm === primaryArm ? buildPrimaryMarkLine(frame.clamped, frame.showPlayhead) : undefined,
      }));
      patches.push({
        id: "playhead-dot",
        type: "scatter",
        data: frame.playhead,
      });
      return patches;
    },
    [activeArms, primaryArm, computeFrameData, buildPrimaryMarkLine],
  );

  // 初始化 ECharts 实例与容器尺寸监听
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const instance = echarts.init(el);
    chartRef.current = instance;
    const observer = new ResizeObserver(() => instance.resize());
    observer.observe(el);
    return () => {
      observer.disconnect();
      instance.dispose();
      chartRef.current = null;
    };
  }, []);

  // 仅当任务曲线结构、实验臂、视图模式或主题变化时重建固定坐标系
  useEffect(() => {
    const chart = chartRef.current;
    if (!chart || curves.length === 0) return;

    if (lastSeekTokenRef.current !== seekToken) {
      lastSeekTokenRef.current = seekToken;
      cursorRef.current = Math.max(0, Math.min(visibleDays - 1, curves.length - 1));
      lastReportedDayRef.current = Math.floor(cursorRef.current) + 1;
    }

    const maxIdx = Math.max(1, curves.length - 1);
    const primaryColor = palette.accent;

    const cur = Math.max(0, Math.min(cursorRef.current, curves.length - 1));
    const showPlayhead = isAnimating || cur < curves.length - 1 - 1e-4;
    const frame = computeFrameData(cur, showPlayhead);

    const series: echarts.SeriesOption[] = activeArms.map((arm) => {
      const meta = ARM_META[arm];
      const isPrimary = arm === primaryArm;
      const isBench = isBenchmarkArm(arm);
      const color = isPrimary
        ? palette.accent
        : meta
          ? theme === "dark"
            ? meta.colorDark
            : meta.colorLight
          : palette.textMuted;

      return {
        id: `arm-${arm}`,
        name: getArmLabel(arm, true),
        type: "line",
        data: frame.lines[arm] ?? [],
        showSymbol: false,
        smooth: false,
        animation: false,
        lineStyle: {
          width: isPrimary ? 2.6 : isBench ? 1.8 : 1.6,
          type: meta?.dashed ? "dashed" : "solid",
          color,
        },
        itemStyle: { color },
        areaStyle: isPrimary
          ? {
              color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
                { offset: 0, color: theme === "dark" ? "rgba(59,130,246,0.22)" : "rgba(37,99,235,0.16)" },
                { offset: 1, color: theme === "dark" ? "rgba(59,130,246,0.01)" : "rgba(37,99,235,0.01)" },
              ]),
            }
          : undefined,
        markLine: isPrimary ? buildPrimaryMarkLine(frame.clamped, frame.showPlayhead) : undefined,
        z: isPrimary ? 10 : isBench ? 5 : 4,
      };
    });

    series.push({
      id: "playhead-dot",
      name: "__playhead__",
      type: "scatter",
      coordinateSystem: "cartesian2d",
      silent: true,
      tooltip: { show: false },
      symbolSize: 8,
      itemStyle: {
        color: primaryColor,
        borderColor: palette.background,
        borderWidth: 2,
      },
      data: frame.playhead,
      z: 20,
    });

    chart.setOption(
      {
        backgroundColor: "transparent",
        animation: false,
        textStyle: { fontFamily: CHART_FONT },
        tooltip: {
          trigger: "axis",
          backgroundColor: palette.tooltipBg,
          borderColor: palette.tooltipBorder,
          borderWidth: 1,
          padding: [10, 12],
          textStyle: { color: palette.tooltipText, fontSize: 12, fontFamily: CHART_FONT },
          axisPointer: {
            type: "line",
            lineStyle: { color: palette.accent, width: 1, type: "dashed" },
          },
          formatter: (params: unknown) => {
            const list = Array.isArray(params) ? params : [];
            if (list.length === 0) return "";
            const rawX = Number((list[0] as { axisValue?: number }).axisValue ?? 0);
            const allCurves = curvesRef.current;
            const maxAllowed = Math.min(allCurves.length - 1, Math.floor(cursorRef.current + 0.001));
            const idx = Math.max(0, Math.min(maxAllowed, Math.round(rawX)));
            const point = allCurves[idx];
            if (!point) return "";

            const rows = activeArmsRef.current.map((arm) => {
              const meta = ARM_META[arm];
              const color = meta
                ? theme === "dark"
                  ? meta.colorDark
                  : meta.colorLight
                : palette.accent;
              const nav = point.values[arm];
              const valStr =
                nav == null
                  ? "—"
                  : viewMode === "return"
                    ? `${(nav - 1) * 100 > 0 ? "+" : ""}${((nav - 1) * 100).toFixed(2)}%`
                    : nav.toFixed(4);
              return `<div style="display:flex;align-items:center;justify-content:space-between;gap:16px;padding:2px 0;">
                <span style="display:inline-flex;align-items:center;gap:6px;color:${palette.textSecondary};font-size:11.5px;">
                  <span style="width:8px;height:8px;border-radius:999px;background:${color};display:inline-block;"></span>
                  ${getArmLabel(arm, true)}
                </span>
                <span style="font-variant-numeric:tabular-nums;font-weight:600;color:${palette.tooltipText};font-size:12px;">${valStr}</span>
              </div>`;
            });
            return `<div style="min-width:190px;">
              <div style="font-weight:600;font-size:12px;margin-bottom:6px;padding-bottom:5px;border-bottom:1px solid ${palette.gridLine};">${point.trade_date}</div>
              ${rows.join("")}
            </div>`;
          },
        },
        legend: {
          top: 0,
          left: 0,
          data: activeArms.map((a) => getArmLabel(a, true)),
          icon: "roundRect",
          itemWidth: 12,
          itemHeight: 3,
          itemGap: 14,
          textStyle: { color: palette.textSecondary, fontSize: 11.5, fontFamily: CHART_FONT },
        },
        grid: { left: 54, right: 18, top: 38, bottom: 28 },
        xAxis: {
          type: "value",
          min: 0,
          max: maxIdx,
          splitLine: { show: false },
          axisLine: { lineStyle: { color: palette.gridLine } },
          axisTick: { show: false },
          axisLabel: {
            color: palette.textMuted,
            fontSize: 11,
            fontFamily: CHART_FONT,
            formatter: (v: number) => {
              const idx = Math.round(v);
              if (Math.abs(v - idx) > 0.25) return "";
              const d = curvesRef.current[idx]?.trade_date;
              return d ? d.slice(5) : "";
            },
          },
        },
        yAxis: {
          type: "value",
          min: prepared.yMin,
          max: prepared.yMax,
          interval: prepared.yInterval,
          splitLine: { lineStyle: { color: palette.gridLine, type: "dashed" } },
          axisLabel: {
            color: palette.textMuted,
            fontSize: 11,
            fontFamily: CHART_FONT,
            formatter: (v: number) =>
              viewMode === "return" ? `${v > 0 ? "+" : ""}${v.toFixed(0)}%` : v.toFixed(2),
          },
        },
        series,
      },
      true,
    );
    // 仅在坐标系元信息变化时重建；连续帧推演走下方 rAF 轻量增量更新
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [curves, activeArms, primaryArm, viewMode, prepared, theme, palette]);

  // 外部手动 seek（拖动滑块、切换任务、重新开始）时立刻对齐画布
  useEffect(() => {
    const chart = chartRef.current;
    if (!chart || curves.length === 0) return;
    lastSeekTokenRef.current = seekToken;
    const targetCursor = Math.max(0, Math.min(visibleDays - 1, curves.length - 1));
    cursorRef.current = targetCursor;
    lastReportedDayRef.current = Math.floor(targetCursor) + 1;
    const showPlayhead = isAnimating || targetCursor < curves.length - 1 - 1e-4;
    chart.setOption({ series: buildDynamicSeries(targetCursor, showPlayhead) }, false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seekToken]);

  // 60fps 连续帧推演：曲线按真实时间插值延伸，仅在跨过完整交易日时通知外层更新 KPI 与表格
  useEffect(() => {
    const chart = chartRef.current;
    if (!chart || !isAnimating || curves.length < 2) return;

    const maxCursor = curves.length - 1;
    let rafId = 0;
    let prevTs = performance.now();

    const tick = (now: number) => {
      const dt = Math.min(0.08, Math.max(0, (now - prevTs) / 1000));
      prevTs = now;

      const nextCursor = Math.min(maxCursor, cursorRef.current + dt * speedRef.current);
      cursorRef.current = nextCursor;

      const reachedEnd = nextCursor >= maxCursor - 1e-4;
      const finalCursor = reachedEnd ? maxCursor : nextCursor;
      chart.setOption(
        { series: buildDynamicSeries(finalCursor, !reachedEnd) },
        false,
      );

      const dayNum = Math.floor(finalCursor) + 1;
      if (dayNum !== lastReportedDayRef.current) {
        lastReportedDayRef.current = dayNum;
        onDayChangeRef.current(dayNum);
      }

      if (reachedEnd) {
        onPlaybackEndRef.current();
        return;
      }
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [isAnimating, curves.length, buildDynamicSeries]);

  return <div ref={containerRef} className="h-[340px] w-full" />;
}

function computeSliceMetrics(
  curves: PitEquityPoint[],
  arm: string,
  initialCash: number,
  benchmarkKey: string,
): {
  totalReturnPct: number | null;
  benchReturnPct: number | null;
  excessReturnPct: number | null;
  maxDrawdownPct: number | null;
  benchMaxDrawdownPct: number | null;
  finalEquity: number | null;
} {
  if (curves.length === 0) {
    return {
      totalReturnPct: null,
      benchReturnPct: null,
      excessReturnPct: null,
      maxDrawdownPct: null,
      benchMaxDrawdownPct: null,
      finalEquity: null,
    };
  }
  const calcSeries = (key: string) => {
    let peak = -Infinity;
    let maxDd = 0;
    let lastNav: number | null = null;
    for (const pt of curves) {
      const v = pt.values[key];
      if (v === undefined || !Number.isFinite(v)) continue;
      lastNav = v;
      if (v > peak) peak = v;
      if (peak > 0) {
        const dd = ((v - peak) / peak) * 100;
        if (dd < maxDd) maxDd = dd;
      }
    }
    return {
      retPct: lastNav != null ? (lastNav - 1) * 100 : null,
      maxDdPct: lastNav != null ? maxDd : null,
      lastNav,
    };
  };
  const s = calcSeries(arm);
  const b = calcSeries(benchmarkKey);
  return {
    totalReturnPct: s.retPct,
    benchReturnPct: b.retPct,
    excessReturnPct: s.retPct != null && b.retPct != null ? s.retPct - b.retPct : null,
    maxDrawdownPct: s.maxDdPct,
    benchMaxDrawdownPct: b.maxDdPct,
    finalEquity: s.lastNav != null ? s.lastNav * initialCash : null,
  };
}

export function BacktestPage() {
  const queryClient = useQueryClient();

  const [selectedRunId, setSelectedRunId] = useState<string>("");
  const [selectedArm, setSelectedArm] = useState<string>("");
  const [displayBenchmark, setDisplayBenchmark] = useState<PitBenchmarkKey>("csi300");
  const [chartView, setChartView] = useState<"nav" | "return">("return");
  const [detailTab, setDetailTab] = useState<"weeks" | "trades">("weeks");
  const [createOpen, setCreateOpen] = useState(false);
  const [deleteTargetId, setDeleteTargetId] = useState<string | null>(null);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [logsOpen, setLogsOpen] = useState(true);
  const [visibleDays, setVisibleDays] = useState<number>(0);
  const [seekToken, setSeekToken] = useState<number>(0);
  const [isReplaying, setIsReplaying] = useState(false);
  const [replaySpeed, setReplaySpeed] = useState<0.5 | 1 | 2 | 4>(1);
  const lastRunRef = useRef<string>("");
  const lastTotalDaysRef = useRef<number>(0);

  // 新建 PIT 回测表单
  const [startDate, setStartDate] = useState("2026-07-01");
  const [endDate, setEndDate] = useState("2026-09-30");
  const [initialCash, setInitialCash] = useState("1000000");
  const [runName, setRunName] = useState("");
  const [selectedArms, setSelectedArms] = useState<string[]>(["full_memory_on"]);
  const [rebalanceEvery, setRebalanceEvery] = useState("5");
  const [maxHoldings, setMaxHoldings] = useState("5");
  const [topCandidates, setTopCandidates] = useState("5");
  const [screenerMode, setScreenerMode] = useState<"dynamic" | "static">("dynamic");
  const [portfolioManager, setPortfolioManager] = useState(true);
  const [maxSinglePos, setMaxSinglePos] = useState("30");
  const [formError, setFormError] = useState<string | null>(null);

  const runsQuery = useQuery({
    queryKey: ["backtests", "pit", "list"],
    queryFn: listPitBacktestRuns,
    refetchInterval: (q) =>
      q.state.data?.some((r) => r.status === "RUNNING") ? 2000 : false,
  });

  const runs = runsQuery.data ?? [];
  const activeRunId =
    selectedRunId && runs.some((r) => r.run_id === selectedRunId)
      ? selectedRunId
      : (runs[0]?.run_id ?? "");
  const activeSummary = runs.find((r) => r.run_id === activeRunId) ?? null;

  const detailQuery = useQuery({
    queryKey: ["backtests", "pit", "detail", activeRunId],
    queryFn: () => getPitBacktestRun(activeRunId),
    enabled: Boolean(activeRunId),
    refetchInterval: (q) => (q.state.data?.status === "RUNNING" ? 2000 : false),
  });

  const detail: PitBacktestRunDetail | undefined = detailQuery.data;
  const totalCurveDays = detail?.equity_curves.length ?? 0;

  const runBenchmark: PitBenchmarkKey = useMemo(() => {
    if (!detail) return "csi300";
    if (detail.benchmark && isBenchmarkArm(detail.benchmark)) return detail.benchmark;
    const found = detail.arms.find((a) => isBenchmarkArm(a));
    return found ?? "csi300";
  }, [detail]);

  const needDynamicBenchmark = Boolean(
    detail &&
      detail.start_date &&
      detail.end_date &&
      displayBenchmark !== runBenchmark,
  );

  const dynamicBenchmarkQuery = useQuery({
    queryKey: [
      "backtests",
      "pit",
      "benchmark",
      displayBenchmark,
      detail?.start_date,
      detail?.end_date,
    ],
    queryFn: () =>
      getPitBenchmarkSeries({
        benchmark: displayBenchmark,
        start_date: detail!.start_date!,
        end_date: detail!.end_date!,
      }),
    enabled: needDynamicBenchmark,
    staleTime: 10 * 60 * 1000,
  });

  // 切换回测任务时重置播放进度、默认主观察臂与默认基准指数；同任务轮询时保留用户当前选择
  useEffect(() => {
    if (!detail) return;
    const len = detail.equity_curves.length;
    const armKeys = Object.keys(detail.summaries).sort(
      (a, b) => getArmOrderIndex(a) - getArmOrderIndex(b),
    );
    const defaultArm =
      (detail.primary_arm && armKeys.includes(detail.primary_arm) ? detail.primary_arm : null) ||
      armKeys[0] ||
      "";

    if (lastRunRef.current !== detail.run_id) {
      lastRunRef.current = detail.run_id;
      lastTotalDaysRef.current = len;
      setIsReplaying(false);
      setVisibleDays(len);
      setSeekToken((t) => t + 1);
      setLogsOpen(detail.status !== "SUCCEEDED");
      setSelectedArm(defaultArm);
      setDisplayBenchmark(runBenchmark);
      return;
    }

    if (defaultArm && (!selectedArm || !armKeys.includes(selectedArm))) {
      setSelectedArm(defaultArm);
    }

    if (len > lastTotalDaysRef.current && detail.status !== "RUNNING" && !isReplaying) {
      const prevLen = lastTotalDaysRef.current;
      setVisibleDays((prev) => {
        if (prev >= prevLen) {
          setSeekToken((t) => t + 1);
          return len;
        }
        return prev;
      });
    }
    lastTotalDaysRef.current = len;
  }, [detail, isReplaying, selectedArm, runBenchmark]);

  const handleCursorDayChange = useCallback((day: number) => {
    setVisibleDays(day);
  }, []);

  const handlePlaybackEnd = useCallback(() => {
    setIsReplaying(false);
  }, []);

  const createMut = useMutation({
    mutationFn: createPitBacktestRun,
    onSuccess: (created) => {
      setCreateOpen(false);
      setRunName("");
      setFormError(null);
      setSelectedRunId(created.run_id);
      void queryClient.invalidateQueries({ queryKey: ["backtests", "pit"] });
    },
    onError: (err: Error) => {
      setFormError(err.message);
    },
  });

  const cancelMut = useMutation({
    mutationFn: cancelPitBacktestRun,
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["backtests", "pit"] });
    },
  });

  const resumeMut = useMutation({
    mutationFn: resumePitBacktestRun,
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["backtests", "pit"] });
    },
  });

  const deleteMut = useMutation({
    mutationFn: deletePitBacktestRun,
    onSuccess: () => {
      if (deleteTargetId === selectedRunId) setSelectedRunId("");
      setDeleteTargetId(null);
      void queryClient.invalidateQueries({ queryKey: ["backtests", "pit"] });
    },
  });

  const toggleArmOption = (armId: string) => {
    setSelectedArms((prev) =>
      prev.includes(armId)
        ? prev.length > 1
          ? prev.filter((x) => x !== armId)
          : prev
        : [...prev, armId],
    );
  };

  const applyPresetRange = (months: number) => {
    const end = new Date("2026-09-30");
    const start = new Date(end);
    start.setMonth(start.getMonth() - months);
    start.setDate(start.getDate() + 1);
    setStartDate(start.toISOString().slice(0, 10));
    setEndDate(end.toISOString().slice(0, 10));
  };

  const handleCreateSubmit = (e: FormEvent) => {
    e.preventDefault();
    setFormError(null);
    if (!startDate || !endDate || endDate <= startDate) {
      setFormError("结束日期必须晚于开始日期");
      return;
    }
    const cashNum = Number(initialCash);
    if (!Number.isFinite(cashNum) || cashNum <= 0) {
      setFormError("请输入有效的初始资金");
      return;
    }
    createMut.mutate({
      start_date: startDate,
      end_date: endDate,
      initial_cash: cashNum,
      benchmark: "csi300",
      arms: ["csi300", ...selectedArms],
      rebalance_every: Number(rebalanceEvery) || 5,
      max_holdings: Number(maxHoldings) || 5,
      top_candidates: Number(topCandidates) || 5,
      screener_mode: screenerMode,
      portfolio_manager: portfolioManager,
      max_single_position_pct: Number(maxSinglePos) || 30,
      name: runName.trim() || null,
    });
  };

  const estWeeks = estimateWeeks(startDate, endDate, Number(rebalanceEvery) || 5);
  const hasLlmArm = selectedArms.some((a) => a !== "quant_only");

  // 合成当前生效基准（默认使用回测原生基准；若用户在详情页切换其他宽基指数则实时替换并重算超额）
  const activeBenchmarkKey: PitBenchmarkKey =
    displayBenchmark !== runBenchmark &&
    dynamicBenchmarkQuery.data &&
    dynamicBenchmarkQuery.data.points.length > 0
      ? displayBenchmark
      : runBenchmark;

  const displayCurves: PitEquityPoint[] = useMemo(() => {
    if (!detail) return [];
    if (activeBenchmarkKey === runBenchmark || !dynamicBenchmarkQuery.data?.points.length) {
      return detail.equity_curves;
    }
    const navByDate = new Map(
      dynamicBenchmarkQuery.data.points.map((p) => [p.trade_date, p.nav]),
    );
    let baseNav: number | null = null;
    let lastRawNav = 1;
    return detail.equity_curves.map((pt) => {
      const raw = navByDate.get(pt.trade_date);
      if (raw != null && Number.isFinite(raw)) {
        lastRawNav = raw;
        if (baseNav === null && raw > 0) baseNav = raw;
      }
      const normNav = baseNav && baseNav > 0 ? lastRawNav / baseNav : 1;
      const nextVals: Record<string, number> = {};
      for (const [k, v] of Object.entries(pt.values)) {
        if (!isBenchmarkArm(k)) nextVals[k] = v;
      }
      nextVals[activeBenchmarkKey] = Number(normNav.toFixed(6));
      return { trade_date: pt.trade_date, values: nextVals };
    });
  }, [detail, activeBenchmarkKey, runBenchmark, dynamicBenchmarkQuery.data]);

  const displaySummaries: Record<string, PitArmSummary> = useMemo(() => {
    if (!detail) return {};
    if (activeBenchmarkKey === runBenchmark || !dynamicBenchmarkQuery.data?.points.length) {
      return detail.summaries;
    }
    const benchMetrics = computeSliceMetrics(
      displayCurves,
      activeBenchmarkKey,
      detail.initial_cash,
      activeBenchmarkKey,
    );
    const benchRet = benchMetrics.benchReturnPct;
    const benchDd = benchMetrics.benchMaxDrawdownPct;
    const next: Record<string, PitArmSummary> = {};
    for (const [k, s] of Object.entries(detail.summaries)) {
      if (isBenchmarkArm(k)) continue;
      next[k] = {
        ...s,
        excess_return_pct:
          s.total_return_pct != null && benchRet != null
            ? Number((s.total_return_pct - benchRet).toFixed(2))
            : s.excess_return_pct,
      };
    }
    next[activeBenchmarkKey] = {
      final_equity: benchRet != null ? detail.initial_cash * (1 + benchRet / 100) : detail.initial_cash,
      total_return_pct: benchRet != null ? Number(benchRet.toFixed(2)) : undefined,
      excess_return_pct: 0,
      max_drawdown_pct: benchDd != null ? Number(benchDd.toFixed(2)) : undefined,
      sharpe: null,
      filled_trades: 0,
      win_rate_pct: null,
      total_fees: 0,
    };
    return next;
  }, [detail, activeBenchmarkKey, runBenchmark, dynamicBenchmarkQuery.data, displayCurves]);

  const availableArms = useMemo(() => {
    if (!detail) return [];
    const unique: string[] = [];
    for (const a of detail.arms) {
      const mapped = isBenchmarkArm(a) ? activeBenchmarkKey : a;
      if (mapped in displaySummaries && !unique.includes(mapped)) unique.push(mapped);
    }
    for (const k of Object.keys(displaySummaries)) {
      if (!unique.includes(k)) unique.push(k);
    }
    return unique.sort((a, b) => getArmOrderIndex(a) - getArmOrderIndex(b));
  }, [detail, activeBenchmarkKey, displaySummaries]);

  const strategyArms = useMemo(
    () => availableArms.filter((a) => !isBenchmarkArm(a)),
    [availableArms],
  );

  const focusedArm =
    selectedArm && displaySummaries[selectedArm]
      ? selectedArm
      : detail?.primary_arm || strategyArms[0] || availableArms[0] || "";
  const focusedPerf: PitArmSummary | null = displaySummaries[focusedArm] ?? null;
  const benchPerf: PitArmSummary | null = displaySummaries[activeBenchmarkKey] ?? null;
  const focusedTrades: PitTradeRecord[] = detail?.trades[focusedArm] ?? [];

  const effectiveVisibleDays =
    totalCurveDays > 0 ? Math.max(1, Math.min(visibleDays || totalCurveDays, totalCurveDays)) : 0;
  const visibleCurves = useMemo(
    () => displayCurves.slice(0, effectiveVisibleDays),
    [displayCurves, effectiveVisibleDays],
  );
  const isSlicedView = totalCurveDays > 0 && effectiveVisibleDays < totalCurveDays;
  const sliceMetrics = useMemo(
    () =>
      isSlicedView && detail
        ? computeSliceMetrics(visibleCurves, focusedArm, detail.initial_cash, activeBenchmarkKey)
        : null,
    [isSlicedView, detail, visibleCurves, focusedArm, activeBenchmarkKey],
  );
  const currentCursorDate = visibleCurves[visibleCurves.length - 1]?.trade_date ?? null;
  const visibleWeeklyLogs = useMemo(() => {
    const all = detail?.weekly_logs ?? [];
    if (!isSlicedView || !currentCursorDate) return all;
    return all.filter((w) => {
      const d = String(w.signal_date ?? "");
      return !d || d <= currentCursorDate;
    });
  }, [detail, isSlicedView, currentCursorDate]);
  const visibleTrades = useMemo(() => {
    if (!isSlicedView || !currentCursorDate) return focusedTrades;
    return focusedTrades.filter((t) => {
      const d = String(t.date ?? t.trade_date ?? "");
      return !d || d <= currentCursorDate;
    });
  }, [focusedTrades, isSlicedView, currentCursorDate]);
  const plannedTradingDays = Number(detail?.meta?.trading_days_count ?? 0);
  const completedTradingDays = Number(detail?.meta?.completed_trading_days ?? totalCurveDays);
  const progressPct =
    plannedTradingDays > 0
      ? Math.min(100, Math.round((completedTradingDays / plannedTradingDays) * 100))
      : 0;

  const isLiveCatchingUp =
    !isReplaying && detail?.status === "RUNNING" && effectiveVisibleDays < totalCurveDays;
  const chartIsAnimating = isReplaying || isLiveCatchingUp;
  const chartSpeedDaysPerSec = isReplaying ? REPLAY_SPEED_DAYS_PER_SEC[replaySpeed] : 2.2;

  const handleToggleReplay = () => {
    if (totalCurveDays < 2) return;
    if (isReplaying) {
      setIsReplaying(false);
      return;
    }
    if (effectiveVisibleDays >= totalCurveDays) {
      setVisibleDays(1);
      setSeekToken((t) => t + 1);
    }
    setIsReplaying(true);
  };

  return (
    <div className="mx-auto max-w-[1440px] space-y-6 px-4 py-6 sm:px-8">
      {/* 顶栏 */}
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-subtle pb-4">
        <h1 className="editorial-title text-2xl">策略历史回测</h1>

        <button
          type="button"
          onClick={() => {
            setFormError(null);
            setCreateOpen(true);
          }}
          className="btn-primary inline-flex h-9 items-center gap-1.5 rounded-lg px-4 text-xs"
        >
          <Plus className="h-4 w-4" strokeWidth={1.5} />
          <span>新建时间段回测</span>
        </button>
      </header>

      {runsQuery.isError && (
        <ErrorBanner
          message={(runsQuery.error as Error).message}
          onRetry={() => void runsQuery.refetch()}
        />
      )}

      {runsQuery.isLoading ? (
        <Spinner label="加载回测记录…" />
      ) : runs.length === 0 ? (
        <EmptyState
          icon={<BarChart3 className="h-5 w-5" strokeWidth={1.5} />}
          title="尚无历史策略回测记录"
          description="选择一个历史时间段，系统将按周期自动量化选股、深度研判与模拟交易，并生成完整收益曲线。"
          action={
            <button
              type="button"
              onClick={() => setCreateOpen(true)}
              className="btn-primary inline-flex h-9 items-center gap-1.5 rounded-lg px-4 text-xs"
            >
              <Play className="h-4 w-4" strokeWidth={1.5} />
              <span>发起首次回测</span>
            </button>
          }
        />
      ) : (
        <div className="grid grid-cols-1 gap-6 xl:grid-cols-[288px_minmax(0,1fr)] xl:gap-0">
          {/* 左侧：无框平铺回测记录列表 */}
          <aside className="space-y-2 xl:border-r xl:border-subtle xl:pr-4">
            <div className="flex items-center justify-between px-1 pb-1 text-xs text-muted">
              <span className="font-semibold text-secondary">回测记录（{runs.length}）</span>
              <span>点击切换</span>
            </div>
            <div className="max-h-[calc(100vh-200px)] divide-y divide-subtle/70 overflow-y-auto pr-0.5">
              {runs.map((item) => {
                const active = item.run_id === activeRunId;
                const st = STATUS_BADGE[item.status];
                return (
                  <div
                    key={item.run_id}
                    onClick={() => setSelectedRunId(item.run_id)}
                    className={`group relative cursor-pointer px-3 py-3 transition-colors ${
                      active
                        ? "bg-accent-soft/55"
                        : "hover:bg-hover/50"
                    }`}
                  >
                    {active && (
                      <span
                        aria-hidden="true"
                        className="absolute inset-y-2 left-0 w-0.5 rounded-r bg-accent"
                      />
                    )}
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0 flex-1">
                        <div className="truncate text-sm font-semibold text-primary">
                          {item.name || `${item.start_date ?? "?"} ~ ${item.end_date ?? "?"}`}
                        </div>
                        <div className="mono mt-0.5 flex items-center gap-1.5 text-xs text-muted">
                          {item.name ? (
                            <>
                              <Calendar className="h-3.5 w-3.5 shrink-0" strokeWidth={1.5} />
                              <span className="truncate">
                                {item.start_date} → {item.end_date}
                              </span>
                            </>
                          ) : (
                            <span className="truncate">
                              {item.completed_weeks} 个周期 ·{" "}
                              {item.primary_arm ? getArmLabel(item.primary_arm, true) : "策略回测"}
                            </span>
                          )}
                        </div>
                      </div>
                      <span
                        className={`inline-flex shrink-0 items-center gap-1 rounded-md border px-1.5 py-0.5 text-xs font-semibold ${st.cls}`}
                      >
                        {item.status === "RUNNING" && <Loader2 className="h-2.5 w-2.5 animate-spin" strokeWidth={1.5} />}
                        <span>{st.label}</span>
                      </span>
                    </div>

                    <div className="mt-2 flex items-end justify-between gap-2">
                      {item.primary_return_pct != null ? (
                        <>
                          <div>
                            <div className="text-xs text-muted">
                              {item.status === "RUNNING"
                                ? `实时 · 已跑 ${item.completed_weeks} 个周期`
                                : item.primary_arm
                                  ? getArmLabel(item.primary_arm, true)
                                  : "策略收益"}
                            </div>
                            <div
                              className={`mono text-base font-semibold ${signedColor(item.primary_return_pct)}`}
                            >
                              {formatSignedPct(item.primary_return_pct)}
                            </div>
                          </div>
                          <div className="text-right">
                            <div className="text-xs text-muted">超额收益</div>
                            <div
                              className={`mono text-xs font-semibold ${signedColor(item.excess_return_pct)}`}
                            >
                              {formatSignedPct(item.excess_return_pct)}
                            </div>
                          </div>
                        </>
                      ) : (
                        <div className="mono text-xs text-muted">
                          {item.status === "RUNNING"
                            ? `已推进 ${item.completed_weeks} 个周期…`
                            : item.error_message || `已缓存 ${item.completed_weeks} 个周期`}
                        </div>
                      )}

                      {item.status !== "RUNNING" && (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            setDeleteTargetId(item.run_id);
                          }}
                          title="删除回测记录"
                          aria-label="删除回测记录"
                          className="rounded p-1 text-muted opacity-0 transition-opacity hover:bg-bull-soft hover:text-bull group-hover:opacity-100"
                        >
                          <Trash2 className="h-3.5 w-3.5" strokeWidth={1.5} />
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </aside>

          {/* 右侧：回测详情区 */}
          <div className="min-w-0 space-y-6 xl:pl-7">
            {detailQuery.isLoading && !detail ? (
              <Spinner label="加载回测详情…" />
            ) : detailQuery.isError ? (
              <ErrorBanner
                message={(detailQuery.error as Error).message}
                onRetry={() => void detailQuery.refetch()}
              />
            ) : detail ? (
              <>
                {/* 任务状态与操作头 */}
                <section className="border-b border-subtle pb-4">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <h2 className="heading-tight text-lg font-semibold text-primary">
                          {detail.name || `${detail.start_date} ~ ${detail.end_date}`}
                        </h2>
                        <span
                          className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-xs font-semibold ${STATUS_BADGE[detail.status].cls}`}
                        >
                          {detail.status === "RUNNING" && <Loader2 className="h-3 w-3 animate-spin" strokeWidth={1.5} />}
                          <span>{STATUS_BADGE[detail.status].label}</span>
                        </span>
                      </div>
                      <div className="mono mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted">
                        <span>区间 {detail.start_date} → {detail.end_date}</span>
                        <span>初始资金 {formatMoney(detail.initial_cash, 0)}</span>
                        {detail.rebalance_count != null && <span>共 {detail.rebalance_count} 个调仓周期</span>}
                        {detail.completed_at && <span>完成于 {formatDateTime(detail.completed_at)}</span>}
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      {detail.status === "RUNNING" && (
                        <button
                          type="button"
                          disabled={cancelMut.isPending}
                          onClick={() => cancelMut.mutate(detail.run_id)}
                          className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-bull/35 bg-bull-soft px-3.5 text-xs font-medium text-bull transition-opacity duration-150 hover:opacity-85 disabled:opacity-50"
                        >
                          <Square className="h-3 w-3 fill-current" strokeWidth={1.5} />
                          <span>{cancelMut.isPending ? "停止中…" : "停止回测"}</span>
                        </button>
                      )}
                      {(detail.status === "CANCELLED" || detail.status === "FAILED") &&
                        Object.keys(detail.config).length > 0 && (
                          <button
                            type="button"
                            disabled={resumeMut.isPending}
                            onClick={() => resumeMut.mutate(detail.run_id)}
                            className="btn-primary inline-flex h-8 items-center gap-1.5 rounded-lg px-3.5 text-xs disabled:opacity-50"
                          >
                            <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.5} />
                            <span>{resumeMut.isPending ? "启动中…" : "断点续跑"}</span>
                          </button>
                        )}
                      {strategyArms.length > 1 && (
                        <Select
                          size="sm"
                          value={focusedArm}
                          onChange={setSelectedArm}
                          ariaLabel="选择主观察实验臂"
                          className="min-w-[170px]"
                          options={strategyArms.map((a) => ({
                            value: a,
                            label: getArmLabel(a, true),
                          }))}
                        />
                      )}
                    </div>
                  </div>

                  {detail.status === "RUNNING" && plannedTradingDays > 0 && (
                    <div className="mt-3.5 space-y-1.5 pt-2">
                      <div className="mono flex items-center justify-between text-xs text-muted">
                        <span>
                          实时模拟进度：{completedTradingDays} / {plannedTradingDays} 个交易日
                          {currentCursorDate ? `（当前 ${currentCursorDate}）` : ""}
                        </span>
                        <span className="font-semibold text-accent">{progressPct}%</span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-surface-2">
                        <div
                          className="h-full origin-left rounded-full bg-accent transition-transform duration-200"
                          style={{ transform: `scaleX(${progressPct / 100})` }}
                        />
                      </div>
                    </div>
                  )}

                  {detail.error_message && detail.status !== "SUCCEEDED" && (
                    <div className="mt-3 flex items-center gap-2 border-l-2 border-amber pl-3 text-xs text-amber">
                      <AlertTriangle className="h-4 w-4 shrink-0" strokeWidth={1.5} />
                      <span>{detail.error_message}</span>
                    </div>
                  )}
                </section>

                {/* 只要已有每日净值数据，运行中与已完成均实时展示收益 KPI、按天动态对比曲线与明细 */}
                {detail.equity_curves.length > 0 && (
                  <>
                    {/* 通栏平铺核心指标带 */}
                    {focusedPerf && (() => {
                      const shownRet = sliceMetrics?.totalReturnPct ?? focusedPerf.total_return_pct;
                      const shownBenchRet = sliceMetrics?.benchReturnPct ?? benchPerf?.total_return_pct;
                      const shownExcess = sliceMetrics?.excessReturnPct ?? focusedPerf.excess_return_pct;
                      const shownDd = sliceMetrics?.maxDrawdownPct ?? focusedPerf.max_drawdown_pct;
                      const shownBenchDd = sliceMetrics?.benchMaxDrawdownPct ?? benchPerf?.max_drawdown_pct;
                      const shownEquity = sliceMetrics?.finalEquity ?? focusedPerf.final_equity;
                      return (
                        <section className="grid grid-cols-2 gap-x-6 gap-y-4 border-b border-subtle pb-5 lg:grid-cols-4">
                          <div>
                            <div className="text-xs text-muted">
                              {isSlicedView ? "截至当日收益" : "累计收益率"}
                            </div>
                            <div className={`mono mt-2 text-2xl font-semibold leading-none ${signedColor(shownRet)}`}>
                              <NumberTicker value={formatSignedPct(shownRet)} />
                            </div>
                            <div className="mono mt-2 flex items-center justify-between text-xs text-muted">
                              <span>
                                {getArmLabel(activeBenchmarkKey, true)} {formatSignedPct(shownBenchRet)}
                              </span>
                              <span className={`font-medium ${signedColor(shownExcess)}`}>
                                超额 {formatSignedPct(shownExcess)}
                              </span>
                            </div>
                          </div>

                          <div>
                            <div className="text-xs text-muted">最大回撤</div>
                            <div className="mono mt-2 text-2xl font-semibold leading-none text-bear">
                              <NumberTicker value={formatSignedPct(shownDd)} />
                            </div>
                            <div className="mono mt-2 flex items-center justify-between text-xs text-muted">
                              <span>基准回撤 {formatSignedPct(shownBenchDd)}</span>
                              {focusedPerf.decision_quality?.calmar != null && !isSlicedView && (
                                <span>卡玛 {focusedPerf.decision_quality.calmar.toFixed(2)}</span>
                              )}
                            </div>
                          </div>

                          <div>
                            <div className="text-xs text-muted">夏普比率 / 胜率</div>
                            <div className="mono mt-2 text-2xl font-semibold leading-none text-primary">
                              <NumberTicker
                                value={focusedPerf.sharpe != null ? focusedPerf.sharpe.toFixed(2) : "—"}
                              />
                            </div>
                            <div className="mono mt-2 flex items-center justify-between text-xs text-muted">
                              <span>
                                平仓胜率{" "}
                                {focusedPerf.win_rate_pct != null
                                  ? `${focusedPerf.win_rate_pct.toFixed(1)}%`
                                  : "—"}
                              </span>
                              {focusedPerf.decision_quality?.bull_hit_rate_5d_pct != null && (
                                <span>
                                  5日命中 {focusedPerf.decision_quality.bull_hit_rate_5d_pct.toFixed(1)}%
                                </span>
                              )}
                            </div>
                          </div>

                          <div>
                            <div className="text-xs text-muted">
                              {isSlicedView ? "当日总资产" : "期末总资产"}
                            </div>
                            <div className="mono mt-2 text-2xl font-semibold leading-none text-primary">
                              <NumberTicker value={formatMoney(shownEquity, 0)} />
                            </div>
                            <div className="mono mt-2 flex items-center justify-between text-xs text-muted">
                              <span>成交 {focusedPerf.filled_trades ?? 0} 笔</span>
                              <span>费用 {formatMoney(focusedPerf.total_fees ?? 0, 0)}</span>
                            </div>
                          </div>
                        </section>
                      );
                    })()}

                    {/* 多臂归一化净值 / 收益率曲线（仅图表画布保留极轻底色） */}
                    <section className="space-y-3">
                      <div className="flex flex-wrap items-center justify-between gap-3">
                        <div>
                          <h3 className="heading-tight text-sm font-semibold text-primary">
                            多臂净值走势对比
                          </h3>
                          <p className="mt-0.5 text-xs text-muted">
                            {`主观察臂：${getArmLabel(focusedArm)}${currentCursorDate ? ` · 当前展示至 ${currentCursorDate}（第 ${effectiveVisibleDays}/${totalCurveDays} 天）` : ""}`}
                          </p>
                        </div>
                        <div className="flex flex-wrap items-center gap-2">
                          <div className="inline-flex items-center gap-1.5">
                            <span className="text-xs text-muted">对比基准</span>
                            <Select
                              size="sm"
                              ariaLabel="切换对比基准指数"
                              value={displayBenchmark}
                              onChange={(v) => setDisplayBenchmark(v as PitBenchmarkKey)}
                              options={BENCHMARK_OPTIONS.map((b) => ({
                                value: b.value,
                                label: b.label,
                              }))}
                            />
                            {dynamicBenchmarkQuery.isFetching && (
                              <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" strokeWidth={1.5} />
                            )}
                          </div>

                          {totalCurveDays >= 2 && (
                            <div className="inline-flex items-center gap-1 rounded-lg border border-subtle bg-surface-2/70 p-0.5">
                              <button
                                type="button"
                                onClick={handleToggleReplay}
                                className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium transition-colors ${
                                  isReplaying
                                    ? "bg-accent text-white"
                                    : "text-secondary hover:bg-hover hover:text-primary"
                                }`}
                              >
                                {isReplaying ? (
                                  <>
                                    <Pause className="h-3 w-3" strokeWidth={1.5} />
                                    <span>暂停</span>
                                  </>
                                ) : (
                                  <>
                                    <Play className="h-3 w-3" strokeWidth={1.5} />
                                    <span>按天回放</span>
                                  </>
                                )}
                              </button>
                              {([0.5, 1, 2, 4] as const).map((spd) => (
                                <button
                                  key={spd}
                                  type="button"
                                  onClick={() => setReplaySpeed(spd)}
                                  className={`mono rounded-md px-2 py-1 text-xs font-medium transition-colors ${
                                    replaySpeed === spd
                                      ? "bg-surface text-accent shadow-card"
                                      : "text-muted hover:text-primary"
                                  }`}
                                >
                                  {spd}x
                                </button>
                              ))}
                            </div>
                          )}

                          <SlidingTabs
                            size="sm"
                            ariaLabel="切换净值或收益率视图"
                            value={chartView}
                            onChange={setChartView}
                            options={[
                              { value: "return" as const, label: "累计收益 (%)" },
                              { value: "nav" as const, label: "单位净值" },
                            ]}
                          />
                        </div>
                      </div>

                      <div className="rounded-xl bg-surface-2/35 p-3">
                        <PitMultiArmChart
                          curves={displayCurves}
                          arms={availableArms}
                          primaryArm={focusedArm}
                          viewMode={chartView}
                          visibleDays={effectiveVisibleDays}
                          isAnimating={chartIsAnimating}
                          speedDaysPerSec={chartSpeedDaysPerSec}
                          seekToken={seekToken}
                          onCursorDayChange={handleCursorDayChange}
                          onPlaybackEnd={handlePlaybackEnd}
                        />

                        {totalCurveDays >= 2 && (
                          <div className="mt-3 flex items-center gap-3 border-t border-subtle pt-2.5 text-xs text-muted">
                            <span className="mono shrink-0 font-medium text-primary">
                              {currentCursorDate ?? "—"}
                            </span>
                            <input
                              type="range"
                              min={1}
                              max={totalCurveDays}
                              value={effectiveVisibleDays}
                              onChange={(e) => {
                                setIsReplaying(false);
                                setVisibleDays(Number(e.target.value));
                                setSeekToken((t) => t + 1);
                              }}
                              aria-label="按交易日拖动回放进度"
                              className="h-1.5 flex-1 cursor-pointer accent-accent"
                            />
                            <span className="mono shrink-0">
                              {effectiveVisibleDays} / {totalCurveDays} 日
                            </span>
                          </div>
                        )}
                      </div>
                    </section>

                    {/* 多臂绩效对比表（无外框平铺） */}
                    {availableArms.length > 1 && (
                      <section className="space-y-3 border-t border-subtle pt-5">
                        <h3 className="heading-tight text-sm font-semibold text-primary">
                          各实验臂绩效横向对比
                        </h3>
                        <div className="overflow-x-auto">
                          <table className="data-table text-xs">
                            <thead>
                              <tr>
                                <th>实验臂</th>
                                <th className="text-right">累计收益</th>
                                <th className="text-right">超额收益</th>
                                <th className="text-right">最大回撤</th>
                                <th className="text-right">夏普比率</th>
                                <th className="text-right">卡玛比率</th>
                                <th className="text-right">平仓胜率</th>
                                <th className="text-right">成交笔数</th>
                                <th className="text-right">期末资产</th>
                              </tr>
                            </thead>
                            <tbody>
                              {availableArms.map((arm) => {
                                const s = displaySummaries[arm];
                                if (!s) return null;
                                const isBenchRow = isBenchmarkArm(arm);
                                const armSlice = isSlicedView
                                  ? computeSliceMetrics(
                                      visibleCurves,
                                      arm,
                                      detail.initial_cash,
                                      activeBenchmarkKey,
                                    )
                                  : null;
                                const retVal = armSlice?.totalReturnPct ?? s.total_return_pct;
                                const excessVal = isBenchRow
                                  ? 0
                                  : (armSlice?.excessReturnPct ?? s.excess_return_pct);
                                const ddVal = armSlice?.maxDrawdownPct ?? s.max_drawdown_pct;
                                const eqVal = armSlice?.finalEquity ?? s.final_equity;
                                const isFocused = arm === focusedArm;
                                return (
                                  <tr
                                    key={arm}
                                    onClick={() => !isBenchRow && setSelectedArm(arm)}
                                    className={`${
                                      !isBenchRow ? "cursor-pointer" : ""
                                    } ${isFocused ? "bg-accent-soft/55" : ""}`}
                                  >
                                    <td className="font-medium text-primary">
                                      <div className="flex items-center gap-2">
                                        {isFocused && (
                                          <span className="h-2 w-2 rounded-full bg-accent" />
                                        )}
                                        <span>{getArmLabel(arm)}</span>
                                      </div>
                                    </td>
                                    <td className={`mono text-right font-semibold ${signedColor(retVal)}`}>
                                      {formatSignedPct(retVal)}
                                    </td>
                                    <td className={`mono text-right font-medium ${signedColor(excessVal)}`}>
                                      {isBenchRow ? "—" : formatSignedPct(excessVal)}
                                    </td>
                                    <td className="mono text-right text-bear">
                                      {formatSignedPct(ddVal)}
                                    </td>
                                    <td className="mono text-right text-secondary">
                                      {s.sharpe != null ? s.sharpe.toFixed(2) : "—"}
                                    </td>
                                    <td className="mono text-right text-secondary">
                                      {s.decision_quality?.calmar != null
                                        ? s.decision_quality.calmar.toFixed(2)
                                        : "—"}
                                    </td>
                                    <td className="mono text-right text-secondary">
                                      {s.win_rate_pct != null ? `${s.win_rate_pct.toFixed(1)}%` : "—"}
                                    </td>
                                    <td className="mono text-right text-secondary">
                                      {s.filled_trades ?? 0}
                                    </td>
                                    <td className="mono text-right font-medium text-primary">
                                      {formatMoney(eqVal, 0)}
                                    </td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      </section>
                    )}

                    {/* 调仓周期与成交明细 */}
                    <section className="space-y-3 border-t border-subtle pt-5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <h3 className="heading-tight text-sm font-semibold text-primary">
                          {detailTab === "weeks"
                            ? `调仓周期记录（${visibleWeeklyLogs.length} 个周期）`
                            : `逐笔成交明细 · ${getArmLabel(focusedArm, true)}（${visibleTrades.length} 笔）`}
                        </h3>
                        <SlidingTabs
                          size="sm"
                          ariaLabel="切换调仓周期与成交明细"
                          value={detailTab}
                          onChange={setDetailTab}
                          options={[
                            { value: "weeks" as const, label: "调仓周期" },
                            { value: "trades" as const, label: "成交明细" },
                          ]}
                        />
                      </div>
                      {detailTab === "weeks" ? (
                        <div className="overflow-x-auto">
                          <table className="data-table text-xs">
                            <thead>
                              <tr>
                                <th>信号日</th>
                                <th>市场环境</th>
                                <th>候选标的</th>
                                <th>{getArmLabel(focusedArm, true)} 决策动作</th>
                              </tr>
                            </thead>
                            <tbody>
                              {visibleWeeklyLogs.map((w, idx) => {
                                const sigDate = String(w.signal_date ?? `W${idx + 1}`);
                                const regime = String(w.regime_label ?? w.market_regime ?? "—");
                                const cands = Array.isArray(w.dynamic_candidates)
                                  ? w.dynamic_candidates
                                  : Array.isArray(w.candidates)
                                    ? w.candidates
                                    : [];
                                const armActionsMap = (w.arm_actions ?? {}) as Record<
                                  string,
                                  Array<{ code?: string; rating?: string; status?: string }>
                                >;
                                const actions = armActionsMap[focusedArm] ?? [];
                                return (
                                  <tr key={`${sigDate}-${idx}`}>
                                    <td className="mono whitespace-nowrap font-medium text-primary">
                                      {sigDate}
                                    </td>
                                    <td className="whitespace-nowrap text-secondary">{regime}</td>
                                    <td className="mono text-secondary">
                                      {cands.length > 0 ? cands.map(String).join("、") : "—"}
                                    </td>
                                    <td>
                                      {actions.length > 0 ? (
                                        <div className="flex flex-wrap gap-1.5">
                                          {actions.map((act, aIdx) => (
                                            <span
                                              key={aIdx}
                                              className={`mono inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-xs ${
                                                act.rating === "BUY" || act.rating === "STRONG_BUY"
                                                  ? "border-bull/30 bg-bull-soft text-bull"
                                                  : act.rating === "REDUCE"
                                                    ? "border-bear/30 bg-bear-soft text-bear"
                                                    : "border-subtle bg-surface-2 text-secondary"
                                              }`}
                                            >
                                              <span>{act.code}</span>
                                              <span>{act.rating}</span>
                                            </span>
                                          ))}
                                        </div>
                                      ) : (
                                        <span className="text-muted">无操作 / 观望</span>
                                      )}
                                    </td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      ) : visibleTrades.length === 0 ? (
                        <div className="py-10 text-center text-xs text-muted">
                          该实验臂在当前回测区间内无成交记录
                        </div>
                      ) : (
                        <div className="overflow-x-auto">
                          <table className="data-table text-xs">
                            <thead>
                              <tr>
                                <th>成交日</th>
                                <th>方向</th>
                                <th>代码</th>
                                <th className="text-right">成交价</th>
                                <th className="text-right">股数</th>
                                <th className="text-right">成交额</th>
                                <th className="text-right">费用</th>
                                <th>触发原因</th>
                              </tr>
                            </thead>
                            <tbody>
                              {visibleTrades.map((t, idx) => {
                                const isBuy = String(t.side).toUpperCase() === "BUY";
                                const qty = t.shares ?? t.quantity ?? 0;
                                const px = t.price ?? 0;
                                const amt = t.amount ?? px * qty;
                                return (
                                  <tr key={idx}>
                                    <td className="mono text-secondary">
                                      {t.date ?? t.trade_date ?? "—"}
                                    </td>
                                    <td>
                                      <span
                                        className={`inline-flex rounded border px-1.5 py-0.5 text-xs font-semibold ${
                                          isBuy
                                            ? "border-bull/30 bg-bull-soft text-bull"
                                            : "border-bear/30 bg-bear-soft text-bear"
                                        }`}
                                      >
                                        {isBuy ? "买入" : "卖出"}
                                      </span>
                                    </td>
                                    <td className="mono font-semibold text-primary">
                                      {t.stock_code ?? "—"}
                                    </td>
                                    <td className="mono text-right text-secondary">
                                      {px ? formatNumber(px) : "—"}
                                    </td>
                                    <td className="mono text-right text-primary">
                                      {qty ? qty.toLocaleString("zh-CN") : "—"}
                                    </td>
                                    <td className="mono text-right font-medium text-primary">
                                      {amt ? formatMoney(amt, 0) : "—"}
                                    </td>
                                    <td className="mono text-right text-muted">
                                      {t.fees != null ? formatMoney(t.fees) : "—"}
                                    </td>
                                    <td className="text-secondary">{t.reason ?? "—"}</td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </section>
                  </>
                )}

                {/* 执行日志：无外框平铺折叠区 */}
                {(detail.equity_curves.length === 0 ||
                  detail.status !== "SUCCEEDED" ||
                  detail.log_tail.length > 0) && (
                  <section className="space-y-3 border-t border-subtle pt-5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h3 className="heading-tight text-sm font-semibold text-primary">
                          回测执行日志
                        </h3>
                        <p className="mt-0.5 text-xs text-muted">
                          {detail.status === "RUNNING"
                            ? detail.equity_curves.length === 0
                              ? "正在初始化行情与首个周期选股（每 2 秒自动刷新）"
                              : `后台实时推进中，已完成 ${completedTradingDays} 个交易日 / ${detail.completed_weeks} 个周期调仓`
                            : `已缓存 ${detail.completed_weeks} 个周期断点数据`}
                        </p>
                      </div>
                      {detail.equity_curves.length > 0 ? (
                        <button
                          type="button"
                          onClick={() => setLogsOpen((v) => !v)}
                          className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium text-secondary hover:bg-hover hover:text-primary"
                        >
                          <Terminal className="h-3 w-3" strokeWidth={1.5} />
                          <span>{logsOpen ? "收起日志" : "展开日志"}</span>
                          {logsOpen ? (
                            <ChevronDown className="h-3 w-3" strokeWidth={1.5} />
                          ) : (
                            <ChevronRight className="h-3 w-3" strokeWidth={1.5} />
                          )}
                        </button>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-xs text-muted">
                          <Terminal className="h-3.5 w-3.5" strokeWidth={1.5} />
                          <span>实时输出</span>
                        </span>
                      )}
                    </div>
                    {(detail.equity_curves.length === 0 || logsOpen) && (
                      <pre className="selectable max-h-[360px] overflow-auto border-l-2 border-subtle bg-surface-2/40 py-2.5 pl-3.5 pr-2 font-mono text-xs leading-relaxed text-secondary">
                        {detail.log_tail.length > 0
                          ? detail.log_tail.join("\n")
                          : "正在启动回测引擎并加载历史行情数据，首个交易日完成后将实时绘制对比曲线…"}
                      </pre>
                    )}
                  </section>
                )}
              </>
            ) : activeSummary ? (
              <Spinner label="正在加载…" />
            ) : null}
          </div>
        </div>
      )}

      {/* 新建时间段回测弹窗 */}
      <Modal
        open={createOpen}
        title="新建历史策略回测"
        subtitle="选择时间段与实验臂，直接运行周期策略回测"
        onClose={() => setCreateOpen(false)}
        maxWidth="max-w-xl"
      >
        <form onSubmit={handleCreateSubmit} className="space-y-4 text-xs">
          {formError && <ErrorBanner message={formError} />}

          {/* 快捷区间按钮 */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-medium text-secondary">回测时间段</span>
            <div className="flex items-center gap-1.5">
              {[
                { label: "1 个月", months: 1 },
                { label: "3 个月", months: 3 },
                { label: "6 个月", months: 6 },
              ].map((p) => (
                <button
                  key={p.label}
                  type="button"
                  onClick={() => applyPresetRange(p.months)}
                  className="rounded-md border border-subtle bg-surface-2 px-2 py-0.5 text-xs font-medium text-secondary hover:border-accent/45 hover:bg-accent-soft hover:text-accent"
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="mb-1.5 block font-medium text-secondary">开始日期</label>
              <input
                type="date"
                required
                value={startDate}
                onChange={(e) => setStartDate(e.target.value)}
                className="terminal-input mono w-full rounded-lg px-3 py-2 text-sm"
              />
            </div>
            <div>
              <label className="mb-1.5 block font-medium text-secondary">结束日期</label>
              <input
                type="date"
                required
                value={endDate}
                onChange={(e) => setEndDate(e.target.value)}
                className="terminal-input mono w-full rounded-lg px-3 py-2 text-sm"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1.5 block font-medium text-secondary">初始资金（元）</label>
              <input
                type="number"
                required
                min={10000}
                step={10000}
                value={initialCash}
                onChange={(e) => setInitialCash(e.target.value)}
                className="terminal-input mono w-full rounded-lg px-3 py-2 text-sm"
              />
            </div>
            <div>
              <label className="mb-1.5 block font-medium text-secondary">回测备注名称（可选）</label>
              <input
                type="text"
                value={runName}
                onChange={(e) => setRunName(e.target.value)}
                placeholder="例如：2026Q3 震荡市验证"
                className="terminal-input w-full rounded-lg px-3 py-2 text-sm"
              />
            </div>
          </div>

          {/* 实验臂选择 */}
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <span className="font-medium text-secondary">实验臂配置</span>
              <span className="text-xs text-muted">已选 {selectedArms.length} 组</span>
            </div>
            <div className="space-y-1.5">
              {SELECTABLE_ARMS.map((arm) => {
                const checked = selectedArms.includes(arm.id);
                return (
                  <button
                    key={arm.id}
                    type="button"
                    onClick={() => toggleArmOption(arm.id)}
                    className={`flex w-full items-center justify-between gap-3 rounded-lg border px-3 py-2 text-left transition-colors ${
                      checked
                        ? "border-accent/45 bg-accent-soft/75"
                        : "border-subtle bg-surface-2/40 hover:bg-hover/60"
                    }`}
                  >
                    <div className="min-w-0">
                      <div className={`font-medium ${checked ? "text-accent" : "text-primary"}`}>
                        {arm.label}
                      </div>
                      <div className="mt-0.5 text-xs text-muted">{arm.hint}</div>
                    </div>
                    <span
                      className={`grid h-4 w-4 shrink-0 place-items-center rounded border ${
                        checked
                          ? "border-accent bg-accent text-white"
                          : "border-strong bg-surface"
                      }`}
                    >
                      {checked && <Check className="h-3 w-3" strokeWidth={1.5} />}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* 进阶参数折叠 */}
          <div className="rounded-xl border border-subtle bg-surface-2/40">
            <button
              type="button"
              onClick={() => setAdvancedOpen((v) => !v)}
              className="flex w-full items-center justify-between px-3.5 py-2.5 text-xs font-medium text-secondary hover:text-primary"
            >
              <span>进阶组合与选股参数</span>
              {advancedOpen ? (
                <ChevronDown className="h-3.5 w-3.5" strokeWidth={1.5} />
              ) : (
                <ChevronRight className="h-3.5 w-3.5" strokeWidth={1.5} />
              )}
            </button>
            {advancedOpen && (
              <div className="grid grid-cols-2 gap-3 border-t border-subtle p-3.5">
                <div>
                  <label className="mb-1 block text-xs text-muted">调仓周期（交易日）</label>
                  <input
                    type="number"
                    min={1}
                    max={20}
                    value={rebalanceEvery}
                    onChange={(e) => setRebalanceEvery(e.target.value)}
                    className="terminal-input mono w-full rounded-lg px-2.5 py-1.5 text-xs"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs text-muted">最大持股只数</label>
                  <input
                    type="number"
                    min={1}
                    max={20}
                    value={maxHoldings}
                    onChange={(e) => setMaxHoldings(e.target.value)}
                    className="terminal-input mono w-full rounded-lg px-2.5 py-1.5 text-xs"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs text-muted">每期候选只数</label>
                  <input
                    type="number"
                    min={1}
                    max={15}
                    value={topCandidates}
                    onChange={(e) => setTopCandidates(e.target.value)}
                    className="terminal-input mono w-full rounded-lg px-2.5 py-1.5 text-xs"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs text-muted">单票仓位上限 (%)</label>
                  <input
                    type="number"
                    min={5}
                    max={100}
                    value={maxSinglePos}
                    onChange={(e) => setMaxSinglePos(e.target.value)}
                    className="terminal-input mono w-full rounded-lg px-2.5 py-1.5 text-xs"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs text-muted">选股策略</label>
                  <Select
                    size="sm"
                    value={screenerMode}
                    onChange={(v) => setScreenerMode(v as "dynamic" | "static")}
                    className="w-full"
                    options={[
                      { value: "dynamic", label: "动态选股（随市场环境自适应）" },
                      { value: "static", label: "固定条件选股" },
                    ]}
                  />
                </div>
                <div className="flex items-end pb-1">
                  <ToggleSwitch
                    label="启用组合仓位管理"
                    checked={portfolioManager}
                    onChange={setPortfolioManager}
                  />
                </div>
              </div>
            )}
          </div>

          {/* 耗时与成本提示 */}
          <div className="rounded-xl border border-accent/25 bg-accent-soft/60 px-4 py-3 text-xs leading-relaxed text-secondary">
            预计约 <strong className="mono text-primary">{estWeeks}</strong> 个调仓周期。
            {hasLlmArm
              ? "包含深度研判，运行需数分钟并消耗模型额度；过程自动保存进度，可随时停止与继续。"
              : screenerMode === "static"
                ? "当前仅选择了静态纯选股基线，不消耗模型额度，通常数十秒内即可完成。"
                : "当前仅选择了动态纯选股基线，仅选股阶段消耗少量模型额度，通常一两分钟内即可完成。"}
          </div>

          <div className="flex justify-end gap-2 border-t border-subtle pt-4">
            <button
              type="button"
              onClick={() => setCreateOpen(false)}
              className="btn-secondary rounded-lg px-4 py-2 text-xs font-medium"
            >
              取消
            </button>
            <button
              type="submit"
              disabled={createMut.isPending}
              className="btn-primary inline-flex items-center gap-1.5 rounded-lg px-4 py-2 text-xs"
            >
              {createMut.isPending ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={1.5} />
              ) : (
                <Play className="h-3.5 w-3.5" strokeWidth={1.5} />
              )}
              <span>{createMut.isPending ? "启动中…" : "开始回测"}</span>
            </button>
          </div>
        </form>
      </Modal>

      {/* 删除确认弹窗 */}
      <Modal
        open={Boolean(deleteTargetId)}
        title="确认删除回测记录"
        onClose={() => !deleteMut.isPending && setDeleteTargetId(null)}
        maxWidth="max-w-md"
      >
        <div className="space-y-4 text-xs text-secondary">
          <p className="m-0">
            确定删除回测记录 <span className="mono font-semibold text-primary">{deleteTargetId}</span> 及其缓存目录吗？此操作不可撤销。
          </p>
          <div className="flex justify-end gap-2">
            <button
              type="button"
              disabled={deleteMut.isPending}
              onClick={() => setDeleteTargetId(null)}
              className="btn-secondary rounded-lg px-4 py-2 font-medium"
            >
              取消
            </button>
            <button
              type="button"
              disabled={deleteMut.isPending}
              onClick={() => deleteTargetId && deleteMut.mutate(deleteTargetId)}
              className="btn-danger inline-flex items-center gap-1.5 rounded-lg px-4 py-2 text-xs"
            >
              {deleteMut.isPending && (
                <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={1.5} />
              )}
              <span>确认删除</span>
            </button>
          </div>
        </div>
      </Modal>
    </div>
  );
}
