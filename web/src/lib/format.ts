import type { AccountMode, PitBenchmarkKey, RatingAction } from "@/api/types";

export const BENCHMARK_OPTIONS: ReadonlyArray<{
  value: PitBenchmarkKey;
  label: string;
  short: string;
}> = [
  { value: "csi300", label: "沪深 300", short: "沪深300" },
  { value: "sse", label: "上证指数", short: "上证指数" },
  { value: "szse", label: "深证成指", short: "深证成指" },
  { value: "chinext", label: "创业板指", short: "创业板指" },
  { value: "csi500", label: "中证 500", short: "中证500" },
  { value: "star50", label: "科创 50", short: "科创50" },
];

export function formatMoney(val: number | string | null | undefined, digits = 2): string {
  if (val === null || val === undefined || val === "") return "—";
  const num = typeof val === "number" ? val : Number(val);
  if (!Number.isFinite(num)) return "—";
  return `¥${num.toLocaleString("zh-CN", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}`;
}

export function formatNumber(val: number | string | null | undefined, digits = 2): string {
  if (val === null || val === undefined || val === "") return "—";
  const num = typeof val === "number" ? val : Number(val);
  if (!Number.isFinite(num)) return "—";
  return num.toLocaleString("zh-CN", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function formatPct(val: number | string | null | undefined, signed = false): string {
  if (val === null || val === undefined || val === "") return "—";
  const num = typeof val === "number" ? val : Number(val);
  if (!Number.isFinite(num)) return "—";
  const sign = signed && num > 0 ? "+" : "";
  return `${sign}${num.toFixed(2)}%`;
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${dt.getFullYear()}-${pad(dt.getMonth() + 1)}-${pad(dt.getDate())} ${pad(dt.getHours())}:${pad(dt.getMinutes())}:${pad(dt.getSeconds())}`;
}

export function formatDateShort(iso: string | null | undefined): string {
  if (!iso) return "—";
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso.slice(0, 10);
  const y = dt.getFullYear();
  const m = String(dt.getMonth() + 1).padStart(2, "0");
  const d = String(dt.getDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

export function formatRelativeTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return "—";
  const diffSec = Math.max(0, Math.floor((Date.now() - dt.getTime()) / 1000));
  if (diffSec < 60) return "刚刚";
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}分钟前`;
  const diffHour = Math.floor(diffMin / 60);
  if (diffHour < 24) return `${diffHour}小时前`;
  const diffDay = Math.floor(diffHour / 24);
  if (diffDay < 30) return `${diffDay}天前`;
  const diffMon = Math.floor(diffDay / 30);
  if (diffMon < 12) return `${diffMon}个月前`;
  return `${Math.floor(diffMon / 12)}年前`;
}

export const RATING_META: Record<RatingAction, { label: string }> = {
  STRONG_BUY: { label: "强烈买入" },
  BUY: { label: "买入" },
  HOLD: { label: "持有" },
  WATCH: { label: "观察" },
  REDUCE: { label: "减仓" },
  HIGH_RISK_AVOID: { label: "高风险回避" },
};

export const HOLDING_HORIZON_LABEL: Record<string, string> = {
  SHORT_TERM: "短期（1–4周）",
  MEDIUM_TERM: "中期（1–3月）",
  LONG_TERM: "长期（3月以上）",
};

export function formatHoldingHorizon(val: string | null | undefined): string {
  if (!val) return "—";
  return HOLDING_HORIZON_LABEL[val] ?? val;
}

export const CONTEXT_SOURCE_LABEL: Record<string, string> = {
  ACCOUNT: "绑定账户",
  HYPOTHETICAL: "模拟分析",
};

export function formatContextSource(val: string | null | undefined): string {
  const key = val || "HYPOTHETICAL";
  return CONTEXT_SOURCE_LABEL[key] ?? key;
}

export const ACCOUNT_MODE_LABEL: Record<AccountMode, string> = {
  REAL: "实盘",
  SIMULATION: "模拟",
  BACKTEST: "回测",
};

const THREAD_TITLES_KEY = "finarbiter_thread_titles_v2";
export const THREAD_TITLES_EVENT = "finarbiter:thread-titles-updated";

export function loadThreadTitles(): Record<string, string> {
  try {
    const raw = localStorage.getItem(THREAD_TITLES_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as unknown;
    return parsed && typeof parsed === "object" ? (parsed as Record<string, string>) : {};
  } catch {
    return {};
  }
}

export function saveThreadTitle(
  threadId: string,
  query: string,
  options?: { overwrite?: boolean },
): Record<string, string> {
  const existing = loadThreadTitles();
  if (existing[threadId] && !options?.overwrite) return existing;
  const clean = query.trim().slice(0, 36);
  if (!clean || existing[threadId] === clean) return existing;
  const next = { ...existing, [threadId]: clean };
  try {
    localStorage.setItem(THREAD_TITLES_KEY, JSON.stringify(next));
    window.dispatchEvent(new Event(THREAD_TITLES_EVENT));
  } catch {
    // 忽略本地存储空间异常
  }
  return next;
}

export function removeThreadTitle(threadId: string): Record<string, string> {
  const existing = loadThreadTitles();
  if (!(threadId in existing)) return existing;
  const next = { ...existing };
  delete next[threadId];
  try {
    localStorage.setItem(THREAD_TITLES_KEY, JSON.stringify(next));
    window.dispatchEvent(new Event(THREAD_TITLES_EVENT));
  } catch {
    // 忽略本地存储空间异常
  }
  return next;
}
