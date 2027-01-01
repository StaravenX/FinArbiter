import { Check, Lock } from "lucide-react";
import type {
  ExecutionCheckResult,
  LedgerEntryKind,
  MemoryStatus,
  PlaybookStatus,
  RatingAction,
} from "@/api/types";
import { RATING_META } from "@/lib/format";

const RATING_STYLE: Record<
  RatingAction,
  { label: string; bg: string; border: string; text: string; dot: string }
> = {
  STRONG_BUY: {
    label: "强烈买入",
    bg: "bg-bull-soft",
    border: "border-bull/30",
    text: "text-bull",
    dot: "bg-bull",
  },
  BUY: {
    label: "买入",
    bg: "bg-bull-soft",
    border: "border-bull/25",
    text: "text-bull",
    dot: "bg-bull",
  },
  HOLD: {
    label: "持有",
    bg: "bg-gold-soft",
    border: "border-gold/30",
    text: "text-gold",
    dot: "bg-gold",
  },
  WATCH: {
    label: "观察",
    bg: "bg-surface-2",
    border: "border-strong",
    text: "text-secondary",
    dot: "bg-muted",
  },
  REDUCE: {
    label: "减仓",
    bg: "bg-bear-soft",
    border: "border-bear/25",
    text: "text-bear",
    dot: "bg-bear",
  },
  HIGH_RISK_AVOID: {
    label: "高风险回避",
    bg: "bg-amber-soft",
    border: "border-amber/30",
    text: "text-amber",
    dot: "bg-amber",
  },
};

const LEDGER_STYLE: Record<LedgerEntryKind, { label: string; className: string }> = {
  BUY: { label: "买入", className: "bg-bull-soft text-bull border-bull/25" },
  SELL: { label: "卖出", className: "bg-bear-soft text-bear border-bear/25" },
  DEPOSIT: { label: "入金", className: "bg-accent-soft text-accent border-accent/25" },
  WITHDRAW: { label: "出金", className: "bg-surface-2 text-secondary border-strong" },
  OPENING_POSITION: { label: "期初持仓", className: "bg-gold-soft text-gold border-gold/30" },
  REVERSAL: { label: "作废流水", className: "bg-amber-soft text-amber border-amber/30" },
};

const MEMORY_STYLE: Record<MemoryStatus, { label: string; className: string }> = {
  PENDING: { label: "待结算", className: "bg-accent-soft text-accent border-accent/25" },
  SETTLED: { label: "已结算", className: "bg-bear-soft text-bear border-bear/25" },
  INSUFFICIENT_DATA: { label: "数据不足", className: "bg-amber-soft text-amber border-amber/30" },
};

const PLAYBOOK_STYLE: Record<PlaybookStatus, { label: string; className: string }> = {
  DRAFT: { label: "草案", className: "bg-amber-soft text-amber border-amber/30" },
  ACTIVE: { label: "生效中", className: "bg-bear-soft text-bear border-bear/25" },
  RETIRED: { label: "已淘汰", className: "bg-surface-2 text-muted border-strong" },
};

export function RatingBadge({
  rating,
  size = "sm",
}: {
  rating: RatingAction | string;
  size?: "sm" | "lg";
}) {
  const custom = RATING_STYLE[rating as RatingAction];
  const fallback = RATING_META[rating as RatingAction];
  const meta = custom ?? {
    label: fallback?.label ?? rating,
    bg: "bg-surface-2",
    border: "border-strong",
    text: "text-primary",
    dot: "bg-muted",
  };

  if (size === "lg") {
    return (
      <span
        className={`inline-flex items-center justify-center gap-2 rounded-lg border px-3 py-1.5 text-base font-semibold ${meta.bg} ${meta.border} ${meta.text}`}
      >
        <span aria-hidden="true" className={`h-2 w-2 rounded-full ${meta.dot}`} />
        <span>{meta.label}</span>
      </span>
    );
  }
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-xs font-medium leading-none ${meta.bg} ${meta.border} ${meta.text}`}
    >
      <span aria-hidden="true" className={`h-1.5 w-1.5 rounded-full ${meta.dot}`} />
      <span>{meta.label}</span>
    </span>
  );
}

function isUnboundAccountCheck(
  check: ExecutionCheckResult | null | undefined,
  holdingSource?: string | null,
): boolean {
  if (!check) return true;
  if (holdingSource && holdingSource !== "ACCOUNT") return true;
  if (
    check.status !== "PASSED" &&
    check.reasons.length > 0 &&
    check.reasons.every((r) => r.trim() === "模拟分析" || r.includes("未提供可信账户快照"))
  ) {
    return true;
  }
  return false;
}

export function ExecutionCheckBadge({
  check,
  holdingSource,
  showReasons = false,
}: {
  check: ExecutionCheckResult | null | undefined;
  holdingSource?: string | null;
  showReasons?: boolean;
}) {
  if (isUnboundAccountCheck(check, holdingSource)) {
    return (
      <div className="space-y-1.5">
        <span className="inline-flex items-center rounded-md border border-subtle bg-surface-2 px-2 py-1 text-xs font-medium leading-none text-secondary">
          未关联持仓账户
        </span>
        {showReasons && (
          <p className="m-0 text-xs leading-relaxed text-muted">
            本次为纯个股独立研判，未校验你的账户可用资金与持仓数量。
          </p>
        )}
      </div>
    );
  }
  const passed = check!.status === "PASSED";
  return (
    <div className="space-y-1.5">
      <span
        className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-xs font-medium leading-none ${
          passed
            ? "border-bear/25 bg-bear-soft text-bear"
            : "border-amber/30 bg-amber-soft text-amber"
        }`}
      >
        {passed ? (
          <Check className="h-3.5 w-3.5" strokeWidth={1.5} />
        ) : (
          <Lock className="h-3.5 w-3.5" strokeWidth={1.5} />
        )}
        <span>{passed ? "资金与仓位校验通过" : "资金或仓位受限"}</span>
      </span>
      {showReasons && check!.reasons.length > 0 && (
        <ul className="list-disc space-y-1 pl-4 text-xs leading-relaxed text-secondary">
          {check!.reasons.map((r, i) => (
            <li key={i}>
              {r.replace(/(\d+)\.(\d{3,})/g, (_, intPart: string, decPart: string) =>
                Number(`${intPart}.${decPart}`).toLocaleString("zh-CN", {
                  minimumFractionDigits: 2,
                  maximumFractionDigits: 2,
                }),
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function LedgerKindBadge({ kind }: { kind: LedgerEntryKind | string }) {
  const meta = LEDGER_STYLE[kind as LedgerEntryKind] ?? {
    label: kind,
    className: "bg-surface-2 text-secondary border-strong",
  };
  return (
    <span
      className={`inline-flex items-center rounded-md border px-2 py-1 text-xs font-medium leading-none ${meta.className}`}
    >
      {meta.label}
    </span>
  );
}

export function MemoryStatusBadge({ status }: { status: MemoryStatus | string }) {
  const meta = MEMORY_STYLE[status as MemoryStatus] ?? {
    label: status,
    className: "bg-surface-2 text-secondary border-strong",
  };
  return (
    <span
      className={`inline-flex items-center rounded-md border px-2 py-1 text-xs font-medium leading-none ${meta.className}`}
    >
      {meta.label}
    </span>
  );
}

export function PlaybookStatusBadge({ status }: { status: PlaybookStatus | string }) {
  const meta = PLAYBOOK_STYLE[status as PlaybookStatus] ?? {
    label: status,
    className: "bg-surface-2 text-secondary border-strong",
  };
  return (
    <span
      className={`inline-flex items-center rounded-md border px-2 py-1 text-xs font-medium leading-none ${meta.className}`}
    >
      {meta.label}
    </span>
  );
}
