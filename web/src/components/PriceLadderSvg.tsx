import type { FinalArbitrationDecision } from "@/api/types";
import { RATING_META, formatNumber } from "@/lib/format";

function formatSignedDeltaPct(price: number | null | undefined, current: number): string | null {
  if (price == null || !Number.isFinite(price) || !Number.isFinite(current) || current <= 0) {
    return null;
  }
  const pct = ((price - current) / current) * 100;
  if (Math.abs(pct) < 0.05) return "基准价";
  return `${pct > 0 ? "+" : ""}${pct.toFixed(1)}%`;
}

/** 结构化风控价位与分批建仓视图。 */
export function PriceLadderSvg({
  decision,
  compact = false,
}: {
  decision: FinalArbitrationDecision;
  compact?: boolean;
}) {
  const isReduce = decision.rating === "REDUCE";
  const bandLow = isReduce ? decision.exit_price_low : decision.entry_price_low;
  const bandHigh = isReduce ? decision.exit_price_high : decision.entry_price_high;
  const hasBand = bandLow != null && bandHigh != null;

  const hasAnyLevel =
    decision.stop_loss_price != null ||
    decision.target_profit_price != null ||
    hasBand ||
    decision.entry_tranches.length > 0;

  if (!hasAnyLevel) {
    const ratingLabel = RATING_META[decision.rating]?.label ?? decision.rating;
    return (
      <div className="flex items-center justify-between gap-2 rounded-lg border border-subtle bg-surface-2 px-3 py-2 text-xs text-secondary">
        <span>当前评级（{ratingLabel}）无区间约束</span>
        <span className="mono font-medium text-primary">
          现价 ¥{formatNumber(decision.current_price)}
        </span>
      </div>
    );
  }

  if (compact) {
    return (
      <div className="grid grid-cols-2 gap-x-3 gap-y-2 rounded-lg border border-subtle bg-surface-2 px-3 py-2.5 text-xs">
        <span className="mono inline-flex items-center gap-1.5 text-primary">
          <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-accent" />
          <span className="text-muted">现价</span>
          <span className="font-medium">{formatNumber(decision.current_price, 2)}</span>
        </span>
        {hasBand && (
          <span
            className={`mono inline-flex items-center gap-1.5 ${
              isReduce ? "text-bear" : "text-gold"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                isReduce ? "bg-bear" : "bg-gold"
              }`}
            />
            <span className="text-muted">{isReduce ? "减仓" : "建仓"}</span>
            <span className="font-medium">
              {formatNumber(bandLow, 2)}–{formatNumber(bandHigh, 2)}
            </span>
          </span>
        )}
        {decision.stop_loss_price != null && (
          <span className="mono inline-flex items-center gap-1.5 text-bear">
            <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-bear" />
            <span className="text-muted">止损</span>
            <span className="font-medium">{formatNumber(decision.stop_loss_price, 2)}</span>
          </span>
        )}
        {decision.target_profit_price != null && (
          <span className="mono inline-flex items-center gap-1.5 text-bull">
            <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-bull" />
            <span className="text-muted">目标</span>
            <span className="font-medium">{formatNumber(decision.target_profit_price, 2)}</span>
          </span>
        )}
      </div>
    );
  }

  const totalTrancheWeight =
    decision.entry_tranches.reduce((acc, t) => acc + t.weight, 0) || 1;

  const priceCards = [
    {
      key: "stop",
      sortVal: decision.stop_loss_price ?? Number.POSITIVE_INFINITY,
      spineClass: "bg-bear",
      label: "止损防线",
      valueClass: "text-bear",
      deltaClass: "text-bear",
      value: decision.stop_loss_price != null ? `¥${formatNumber(decision.stop_loss_price)}` : "—",
      delta: formatSignedDeltaPct(decision.stop_loss_price, decision.current_price),
    },
    {
      key: "band",
      sortVal: hasBand ? (bandLow + bandHigh) / 2 : Number.POSITIVE_INFINITY,
      spineClass: isReduce ? "bg-bear" : "bg-gold",
      label: isReduce ? "建议减仓区间" : "建议建仓区间",
      valueClass: isReduce ? "text-bear" : "text-gold",
      deltaClass: isReduce ? "text-bear" : "text-gold",
      value: hasBand ? `${formatNumber(bandLow)}–${formatNumber(bandHigh)}` : "—",
      delta: hasBand
        ? formatSignedDeltaPct((bandLow + bandHigh) / 2, decision.current_price)
        : null,
    },
    {
      key: "current",
      sortVal: decision.current_price,
      spineClass: "bg-accent",
      label: "当前参考价",
      valueClass: "text-primary",
      deltaClass: "text-muted",
      value: `¥${formatNumber(decision.current_price)}`,
      delta: "基准价",
    },
    {
      key: "target",
      sortVal: decision.target_profit_price ?? Number.POSITIVE_INFINITY,
      spineClass: "bg-bull",
      label: "目标止盈价",
      valueClass: "text-bull",
      deltaClass: "text-bull",
      value:
        decision.target_profit_price != null
          ? `¥${formatNumber(decision.target_profit_price)}`
          : "—",
      delta: formatSignedDeltaPct(decision.target_profit_price, decision.current_price),
    },
  ].sort((a, b) => a.sortVal - b.sortVal);

  return (
    <div className="space-y-3">
      {/* 按价格由低到高排列的细线分隔读数带 */}
      <div className="grid grid-cols-2 divide-y divide-subtle overflow-hidden rounded-lg border border-subtle bg-surface-2/60 sm:grid-cols-4 sm:divide-x sm:divide-y-0">
        {priceCards.map((card) => (
          <div key={card.key} className="relative px-4 py-3">
            <span
              aria-hidden="true"
              className={`absolute top-3 bottom-3 left-0 w-0.5 ${card.spineClass}`}
            />
            <div className="flex items-center justify-between gap-2 text-xs text-muted">
              <span>{card.label}</span>
              {card.delta && (
                <span className={`mono text-xs font-medium ${card.deltaClass}`}>
                  {card.delta}
                </span>
              )}
            </div>
            <div className={`mono mt-1.5 text-base font-semibold ${card.valueClass}`}>
              {card.value}
            </div>
          </div>
        ))}
      </div>

      {decision.entry_tranches.length > 0 && (
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-subtle pt-3 text-xs">
          <span className="font-medium text-secondary">分批建仓计划</span>
          <div className="flex flex-wrap items-center gap-2">
            {decision.entry_tranches.map((tranche, idx) => {
              const pct = Math.round((tranche.weight / totalTrancheWeight) * 100);
              return (
                <span
                  key={`${tranche.price}-${idx}`}
                  className="mono inline-flex items-center gap-1.5 rounded-md border border-subtle bg-surface-2 px-2.5 py-1 text-xs text-secondary"
                >
                  <span className="text-muted">第{idx + 1}批</span>
                  <span className="font-medium text-primary">¥{formatNumber(tranche.price)}</span>
                  <span className="text-muted">· {pct}%</span>
                </span>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
