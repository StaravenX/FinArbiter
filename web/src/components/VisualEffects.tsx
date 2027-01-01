import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";

export interface SlidingTabOption<T extends string> {
  value: T;
  label: string;
  title?: string;
}

/** 分段页签切换器。 */
export function SlidingTabs<T extends string>({
  options,
  value,
  onChange,
  size = "md",
  ariaLabel,
  className = "",
  variant = "default",
}: {
  options: ReadonlyArray<SlidingTabOption<T>>;
  value: T | null;
  onChange: (val: T) => void;
  size?: "sm" | "md";
  ariaLabel?: string;
  className?: string;
  variant?: "default" | "brass";
}) {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const btnRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const [indicator, setIndicator] = useState<{ left: number; width: number; visible: boolean }>({
    left: 0,
    width: 0,
    visible: false,
  });

  const measure = useCallback(() => {
    if (value === null || !trackRef.current) {
      setIndicator((prev) => (prev.visible ? { ...prev, visible: false } : prev));
      return;
    }
    const btn = btnRefs.current[value];
    if (!btn) {
      setIndicator((prev) => (prev.visible ? { ...prev, visible: false } : prev));
      return;
    }
    const left = btn.offsetLeft - 4;
    const width = btn.offsetWidth;
    setIndicator({ left, width, visible: width > 0 });
  }, [value]);

  useLayoutEffect(() => {
    measure();
  }, [measure, options]);

  useEffect(() => {
    if (!trackRef.current || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => measure());
    ro.observe(trackRef.current);
    return () => ro.disconnect();
  }, [measure]);

  const padCls = size === "sm" ? "px-3 py-1 text-xs" : "px-3 py-1.5 text-xs";
  const indicatorCls =
    variant === "brass"
      ? "border-strong bg-surface shadow-card"
      : "border-subtle bg-surface shadow-card";

  return (
    <div
      ref={trackRef}
      role="tablist"
      aria-label={ariaLabel}
      className={`relative inline-flex flex-wrap items-center rounded-lg border border-subtle bg-surface-2 p-1 ${className}`}
    >
      {indicator.visible && (
        <span
          aria-hidden="true"
          className={`sliding-indicator pointer-events-none absolute top-1 bottom-1 left-1 rounded border ${indicatorCls}`}
          style={{
            width: `${indicator.width}px`,
            transform: `translateX(${indicator.left}px)`,
          }}
        />
      )}
      {options.map((opt) => {
        const active = value === opt.value;
        return (
          <button
            key={opt.value}
            ref={(el) => {
              btnRefs.current[opt.value] = el;
            }}
            type="button"
            role="tab"
            aria-selected={active}
            title={opt.title}
            onClick={() => onChange(opt.value)}
            className={`relative z-10 rounded font-medium transition-colors duration-150 ${padCls} ${
              active
                ? variant === "brass"
                  ? "text-accent"
                  : "text-primary"
                : "text-muted hover:text-primary"
            }`}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}

const DIGITS = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];

/** 数字垂直滚动展示组件。 */
export function NumberTicker({
  value,
  className = "",
}: {
  value: string;
  className?: string;
}) {
  const [rendered, setRendered] = useState(value);
  const firstRenderRef = useRef(true);

  useEffect(() => {
    if (firstRenderRef.current) {
      firstRenderRef.current = false;
      setRendered(value);
      return;
    }
    const raf = requestAnimationFrame(() => setRendered(value));
    return () => cancelAnimationFrame(raf);
  }, [value]);

  const chars = Array.from(rendered);

  return (
    <span className={`mono tabular-nums inline-flex items-center leading-none ${className}`}>
      {chars.map((ch, idx) => {
        if (ch >= "0" && ch <= "9") {
          return (
            <span key={`d-${chars.length - idx}`} className="digit-slot">
              <span
                className="digit-reel"
                style={{ transform: `translateY(-${Number(ch) * 1.2}em)` }}
              >
                {DIGITS.map((d) => (
                  <span key={d}>{d}</span>
                ))}
              </span>
            </span>
          );
        }
        return (
          <span key={`p-${chars.length - idx}-${ch}`} className="leading-[1.2em]">
            {ch}
          </span>
        );
      })}
    </span>
  );
}
