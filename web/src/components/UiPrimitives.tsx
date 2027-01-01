import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactNode,
} from "react";
import { createPortal } from "react-dom";
import { AlertCircle, Check, ChevronDown, Inbox, Loader2, X } from "lucide-react";

export function SectionHeader({
  title,
  subtitle,
  action,
  className = "",
}: {
  title: ReactNode;
  subtitle?: ReactNode;
  action?: ReactNode;
  className?: string;
}) {
  return (
    <div className={`flex flex-wrap items-end justify-between gap-3 ${className}`}>
      <div className="min-w-0">
        <h2 className="editorial-title text-xl">{title}</h2>
        {subtitle && <p className="mt-1 text-sm text-muted">{subtitle}</p>}
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}

export function Spinner({ label = "加载中…" }: { label?: string }) {
  return (
    <div className="flex items-center justify-center gap-2 py-10 text-xs text-muted">
      <Loader2 className="h-4 w-4 animate-spin text-accent" strokeWidth={1.5} />
      <span>{label}</span>
    </div>
  );
}

export function EmptyState({
  title,
  description,
  action,
  icon,
  className = "",
}: {
  title: string;
  description?: string;
  action?: ReactNode;
  icon?: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={`flex flex-col items-center justify-center gap-3 rounded-xl border border-dashed border-strong bg-surface-2/50 px-6 py-12 text-center ${className}`}
    >
      <div className="grid h-10 w-10 place-items-center rounded-lg border border-subtle bg-surface text-muted">
        {icon ?? <Inbox className="h-4 w-4" strokeWidth={1.5} />}
      </div>
      <div className="heading-tight text-sm font-semibold text-primary">{title}</div>
      {description && (
        <div className="max-w-md text-xs leading-relaxed text-muted">{description}</div>
      )}
      {action && <div className="mt-1">{action}</div>}
    </div>
  );
}

export function ErrorBanner({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div className="flex items-center justify-between gap-3 rounded-lg border border-bull/25 bg-bull-soft px-4 py-3 text-xs text-bull">
      <div className="flex items-center gap-2">
        <AlertCircle className="h-4 w-4 shrink-0 text-bull" strokeWidth={1.5} />
        <span className="leading-relaxed font-medium">{message}</span>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="shrink-0 rounded-md border border-bull/30 bg-surface px-3 py-1 text-xs font-medium text-bull transition-colors duration-150 hover:bg-bull-soft"
        >
          重试
        </button>
      )}
    </div>
  );
}

export function Modal({
  open,
  title,
  subtitle,
  onClose,
  children,
  maxWidth = "max-w-xl",
}: {
  open: boolean;
  title: string;
  subtitle?: string;
  onClose: () => void;
  children: ReactNode;
  maxWidth?: string;
}) {
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-[var(--scrim-bg)] p-4">
      <div
        role="dialog"
        aria-modal="true"
        className={`popover-surface relative w-full ${maxWidth} max-h-[88vh] overflow-y-auto rounded-xl p-6`}
      >
        <div className="mb-4 flex items-start justify-between gap-4 border-b border-subtle pb-4">
          <div className="min-w-0">
            <h3 className="heading-tight text-base font-semibold text-primary">{title}</h3>
            {subtitle && <p className="mt-1 text-xs text-muted">{subtitle}</p>}
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="关闭窗口"
            className="rounded-lg p-1.5 text-muted transition-colors duration-150 hover:bg-hover hover:text-primary"
          >
            <X className="h-4 w-4" strokeWidth={1.5} />
          </button>
        </div>
        {children}
      </div>
    </div>
  );
}

export function ToggleSwitch({
  label,
  checked,
  onChange,
  disabled = false,
}: {
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={`inline-flex items-center gap-2 text-xs font-medium transition-colors duration-150 disabled:opacity-45 ${
        checked ? "text-primary" : "text-muted hover:text-secondary"
      }`}
    >
      {label && <span>{label}</span>}
      <span
        aria-hidden="true"
        className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-[background-color,border-color] duration-150 ${
          checked
            ? "border-accent bg-accent"
            : "border-strong bg-surface-2"
        }`}
      >
        <span
          className={`inline-block h-3.5 w-3.5 rounded-full bg-white transition-transform duration-150 ${
            checked ? "translate-x-[17px]" : "translate-x-[2px]"
          }`}
        />
      </span>
    </button>
  );
}

export interface SelectOption {
  value: string;
  label: string;
  description?: string;
  disabled?: boolean;
}

export function Select({
  id,
  value,
  onChange,
  options,
  placeholder = "请选择",
  ariaLabel,
  disabled = false,
  size = "md",
  className = "",
  align = "left",
}: {
  id?: string;
  value: string;
  onChange: (value: string) => void;
  options: SelectOption[];
  placeholder?: string;
  ariaLabel?: string;
  disabled?: boolean;
  size?: "sm" | "md";
  className?: string;
  align?: "left" | "right";
}) {
  const [open, setOpen] = useState(false);
  const [highlightedIdx, setHighlightedIdx] = useState<number>(-1);
  const [menuStyle, setMenuStyle] = useState<{
    top: number;
    left: number;
    minWidth: number;
    maxHeight: number;
    placement: "bottom" | "top";
  } | null>(null);

  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);

  const selectedOption = options.find((opt) => opt.value === value);

  const updateMenuPosition = useCallback(() => {
    const trigger = triggerRef.current;
    if (!trigger) return;
    const rect = trigger.getBoundingClientRect();
    const gap = 4;
    const viewportW = window.innerWidth;
    const viewportH = window.innerHeight;
    const spaceBelow = viewportH - rect.bottom - gap - 12;
    const spaceAbove = rect.top - gap - 12;
    const estimatedHeight = Math.min(options.length * 36 + 8, 260);
    const openUpward = spaceBelow < estimatedHeight && spaceAbove > spaceBelow;
    const maxHeight = Math.max(120, Math.min(280, openUpward ? spaceAbove : spaceBelow));
    const minWidth = Math.max(rect.width, 152);
    let left = align === "right" ? rect.right - minWidth : rect.left;
    if (left + minWidth > viewportW - 12) left = Math.max(12, viewportW - minWidth - 12);
    if (left < 12) left = 12;

    setMenuStyle({
      top: openUpward ? rect.top - gap : rect.bottom + gap,
      left,
      minWidth,
      maxHeight,
      placement: openUpward ? "top" : "bottom",
    });
  }, [align, options.length]);

  useLayoutEffect(() => {
    if (!open) return;
    updateMenuPosition();
  }, [open, updateMenuPosition]);

  useEffect(() => {
    if (!open) return;
    const currentIdx = options.findIndex((opt) => opt.value === value && !opt.disabled);
    setHighlightedIdx(currentIdx >= 0 ? currentIdx : options.findIndex((opt) => !opt.disabled));

    const handlePointerDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (triggerRef.current?.contains(target) || menuRef.current?.contains(target)) {
        return;
      }
      setOpen(false);
    };

    const handleScrollOrResize = (e: Event) => {
      if (menuRef.current && e.target instanceof Node && menuRef.current.contains(e.target)) {
        return;
      }
      updateMenuPosition();
    };

    document.addEventListener("mousedown", handlePointerDown);
    window.addEventListener("resize", handleScrollOrResize);
    window.addEventListener("scroll", handleScrollOrResize, true);
    return () => {
      document.removeEventListener("mousedown", handlePointerDown);
      window.removeEventListener("resize", handleScrollOrResize);
      window.removeEventListener("scroll", handleScrollOrResize, true);
    };
  }, [open, options, value, updateMenuPosition]);

  const moveHighlight = (step: 1 | -1) => {
    if (options.length === 0) return;
    let next = highlightedIdx;
    for (let i = 0; i < options.length; i += 1) {
      next = (next + step + options.length) % options.length;
      if (!options[next].disabled) {
        setHighlightedIdx(next);
        return;
      }
    }
  };

  const handleKeyDown = (e: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (disabled) return;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      if (!open) setOpen(true);
      else moveHighlight(1);
      return;
    }
    if (e.key === "ArrowUp") {
      e.preventDefault();
      if (!open) setOpen(true);
      else moveHighlight(-1);
      return;
    }
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      if (!open) {
        setOpen(true);
      } else if (highlightedIdx >= 0 && options[highlightedIdx] && !options[highlightedIdx].disabled) {
        onChange(options[highlightedIdx].value);
        setOpen(false);
      }
      return;
    }
    if (e.key === "Escape" && open) {
      e.preventDefault();
      setOpen(false);
    }
  };

  const sizeCls =
    size === "sm"
      ? "h-8 rounded-lg px-3 text-xs gap-2"
      : "h-9 rounded-lg px-3 text-sm gap-2";

  return (
    <>
      <button
        ref={triggerRef}
        id={id}
        type="button"
        role="combobox"
        aria-expanded={open}
        aria-haspopup="listbox"
        aria-label={ariaLabel}
        disabled={disabled}
        onClick={() => !disabled && setOpen((v) => !v)}
        onKeyDown={handleKeyDown}
        className={`inline-flex items-center justify-between border bg-input text-left transition-[border-color,box-shadow,background-color] duration-150 focus:outline-none disabled:cursor-not-allowed disabled:opacity-50 ${sizeCls} ${
          open
            ? "border-accent ring-2 ring-accent/15"
            : "border-strong hover:border-accent/50 hover:bg-surface"
        } ${className}`}
      >
        <span className={`truncate ${selectedOption ? "text-primary" : "text-muted"}`}>
          {selectedOption ? selectedOption.label : placeholder}
        </span>
        <ChevronDown
          className={`h-4 w-4 shrink-0 text-muted transition-transform duration-150 ${
            open ? "rotate-180 text-accent" : ""
          }`}
          strokeWidth={1.5}
        />
      </button>

      {open &&
        menuStyle &&
        typeof document !== "undefined" &&
        createPortal(
          <div
            ref={menuRef}
            role="listbox"
            style={{
              position: "fixed",
              top: menuStyle.top,
              left: menuStyle.left,
              minWidth: menuStyle.minWidth,
              maxHeight: menuStyle.maxHeight,
              transform: menuStyle.placement === "top" ? "translateY(-100%)" : undefined,
            }}
            className="popover-surface z-[100] overflow-y-auto rounded-xl p-1"
          >
            {options.length === 0 ? (
              <div className="px-3 py-2 text-center text-xs text-muted">暂无可选项</div>
            ) : (
              options.map((opt, idx) => {
                const isSelected = opt.value === value;
                const isHighlighted = idx === highlightedIdx;
                return (
                  <button
                    key={`${opt.value}-${idx}`}
                    type="button"
                    role="option"
                    aria-selected={isSelected}
                    disabled={opt.disabled}
                    onMouseEnter={() => setHighlightedIdx(idx)}
                    onClick={() => {
                      if (opt.disabled) return;
                      onChange(opt.value);
                      setOpen(false);
                      triggerRef.current?.focus();
                    }}
                    className={`flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-left transition-colors duration-100 disabled:cursor-not-allowed disabled:opacity-45 ${
                      size === "sm" ? "text-xs" : "text-sm"
                    } ${
                      isSelected
                        ? "bg-accent-soft font-medium text-accent"
                        : isHighlighted
                          ? "bg-hover text-primary"
                          : "text-secondary"
                    }`}
                  >
                    <div className="min-w-0 flex-1">
                      <div className="truncate">{opt.label}</div>
                      {opt.description && (
                        <div className="mt-0.5 truncate text-xs font-normal text-muted">
                          {opt.description}
                        </div>
                      )}
                    </div>
                    {isSelected && (
                      <Check className="h-4 w-4 shrink-0 text-accent" strokeWidth={1.5} />
                    )}
                  </button>
                );
              })
            )}
          </div>,
          document.body,
        )}
    </>
  );
}
