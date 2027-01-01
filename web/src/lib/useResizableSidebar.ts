import { useCallback, useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";

interface UseResizableSidebarOptions {
  storageKey: string;
  defaultWidth: number;
  minWidth: number;
  maxWidth: number;
  /** left: 左侧栏（右边缘拖拽）；right: 右侧栏（左边缘拖拽） */
  side: "left" | "right";
  /** 拖拽时为中区保留的最小像素宽度 */
  minCenterWidth?: number;
  /** 当前是否处于收起状态 */
  collapsed?: boolean;
  /** 收起状态的占位像素宽度（左侧图标栏为 56，右侧隐藏为 0） */
  collapsedWidth?: number;
  /** 低于下限后继续向内拖到该像素阈值时自动收起 */
  collapseThreshold?: number;
  /** 收起态向外拖过该像素阈值时自动展开 */
  expandThreshold?: number;
  onAutoCollapse?: () => void;
  onAutoExpand?: () => void;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(Math.round(value), min), max);
}

function readStoredWidth(key: string, fallback: number, min: number, max: number): number {
  if (typeof window === "undefined") return fallback;
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return fallback;
    const parsed = Number(raw);
    if (!Number.isFinite(parsed)) return fallback;
    return clamp(parsed, min, max);
  } catch {
    return fallback;
  }
}

export function useResizableSidebar({
  storageKey,
  defaultWidth,
  minWidth,
  maxWidth,
  side,
  minCenterWidth = 420,
  collapsed = false,
  collapsedWidth = 0,
  collapseThreshold,
  expandThreshold,
  onAutoCollapse,
  onAutoExpand,
}: UseResizableSidebarOptions) {
  const [width, setWidth] = useState<number>(() =>
    readStoredWidth(storageKey, defaultWidth, minWidth, maxWidth),
  );
  const [resizing, setResizing] = useState(false);
  const widthRef = useRef(width);
  widthRef.current = width;
  const collapsedRef = useRef(collapsed);
  collapsedRef.current = collapsed;
  const onAutoCollapseRef = useRef(onAutoCollapse);
  onAutoCollapseRef.current = onAutoCollapse;
  const onAutoExpandRef = useRef(onAutoExpand);
  onAutoExpandRef.current = onAutoExpand;

  const persistWidth = useCallback(
    (nextWidth: number) => {
      try {
        window.localStorage.setItem(storageKey, String(nextWidth));
      } catch {
        // 忽略本地存储异常
      }
    },
    [storageKey],
  );

  const resetWidth = useCallback(() => {
    const next = clamp(defaultWidth, minWidth, maxWidth);
    setWidth(next);
    persistWidth(next);
  }, [defaultWidth, minWidth, maxWidth, persistWidth]);

  useEffect(() => {
    if (!resizing) return;
    const prevCursor = document.body.style.cursor;
    const prevUserSelect = document.body.style.userSelect;
    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";
    return () => {
      document.body.style.cursor = prevCursor;
      document.body.style.userSelect = prevUserSelect;
    };
  }, [resizing]);

  const handlePointerDown = useCallback(
    (e: ReactPointerEvent<HTMLDivElement>) => {
      if (e.button !== 0) return;
      e.preventDefault();
      const startX = e.clientX;
      let isCollapsedNow = collapsedRef.current;
      const rememberedWidth = widthRef.current;
      const startWidth = isCollapsedNow ? collapsedWidth : rememberedWidth;
      setResizing(true);

      const detachListeners = () => {
        window.removeEventListener("pointermove", onPointerMove);
        window.removeEventListener("pointerup", onPointerEnd);
        window.removeEventListener("pointercancel", onPointerEnd);
        setResizing(false);
      };

      const onPointerMove = (moveEvent: PointerEvent) => {
        const delta = moveEvent.clientX - startX;
        const raw = side === "left" ? startWidth + delta : startWidth - delta;
        const viewportCap = Math.max(minWidth, window.innerWidth - minCenterWidth);
        const effectiveMax = Math.min(maxWidth, viewportCap);

        const safeExpandThreshold =
          expandThreshold !== undefined
            ? collapseThreshold !== undefined
              ? Math.max(expandThreshold, collapseThreshold + 8)
              : expandThreshold
            : undefined;

        if (isCollapsedNow) {
          if (
            safeExpandThreshold !== undefined &&
            onAutoExpandRef.current &&
            raw >= safeExpandThreshold
          ) {
            isCollapsedNow = false;
            onAutoExpandRef.current();
            setWidth(clamp(Math.max(raw, minWidth), minWidth, effectiveMax));
          }
          return;
        }

        if (
          collapseThreshold !== undefined &&
          onAutoCollapseRef.current &&
          raw <= collapseThreshold
        ) {
          isCollapsedNow = true;
          onAutoCollapseRef.current();
          return;
        }

        setWidth(clamp(raw, minWidth, effectiveMax));
      };

      const onPointerEnd = () => {
        detachListeners();
        if (isCollapsedNow) {
          setWidth(rememberedWidth);
          persistWidth(rememberedWidth);
        } else {
          persistWidth(widthRef.current);
        }
      };

      window.addEventListener("pointermove", onPointerMove);
      window.addEventListener("pointerup", onPointerEnd);
      window.addEventListener("pointercancel", onPointerEnd);
    },
    [
      side,
      minWidth,
      maxWidth,
      minCenterWidth,
      collapsedWidth,
      collapseThreshold,
      expandThreshold,
      persistWidth,
    ],
  );

  return {
    width,
    resizing,
    handlePointerDown,
    resetWidth,
  };
}
