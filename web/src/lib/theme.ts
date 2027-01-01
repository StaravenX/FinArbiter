import { useSyncExternalStore } from "react";

export type ThemeMode = "light" | "dark";

export const THEME_STORAGE_KEY = "finarbiter-theme";

export interface ChartPalette {
  mode: ThemeMode;
  background: string;
  surface: string;
  textPrimary: string;
  textSecondary: string;
  textMuted: string;
  gridLine: string;
  axisLine: string;
  accent: string;
  accentSoft: string;
  gold: string;
  goldSoft: string;
  bull: string;
  bullSoft: string;
  bear: string;
  bearSoft: string;
  amber: string;
  tooltipBg: string;
  tooltipBorder: string;
  tooltipText: string;
}

const CHART_PALETTES: Record<ThemeMode, ChartPalette> = {
  light: {
    mode: "light",
    background: "#FFFFFF",
    surface: "#F4F4F5",
    textPrimary: "#171717",
    textSecondary: "#525252",
    textMuted: "#66666B",
    gridLine: "rgba(23, 23, 23, 0.08)",
    axisLine: "rgba(23, 23, 23, 0.14)",
    accent: "#2563EB",
    accentSoft: "rgba(37, 99, 235, 0.10)",
    gold: "#A16207",
    goldSoft: "rgba(161, 98, 7, 0.12)",
    bull: "#DC2626",
    bullSoft: "rgba(220, 38, 38, 0.10)",
    bear: "#15803D",
    bearSoft: "rgba(21, 128, 61, 0.10)",
    amber: "#B45309",
    tooltipBg: "#FFFFFF",
    tooltipBorder: "rgba(23, 23, 23, 0.14)",
    tooltipText: "#171717",
  },
  dark: {
    mode: "dark",
    background: "#19191B",
    surface: "#222225",
    textPrimary: "#EDEDED",
    textSecondary: "#A1A1A6",
    textMuted: "#8E8E93",
    gridLine: "rgba(237, 237, 237, 0.08)",
    axisLine: "rgba(237, 237, 237, 0.15)",
    accent: "#3B82F6",
    accentSoft: "rgba(59, 130, 246, 0.16)",
    gold: "#D4A154",
    goldSoft: "rgba(212, 161, 84, 0.16)",
    bull: "#E5484D",
    bullSoft: "rgba(229, 72, 77, 0.16)",
    bear: "#4CC38A",
    bearSoft: "rgba(76, 195, 138, 0.16)",
    amber: "#E5A956",
    tooltipBg: "#19191B",
    tooltipBorder: "rgba(237, 237, 237, 0.15)",
    tooltipText: "#EDEDED",
  },
};

function parseTheme(raw: string | null | undefined): ThemeMode {
  return raw === "dark" ? "dark" : "light";
}

function readInitialTheme(): ThemeMode {
  if (typeof window === "undefined") return "light";
  const fromDom = document.documentElement.dataset.theme;
  if (fromDom === "dark" || fromDom === "light") return fromDom;
  try {
    return parseTheme(window.localStorage.getItem(THEME_STORAGE_KEY));
  } catch {
    return "light";
  }
}

function applyThemeToDom(mode: ThemeMode, disableTransitions = false): void {
  if (typeof document === "undefined") return;
  const root = document.documentElement;
  if (disableTransitions) {
    root.classList.add("theme-switching");
  }
  root.dataset.theme = mode;
  root.classList.toggle("dark", mode === "dark");
  root.style.colorScheme = mode;
  const meta = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]');
  if (meta) {
    meta.content = mode === "dark" ? "#141415" : "#FAFAFA";
  }
  const targetIconHref = mode === "dark" ? "/favicon.svg?v=2" : "/favicon-light.svg?v=2";
  const prevIcon = document.querySelector<HTMLLinkElement>('link[rel="icon"]');
  if (!prevIcon || prevIcon.getAttribute("href") !== targetIconHref) {
    prevIcon?.remove();
    const nextIcon = document.createElement("link");
    nextIcon.id = "app-favicon";
    nextIcon.rel = "icon";
    nextIcon.type = "image/svg+xml";
    nextIcon.href = targetIconHref;
    document.head.appendChild(nextIcon);
  }
  if (disableTransitions) {
    void root.offsetHeight;
    requestAnimationFrame(() => {
      root.classList.remove("theme-switching");
    });
  }
}

let currentTheme: ThemeMode = readInitialTheme();
const listeners = new Set<() => void>();
let storageBound = false;

if (typeof document !== "undefined") {
  applyThemeToDom(currentTheme);
}

function notify(): void {
  listeners.forEach((listener) => listener());
}

function bindStorageListener(): void {
  if (storageBound || typeof window === "undefined") return;
  storageBound = true;
  window.addEventListener("storage", (event) => {
    if (event.key !== THEME_STORAGE_KEY) return;
    const next = parseTheme(event.newValue);
    if (next === currentTheme) return;
    currentTheme = next;
    applyThemeToDom(next);
    notify();
  });
}

function subscribe(listener: () => void): () => void {
  bindStorageListener();
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function getTheme(): ThemeMode {
  return currentTheme;
}

export function setTheme(mode: ThemeMode): void {
  const next = parseTheme(mode);
  currentTheme = next;
  applyThemeToDom(next, true);
  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, next);
  } catch {
    // 忽略受限环境下的本地存储异常
  }
  notify();
}

export function toggleTheme(): void {
  setTheme(currentTheme === "dark" ? "light" : "dark");
}

export function getChartPalette(theme: ThemeMode): ChartPalette {
  return CHART_PALETTES[theme];
}

export function useTheme(): {
  theme: ThemeMode;
  isDark: boolean;
  setTheme: (mode: ThemeMode) => void;
  toggleTheme: () => void;
} {
  const theme = useSyncExternalStore<ThemeMode>(subscribe, getTheme, () => "light");
  return {
    theme,
    isDark: theme === "dark",
    setTheme,
    toggleTheme,
  };
}
