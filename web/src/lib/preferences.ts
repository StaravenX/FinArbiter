import { useSyncExternalStore } from "react";

export interface ResearchPreferences {
  useAccount: boolean;
  accountId: string;
  useMemory: boolean;
  archive: boolean;
}

const STORAGE_KEY = "finarbiter-research-prefs-v1";

const DEFAULT_PREFS: ResearchPreferences = {
  useAccount: true,
  accountId: "",
  useMemory: true,
  archive: true,
};

function readInitialPreferences(): ResearchPreferences {
  if (typeof window === "undefined") return DEFAULT_PREFS;
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_PREFS;
    const parsed = JSON.parse(raw) as Partial<ResearchPreferences>;
    return {
      useAccount: typeof parsed.useAccount === "boolean" ? parsed.useAccount : DEFAULT_PREFS.useAccount,
      accountId: typeof parsed.accountId === "string" ? parsed.accountId : DEFAULT_PREFS.accountId,
      useMemory: typeof parsed.useMemory === "boolean" ? parsed.useMemory : DEFAULT_PREFS.useMemory,
      archive: typeof parsed.archive === "boolean" ? parsed.archive : DEFAULT_PREFS.archive,
    };
  } catch {
    return DEFAULT_PREFS;
  }
}

let currentPrefs: ResearchPreferences = readInitialPreferences();
const listeners = new Set<() => void>();
let storageBound = false;

function notify(): void {
  listeners.forEach((listener) => listener());
}

function bindStorageListener(): void {
  if (storageBound || typeof window === "undefined") return;
  storageBound = true;
  window.addEventListener("storage", (event) => {
    if (event.key !== STORAGE_KEY) return;
    currentPrefs = readInitialPreferences();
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

export function getResearchPreferences(): ResearchPreferences {
  return currentPrefs;
}

export function updateResearchPreferences(patch: Partial<ResearchPreferences>): void {
  currentPrefs = { ...currentPrefs, ...patch };
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(currentPrefs));
  } catch {
    // 忽略受限环境下的本地存储异常
  }
  notify();
}

export function useResearchPreferences(): {
  prefs: ResearchPreferences;
  updatePrefs: (patch: Partial<ResearchPreferences>) => void;
} {
  const prefs = useSyncExternalStore<ResearchPreferences>(
    subscribe,
    getResearchPreferences,
    () => DEFAULT_PREFS,
  );
  return {
    prefs,
    updatePrefs: updateResearchPreferences,
  };
}
