import { useEffect, useMemo, useState, type ReactNode } from "react";
import { NavLink, useLocation, useNavigate } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Archive,
  BarChart3,
  Brain,
  Loader2,
  Menu,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Settings,
  SquarePen,
  Sun,
  Trash2,
  Wallet,
  X,
} from "lucide-react";
import { deleteThread, fetchHealth, getSettings, listPlaybooks, listTasks } from "@/api/endpoints";
import type { TaskSummaryResponse } from "@/api/types";
import { BrandLogo } from "@/components/BrandLogo";
import { Modal } from "@/components/UiPrimitives";
import { OnboardingModal } from "@/features/settings/OnboardingModal";
import {
  formatRelativeTime,
  loadThreadTitles,
  removeThreadTitle,
  THREAD_TITLES_EVENT,
} from "@/lib/format";
import { useTheme } from "@/lib/theme";
import { useResizableSidebar } from "@/lib/useResizableSidebar";

const NAV_ITEMS = [
  { to: "/archives", label: "投研档案", icon: Archive },
  { to: "/portfolio", label: "持仓账本", icon: Wallet },
  { to: "/backtest", label: "回测中心", icon: BarChart3 },
  { to: "/memory", label: "记忆与准则", icon: Brain },
] as const;

const SIDEBAR_COLLAPSE_KEY = "finarbiter-sidebar-collapsed";
const SIDEBAR_WIDTH_KEY = "finarbiter-left-sidebar-width";
const LEFT_SIDEBAR_DEFAULT_WIDTH = 248;
const LEFT_SIDEBAR_MIN_WIDTH = 200;
const LEFT_SIDEBAR_MAX_WIDTH = 360;
const LEFT_SIDEBAR_COLLAPSED_WIDTH = 56;
const LEFT_SIDEBAR_COLLAPSE_THRESHOLD = 124;
const LEFT_SIDEBAR_EXPAND_THRESHOLD = 136;

function readSidebarCollapsed(): boolean {
  if (typeof window === "undefined") return false;
  try {
    return window.localStorage.getItem(SIDEBAR_COLLAPSE_KEY) === "1";
  } catch {
    return false;
  }
}

export function AppShell({ children }: { children: ReactNode }) {
  const { pathname, search } = useLocation();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { theme, toggleTheme } = useTheme();

  const [onboardingDismissed, setOnboardingDismissed] = useState(false);
  const [collapsed, setCollapsed] = useState<boolean>(readSidebarCollapsed);
  const setSidebarCollapsed = (next: boolean) => {
    setCollapsed(next);
    try {
      window.localStorage.setItem(SIDEBAR_COLLAPSE_KEY, next ? "1" : "0");
    } catch {
      // 忽略本地存储异常
    }
  };
  const {
    width: sidebarWidth,
    resizing: sidebarResizing,
    handlePointerDown: handleLeftResizeStart,
    resetWidth: resetLeftWidth,
  } = useResizableSidebar({
    storageKey: SIDEBAR_WIDTH_KEY,
    defaultWidth: LEFT_SIDEBAR_DEFAULT_WIDTH,
    minWidth: LEFT_SIDEBAR_MIN_WIDTH,
    maxWidth: LEFT_SIDEBAR_MAX_WIDTH,
    side: "left",
    minCenterWidth: 520,
    collapsed,
    collapsedWidth: LEFT_SIDEBAR_COLLAPSED_WIDTH,
    collapseThreshold: LEFT_SIDEBAR_COLLAPSE_THRESHOLD,
    expandThreshold: LEFT_SIDEBAR_EXPAND_THRESHOLD,
    onAutoCollapse: () => setSidebarCollapsed(true),
    onAutoExpand: () => setSidebarCollapsed(false),
  });
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [threadTitles, setThreadTitles] = useState<Record<string, string>>(() => loadThreadTitles());
  const [deleteTarget, setDeleteTarget] = useState<{ threadId: string; title: string } | null>(null);
  const [deletingThread, setDeletingThread] = useState(false);

  const activeThreadId = useMemo(() => {
    if (pathname !== "/workbench") return null;
    return new URLSearchParams(search).get("thread");
  }, [pathname, search]);

  useEffect(() => {
    setMobileMenuOpen(false);
  }, [pathname, search]);

  useEffect(() => {
    const syncTitles = () => setThreadTitles(loadThreadTitles());
    window.addEventListener(THREAD_TITLES_EVENT, syncTitles);
    window.addEventListener("storage", syncTitles);
    return () => {
      window.removeEventListener(THREAD_TITLES_EVENT, syncTitles);
      window.removeEventListener("storage", syncTitles);
    };
  }, []);

  const toggleSidebar = () => {
    setSidebarCollapsed(!collapsed);
  };

  const healthQuery = useQuery({
    queryKey: ["health"],
    queryFn: fetchHealth,
    refetchInterval: 30_000,
    retry: 1,
  });

  const settingsQuery = useQuery({
    queryKey: ["settings"],
    queryFn: getSettings,
    staleTime: 60_000,
    retry: 1,
  });

  const tasksQuery = useQuery({
    queryKey: ["tasks", "list"],
    queryFn: () => listTasks({ limit: 50, offset: 0 }),
    refetchInterval: 5000,
    retry: 1,
  });

  const draftPlaybooksQuery = useQuery({
    queryKey: ["playbooks", "draft-badge"],
    queryFn: () => listPlaybooks({ status: "DRAFT" }),
    refetchInterval: 60_000,
    retry: 1,
  });

  const draftRuleCount = draftPlaybooksQuery.data?.length ?? 0;

  const threadList = useMemo(() => {
    const map = new Map<string, { task: TaskSummaryResponse; firstQuery: string | null }>();
    for (const item of tasksQuery.data?.items ?? []) {
      const tid = item.thread_id || item.id;
      const existing = map.get(tid);
      if (!existing) {
        map.set(tid, { task: item, firstQuery: item.query ?? null });
      } else if (item.query) {
        existing.firstQuery = item.query;
      }
    }
    return Array.from(map.entries()).map(([tid, info]) => ({
      threadId: tid,
      task: info.task,
      firstQuery: info.firstQuery,
    }));
  }, [tasksQuery.data]);

  const runningCount = useMemo(
    () =>
      (tasksQuery.data?.items ?? []).filter(
        (t) => t.status === "PENDING" || t.status === "RUNNING" || t.status === "CANCELLING",
      ).length,
    [tasksQuery.data],
  );

  const isHealthy = healthQuery.data?.status === "UP";
  const needsOnboarding = Boolean(settingsQuery.data?.needs_onboarding);
  const showOnboardingModal =
    needsOnboarding && !onboardingDismissed && pathname !== "/settings" && Boolean(settingsQuery.data);

  const statusDotClass = !isHealthy ? "bg-bull" : needsOnboarding ? "bg-amber" : "bg-bear";
  const serviceStatusText = !isHealthy ? "服务异常" : "服务正常";

  const handleNewConversation = () => {
    setMobileMenuOpen(false);
    navigate("/workbench", { state: { newChatNonce: Date.now() } });
  };

  const handleSelectThread = (threadId: string) => {
    setMobileMenuOpen(false);
    navigate(`/workbench?thread=${encodeURIComponent(threadId)}`);
  };

  const handleConfirmDeleteThread = async () => {
    if (!deleteTarget || deletingThread) return;
    const tid = deleteTarget.threadId;
    setDeletingThread(true);
    try {
      await deleteThread(tid);
      setThreadTitles(removeThreadTitle(tid));
      queryClient.removeQueries({ queryKey: ["threads", "messages", tid] });
      await queryClient.invalidateQueries({ queryKey: ["tasks"] });
      if (activeThreadId === tid) {
        navigate("/workbench", { replace: true, state: { newChatNonce: Date.now() } });
      }
      setDeleteTarget(null);
    } finally {
      setDeletingThread(false);
    }
  };

  const isNewChatActive = pathname === "/workbench" && !activeThreadId;

  const renderSidebarContent = (isCompact: boolean, isDrawer = false) => (
    <div className="flex h-full select-none flex-col">
      {/* 1. 品牌与折叠开关 */}
      <div className="flex h-14 shrink-0 items-center px-2">
        <button
          type="button"
          onClick={isCompact ? toggleSidebar : handleNewConversation}
          aria-label={isCompact ? "展开侧边栏" : "FinArbiter"}
          className={`group relative flex h-9 min-w-0 items-center rounded-lg transition-colors duration-150 ${
            isCompact ? "w-10 hover:bg-hover" : "flex-1 pr-2"
          }`}
        >
          <span className="relative grid h-9 w-10 shrink-0 place-items-center">
            <BrandLogo
              size={26}
              className={`shrink-0 transition-opacity duration-150 ${
                isCompact ? "group-hover:opacity-0" : ""
              }`}
            />
            {isCompact && (
              <PanelLeftOpen
                className="absolute h-4 w-4 text-primary opacity-0 transition-opacity duration-150 group-hover:opacity-100"
                strokeWidth={1.5}
              />
            )}
          </span>
          <span
            className={`overflow-hidden whitespace-nowrap text-left text-base font-semibold leading-none text-primary transition-opacity duration-150 ${
              isCompact ? "w-0 opacity-0" : "ml-1 flex-1 opacity-100"
            }`}
          >
            Fin<span className="text-accent">Arbiter</span>
          </span>
          {isCompact && (
            <span className="nav-tooltip popover-surface pointer-events-none absolute left-12 top-1/2 z-50 whitespace-nowrap rounded-lg px-2.5 py-1.5 text-xs font-medium text-primary">
              展开侧边栏
            </span>
          )}
        </button>

        {!isCompact && (
          <button
            type="button"
            onClick={toggleSidebar}
            aria-label="收起侧边栏"
            title="收起侧边栏"
            className="hidden h-8 w-8 shrink-0 place-items-center rounded-lg text-muted transition-colors duration-150 hover:bg-hover hover:text-primary lg:grid"
          >
            <PanelLeftClose className="h-4 w-4" strokeWidth={1.5} />
          </button>
        )}
      </div>

      {/* 2. 新对话 + 核心导航 */}
      <div className="shrink-0 space-y-1 px-2 pb-2">
        <button
          type="button"
          onClick={handleNewConversation}
          aria-label="新对话"
          className={`group relative mb-2 flex h-9 w-full items-center rounded-lg border text-sm font-medium transition-[background-color,border-color,color] duration-150 ${
            isNewChatActive
              ? "border-subtle bg-surface-2 text-primary"
              : "border-subtle bg-surface text-secondary hover:border-strong hover:bg-hover hover:text-primary"
          }`}
        >
          {isNewChatActive && !isCompact && (
            <span
              aria-hidden="true"
              className="absolute top-2 bottom-2 left-0 w-0.5 rounded-r bg-accent"
            />
          )}
          <span className="grid h-9 w-10 shrink-0 place-items-center">
            <SquarePen
              className={`h-4 w-4 ${isNewChatActive ? "text-accent" : "text-muted group-hover:text-primary"}`}
              strokeWidth={1.5}
            />
          </span>
          <span
            className={`overflow-hidden whitespace-nowrap text-left transition-opacity duration-150 ${
              isCompact ? "w-0 opacity-0" : "flex-1 pr-3 opacity-100"
            }`}
          >
            新对话
          </span>
          {isCompact && (
            <span className="nav-tooltip popover-surface pointer-events-none absolute left-12 top-1/2 z-50 whitespace-nowrap rounded-lg px-2.5 py-1.5 text-xs font-medium text-primary">
              新对话
            </span>
          )}
        </button>

        <nav aria-label="主工作区导航" className="space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                aria-label={item.label}
                className={({ isActive }) => {
                  const active =
                    isActive || (item.to === "/archives" && pathname.startsWith("/reports"));
                  return `group relative flex h-9 w-full items-center rounded-lg text-sm font-medium transition-[background-color,color] duration-150 ${
                    active
                      ? "bg-surface-2 text-primary"
                      : "text-secondary hover:bg-hover hover:text-primary"
                  }`;
                }}
              >
                {({ isActive }) => {
                  const active =
                    isActive || (item.to === "/archives" && pathname.startsWith("/reports"));
                  return (
                    <>
                      {active && !isCompact && (
                        <span
                          aria-hidden="true"
                          className="absolute top-2 bottom-2 left-0 w-0.5 rounded-r bg-accent"
                        />
                      )}
                      <span className="relative grid h-9 w-10 shrink-0 place-items-center">
                        <Icon
                          className={`h-4 w-4 ${
                            active ? "text-accent" : "text-muted group-hover:text-primary"
                          }`}
                          strokeWidth={1.5}
                        />
                        {isCompact && item.to === "/memory" && draftRuleCount > 0 && (
                          <span
                            aria-hidden="true"
                            className="absolute top-2 right-2.5 h-1.5 w-1.5 rounded-full bg-accent"
                          />
                        )}
                      </span>
                      <span
                        className={`flex items-center justify-between gap-2 overflow-hidden whitespace-nowrap transition-opacity duration-150 ${
                          isCompact ? "w-0 opacity-0" : "flex-1 pr-3 opacity-100"
                        }`}
                      >
                        <span>{item.label}</span>
                        {item.to === "/memory" && draftRuleCount > 0 && (
                          <span
                            title={`${draftRuleCount} 条待审批投资准则草案`}
                            className="mono text-xs text-muted"
                          >
                            {draftRuleCount}
                          </span>
                        )}
                      </span>
                      {isCompact && (
                        <span className="nav-tooltip popover-surface pointer-events-none absolute left-12 top-1/2 z-50 whitespace-nowrap rounded-lg px-2.5 py-1.5 text-xs font-medium text-primary">
                          {item.to === "/memory" && draftRuleCount > 0
                            ? `${item.label}（${draftRuleCount} 条待审批）`
                            : item.label}
                        </span>
                      )}
                    </>
                  );
                }}
              </NavLink>
            );
          })}
        </nav>
      </div>

      {/* 3. 对话历史 */}
      <div
        aria-hidden={isCompact}
        className={`min-h-0 flex-1 overflow-hidden border-t transition-[opacity,border-color] duration-150 ${
          isCompact
            ? "pointer-events-none border-transparent opacity-0"
            : "border-subtle opacity-100"
        }`}
      >
        <div
          className="flex h-full flex-col pt-6"
          style={isDrawer ? { width: "100%" } : { width: `${sidebarWidth}px` }}
        >
          <div className="flex shrink-0 items-center justify-between px-4 pb-2 text-xs font-medium text-muted">
            <span>对话历史</span>
            {runningCount > 0 && (
              <span className="mono text-xs text-accent">{runningCount} 运行中</span>
            )}
          </div>

          <div className="min-h-0 flex-1 space-y-1 overflow-y-auto px-2 pb-2">
            {threadList.length === 0 ? (
              <div className="px-3 py-6 text-center text-xs text-muted">暂无历史对话</div>
            ) : (
              threadList.map(({ threadId, task, firstQuery }) => {
                const selected = activeThreadId === threadId;
                const displayTitle = threadTitles[threadId] || firstQuery || "对话记录";
                const isItemActive =
                  task.status === "PENDING" ||
                  task.status === "RUNNING" ||
                  task.status === "CANCELLING";
                const updatedAt = task.completed_at ?? task.started_at ?? task.created_at;

                return (
                  <div
                    key={threadId}
                    className={`group relative flex h-8 items-center gap-2 rounded-lg px-3 transition-colors duration-150 ${
                      selected ? "bg-surface-2" : "hover:bg-hover"
                    }`}
                  >
                    {selected && (
                      <span
                        aria-hidden="true"
                        className="absolute top-1.5 bottom-1.5 left-0 w-0.5 rounded-r bg-accent"
                      />
                    )}
                    <button
                      type="button"
                      tabIndex={isCompact ? -1 : 0}
                      onClick={() => handleSelectThread(threadId)}
                      title={displayTitle}
                      className="min-w-0 flex-1 text-left"
                    >
                      <div
                        className={`truncate text-xs ${
                          selected
                            ? "font-medium text-primary"
                            : "text-secondary group-hover:text-primary"
                        }`}
                      >
                        {displayTitle}
                      </div>
                    </button>

                    <div className="flex shrink-0 items-center justify-end">
                      <span className="flex items-center gap-1 whitespace-nowrap group-hover:hidden">
                        {isItemActive ? (
                          <Loader2
                            aria-label="运行中"
                            className="h-3.5 w-3.5 shrink-0 animate-spin text-accent"
                            strokeWidth={1.5}
                          />
                        ) : (
                          <span className="mono whitespace-nowrap text-xs text-muted">
                            {formatRelativeTime(updatedAt)}
                          </span>
                        )}
                      </span>

                      <button
                        type="button"
                        tabIndex={isCompact ? -1 : 0}
                        onClick={(e) => {
                          e.stopPropagation();
                          setDeleteTarget({ threadId, title: displayTitle });
                        }}
                        title="删除对话"
                        aria-label={`删除对话 ${displayTitle}`}
                        className="hidden h-6 w-6 place-items-center rounded text-muted transition-colors duration-150 hover:bg-bull-soft hover:text-bull group-hover:grid"
                      >
                        <Trash2 className="h-3.5 w-3.5" strokeWidth={1.5} />
                      </button>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>
      </div>

      {/* 4. 底部固定区：主题切换 + 系统设置 */}
      <div className="shrink-0 space-y-1 border-t border-subtle px-2 py-2">
        <button
          type="button"
          onClick={(e) => {
            toggleTheme();
            if (e.detail > 0) e.currentTarget.blur();
          }}
          aria-label={theme === "light" ? "切换至深色主题" : "切换至浅色主题"}
          className="group relative flex h-9 w-full items-center rounded-lg text-sm font-medium text-secondary transition-colors duration-150 hover:bg-hover hover:text-primary"
        >
          <span className="grid h-9 w-10 shrink-0 place-items-center">
            {theme === "light" ? (
              <Moon className="h-4 w-4 text-muted group-hover:text-primary" strokeWidth={1.5} />
            ) : (
              <Sun className="h-4 w-4 text-muted group-hover:text-primary" strokeWidth={1.5} />
            )}
          </span>
          <span
            className={`overflow-hidden whitespace-nowrap text-left transition-opacity duration-150 ${
              isCompact ? "w-0 opacity-0" : "flex-1 pr-3 opacity-100"
            }`}
          >
            {theme === "light" ? "深色主题" : "浅色主题"}
          </span>
          {isCompact && (
            <span className="nav-tooltip popover-surface pointer-events-none absolute left-12 top-1/2 z-50 whitespace-nowrap rounded-lg px-2.5 py-1.5 text-xs font-medium text-primary">
              {theme === "light" ? "深色主题" : "浅色主题"}
            </span>
          )}
        </button>

        <NavLink
          to="/settings"
          aria-label="系统设置"
          className={({ isActive }) =>
            `group relative flex h-9 w-full items-center rounded-lg text-sm font-medium transition-colors duration-150 ${
              isActive
                ? "bg-surface-2 text-primary"
                : "text-secondary hover:bg-hover hover:text-primary"
            }`
          }
        >
          {({ isActive }) => (
            <>
              {isActive && !isCompact && (
                <span
                  aria-hidden="true"
                  className="absolute top-2 bottom-2 left-0 w-0.5 rounded-r bg-accent"
                />
              )}
              <span className="relative grid h-9 w-10 shrink-0 place-items-center">
                <Settings
                  className={`h-4 w-4 ${isActive ? "text-accent" : "text-muted group-hover:text-primary"}`}
                  strokeWidth={1.5}
                />
                {isCompact && (
                  <span
                    className={`absolute top-2 right-2 h-1.5 w-1.5 rounded-full ${statusDotClass}`}
                  />
                )}
              </span>

              <span
                className={`flex min-w-0 items-center justify-between gap-2 overflow-hidden whitespace-nowrap transition-opacity duration-150 ${
                  isCompact ? "w-0 opacity-0" : "flex-1 pr-3 opacity-100"
                }`}
              >
                <span className="truncate">系统设置</span>
                {needsOnboarding ? (
                  <span className="shrink-0 text-xs font-medium text-bull">待配模型</span>
                ) : (
                  <span className="flex shrink-0 items-center gap-1.5 text-xs font-normal text-muted">
                    <span className={`h-1.5 w-1.5 rounded-full ${statusDotClass}`} />
                    <span>{serviceStatusText}</span>
                  </span>
                )}
              </span>

              {isCompact && (
                <span className="nav-tooltip popover-surface pointer-events-none absolute left-12 top-1/2 z-50 whitespace-nowrap rounded-lg px-2.5 py-1.5 text-xs font-medium text-primary">
                  {needsOnboarding ? "系统设置 · 待配模型" : `系统设置 · ${serviceStatusText}`}
                </span>
              )}
            </>
          )}
        </NavLink>
      </div>
    </div>
  );

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-canvas text-primary lg:flex-row">
      {/* 移动端顶栏 */}
      <header className="z-30 flex h-12 shrink-0 items-center justify-between border-b border-subtle bg-sidebar px-3 lg:hidden">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setMobileMenuOpen(true)}
            aria-label="打开导航菜单"
            className="grid h-8 w-8 place-items-center rounded-lg text-secondary hover:bg-hover hover:text-primary"
          >
            <Menu className="h-4 w-4" strokeWidth={1.5} />
          </button>
          <span className="text-sm font-semibold text-primary">
            Fin<span className="text-accent">Arbiter</span>
          </span>
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={handleNewConversation}
            aria-label="新对话"
            className="grid h-8 w-8 place-items-center rounded-lg text-secondary hover:bg-hover hover:text-primary"
          >
            <SquarePen className="h-4 w-4" strokeWidth={1.5} />
          </button>
          <button
            type="button"
            onClick={toggleTheme}
            aria-label={theme === "light" ? "切换至深色主题" : "切换至浅色主题"}
            className="grid h-8 w-8 place-items-center rounded-lg text-secondary hover:bg-hover hover:text-primary"
          >
            {theme === "light" ? (
              <Moon className="h-4 w-4" strokeWidth={1.5} />
            ) : (
              <Sun className="h-4 w-4" strokeWidth={1.5} />
            )}
          </button>
        </div>
      </header>

      {/* 桌面端统一单左侧栏 */}
      <aside
        style={{ width: collapsed ? LEFT_SIDEBAR_COLLAPSED_WIDTH : sidebarWidth }}
        className="relative z-30 hidden shrink-0 border-r border-subtle bg-sidebar lg:block"
      >
        {renderSidebarContent(collapsed)}

        <div
          role="separator"
          aria-orientation="vertical"
          aria-label={collapsed ? "向右拖动展开左侧边栏" : "调整左侧边栏宽度"}
          title={collapsed ? "向右拖动或双击展开侧边栏" : "拖动调整宽度（双击还原默认）"}
          onPointerDown={handleLeftResizeStart}
          onDoubleClick={() => {
            if (collapsed) setSidebarCollapsed(false);
            else resetLeftWidth();
          }}
          className="group absolute inset-y-0 right-0 z-40 w-2 translate-x-1/2 cursor-col-resize select-none"
        >
          <span
            aria-hidden="true"
            className={`pointer-events-none absolute inset-y-0 left-1/2 w-0.5 -translate-x-1/2 transition-colors duration-150 ${
              sidebarResizing ? "bg-accent" : "bg-transparent group-hover:bg-accent/60"
            }`}
          />
        </div>
      </aside>

      {/* 移动端滑出抽屉 */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <button
            type="button"
            aria-label="关闭导航菜单"
            onClick={() => setMobileMenuOpen(false)}
            className="fixed inset-0 bg-[var(--scrim-bg)]"
          />
          <aside className="relative z-10 flex h-full w-64 max-w-[85vw] flex-col border-r border-subtle bg-sidebar shadow-elevated">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(false)}
              aria-label="关闭侧栏"
              className="absolute top-3 right-3 z-20 grid h-8 w-8 place-items-center rounded-lg text-muted hover:bg-hover hover:text-primary"
            >
              <X className="h-4 w-4" strokeWidth={1.5} />
            </button>
            {renderSidebarContent(false, true)}
          </aside>
        </div>
      )}

      {/* 右侧主画布 */}
      <main
        className={`min-w-0 flex-1 bg-canvas ${
          pathname === "/workbench" ? "overflow-hidden" : "overflow-y-scroll"
        }`}
      >
        {children}
      </main>

      {/* 删除对话历史确认弹窗 */}
      <Modal
        open={Boolean(deleteTarget)}
        title="确认删除对话历史"
        onClose={() => {
          if (!deletingThread) setDeleteTarget(null);
        }}
        maxWidth="max-w-md"
      >
        <div className="space-y-4 text-xs leading-relaxed text-secondary">
          <p className="m-0">
            确定删除对话“<span className="font-medium text-primary">{deleteTarget?.title}</span>”吗？
          </p>
          <p className="m-0 text-muted">
            删除后将清除该会话的对话记录与任务轨迹，已归档至“投研档案”的决策报告不受影响。
          </p>
          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              disabled={deletingThread}
              onClick={() => setDeleteTarget(null)}
              className="btn-secondary rounded-lg px-4 py-2 font-medium disabled:opacity-50"
            >
              取消
            </button>
            <button
              type="button"
              disabled={deletingThread}
              onClick={() => void handleConfirmDeleteThread()}
              className="btn-danger inline-flex items-center gap-1.5 rounded-lg px-4 py-2 text-xs"
            >
              {deletingThread && <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={1.5} />}
              <span>确认删除</span>
            </button>
          </div>
        </div>
      </Modal>

      {showOnboardingModal && settingsQuery.data && (
        <OnboardingModal
          open={showOnboardingModal}
          snapshot={settingsQuery.data}
          onDismiss={() => setOnboardingDismissed(true)}
        />
      )}
    </div>
  );
}
