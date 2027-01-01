import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AppShell } from "@/components/AppShell";
import { ArchivesPage } from "@/features/archives/ArchivesPage";
import { BacktestPage } from "@/features/backtest/BacktestPage";
import { MemoryPage } from "@/features/memory/MemoryPage";
import { PortfolioPage } from "@/features/portfolio/PortfolioPage";
import { ReportPage } from "@/features/report/ReportPage";
import { SettingsPage } from "@/features/settings/SettingsPage";
import { WorkbenchPage } from "@/features/workbench/WorkbenchPage";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 10_000,
      refetchOnWindowFocus: false,
      retry: 1,
    },
  },
});

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <AppShell>
          <Routes>
            <Route path="/" element={<Navigate to="/workbench" replace />} />
            <Route path="/workbench" element={<WorkbenchPage />} />
            <Route path="/reports" element={<Navigate to="/archives" replace />} />
            <Route path="/reports/:decisionId" element={<ReportPage />} />
            <Route path="/screener" element={<Navigate to="/workbench" replace />} />
            <Route path="/portfolio" element={<PortfolioPage />} />
            <Route path="/backtest" element={<BacktestPage />} />
            <Route path="/memory" element={<MemoryPage />} />
            <Route path="/archives" element={<ArchivesPage />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="/lab" element={<Navigate to="/memory" replace />} />
            <Route path="*" element={<Navigate to="/workbench" replace />} />
          </Routes>
        </AppShell>
      </BrowserRouter>
    </QueryClientProvider>
  );
}
export default App;
