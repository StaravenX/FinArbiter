import { useEffect, useMemo, useRef, useState, type ClipboardEvent, type FormEvent } from "react";
import { useLocation, useNavigate, useSearchParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  ArrowUpRight,
  Calendar,
  Check,
  ChevronDown,
  FileSearch,
  ImagePlus,
  Layers,
  Loader2,
  Plus,
  ReceiptText,
  RefreshCw,
  RotateCcw,
  Settings2,
  ShieldAlert,
  Trash2,
  X,
} from "lucide-react";
import {
  createAccount,
  deleteAccount,
  getAccountEntries,
  getAccountEquityCurve,
  getAccountSnapshot,
  getAccountValuation,
  getPitBenchmarkSeries,
  getPortfolioQuoteHint,
  listAccounts,
  listDecisionArchives,
  parsePortfolioEntries,
  recordAccountEntries,
  updateAccount,
} from "@/api/endpoints";
import type {
  AccountFeeConfig,
  AccountMode,
  AccountResponse,
  AccountValuationPosition,
  CandidateDecisionOption,
  DailyEquityPoint,
  DecisionArchiveSummary,
  LedgerEntryCreateRequest,
  LedgerEntryKind,
  LedgerEntryResponse,
  ParsedEntryDraft,
  PitBenchmarkKey,
  QuoteHintResponse,
} from "@/api/types";
import { LedgerKindBadge } from "@/components/Badges";
import { EquityChart } from "@/components/EquityChart";
import { EmptyState, ErrorBanner, Modal, Select, Spinner } from "@/components/UiPrimitives";
import { NumberTicker, SlidingTabs } from "@/components/VisualEffects";
import {
  ACCOUNT_MODE_LABEL,
  BENCHMARK_OPTIONS,
  formatDateShort,
  formatDateTime,
  formatMoney,
  formatNumber,
  formatPct,
  RATING_META,
} from "@/lib/format";
import {
  extractClipboardImages,
  prepareImageFile,
  type PreparedImage,
} from "@/lib/imageUpload";
import { getChartPalette, useTheme } from "@/lib/theme";

type EntryFilter = "ALL" | "TRADE" | "CASH" | "OTHER";

const ENTRY_FILTER_OPTIONS = [
  { value: "ALL" as const, label: "全部" },
  { value: "TRADE" as const, label: "买卖交易" },
  { value: "CASH" as const, label: "出入金" },
  { value: "OTHER" as const, label: "期初/作废" },
];

const CURVE_RANGE_OPTIONS = [
  { value: "30", label: "近 1 月" },
  { value: "90", label: "近 3 月" },
  { value: "180", label: "近 6 月" },
  { value: "0", label: "全部" },
] as const;

function formatDecisionOptionLabel(
  item: Pick<CandidateDecisionOption, "rating" | "completed_at" | "id">,
  isRecommended = false,
): string {
  const ratingText =
    RATING_META[item.rating as keyof typeof RATING_META]?.label ?? item.rating;
  const dateText = item.completed_at ? formatDateShort(item.completed_at) : item.id.slice(0, 8);
  return `${isRecommended ? "[推荐] " : ""}${ratingText} · ${dateText}`;
}

function AccountSwitcher({
  accounts,
  activeAccount,
  onSelect,
  onCreate,
  onRequestDelete,
}: {
  accounts: AccountResponse[];
  activeAccount: AccountResponse | null | undefined;
  onSelect: (accountId: string) => void;
  onCreate: () => void;
  onRequestDelete: (account: AccountResponse) => void;
}) {
  const [open, setOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  return (
    <div ref={containerRef} className="relative">
      <button
        type="button"
        role="combobox"
        aria-expanded={open}
        aria-haspopup="listbox"
        aria-label="切换或管理持仓账户"
        onClick={() => setOpen((v) => !v)}
        className={`inline-flex h-9 min-w-48 items-center justify-between gap-2 rounded-lg border bg-input px-3 text-left text-sm font-medium transition-[border-color,box-shadow,background-color] duration-150 focus:outline-none ${
          open
            ? "border-accent ring-2 ring-accent/15"
            : "border-strong hover:border-accent/50 hover:bg-surface"
        }`}
      >
        <span className={`truncate ${activeAccount ? "text-primary" : "text-muted"}`}>
          {activeAccount
            ? `${activeAccount.name}（${ACCOUNT_MODE_LABEL[activeAccount.mode]}）`
            : "暂无账户"}
        </span>
        <ChevronDown
          className={`h-4 w-4 shrink-0 text-muted transition-transform duration-150 ${
            open ? "rotate-180 text-accent" : ""
          }`}
          strokeWidth={1.5}
        />
      </button>

      {open && (
        <div
          role="listbox"
          className="popover-surface absolute top-full left-0 z-50 mt-1.5 min-w-full max-w-80 overflow-hidden rounded-xl p-1"
        >
          <div className="max-h-60 overflow-y-auto">
            {accounts.length === 0 ? (
              <div className="px-3 py-2 text-center text-xs text-muted">暂无持仓账户</div>
            ) : (
              accounts.map((acc) => {
                const isSelected = acc.id === activeAccount?.id;
                return (
                  <div
                    key={acc.id}
                    className={`group flex items-center gap-1 rounded-lg px-1 py-0.5 transition-colors duration-100 ${
                      isSelected ? "bg-accent-soft" : "hover:bg-hover"
                    }`}
                  >
                    <button
                      type="button"
                      role="option"
                      aria-selected={isSelected}
                      onClick={() => {
                        onSelect(acc.id);
                        setOpen(false);
                      }}
                      className={`flex min-w-0 flex-1 items-center rounded-md px-2 py-1.5 text-left text-sm ${
                        isSelected ? "font-medium text-accent" : "text-secondary group-hover:text-primary"
                      }`}
                    >
                      <span className="truncate">
                        {acc.name}（{ACCOUNT_MODE_LABEL[acc.mode]}）
                      </span>
                    </button>
                    <div className="relative flex h-7 w-7 shrink-0 items-center justify-center">
                      {isSelected && (
                        <Check
                          className="pointer-events-none h-3.5 w-3.5 text-accent transition-opacity duration-100 group-hover:opacity-0 group-focus-within:opacity-0"
                          strokeWidth={2}
                        />
                      )}
                      <button
                        type="button"
                        aria-label={`删除账户 ${acc.name}`}
                        title={`删除账户 ${acc.name}`}
                        onClick={(e) => {
                          e.stopPropagation();
                          setOpen(false);
                          onRequestDelete(acc);
                        }}
                        className="absolute inset-0 flex items-center justify-center rounded-md text-muted opacity-0 transition-opacity duration-100 group-hover:opacity-100 group-focus-within:opacity-100 hover:bg-bull-soft hover:text-bull focus-visible:opacity-100"
                      >
                        <Trash2 className="h-3.5 w-3.5" strokeWidth={1.5} />
                      </button>
                    </div>
                  </div>
                );
              })
            )}
          </div>

          <div className="mt-1 border-t border-subtle pt-1">
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                onCreate();
              }}
              className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-xs font-medium text-accent transition-colors duration-100 hover:bg-accent-soft"
            >
              <Plus className="h-3.5 w-3.5" strokeWidth={1.75} />
              <span>新建账户</span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

const ENTRY_MODAL_TABS = [
  { value: "manual" as const, label: "快捷登记" },
  { value: "smart" as const, label: "截图 / 一句话导入" },
];

export interface PortfolioPrefillEntry {
  kind: "BUY" | "SELL";
  stock_code: string;
  price?: number | null;
  recommended_position_pct?: number | null;
  decision_id?: string | null;
  note?: string | null;
}

function toLocalDatetimeInput(date: Date): string {
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

interface FeeFormDraft {
  stockCommissionWan: string;
  stockMinCommission: string;
  stockTransferWan: string;
  stockStampWan: string;
  etfCommissionWan: string;
  etfMinCommission: string;
  etfTransferWan: string;
}

const DEFAULT_FEE_CONFIG: AccountFeeConfig = {
  stock_commission_rate: "0.00025",
  stock_min_commission: "5.00",
  stock_transfer_fee_rate: "0.00001",
  stock_stamp_tax_rate: "0.0005",
  etf_commission_rate: "0.0001",
  etf_min_commission: "5.00",
  etf_transfer_fee_rate: "0.00",
};

function isEtfCode(rawCode: string): boolean {
  const digits = rawCode.replace(/\D/g, "");
  if (digits.length !== 6) return false;
  return /^(50|51|56|58|15|16)/.test(digits);
}

function toWanString(rate: string | number | undefined, fallback: number): string {
  const num = Number(rate);
  const val = Number.isFinite(num) ? num * 10000 : fallback;
  return String(Number(val.toFixed(4)));
}

function feeConfigToDraft(cfg?: AccountFeeConfig | null): FeeFormDraft {
  const src = cfg ?? DEFAULT_FEE_CONFIG;
  return {
    stockCommissionWan: toWanString(src.stock_commission_rate, 2.5),
    stockMinCommission: String(Number(src.stock_min_commission ?? 5)),
    stockTransferWan: toWanString(src.stock_transfer_fee_rate, 0.1),
    stockStampWan: toWanString(src.stock_stamp_tax_rate, 5),
    etfCommissionWan: toWanString(src.etf_commission_rate, 1),
    etfMinCommission: String(Number(src.etf_min_commission ?? 5)),
    etfTransferWan: toWanString(src.etf_transfer_fee_rate, 0),
  };
}

function draftToFeeConfig(draft: FeeFormDraft): AccountFeeConfig {
  const parseRate = (wanStr: string, fallback: number) => {
    const n = Number(wanStr);
    const safe = Number.isFinite(n) && n >= 0 ? n : fallback;
    return (safe / 10000).toFixed(7).replace(/0+$/, "").replace(/\.$/, "") || "0";
  };
  const parseYuan = (yuanStr: string, fallback: number) => {
    const n = Number(yuanStr);
    const safe = Number.isFinite(n) && n >= 0 ? n : fallback;
    return safe.toFixed(2);
  };
  return {
    stock_commission_rate: parseRate(draft.stockCommissionWan, 2.5),
    stock_min_commission: parseYuan(draft.stockMinCommission, 5),
    stock_transfer_fee_rate: parseRate(draft.stockTransferWan, 0.1),
    stock_stamp_tax_rate: parseRate(draft.stockStampWan, 5),
    etf_commission_rate: parseRate(draft.etfCommissionWan, 1),
    etf_min_commission: parseYuan(draft.etfMinCommission, 5),
    etf_transfer_fee_rate: parseRate(draft.etfTransferWan, 0),
  };
}

function estimateTradeFees(
  kind: LedgerEntryKind,
  stockCode: string,
  priceNum: number,
  qtyNum: number,
  feeConfig?: AccountFeeConfig | null,
): string {
  if (kind !== "BUY" && kind !== "SELL") return "0";
  const turnover = priceNum * qtyNum;
  if (!Number.isFinite(turnover) || turnover <= 0) return "0";
  const cfg = feeConfig ?? DEFAULT_FEE_CONFIG;
  if (isEtfCode(stockCode)) {
    const commRate = Number(cfg.etf_commission_rate) || 0;
    const minComm = Number(cfg.etf_min_commission) || 0;
    const transRate = Number(cfg.etf_transfer_fee_rate) || 0;
    const commission = Math.max(minComm, turnover * commRate);
    const transfer = turnover * transRate;
    return (commission + transfer).toFixed(2);
  }
  const commRate = Number(cfg.stock_commission_rate) || 0;
  const minComm = Number(cfg.stock_min_commission) || 0;
  const transRate = Number(cfg.stock_transfer_fee_rate) || 0;
  const stampRate = Number(cfg.stock_stamp_tax_rate) || 0;
  const commission = Math.max(minComm, turnover * commRate);
  const transfer = turnover * transRate;
  const stamp = kind === "SELL" ? turnover * stampRate : 0;
  return (commission + transfer + stamp).toFixed(2);
}

function FeeConfigFields({
  draft,
  onChange,
}: {
  draft: FeeFormDraft;
  onChange: (next: FeeFormDraft) => void;
}) {
  return (
    <div className="space-y-3 rounded-lg border border-subtle bg-surface-2/40 p-3">
      <div>
        <div className="mb-2 text-xs font-medium text-primary">A 股股票费率</div>
        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
          <label className="block">
            <span className="mb-1 block text-[11px] text-muted">佣金（万分之）</span>
            <input
              type="number"
              min="0"
              max="100"
              step="0.01"
              value={draft.stockCommissionWan}
              onChange={(e) => onChange({ ...draft, stockCommissionWan: e.target.value })}
              className="terminal-input mono w-full rounded-md px-2.5 py-1.5 text-xs"
            />
          </label>
          <label className="block">
            <span className="mb-1 block text-[11px] text-muted">最低佣金（元）</span>
            <input
              type="number"
              min="0"
              max="100"
              step="0.1"
              value={draft.stockMinCommission}
              onChange={(e) => onChange({ ...draft, stockMinCommission: e.target.value })}
              className="terminal-input mono w-full rounded-md px-2.5 py-1.5 text-xs"
            />
          </label>
          <label className="block">
            <span className="mb-1 block text-[11px] text-muted">过户费（万分之）</span>
            <input
              type="number"
              min="0"
              max="100"
              step="0.01"
              value={draft.stockTransferWan}
              onChange={(e) => onChange({ ...draft, stockTransferWan: e.target.value })}
              className="terminal-input mono w-full rounded-md px-2.5 py-1.5 text-xs"
            />
          </label>
          <label className="block">
            <span className="mb-1 block text-[11px] text-muted">卖出印花税（万分之）</span>
            <input
              type="number"
              min="0"
              max="100"
              step="0.1"
              value={draft.stockStampWan}
              onChange={(e) => onChange({ ...draft, stockStampWan: e.target.value })}
              className="terminal-input mono w-full rounded-md px-2.5 py-1.5 text-xs"
            />
          </label>
        </div>
      </div>

      <div className="border-t border-subtle pt-2.5">
        <div className="mb-2 flex items-center justify-between text-xs">
          <span className="font-medium text-primary">场内 ETF 费率</span>
          <span className="text-[11px] text-muted">免印花税；最低佣金填 0 即免 5</span>
        </div>
        <div className="grid grid-cols-3 gap-2.5">
          <label className="block">
            <span className="mb-1 block text-[11px] text-muted">佣金（万分之）</span>
            <input
              type="number"
              min="0"
              max="100"
              step="0.01"
              value={draft.etfCommissionWan}
              onChange={(e) => onChange({ ...draft, etfCommissionWan: e.target.value })}
              className="terminal-input mono w-full rounded-md px-2.5 py-1.5 text-xs"
            />
          </label>
          <label className="block">
            <span className="mb-1 block text-[11px] text-muted">最低佣金（元）</span>
            <input
              type="number"
              min="0"
              max="100"
              step="0.1"
              value={draft.etfMinCommission}
              onChange={(e) => onChange({ ...draft, etfMinCommission: e.target.value })}
              className="terminal-input mono w-full rounded-md px-2.5 py-1.5 text-xs"
            />
          </label>
          <label className="block">
            <span className="mb-1 block text-[11px] text-muted">过户费（万分之）</span>
            <input
              type="number"
              min="0"
              max="100"
              step="0.01"
              value={draft.etfTransferWan}
              onChange={(e) => onChange({ ...draft, etfTransferWan: e.target.value })}
              className="terminal-input mono w-full rounded-md px-2.5 py-1.5 text-xs"
            />
          </label>
        </div>
      </div>
    </div>
  );
}

// 资产分布图双主题色板（现金中性灰阶 + 首仓钴蓝 + 其余灰阶递进）
const ALLOCATION_COLORS = {
  light: {
    cash: "#D4D4D8",
    positions: ["#2563EB", "#525252", "#737373", "#8E8E93", "#A1A1AA"],
    rest: "#E4E4E7",
  },
  dark: {
    cash: "#3F3F46",
    positions: ["#3B82F6", "#A1A1A6", "#787880", "#585860", "#4A4A52"],
    rest: "#2E2E34",
  },
} as const;

function pnlColorClass(val: number | string | null | undefined): string {
  if (val === null || val === undefined || val === "") return "text-muted";
  const num = typeof val === "number" ? val : Number(val);
  if (!Number.isFinite(num) || num === 0) return "text-primary";
  return num > 0 ? "text-bull" : "text-bear";
}

export function PortfolioPage() {
  const navigate = useNavigate();
  const location = useLocation();
  const [searchParams] = useSearchParams();
  const queryClient = useQueryClient();
  const { theme } = useTheme();
  const palette = useMemo(() => getChartPalette(theme), [theme]);
  const allocColors = ALLOCATION_COLORS[theme];

  const [selectedAccountId, setSelectedAccountId] = useState<string>(
    () => searchParams.get("accountId") ?? "",
  );
  const [curveDays, setCurveDays] = useState<string>("90");
  const [selectedBenchmark, setSelectedBenchmark] = useState<PitBenchmarkKey>("csi300");
  const [asOfInput, setAsOfInput] = useState<string>("");
  const [createAccountOpen, setCreateAccountOpen] = useState(false);
  const [entryModalOpen, setEntryModalOpen] = useState(false);
  const [entryModalTab, setEntryModalTab] = useState<"manual" | "smart">("manual");
  const [hoveredSlice, setHoveredSlice] = useState<string | null>(null);
  const [entryFilter, setEntryFilter] = useState<EntryFilter>("ALL");

  useEffect(() => {
    const paramId = searchParams.get("accountId");
    if (paramId) setSelectedAccountId(paramId);
  }, [searchParams]);

  // 新建账户表单
  const [accName, setAccName] = useState("");
  const [accMode, setAccMode] = useState<AccountMode>("SIMULATION");
  const [accFeeDraft, setAccFeeDraft] = useState<FeeFormDraft>(() => feeConfigToDraft(DEFAULT_FEE_CONFIG));

  // 编辑账户费率弹窗
  const [feeModalOpen, setFeeModalOpen] = useState(false);
  const [editFeeDraft, setEditFeeDraft] = useState<FeeFormDraft>(() => feeConfigToDraft(DEFAULT_FEE_CONFIG));

  // 登记流水表单
  const [entryKind, setEntryKind] = useState<LedgerEntryKind>("BUY");
  const [entryCode, setEntryCode] = useState("");
  const [entryQty, setEntryQty] = useState("");
  const [entryPrice, setEntryPrice] = useState("");
  const [entryFees, setEntryFees] = useState("0");
  const [feesTouched, setFeesTouched] = useState(false);
  const [entryAmount, setEntryAmount] = useState("");
  const [entryDecisionId, setEntryDecisionId] = useState("");
  const [decisionUserTouched, setDecisionUserTouched] = useState(false);
  const [manualCandidateDecisions, setManualCandidateDecisions] = useState<DecisionArchiveSummary[]>([]);
  const [entryOccurredAt, setEntryOccurredAt] = useState(() => toLocalDatetimeInput(new Date()));
  const [entryNote, setEntryNote] = useState("");
  const [quoteHint, setQuoteHint] = useState<QuoteHintResponse | null>(null);
  const [loadingQuote, setLoadingQuote] = useState(false);
  const [pendingPrefillPct, setPendingPrefillPct] = useState<number | null>(null);

  // 智能文本 / 交割单 / 截图解析
  const [smartText, setSmartText] = useState("");
  const [smartImages, setSmartImages] = useState<PreparedImage[]>([]);
  const [smartImageErr, setSmartImageErr] = useState<string | null>(null);
  const smartFileInputRef = useRef<HTMLInputElement | null>(null);
  const [parsedDrafts, setParsedDrafts] = useState<ParsedEntryDraft[]>([]);
  const [draftDecisions, setDraftDecisions] = useState<Record<number, string>>({});
  const [parseWarnings, setParseWarnings] = useState<string[]>([]);
  const [autoFillInitialCash, setAutoFillInitialCash] = useState(true);

  // 一键作废弹窗
  const [voidTarget, setVoidTarget] = useState<LedgerEntryResponse | null>(null);
  const [voidReason, setVoidReason] = useState("撤销错账");

  // 删除账户确认弹窗
  const [deleteTarget, setDeleteTarget] = useState<AccountResponse | null>(null);

  const accountsQuery = useQuery({
    queryKey: ["portfolio", "accounts"],
    queryFn: listAccounts,
  });

  const accounts = accountsQuery.data ?? [];
  const activeAccountId = selectedAccountId || accounts[0]?.id || "";
  const activeAccount = accounts.find((a) => a.id === activeAccountId) ?? null;

  const asOfIso = useMemo(() => {
    if (!asOfInput) return undefined;
    const d = new Date(asOfInput);
    return Number.isNaN(d.getTime()) ? undefined : d.toISOString();
  }, [asOfInput]);

  const snapshotQuery = useQuery({
    queryKey: ["portfolio", "snapshot", activeAccountId, asOfIso],
    queryFn: () => getAccountSnapshot(activeAccountId, asOfIso),
    enabled: Boolean(activeAccountId),
  });

  const valuationQuery = useQuery({
    queryKey: ["portfolio", "valuation", activeAccountId],
    queryFn: () => getAccountValuation(activeAccountId),
    enabled: Boolean(activeAccountId && !asOfIso),
    refetchInterval: 60_000,
    staleTime: 20_000,
    retry: 1,
  });

  const entriesQuery = useQuery({
    queryKey: ["portfolio", "entries", activeAccountId],
    queryFn: () => getAccountEntries(activeAccountId),
    enabled: Boolean(activeAccountId),
  });

  const equityCurveQuery = useQuery({
    queryKey: ["portfolio", "equity-curve", activeAccountId, curveDays],
    queryFn: () => getAccountEquityCurve(activeAccountId, Number(curveDays)),
    enabled: Boolean(activeAccountId && (entriesQuery.data?.length ?? 0) > 0),
    staleTime: 60_000,
    retry: 1,
  });

  const createAccountMut = useMutation({
    mutationFn: () =>
      createAccount({
        name: accName.trim(),
        mode: accMode,
        fee_config: draftToFeeConfig(accFeeDraft),
      }),
    onSuccess: (created) => {
      setSelectedAccountId(created.id);
      setAccName("");
      setAccFeeDraft(feeConfigToDraft(DEFAULT_FEE_CONFIG));
      setCreateAccountOpen(false);
      void queryClient.invalidateQueries({ queryKey: ["portfolio", "accounts"] });
    },
  });

  const updateAccountFeeMut = useMutation({
    mutationFn: () =>
      updateAccount(activeAccountId, {
        fee_config: draftToFeeConfig(editFeeDraft),
      }),
    onSuccess: () => {
      setFeeModalOpen(false);
      void queryClient.invalidateQueries({ queryKey: ["portfolio", "accounts"] });
    },
  });

  const deleteAccountMut = useMutation({
    mutationFn: (accountId: string) => deleteAccount(accountId),
    onSuccess: (_data, deletedId) => {
      setDeleteTarget(null);
      if (deletedId === activeAccountId) {
        setSelectedAccountId("");
        setAsOfInput("");
      }
      void queryClient.invalidateQueries({ queryKey: ["portfolio"] });
    },
  });

  const resetManualEntryForm = () => {
    setEntryCode("");
    setEntryQty("");
    setEntryPrice("");
    setEntryFees("0");
    setFeesTouched(false);
    setEntryAmount("");
    setEntryDecisionId("");
    setDecisionUserTouched(false);
    setManualCandidateDecisions([]);
    setEntryOccurredAt(toLocalDatetimeInput(new Date()));
    setEntryNote("");
    setQuoteHint(null);
    setPendingPrefillPct(null);
  };

  const recordEntryMut = useMutation({
    mutationFn: (customEntries?: LedgerEntryCreateRequest[]) => {
      const occurredIso = entryOccurredAt
        ? (() => {
            const dt = new Date(entryOccurredAt);
            return Number.isNaN(dt.getTime()) ? undefined : dt.toISOString();
          })()
        : undefined;
      const payloadEntries: LedgerEntryCreateRequest[] = customEntries ?? [
        {
          kind: entryKind,
          stock_code: isTradeKind ? entryCode.trim() || undefined : undefined,
          quantity: isTradeKind && entryQty ? Number(entryQty) : undefined,
          price: isTradeKind ? entryPrice.trim() || undefined : undefined,
          fees: isTradeKind ? entryFees.trim() || "0" : "0",
          amount: isCashKind ? entryAmount.trim() || undefined : undefined,
          decision_id: entryDecisionId.trim() || undefined,
          occurred_at: occurredIso,
          note: entryNote.trim() || undefined,
        },
      ];
      return recordAccountEntries(activeAccountId, { entries: payloadEntries });
    },
    onSuccess: () => {
      setEntryModalOpen(false);
      resetManualEntryForm();
      setSmartText("");
      setSmartImages([]);
      setSmartImageErr(null);
      setParsedDrafts([]);
      setDraftDecisions({});
      setParseWarnings([]);
      setVoidTarget(null);
      setVoidReason("撤销错账");
      void queryClient.invalidateQueries({ queryKey: ["portfolio"] });
    },
  });

  const parseEntriesMut = useMutation({
    mutationFn: ({ text, images }: { text: string; images: string[] }) =>
      parsePortfolioEntries(text, images, activeAccountId || undefined),
    onSuccess: (res) => {
      recordEntryMut.reset();
      setAutoFillInitialCash(true);
      setParsedDrafts(res.entries);
      const nextDecisions: Record<number, string> = {};
      res.entries.forEach((d, idx) => {
        if (d.suggested_decision_id) {
          nextDecisions[idx] = d.suggested_decision_id;
        }
      });
      setDraftDecisions(nextDecisions);
      setParseWarnings(res.warnings);
    },
  });

  const appendSmartImages = async (files: File[]) => {
    if (files.length === 0) return;
    setSmartImageErr(null);
    const remain = Math.max(0, 4 - smartImages.length);
    if (remain === 0) {
      setSmartImageErr("单次最多上传 4 张截图");
      return;
    }
    try {
      const prepared = await Promise.all(files.slice(0, remain).map((f) => prepareImageFile(f)));
      setSmartImages((prev) => [...prev, ...prepared].slice(0, 4));
    } catch (err) {
      setSmartImageErr(err instanceof Error ? err.message : "图片处理失败");
    }
  };

  const handleSmartPaste = (e: ClipboardEvent<HTMLTextAreaElement>) => {
    const imgs = extractClipboardImages(e);
    if (imgs.length > 0) {
      e.preventDefault();
      void appendSmartImages(imgs);
    }
  };

  const snapshot = snapshotQuery.data;
  const valuation = !asOfIso ? valuationQuery.data : undefined;
  const entries = entriesQuery.data ?? [];
  const equityCurve = equityCurveQuery.data;

  const needDynamicBenchmark = Boolean(
    equityCurve?.start_date &&
      equityCurve?.end_date &&
      selectedBenchmark !== "csi300",
  );

  const dynamicBenchmarkQuery = useQuery({
    queryKey: [
      "portfolio",
      "benchmark",
      selectedBenchmark,
      equityCurve?.start_date,
      equityCurve?.end_date,
    ],
    queryFn: () =>
      getPitBenchmarkSeries({
        benchmark: selectedBenchmark,
        start_date: equityCurve!.start_date!,
        end_date: equityCurve!.end_date!,
      }),
    enabled: needDynamicBenchmark,
    staleTime: 10 * 60 * 1000,
    retry: 1,
  });

  const selectedBenchmarkLabel = useMemo(
    () => BENCHMARK_OPTIONS.find((b) => b.value === selectedBenchmark)?.label ?? "比较基准",
    [selectedBenchmark],
  );

  const equityChartPoints = useMemo<DailyEquityPoint[]>(() => {
    if (!equityCurve?.points.length) return [];
    return equityCurve.points.map((pt) => {
      const cumRatio = pt.cum_return_pct / 100;
      const nav = 1 + cumRatio;
      return {
        trade_date: pt.trade_date,
        is_trading_day: true,
        cash: String(pt.cash),
        total_market_value: String(pt.market_value),
        total_equity: String(pt.total_equity),
        nav: nav.toFixed(4),
        daily_return: null,
        cumulative_return: cumRatio.toFixed(6),
        max_drawdown: String(pt.drawdown_pct / 100),
        realized_pnl: "0",
        unrealized_pnl: null,
        fees: "0",
        has_valuation_gap: false,
        gap_reason: null,
      };
    });
  }, [equityCurve]);

  const {
    displayedBenchmarkReturns,
    displayedBenchmarkReturnPct,
    displayedExcessReturnPct,
  } = useMemo(() => {
    if (!equityCurve?.points.length) {
      return {
        displayedBenchmarkReturns: [] as Array<number | null>,
        displayedBenchmarkReturnPct: null as number | null,
        displayedExcessReturnPct: null as number | null,
      };
    }

    if (selectedBenchmark === "csi300") {
      return {
        displayedBenchmarkReturns: equityCurve.points.map((pt) => pt.benchmark_return_pct),
        displayedBenchmarkReturnPct: equityCurve.benchmark_return_pct,
        displayedExcessReturnPct: equityCurve.excess_return_pct,
      };
    }

    const benchPoints = dynamicBenchmarkQuery.data?.points;
    if (!benchPoints || benchPoints.length === 0) {
      return {
        displayedBenchmarkReturns: equityCurve.points.map(() => null),
        displayedBenchmarkReturnPct: null,
        displayedExcessReturnPct: null,
      };
    }

    const navByDate = new Map(benchPoints.map((p) => [p.trade_date, p.nav]));
    let baseNav: number | null = null;
    let lastRawNav: number | null = null;
    const returns: Array<number | null> = equityCurve.points.map((pt) => {
      const raw = navByDate.get(pt.trade_date);
      if (raw != null && Number.isFinite(raw) && raw > 0) {
        lastRawNav = raw;
        if (baseNav === null) baseNav = raw;
      }
      if (baseNav == null || lastRawNav == null) return null;
      return Number(((lastRawNav / baseNav - 1) * 100).toFixed(2));
    });

    const finalBench = returns[returns.length - 1] ?? null;
    const excess =
      equityCurve.total_return_pct != null && finalBench != null
        ? Number((equityCurve.total_return_pct - finalBench).toFixed(2))
        : null;

    return {
      displayedBenchmarkReturns: returns,
      displayedBenchmarkReturnPct: finalBench,
      displayedExcessReturnPct: excess,
    };
  }, [equityCurve, selectedBenchmark, dynamicBenchmarkQuery.data]);

  const activeRiskAlerts = useMemo(
    () => (valuation?.positions ?? []).filter((p) => Boolean(p.risk_alert_level)),
    [valuation?.positions],
  );

  const valuationMap = useMemo(() => {
    const map = new Map<string, AccountValuationPosition>();
    for (const p of valuation?.positions ?? []) {
      map.set(p.stock_code, p);
    }
    return map;
  }, [valuation?.positions]);

  const hasLiveValuation = Boolean(
    valuation &&
      valuation.valuation_complete &&
      valuation.total_equity != null &&
      valuation.total_market_value != null,
  );

  const cashNum = Number(snapshot?.cash ?? 0);
  const totalCostNum = useMemo(
    () => (snapshot?.positions ?? []).reduce((sum, p) => sum + Number(p.remaining_total_cost), 0),
    [snapshot?.positions],
  );
  const bookEquityNum = cashNum + totalCostNum;
  const displayMarketValue = hasLiveValuation
    ? Number(valuation!.total_market_value)
    : totalCostNum;
  const displayEquity = hasLiveValuation ? Number(valuation!.total_equity) : bookEquityNum;
  const liveUnrealizedPnl =
    hasLiveValuation && valuation?.total_unrealized_pnl != null
      ? Number(valuation.total_unrealized_pnl)
      : null;
  const liveUnrealizedPct =
    hasLiveValuation && valuation?.total_unrealized_pnl_pct != null
      ? Number(valuation.total_unrealized_pnl_pct)
      : null;
  const latestQuoteDate = useMemo(() => {
    const dates = (valuation?.positions ?? [])
      .map((p) => p.trade_date)
      .filter((d): d is string => Boolean(d));
    if (dates.length === 0) return null;
    return dates.sort().at(-1) ?? null;
  }, [valuation?.positions]);

  const realizedPnlNum = Number(snapshot?.total_realized_pnl ?? 0);
  const positionRatioPct = displayEquity > 0 ? (displayMarketValue / displayEquity) * 100 : 0;
  const cashRatioPct = displayEquity > 0 ? (cashNum / displayEquity) * 100 : 0;

  const getPositionWeightValue = (stockCode: string, fallbackCost: string) => {
    const v = valuationMap.get(stockCode);
    if (hasLiveValuation && v?.market_value != null) return Number(v.market_value);
    return Number(fallbackCost);
  };

  // 持仓色标映射，保证甜甜圈图与明细行颜色一致
  const positionColorMap = useMemo(() => {
    const map = new Map<string, string>();
    const sorted = [...(snapshot?.positions ?? [])].sort(
      (a, b) =>
        getPositionWeightValue(b.stock_code, b.remaining_total_cost) -
        getPositionWeightValue(a.stock_code, a.remaining_total_cost),
    );
    sorted.forEach((pos, idx) => {
      map.set(
        pos.stock_code,
        idx < 5 ? allocColors.positions[idx] : allocColors.rest,
      );
    });
    return map;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [snapshot?.positions, valuationMap, hasLiveValuation, allocColors]);

  // 甜甜圈分片（可用现金 + Top 5 持仓 + 其余持仓）
  const donutSlices = useMemo(() => {
    if (!snapshot || displayEquity <= 0) return [];
    const sorted = [...snapshot.positions].sort(
      (a, b) =>
        getPositionWeightValue(b.stock_code, b.remaining_total_cost) -
        getPositionWeightValue(a.stock_code, a.remaining_total_cost),
    );
    const items: Array<{ label: string; amount: number; color: string }> = [
      { label: "可用现金", amount: cashNum, color: allocColors.cash },
    ];
    sorted.slice(0, 5).forEach((pos, idx) => {
      items.push({
        label: pos.stock_code,
        amount: getPositionWeightValue(pos.stock_code, pos.remaining_total_cost),
        color: allocColors.positions[idx % allocColors.positions.length],
      });
    });
    const rest = sorted
      .slice(5)
      .reduce((s, p) => s + getPositionWeightValue(p.stock_code, p.remaining_total_cost), 0);
    if (rest > 0) {
      items.push({
        label: `其余 ${sorted.length - 5} 只`,
        amount: rest,
        color: allocColors.rest,
      });
    }
    return items.filter((i) => i.amount > 0);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [snapshot, displayEquity, cashNum, valuationMap, hasLiveValuation, allocColors]);

  const reversedEntryIds = useMemo(() => {
    const set = new Set<string>();
    for (const e of entries) {
      if (e.kind === "REVERSAL" && e.reverses_entry_id) {
        set.add(e.reverses_entry_id);
      }
    }
    return set;
  }, [entries]);

  const filteredEntries = useMemo(() => {
    if (entryFilter === "ALL") return entries;
    if (entryFilter === "TRADE") {
      return entries.filter((e) => e.kind === "BUY" || e.kind === "SELL");
    }
    if (entryFilter === "CASH") {
      return entries.filter((e) => e.kind === "DEPOSIT" || e.kind === "WITHDRAW");
    }
    return entries.filter((e) => e.kind === "OPENING_POSITION" || e.kind === "REVERSAL");
  }, [entries, entryFilter]);

  const activeSliceObj = useMemo(
    () => donutSlices.find((s) => s.label === hoveredSlice) ?? null,
    [donutSlices, hoveredSlice],
  );

  // 接收来自裁决报告或工作台的「一键记账」预填指令
  useEffect(() => {
    const prefill = (location.state as { prefillEntry?: PortfolioPrefillEntry } | null)?.prefillEntry;
    if (!prefill) return;
    setEntryModalTab("manual");
    setEntryKind(prefill.kind);
    setEntryCode(prefill.stock_code);
    setEntryPrice(prefill.price != null && prefill.price > 0 ? prefill.price.toFixed(2) : "");
    setEntryQty("");
    setEntryFees("0");
    setFeesTouched(false);
    setEntryAmount("");
    setEntryDecisionId(prefill.decision_id ?? "");
    setDecisionUserTouched(Boolean(prefill.decision_id));
    setEntryOccurredAt(toLocalDatetimeInput(new Date()));
    setEntryNote(prefill.note ?? "");
    setPendingPrefillPct(prefill.recommended_position_pct ?? null);
    setEntryModalOpen(true);
    navigate(location.pathname + location.search, { replace: true, state: null });
  }, [location.pathname, location.search, location.state, navigate]);

  // 预填建议仓位百分比时，在账户快照加载完成后自动换算 100 股整手数量
  useEffect(() => {
    if (pendingPrefillPct == null || pendingPrefillPct <= 0 || !entryModalOpen) return;
    const priceNum = Number(entryPrice);
    if (!Number.isFinite(priceNum) || priceNum <= 0) return;
    if (entryKind === "BUY" && bookEquityNum > 0) {
      const targetBudget = Math.min(cashNum, (bookEquityNum * pendingPrefillPct) / 100);
      const lots = Math.floor(targetBudget / priceNum / 100);
      if (lots > 0) {
        const qty = lots * 100;
        setEntryQty(String(qty));
        setEntryFees(estimateTradeFees("BUY", entryCode, priceNum, qty, activeAccount?.fee_config));
      }
      setPendingPrefillPct(null);
    }
  }, [pendingPrefillPct, entryModalOpen, entryKind, entryCode, entryPrice, bookEquityNum, cashNum, activeAccount?.fee_config]);

  // 输入 6 位代码后自动拉取最新参考价、标的名称与同代码研判档案
  useEffect(() => {
    if (!entryModalOpen || entryModalTab !== "manual") return;
    if (entryKind !== "BUY" && entryKind !== "SELL" && entryKind !== "OPENING_POSITION") {
      setQuoteHint(null);
      setManualCandidateDecisions([]);
      return;
    }
    const clean = entryCode.trim().replace(/\.(SH|SZ|BJ)$/i, "");
    if (!/^\d{6}$/.test(clean)) {
      setQuoteHint(null);
      setManualCandidateDecisions([]);
      return;
    }
    let cancelled = false;
    setLoadingQuote(true);
    const timer = window.setTimeout(() => {
      void getPortfolioQuoteHint(clean)
        .then((hint) => {
          if (cancelled) return;
          setQuoteHint(hint);
          if (hint.latest_price && !entryPrice.trim()) {
            setEntryPrice(Number(hint.latest_price).toFixed(isEtfCode(clean) ? 3 : 2));
          }
        })
        .catch(() => {
          if (!cancelled) setQuoteHint(null);
        })
        .finally(() => {
          if (!cancelled) setLoadingQuote(false);
        });

      if (entryKind === "BUY" || entryKind === "SELL") {
        void listDecisionArchives({ stock_code: clean, limit: 10 })
          .then((list) => {
            if (cancelled) return;
            setManualCandidateDecisions(list);
            if (!decisionUserTouched && list.length > 0) {
              setEntryDecisionId(list[0].id);
            } else if (
              entryDecisionId &&
              list.every((item) => item.id !== entryDecisionId) &&
              !decisionUserTouched
            ) {
              setEntryDecisionId("");
            }
          })
          .catch(() => {
            if (!cancelled) setManualCandidateDecisions([]);
          });
      } else {
        setManualCandidateDecisions([]);
      }
    }, 320);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [entryCode, entryKind, entryModalOpen, entryModalTab]);

  // 单价、股数或代码变化时按账户自定义费率自动估算交易费用
  useEffect(() => {
    if (feesTouched) return;
    const p = Number(entryPrice);
    const q = Number(entryQty);
    if ((entryKind === "BUY" || entryKind === "SELL") && p > 0 && q > 0) {
      setEntryFees(estimateTradeFees(entryKind, entryCode, p, q, activeAccount?.fee_config));
    } else if (entryKind === "OPENING_POSITION") {
      setEntryFees("0");
    }
  }, [entryKind, entryCode, entryPrice, entryQty, feesTouched, activeAccount?.fee_config]);

  const currentHoldingForEntryCode = useMemo(() => {
    const clean = entryCode.trim().replace(/\.(SH|SZ|BJ)$/i, "");
    return (snapshot?.positions ?? []).find((p) => p.stock_code === clean) ?? null;
  }, [snapshot?.positions, entryCode]);

  const applyQuickPositionRatio = (ratio: number) => {
    const priceNum = Number(entryPrice);
    if (entryKind === "BUY") {
      if (!Number.isFinite(priceNum) || priceNum <= 0 || cashNum <= 0) return;
      const budget = cashNum * ratio;
      const qty = Math.floor(budget / priceNum / 100) * 100;
      if (qty > 0) {
        setEntryQty(String(qty));
        setFeesTouched(false);
      }
      return;
    }
    if (entryKind === "SELL" && currentHoldingForEntryCode) {
      const held = currentHoldingForEntryCode.quantity;
      const qty =
        ratio >= 0.999 ? held : Math.max(100, Math.floor((held * ratio) / 100) * 100);
      setEntryQty(String(Math.min(held, qty)));
      setFeesTouched(false);
    }
  };

  const handleCreateAccountSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!accName.trim()) return;
    createAccountMut.mutate();
  };

  const handleRecordEntrySubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!activeAccountId) return;
    recordEntryMut.mutate(undefined);
  };

  const smartCashShortfall = useMemo(() => {
    if (parsedDrafts.length === 0) return null;
    const reversedIds = new Set(
      entries
        .filter((e) => e.kind === "REVERSAL" && e.reverses_entry_id)
        .map((e) => e.reverses_entry_id as string),
    );
    const nowTs = Date.now();
    const cashDelta = (
      kind: string,
      amount: string | null | undefined,
      price: string | null | undefined,
      quantity: number | null | undefined,
      fees: string | null | undefined,
    ): number => {
      if (kind === "DEPOSIT") return Number(amount || 0);
      if (kind === "WITHDRAW") return -Number(amount || 0);
      if (kind === "BUY") return -(Number(price || 0) * Number(quantity || 0) + Number(fees || 0));
      if (kind === "SELL") return Number(price || 0) * Number(quantity || 0) - Number(fees || 0);
      return 0;
    };

    const events: Array<{ ts: number; order: number; delta: number }> = [];
    let seq = 0;
    for (const e of entries) {
      if (e.kind === "REVERSAL" || reversedIds.has(e.id)) continue;
      const parsedTs = e.occurred_at ? Date.parse(e.occurred_at) : nowTs;
      events.push({
        ts: Number.isNaN(parsedTs) ? nowTs : parsedTs,
        order: seq++,
        delta: cashDelta(e.kind, e.amount, e.price, e.quantity, e.fees),
      });
    }
    for (const d of parsedDrafts) {
      const parsedTs = d.occurred_at ? Date.parse(d.occurred_at) : nowTs;
      events.push({
        ts: Number.isNaN(parsedTs) ? nowTs : parsedTs,
        order: seq++,
        delta: cashDelta(d.kind, d.amount, d.price, d.quantity, d.fees),
      });
    }
    events.sort((a, b) => (a.ts !== b.ts ? a.ts - b.ts : a.order - b.order));

    let cash = 0;
    let minCash = 0;
    let firstShortfallTs: number | null = null;
    for (const ev of events) {
      cash += ev.delta;
      if (cash < -1e-6 && firstShortfallTs === null) {
        firstShortfallTs = ev.ts;
      }
      if (cash < minCash) {
        minCash = cash;
      }
    }
    if (minCash >= -1e-6 || firstShortfallTs === null) return null;
    const shortfall = Math.ceil(Math.abs(minCash) * 100) / 100;
    return {
      shortfall,
      depositAtIso: new Date(firstShortfallTs - 60_000).toISOString(),
    };
  }, [entries, parsedDrafts]);

  const handleConfirmSmartImport = () => {
    if (!activeAccountId || parsedDrafts.length === 0) return;
    const payload: LedgerEntryCreateRequest[] = parsedDrafts.map((d, idx) => ({
      kind: d.kind,
      stock_code: d.stock_code || undefined,
      quantity: d.quantity ?? undefined,
      price: d.price || undefined,
      fees: d.fees || "0",
      amount: d.amount || undefined,
      decision_id:
        d.kind === "BUY" || d.kind === "SELL"
          ? draftDecisions[idx]?.trim() || undefined
          : undefined,
      occurred_at: d.occurred_at || undefined,
      note: d.note || undefined,
    }));
    if (smartCashShortfall && autoFillInitialCash) {
      payload.unshift({
        kind: "DEPOSIT",
        amount: smartCashShortfall.shortfall.toFixed(2),
        fees: "0",
        occurred_at: smartCashShortfall.depositAtIso,
        note: "导入历史成交自动补足期初资金",
      });
    }
    recordEntryMut.mutate(payload);
  };

  const handleConfirmVoidEntry = () => {
    if (!activeAccountId || !voidTarget) return;
    recordEntryMut.mutate([
      {
        kind: "REVERSAL",
        reverses_entry_id: voidTarget.id,
        note: voidReason.trim() || `作废流水 #${voidTarget.sequence}`,
      },
    ]);
  };

  const openEntryWithKind = (kind: LedgerEntryKind) => {
    resetManualEntryForm();
    setEntryModalTab("manual");
    setEntryKind(kind);
    setEntryModalOpen(true);
  };

  const donutRadius = 62;
  const donutCirc = 2 * Math.PI * donutRadius;
  let runningDash = 0;

  const isCashKind = entryKind === "DEPOSIT" || entryKind === "WITHDRAW";
  const isTradeKind =
    entryKind === "BUY" || entryKind === "SELL" || entryKind === "OPENING_POSITION";

  return (
    <div className="mx-auto max-w-[1440px] space-y-6 px-4 py-6 sm:px-8">
      {/* 顶部账户控制栏 */}
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-subtle pb-4">
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="editorial-title text-2xl">持仓账本</h1>

          <span aria-hidden="true" className="hidden h-4 w-px bg-strong sm:inline-block" />

          <AccountSwitcher
            accounts={accounts}
            activeAccount={activeAccount}
            onSelect={setSelectedAccountId}
            onCreate={() => setCreateAccountOpen(true)}
            onRequestDelete={(acc) => {
              deleteAccountMut.reset();
              setDeleteTarget(acc);
            }}
          />

          <label className="terminal-input inline-flex h-9 items-center gap-2 rounded-lg px-3 text-xs text-muted">
            <Calendar className="h-4 w-4 text-muted" strokeWidth={1.5} />
            <span>快照时点</span>
            <input
              type="datetime-local"
              value={asOfInput}
              onChange={(e) => setAsOfInput(e.target.value)}
              className="mono bg-transparent text-primary focus:outline-none"
            />
            {asOfInput && (
              <button
                type="button"
                onClick={() => setAsOfInput("")}
                title="恢复实时快照"
                className="rounded p-0.5 text-muted hover:bg-hover hover:text-primary"
              >
                <X className="h-3.5 w-3.5" strokeWidth={1.5} />
              </button>
            )}
          </label>

          {snapshot && (
            <span className="mono text-xs text-muted">
              版本 <span className="font-medium text-primary">v{snapshot.account_version}</span>
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          {activeAccount && (
            <button
              type="button"
              onClick={() => {
                updateAccountFeeMut.reset();
                setEditFeeDraft(feeConfigToDraft(activeAccount.fee_config));
                setFeeModalOpen(true);
              }}
              className="btn-secondary inline-flex h-9 items-center gap-1.5 rounded-lg px-3 text-xs font-medium"
            >
              <Settings2 className="h-4 w-4 text-muted" strokeWidth={1.5} />
              <span>费率设置</span>
            </button>
          )}
          {!asOfIso && activeAccount && (snapshot?.positions.length ?? 0) > 0 && (
            <button
              type="button"
              disabled={valuationQuery.isFetching}
              onClick={() => void valuationQuery.refetch()}
              title={latestQuoteDate ? `最新行情日：${latestQuoteDate}` : "拉取最新行情估值"}
              className="btn-secondary inline-flex h-9 items-center gap-1.5 rounded-lg px-3 text-xs font-medium"
            >
              <RefreshCw
                className={`h-4 w-4 text-muted ${valuationQuery.isFetching ? "animate-spin text-accent" : ""}`}
                strokeWidth={1.5}
              />
              <span>{valuationQuery.isFetching ? "估值中…" : "刷新行情"}</span>
            </button>
          )}
          <button
            type="button"
            disabled={!activeAccount}
            onClick={() => setEntryModalOpen(true)}
            className="btn-primary inline-flex h-9 items-center gap-1.5 rounded-lg px-4 text-xs"
          >
            <Plus className="h-4 w-4" strokeWidth={1.5} />
            <span>登记流水</span>
          </button>
        </div>
      </header>

      {accountsQuery.error && <ErrorBanner message={(accountsQuery.error as Error).message} />}
      {snapshotQuery.error && <ErrorBanner message={(snapshotQuery.error as Error).message} />}
      {accountsQuery.isLoading && <Spinner label="读取持仓账本…" />}

      {!accountsQuery.isLoading && accounts.length === 0 && (
        <EmptyState
          title="尚未建立持仓账户"
          description="创建个人实盘或模拟账本后，即可登记入金与成交分录，并在研究工作台开启账户约束校验。"
          action={
            <button
              type="button"
              onClick={() => setCreateAccountOpen(true)}
              className="btn-primary rounded-lg px-4 py-2 text-xs"
            >
              新建账户
            </button>
          }
        />
      )}

      {snapshot && (
        <>
          {/* 平铺资产总览与关键指标 */}
          <section className="grid grid-cols-1 gap-6 border-y border-subtle py-6 xl:grid-cols-[minmax(0,1.35fr)_minmax(0,1fr)]">
            {/* 左侧主区域：账户总资产 + 持仓/现金堆叠条 + 快捷操作 */}
            <div className="flex flex-col justify-between xl:border-r xl:border-subtle xl:pr-8">
              <div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2 text-xs font-medium text-muted">
                      <span>{hasLiveValuation ? "账户实时总资产" : "账户账面总资产"}</span>
                      {hasLiveValuation && latestQuoteDate && (
                        <span className="mono text-xs text-muted">行情 {latestQuoteDate}</span>
                      )}
                    </div>
                    {activeAccount && (
                      <div className="mt-1 flex items-center gap-2 text-xs text-secondary">
                        <span className="font-medium text-primary">{activeAccount.name}</span>
                        <span className="text-muted">· {ACCOUNT_MODE_LABEL[activeAccount.mode]}</span>
                      </div>
                    )}
                  </div>

                  <span className="mono text-xs font-medium text-secondary">
                    当前仓位 <span className="text-primary">{positionRatioPct.toFixed(1)}%</span>
                  </span>
                </div>

                {/* 超大号主金额 */}
                <div className="mt-5 flex flex-wrap items-baseline gap-x-4 gap-y-1">
                  <div className="text-3xl leading-none font-semibold tabular-nums text-primary sm:text-4xl">
                    <NumberTicker value={formatMoney(displayEquity, 2)} />
                  </div>
                  {liveUnrealizedPnl != null && snapshot.positions.length > 0 ? (
                    <span
                      className={`mono inline-flex items-center rounded-md px-2 py-0.5 text-xs font-medium ${
                        liveUnrealizedPnl >= 0
                          ? "bg-bull-soft text-bull"
                          : "bg-bear-soft text-bear"
                      }`}
                    >
                      持仓浮盈 {liveUnrealizedPnl > 0 ? "+" : ""}
                      {formatMoney(liveUnrealizedPnl, 2)}
                      {liveUnrealizedPct != null
                        ? ` (${formatPct(liveUnrealizedPct, true)})`
                        : ""}
                    </span>
                  ) : equityCurve?.total_return_pct != null ? (
                    <span
                      className={`mono inline-flex items-center rounded-md px-2 py-0.5 text-xs font-medium ${
                        equityCurve.total_return_pct >= 0
                          ? "bg-bull-soft text-bull"
                          : "bg-bear-soft text-bear"
                      }`}
                    >
                      区间累计 {formatPct(equityCurve.total_return_pct, true)}
                    </span>
                  ) : null}
                </div>

                {/* 持仓市值/成本 vs 可用现金堆叠条 */}
                <div className="mt-5 space-y-2">
                  <div className="flex h-2 w-full overflow-hidden rounded-full bg-surface-2">
                    {positionRatioPct > 0 && (
                      <div
                        className="h-full bg-accent"
                        style={{
                          width: `${Math.min(100, positionRatioPct)}%`,
                        }}
                      />
                    )}
                    {cashRatioPct > 0 && (
                      <div
                        className="h-full bg-bear"
                        style={{
                          width: `${Math.min(100, cashRatioPct)}%`,
                        }}
                      />
                    )}
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="inline-flex items-center gap-2 text-secondary">
                      <span className="h-2 w-2 rounded-full bg-accent" />
                      <span>{hasLiveValuation ? "持仓市值" : "持仓成本"}</span>
                      <span className="mono font-medium text-primary">
                        {formatMoney(displayMarketValue, 2)}
                      </span>
                      <span className="mono text-muted">({positionRatioPct.toFixed(1)}%)</span>
                    </span>
                    <span className="inline-flex items-center gap-2 text-secondary">
                      <span className="h-2 w-2 rounded-full bg-bear" />
                      <span>可用现金</span>
                      <span className="mono font-medium text-primary">
                        {formatMoney(cashNum, 2)}
                      </span>
                      <span className="mono text-muted">({cashRatioPct.toFixed(1)}%)</span>
                    </span>
                  </div>
                </div>
              </div>
            </div>

            {/* 右侧 3 项细线分隔指标 */}
            <div className="grid grid-cols-1 divide-y divide-subtle sm:grid-cols-3 sm:divide-x sm:divide-y-0 xl:grid-cols-1 xl:divide-x-0 xl:divide-y">
              {/* 指标 1：可用现金 */}
              <div className="py-3 first:pt-0 sm:px-4 sm:py-0 sm:first:pl-0 xl:px-0 xl:py-4 xl:first:pt-0">
                <div className="flex items-center justify-between gap-2 text-xs font-medium text-muted">
                  <span>可用现金</span>
                  <span className="mono text-xs text-bear">{cashRatioPct.toFixed(1)}%</span>
                </div>
                <div className="mt-1.5 text-2xl font-semibold tabular-nums text-primary">
                  <NumberTicker value={formatMoney(cashNum, 2)} />
                </div>
                <div className="mt-1 text-xs text-muted">
                  {cashNum === 0 && entries.length === 0
                    ? "尚未入金，可点击左侧快捷登记首笔资金"
                    : "可用于建仓或风控预算校验"}
                </div>
              </div>

              {/* 指标 2：持仓市值与实时浮盈 */}
              <div className="py-3 sm:px-4 sm:py-0 xl:px-0 xl:py-4">
                <div className="flex items-center justify-between gap-2 text-xs font-medium text-muted">
                  <span>{hasLiveValuation ? "持仓实时市值" : "持仓剩余成本"}</span>
                  <span className="mono text-xs text-secondary">{snapshot.positions.length} 只标的</span>
                </div>
                <div className="mt-1.5 text-2xl font-semibold tabular-nums text-primary">
                  <NumberTicker value={formatMoney(displayMarketValue, 2)} />
                </div>
                <div className="mono mt-1 flex flex-wrap items-center gap-2 text-xs text-muted">
                  {liveUnrealizedPnl != null ? (
                    <>
                      <span>成本 {formatMoney(totalCostNum, 0)}</span>
                      <span className={`font-medium ${pnlColorClass(liveUnrealizedPnl)}`}>
                        {liveUnrealizedPnl > 0 ? "+" : ""}
                        {formatMoney(liveUnrealizedPnl, 2)}
                        {liveUnrealizedPct != null ? ` (${formatPct(liveUnrealizedPct, true)})` : ""}
                      </span>
                    </>
                  ) : valuationQuery.isFetching ? (
                    <span>正在拉取最新行情估值…</span>
                  ) : (
                    <span>成本口径快照</span>
                  )}
                </div>
              </div>

              {/* 指标 3：累计已实现盈亏 */}
              <div className="py-3 last:pb-0 sm:px-4 sm:py-0 sm:last:pr-0 xl:px-0 xl:py-4 xl:last:pb-0">
                <div className="flex items-center justify-between gap-2 text-xs font-medium text-muted">
                  <span>累计已实现盈亏</span>
                  <span className="mono text-xs text-muted">{entries.length} 笔分录</span>
                </div>
                <div className={`mt-1.5 text-2xl font-semibold tabular-nums ${pnlColorClass(realizedPnlNum)}`}>
                  <NumberTicker
                    value={`${realizedPnlNum > 0 ? "+" : ""}${formatMoney(realizedPnlNum, 2)}`}
                  />
                </div>
                <div className="mt-1 text-xs text-muted">已平仓交易累计净损益</div>
              </div>
            </div>
          </section>

          {/* 每日收盘收益与净值曲线（仅图表画布保留轻底色） */}
          <section className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="heading-tight text-base font-semibold text-primary">
                  每日收盘收益与净值曲线
                </h2>
                <p className="mt-0.5 text-xs text-muted">
                  {equityCurve?.start_date && equityCurve?.end_date
                    ? `基于交易流水与历史收盘价自动核算（${equityCurve.start_date} → ${equityCurve.end_date} · 共 ${equityCurve.trading_days} 个交易日）`
                    : "基于交易流水与历史收盘价自动核算，未打开系统期间也能完整还原"}
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <div className="inline-flex items-center gap-1.5">
                  <span className="text-xs text-muted">比较基准</span>
                  <Select
                    size="sm"
                    ariaLabel="切换比较基准指数"
                    value={selectedBenchmark}
                    onChange={(v) => setSelectedBenchmark(v as PitBenchmarkKey)}
                    options={BENCHMARK_OPTIONS.map((b) => ({
                      value: b.value,
                      label: b.label,
                    }))}
                  />
                  {dynamicBenchmarkQuery.isFetching && (
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" strokeWidth={1.5} />
                  )}
                </div>
                <SlidingTabs
                  options={CURVE_RANGE_OPTIONS}
                  value={curveDays}
                  onChange={setCurveDays}
                  size="sm"
                  ariaLabel="切换净值曲线时间范围"
                />
                {entries.length > 0 && (
                  <button
                    type="button"
                    disabled={equityCurveQuery.isFetching || dynamicBenchmarkQuery.isFetching}
                    onClick={() => {
                      void equityCurveQuery.refetch();
                      if (needDynamicBenchmark) void dynamicBenchmarkQuery.refetch();
                    }}
                    className="btn-secondary inline-flex h-8 items-center gap-1.5 rounded-lg px-3 text-xs"
                  >
                    <RefreshCw
                      className={`h-3.5 w-3.5 text-muted ${
                        equityCurveQuery.isFetching || dynamicBenchmarkQuery.isFetching
                          ? "animate-spin text-accent"
                          : ""
                      }`}
                      strokeWidth={1.5}
                    />
                    <span>刷新</span>
                  </button>
                )}
              </div>
            </div>

            {equityCurveQuery.error && (
              <div className="mb-3">
                <ErrorBanner message={(equityCurveQuery.error as Error).message} />
              </div>
            )}

            {dynamicBenchmarkQuery.error && (
              <div className="mb-3">
                <ErrorBanner
                  message={`比较基准加载失败：${(dynamicBenchmarkQuery.error as Error).message}`}
                  onRetry={() => void dynamicBenchmarkQuery.refetch()}
                />
              </div>
            )}

            {equityCurveQuery.isLoading ? (
              <Spinner label="正在核算每日收盘净值…" />
            ) : equityChartPoints.length > 0 && equityCurve ? (
              <div className="space-y-4">
                <div className="grid grid-cols-2 gap-x-6 gap-y-3 border-b border-subtle pb-4 sm:grid-cols-4">
                  <div>
                    <div className="text-xs text-muted">区间累计收益</div>
                    <div
                      className={`mono mt-1 text-xl font-semibold ${pnlColorClass(equityCurve.total_return_pct)}`}
                    >
                      {equityCurve.total_return_pct != null
                        ? formatPct(equityCurve.total_return_pct, true)
                        : "—"}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-muted">比较基准</div>
                    <div
                      className={`mono mt-1 text-xl font-semibold ${pnlColorClass(displayedBenchmarkReturnPct)}`}
                    >
                      {displayedBenchmarkReturnPct != null
                        ? formatPct(displayedBenchmarkReturnPct, true)
                        : "—"}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-muted">超额收益</div>
                    <div
                      className={`mono mt-1 text-xl font-semibold ${pnlColorClass(displayedExcessReturnPct)}`}
                    >
                      {displayedExcessReturnPct != null
                        ? formatPct(displayedExcessReturnPct, true)
                        : "—"}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-muted">区间最大回撤</div>
                    <div className="mono mt-1 text-xl font-semibold text-bear">
                      {equityCurve.max_drawdown_pct != null
                        ? `${equityCurve.max_drawdown_pct.toFixed(2)}%`
                        : "—"}
                    </div>
                  </div>
                </div>

                <div className="rounded-xl bg-surface-2/35 p-3">
                  <EquityChart
                    points={equityChartPoints}
                    benchmarkReturns={displayedBenchmarkReturns}
                    benchmarkLabel={selectedBenchmarkLabel}
                    defaultMode="return"
                    height={320}
                    initialEquity={equityCurve.points[0]?.total_equity ?? null}
                  />
                </div>
              </div>
            ) : (
              <div className="relative overflow-hidden rounded-xl border border-dashed border-strong bg-surface-2/40 py-12 text-center">
                <svg
                  aria-hidden="true"
                  viewBox="0 0 800 120"
                  preserveAspectRatio="none"
                  className="pointer-events-none absolute inset-x-0 bottom-0 h-24 w-full opacity-35"
                >
                  <line x1="0" y1="35" x2="800" y2="35" stroke={palette.gridLine} strokeDasharray="4 6" />
                  <line x1="0" y1="80" x2="800" y2="80" stroke={palette.gridLine} strokeDasharray="4 6" />
                  <path
                    d="M0,92 C140,86 240,68 380,72 C520,76 620,40 800,30"
                    fill="none"
                    stroke={palette.accent}
                    strokeWidth="2"
                  />
                </svg>

                <div className="relative z-10 flex flex-col items-center gap-2 px-4">
                  <div className="text-sm font-semibold text-primary">
                    登记交易流水后自动生成每日收盘净值曲线
                  </div>
                  <p className="max-w-md text-xs leading-relaxed text-muted">
                    录入入金、期初持仓或买卖记录后，系统按历史日收盘价自动还原账户收益率、最大回撤及比较基准对比，离线多日也无需补录。
                  </p>
                  {entries.length === 0 && (
                    <button
                      type="button"
                      onClick={() => openEntryWithKind("DEPOSIT")}
                      className="btn-secondary mt-2 inline-flex h-8 items-center gap-1.5 rounded-lg px-3.5 text-xs font-medium"
                    >
                      <Plus className="h-3.5 w-3.5 text-muted" strokeWidth={1.5} />
                      <span>立即登记首笔入金</span>
                    </button>
                  )}
                </div>
              </div>
            )}
          </section>

          {/* 持仓明细 + 资产配置分布 */}
          <div className="grid grid-cols-1 gap-6 border-t border-subtle pt-6 lg:grid-cols-[minmax(0,1fr)_344px]">
            <section className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="heading-tight text-base font-semibold text-primary">
                    当前持仓明细
                  </h2>
                  <p className="mt-0.5 text-xs text-muted">
                    {hasLiveValuation
                      ? `按最新行情实时估值（${latestQuoteDate ?? "最新"}）· 悬停与右侧资产配置图联动`
                      : "账本成本口径快照 · 悬停与右侧资产配置图实时联动"}
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  {activeRiskAlerts.length > 0 && (
                    <span className="inline-flex items-center gap-1 rounded-md border border-bull/35 bg-bull-soft px-2 py-0.5 text-xs font-semibold text-bull">
                      <ShieldAlert className="h-3 w-3" strokeWidth={1.5} />
                      <span>{activeRiskAlerts.length} 项风控提醒</span>
                    </span>
                  )}
                  <span className="mono rounded-md border border-subtle bg-surface-2 px-2 py-0.5 text-xs text-secondary">
                    共 {snapshot.positions.length} 只持仓
                  </span>
                </div>
              </div>
              {snapshot.positions.length === 0 ? (
                <div className="flex flex-col items-center justify-center py-12 text-center">
                  <div className="mb-3 grid h-10 w-10 place-items-center rounded-xl border border-subtle bg-surface-2 text-muted">
                    <Layers className="h-4 w-4" strokeWidth={1.5} />
                  </div>
                  <div className="text-sm font-semibold text-primary">当前空仓</div>
                  <p className="mt-1 max-w-sm text-xs text-muted">
                    账户尚无存量持仓，可通过登记流水录入期初持仓或买入成交记录。
                  </p>
                  <button
                    type="button"
                    onClick={() => openEntryWithKind("OPENING_POSITION")}
                    className="btn-secondary mt-4 inline-flex h-8 items-center gap-1.5 rounded-lg px-3.5 text-xs font-medium"
                  >
                    <Plus className="h-3.5 w-3.5 text-muted" strokeWidth={1.5} />
                    <span>录入期初持仓或买入</span>
                  </button>
                </div>
              ) : (
                <div>
                  {activeRiskAlerts.length > 0 && (
                    <div className="space-y-1.5 border-b border-subtle bg-surface-2/60 px-4 py-3">
                      {activeRiskAlerts.map((alertPos) => {
                        const isStop =
                          alertPos.risk_alert_level === "STOP_LOSS_BREACHED" ||
                          alertPos.risk_alert_level === "STOP_LOSS_NEAR";
                        const prompt = `我的持仓 ${alertPos.stock_code}${alertPos.stock_name ? `(${alertPos.stock_name})` : ""} 现价 ${alertPos.current_price ?? ""} 元，${alertPos.risk_alert_message ?? "触发风控预警"}，请结合最新行情与当前持仓帮我复核后续操作计划。`;
                        return (
                          <div
                            key={alertPos.stock_code}
                            className={`flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-2 text-xs ${
                              isStop
                                ? "border-bull/35 bg-bull-soft/80 text-bull"
                                : "border-bear/35 bg-bear-soft/80 text-bear"
                            }`}
                          >
                            <div className="flex min-w-0 items-center gap-2">
                              <AlertTriangle className="h-3.5 w-3.5 shrink-0" strokeWidth={1.5} />
                              <span className="mono font-semibold">{alertPos.stock_code}</span>
                              {alertPos.stock_name && (
                                <span className="font-medium">{alertPos.stock_name}</span>
                              )}
                              <span>{alertPos.risk_alert_message}</span>
                            </div>
                            <div className="flex shrink-0 items-center gap-1.5">
                              {alertPos.latest_decision_id && (
                                <button
                                  type="button"
                                  onClick={() =>
                                    navigate(`/reports/${alertPos.latest_decision_id}`)
                                  }
                                  className="rounded-md border border-current/25 bg-surface/80 px-2 py-0.5 text-xs font-medium hover:bg-surface"
                                >
                                  原报告
                                </button>
                              )}
                              <button
                                type="button"
                                onClick={() =>
                                  navigate(`/workbench?q=${encodeURIComponent(prompt)}`)
                                }
                                className="inline-flex items-center gap-1 rounded-md border border-subtle bg-surface px-2 py-0.5 text-xs font-medium text-primary hover:bg-hover"
                              >
                                <FileSearch className="h-3.5 w-3.5 text-muted" strokeWidth={1.5} />
                                <span>一键复核</span>
                              </button>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}

                  <div className="overflow-x-auto">
                    <table className="data-table text-xs">
                      <thead>
                        <tr>
                          <th>标的</th>
                          <th className="text-right">持股 / 可卖</th>
                          <th className="text-right">成本价</th>
                          <th className="text-right">现价</th>
                          <th className="text-right">实时市值</th>
                          <th className="text-right">浮动盈亏</th>
                          <th>止损 / 目标位</th>
                          <th className="text-right">仓位占比</th>
                        </tr>
                      </thead>
                      <tbody>
                        {snapshot.positions.map((pos) => {
                          const valPos = valuationMap.get(pos.stock_code);
                          const cost = Number(pos.remaining_total_cost);
                          const mv =
                            valPos?.market_value != null ? Number(valPos.market_value) : null;
                          const weightVal = mv ?? cost;
                          const ratio = displayEquity > 0 ? (weightVal / displayEquity) * 100 : 0;
                          const pnlVal =
                            valPos?.unrealized_pnl != null ? Number(valPos.unrealized_pnl) : null;
                          const pnlPct =
                            valPos?.unrealized_pnl_pct != null
                              ? Number(valPos.unrealized_pnl_pct)
                              : null;
                          const isHovered = hoveredSlice === pos.stock_code;
                          const swatch = positionColorMap.get(pos.stock_code) ?? allocColors.rest;
                          const hasRiskRef =
                            valPos?.stop_loss_price != null || valPos?.target_profit_price != null;
                          const isStopAlert =
                            valPos?.risk_alert_level === "STOP_LOSS_BREACHED" ||
                            valPos?.risk_alert_level === "STOP_LOSS_NEAR";
                          const isTargetAlert =
                            valPos?.risk_alert_level === "TARGET_PROFIT_HIT" ||
                            valPos?.risk_alert_level === "TARGET_PROFIT_NEAR";
                          return (
                            <tr
                              key={pos.stock_code}
                              onMouseEnter={() => setHoveredSlice(pos.stock_code)}
                              onMouseLeave={() => setHoveredSlice(null)}
                              className={isHovered ? "bg-accent-soft" : ""}
                            >
                              <td className="font-semibold text-primary">
                                <div className="flex items-center gap-2">
                                  <span
                                    className="inline-block h-2.5 w-2.5 shrink-0 rounded-xs"
                                    style={{ backgroundColor: swatch }}
                                  />
                                  <div>
                                    <div className="mono leading-tight">{pos.stock_code}</div>
                                    {valPos?.stock_name && (
                                      <div className="mt-0.5 text-xs font-normal text-muted">
                                        {valPos.stock_name}
                                      </div>
                                    )}
                                  </div>
                                </div>
                              </td>
                              <td className="mono text-right text-primary">
                                <div>{pos.quantity.toLocaleString("zh-CN")}</div>
                                {valPos != null && (
                                  <div className="mt-0.5 text-xs text-muted">
                                    可卖 {valPos.sellable_shares.toLocaleString("zh-CN")}
                                  </div>
                                )}
                              </td>
                              <td className="mono text-right text-secondary">
                                {formatNumber(pos.average_cost, 3)}
                              </td>
                              <td className="mono text-right font-medium text-primary">
                                {valPos?.current_price != null
                                  ? formatNumber(valPos.current_price, 2)
                                  : "—"}
                              </td>
                              <td className="mono text-right font-semibold text-primary">
                                <div>{formatMoney(mv ?? cost)}</div>
                                {mv != null && (
                                  <div className="mt-0.5 text-xs font-normal text-muted">
                                    成本 {formatMoney(cost, 0)}
                                  </div>
                                )}
                              </td>
                              <td className={`mono text-right font-semibold ${pnlColorClass(pnlVal)}`}>
                                {pnlVal != null ? (
                                  <>
                                    <div>
                                      {pnlVal > 0 ? "+" : ""}
                                      {formatMoney(pnlVal, 2)}
                                    </div>
                                    {pnlPct != null && (
                                      <div className="mt-0.5 text-xs font-medium">
                                        {formatPct(pnlPct, true)}
                                      </div>
                                    )}
                                  </>
                                ) : (
                                  <span className="font-normal text-muted">—</span>
                                )}
                              </td>
                              <td>
                                {hasRiskRef ? (
                                  <div className="space-y-0.5">
                                    <div className="mono flex flex-wrap items-center gap-x-2 text-xs text-secondary">
                                      {valPos?.stop_loss_price != null && (
                                        <span>止损 ¥{formatNumber(valPos.stop_loss_price, 2)}</span>
                                      )}
                                      {valPos?.target_profit_price != null && (
                                        <span>目标 ¥{formatNumber(valPos.target_profit_price, 2)}</span>
                                      )}
                                    </div>
                                    {valPos?.risk_alert_message && (
                                      <span
                                        className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-xs font-semibold ${
                                          isStopAlert
                                            ? "bg-bull-soft text-bull"
                                            : isTargetAlert
                                              ? "bg-bear-soft text-bear"
                                              : "bg-surface-2 text-secondary"
                                        }`}
                                      >
                                        {valPos.risk_alert_message}
                                      </span>
                                    )}
                                  </div>
                                ) : (
                                  <span className="text-muted">—</span>
                                )}
                              </td>
                              <td className="text-right">
                                <div className="inline-flex items-center justify-end gap-2">
                                  <span className="mono w-11 text-right font-semibold text-primary">
                                    {ratio.toFixed(1)}%
                                  </span>
                                  <div className="h-2 w-16 overflow-hidden rounded-full bg-surface-2">
                                    <div
                                      className="h-full rounded-full"
                                      style={{
                                        width: `${Math.min(100, ratio)}%`,
                                        backgroundColor: swatch,
                                      }}
                                    />
                                  </div>
                                </div>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </section>

            <section className="space-y-4 lg:border-l lg:border-subtle lg:pl-6">
              <div>
                <h2 className="heading-tight text-base font-semibold text-primary">
                  资产配置分布
                </h2>
                <p className="mt-0.5 text-xs text-muted">
                  {hasLiveValuation
                    ? "按实时市值口径 · 悬停切换明细读数"
                    : "按账本成本口径 · 悬停切换明细读数"}
                </p>
              </div>
              {donutSlices.length === 0 ? (
                <div className="flex flex-col items-center justify-center py-6 text-center">
                  <svg width="168" height="168" viewBox="0 0 168 168" aria-hidden="true">
                    <circle
                      cx="84"
                      cy="84"
                      r={donutRadius}
                      fill="none"
                      stroke={palette.gridLine}
                      strokeWidth="18"
                      strokeDasharray="5 5"
                    />
                    <circle
                      cx="84"
                      cy="84"
                      r={donutRadius - 16}
                      fill="none"
                      stroke={palette.axisLine}
                      strokeWidth="1"
                      strokeOpacity="0.6"
                    />
                    <text x="84" y="79" textAnchor="middle" fill={palette.textMuted} fontSize="11">
                      成本权益
                    </text>
                    <text
                      x="84"
                      y="98"
                      textAnchor="middle"
                      fill={palette.textPrimary}
                      fontSize="14"
                      fontWeight="700"
                      className="mono"
                    >
                      ¥0.00
                    </text>
                  </svg>
                  <div className="mt-2 text-xs text-muted">登记入金或持仓后展示资产配置结构</div>
                </div>
              ) : (
                <div className="flex flex-col items-center gap-5">
                  <svg width="180" height="180" viewBox="0 0 180 180">
                    <circle
                      cx="90"
                      cy="90"
                      r={donutRadius}
                      fill="none"
                      stroke={palette.gridLine}
                      strokeWidth="20"
                    />
                    <circle
                      cx="90"
                      cy="90"
                      r={donutRadius - 17}
                      fill="none"
                      stroke={palette.axisLine}
                      strokeWidth="1"
                      strokeOpacity="0.55"
                    />
                    {donutSlices.map((slice) => {
                      const dash = (slice.amount / displayEquity) * donutCirc;
                      const gap = donutSlices.length > 1 ? Math.min(2.6, dash * 0.16) : 0;
                      const offset = -runningDash;
                      runningDash += dash;
                      const isActive = hoveredSlice === slice.label;
                      const isDimmed = hoveredSlice !== null && !isActive;

                      return (
                        <circle
                          key={slice.label}
                          cx="90"
                          cy="90"
                          r={donutRadius}
                          fill="none"
                          stroke={slice.color}
                          strokeWidth={isActive ? 23 : 18}
                          strokeDasharray={`${Math.max(0.5, dash - gap)} ${donutCirc}`}
                          strokeDashoffset={offset}
                          transform="rotate(-90 90 90)"
                          style={{
                            opacity: isDimmed ? 0.3 : 1,
                            transition:
                              "stroke-width 180ms var(--ease-out), opacity 180ms var(--ease-out)",
                            cursor: "pointer",
                          }}
                          onMouseEnter={() => setHoveredSlice(slice.label)}
                          onMouseLeave={() => setHoveredSlice(null)}
                        />
                      );
                    })}

                    <text x="90" y="76" textAnchor="middle" fill={palette.textMuted} fontSize="11">
                      {activeSliceObj ? activeSliceObj.label : "总成本权益"}
                    </text>
                    <text
                      x="90"
                      y="97"
                      textAnchor="middle"
                      fill={palette.textPrimary}
                      fontSize="16"
                      fontWeight="700"
                      className="mono"
                    >
                      {activeSliceObj
                        ? `${((activeSliceObj.amount / displayEquity) * 100).toFixed(1)}%`
                        : displayEquity >= 10000
                          ? `${(displayEquity / 10000).toFixed(1)}万`
                          : formatMoney(displayEquity, 0)}
                    </text>
                    <text
                      x="90"
                      y="114"
                      textAnchor="middle"
                      fill={palette.textSecondary}
                      fontSize="10.5"
                      className="mono"
                    >
                      {activeSliceObj
                        ? formatMoney(activeSliceObj.amount, 0)
                        : `${donutSlices.length} 项配置`}
                    </text>
                  </svg>

                  <div className="w-full divide-y divide-subtle text-xs">
                    {donutSlices.map((slice) => {
                      const pct = (slice.amount / displayEquity) * 100;
                      const isActive = hoveredSlice === slice.label;
                      return (
                        <div
                          key={slice.label}
                          onMouseEnter={() => setHoveredSlice(slice.label)}
                          onMouseLeave={() => setHoveredSlice(null)}
                          className={`flex cursor-pointer items-center justify-between rounded-lg px-2.5 py-2 transition-colors ${
                            isActive ? "bg-accent-soft" : "hover:bg-hover"
                          }`}
                        >
                          <span className="flex items-center gap-2 font-medium text-primary">
                            <span
                              className="inline-block h-2.5 w-2.5 rounded-xs"
                              style={{ backgroundColor: slice.color }}
                            />
                            <span className="mono">{slice.label}</span>
                          </span>
                          <span className="mono text-muted">
                            <span className="font-semibold text-primary">{pct.toFixed(1)}%</span> ·{" "}
                            {formatMoney(slice.amount, 0)}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </section>
          </div>

          {/* 账本流水表（无外框平铺） */}
          <section className="space-y-3 border-t border-subtle pt-6">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="heading-tight text-base font-semibold text-primary">
                  账本流水（{entries.length}）
                </h2>
                <p className="mt-0.5 text-xs text-muted">
                  按序追加记录资金划转与买卖成交，记错可一键作废撤销
                </p>
              </div>
              {entries.length > 0 && (
                <SlidingTabs
                  options={ENTRY_FILTER_OPTIONS}
                  value={entryFilter}
                  onChange={setEntryFilter}
                  size="sm"
                  ariaLabel="按分录类型筛选"
                />
              )}
            </div>
            {entries.length === 0 ? (
              <div className="flex flex-col items-center justify-center py-12 text-center">
                <div className="mb-3 grid h-10 w-10 place-items-center rounded-xl border border-subtle bg-surface-2 text-muted">
                  <ReceiptText className="h-4 w-4" strokeWidth={1.5} />
                </div>
                <div className="text-sm font-semibold text-primary">暂无分录流水</div>
                <p className="mt-1 text-xs text-muted">
                  所有资金划转、成交与作废记录均按序追加存储，支持任意历史时点回溯。
                </p>
              </div>
            ) : filteredEntries.length === 0 ? (
              <div className="py-10 text-center text-xs text-muted">
                当前筛选分类下暂无分录记录
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="data-table text-xs">
                  <thead>
                    <tr>
                      <th>序号</th>
                      <th>时间</th>
                      <th>类型</th>
                      <th>代码</th>
                      <th className="text-right">数量</th>
                      <th className="text-right">价格</th>
                      <th className="text-right">手续费</th>
                      <th className="text-right">金额</th>
                      <th>关联裁决</th>
                      <th>备注</th>
                      <th className="text-right">操作</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredEntries.map((entry) => {
                      const isVoided = reversedEntryIds.has(entry.id);
                      const canVoid = entry.kind !== "REVERSAL" && !isVoided;
                      return (
                        <tr key={entry.id} className={isVoided ? "opacity-55" : undefined}>
                          <td className="mono text-muted">#{entry.sequence}</td>
                          <td className={`mono text-secondary ${isVoided ? "line-through" : ""}`}>
                            {formatDateTime(entry.occurred_at)}
                          </td>
                          <td>
                            <div className="flex items-center gap-1.5">
                              <LedgerKindBadge kind={entry.kind} />
                              {isVoided && (
                                <span className="rounded bg-surface-2 px-1.5 py-0.5 text-xs text-muted">
                                  已作废
                                </span>
                              )}
                            </div>
                          </td>
                          <td className={`mono font-semibold text-primary ${isVoided ? "line-through" : ""}`}>
                            {entry.stock_code ?? "—"}
                          </td>
                          <td className={`mono text-right text-primary ${isVoided ? "line-through" : ""}`}>
                            {entry.quantity != null ? entry.quantity.toLocaleString("zh-CN") : "—"}
                          </td>
                          <td className={`mono text-right text-secondary ${isVoided ? "line-through" : ""}`}>
                            {entry.price ? formatNumber(entry.price) : "—"}
                          </td>
                          <td className="mono text-right text-muted">
                            {formatMoney(entry.fees)}
                          </td>
                          <td className={`mono text-right font-semibold text-primary ${isVoided ? "line-through" : ""}`}>
                            {entry.amount ? formatMoney(entry.amount) : "—"}
                          </td>
                          <td className="mono">
                            {entry.decision_id ? (
                              <button
                                type="button"
                                onClick={() => navigate(`/reports/${entry.decision_id}`)}
                                className="inline-flex items-center gap-0.5 font-medium text-accent hover:underline"
                              >
                                <span>{entry.decision_id.slice(0, 8)}</span>
                                <ArrowUpRight className="h-3 w-3" strokeWidth={1.5} />
                              </button>
                            ) : (
                              <span className="text-muted">—</span>
                            )}
                          </td>
                          <td
                            className="max-w-[200px] truncate text-secondary"
                            title={entry.note ?? ""}
                          >
                            {entry.note ?? "—"}
                          </td>
                          <td className="text-right">
                            {canVoid ? (
                              <button
                                type="button"
                                onClick={() => {
                                  setVoidReason("撤销错账");
                                  setVoidTarget(entry);
                                }}
                                className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium text-muted transition-colors hover:bg-amber-soft hover:text-amber"
                              >
                                <RotateCcw className="h-3 w-3" strokeWidth={1.5} />
                                <span>作废</span>
                              </button>
                            ) : (
                              <span className="text-muted">—</span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}

      {/* 新建账户弹窗 */}
      <Modal
        open={createAccountOpen}
        title="新建投资组合账户"
        subtitle="创建独立的实盘、模拟盘或回测账本"
        onClose={() => setCreateAccountOpen(false)}
      >
        <form onSubmit={handleCreateAccountSubmit} className="space-y-4 text-xs">
          {createAccountMut.error && (
            <ErrorBanner message={(createAccountMut.error as Error).message} />
          )}

          <div>
            <label className="mb-1.5 block font-medium text-secondary">账户名称</label>
            <input
              type="text"
              required
              value={accName}
              onChange={(e) => setAccName(e.target.value)}
              placeholder="例如：主账户 · 个人实盘"
              className="terminal-input w-full rounded-lg px-3 py-2 text-sm"
            />
          </div>

          <div>
            <div className="mb-1.5 font-medium text-secondary">运行模式</div>
            <div className="grid grid-cols-3 gap-2">
              {(
                [
                  { value: "REAL", label: "实盘", desc: "真实资金账本" },
                  { value: "SIMULATION", label: "模拟", desc: "策略模拟验证" },
                  { value: "BACKTEST", label: "回测", desc: "历史回测账本" },
                ] as const
              ).map((opt) => {
                const active = accMode === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => setAccMode(opt.value)}
                    className={`rounded-lg border px-3 py-2.5 text-left transition-colors ${
                      active
                        ? "border-accent bg-accent-soft"
                        : "border-strong bg-surface-2/60 hover:bg-hover"
                    }`}
                  >
                    <div
                      className={`text-sm font-medium ${active ? "text-accent" : "text-primary"}`}
                    >
                      {opt.label}
                    </div>
                    <div className="mt-0.5 text-xs text-muted">{opt.desc}</div>
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <div className="mb-1.5 font-medium text-secondary">交易费率设置</div>
            <FeeConfigFields draft={accFeeDraft} onChange={setAccFeeDraft} />
          </div>

          <div className="flex justify-end gap-2 border-t border-subtle pt-4">
            <button
              type="button"
              onClick={() => setCreateAccountOpen(false)}
              className="btn-secondary rounded-lg px-4 py-2 text-xs font-medium"
            >
              取消
            </button>
            <button
              type="submit"
              disabled={createAccountMut.isPending}
              className="btn-primary rounded-lg px-4 py-2 text-xs"
            >
              {createAccountMut.isPending ? "创建中…" : "确认创建"}
            </button>
          </div>
        </form>
      </Modal>

      {/* 编辑账户交易费率弹窗 */}
      <Modal
        open={feeModalOpen}
        title="账户交易费率设置"
        subtitle={activeAccount ? `当前账本：${activeAccount.name}` : undefined}
        onClose={() => setFeeModalOpen(false)}
        maxWidth="max-w-xl"
      >
        <form
          onSubmit={(e) => {
            e.preventDefault();
            updateAccountFeeMut.mutate();
          }}
          className="space-y-4 text-xs"
        >
          {updateAccountFeeMut.error && (
            <ErrorBanner message={(updateAccountFeeMut.error as Error).message} />
          )}

          <FeeConfigFields draft={editFeeDraft} onChange={setEditFeeDraft} />

          <div className="flex justify-end gap-2 border-t border-subtle pt-4">
            <button
              type="button"
              onClick={() => setFeeModalOpen(false)}
              className="btn-secondary rounded-lg px-4 py-2 text-xs font-medium"
            >
              取消
            </button>
            <button
              type="submit"
              disabled={updateAccountFeeMut.isPending}
              className="btn-primary rounded-lg px-4 py-2 text-xs"
            >
              {updateAccountFeeMut.isPending ? "保存中…" : "保存费率"}
            </button>
          </div>
        </form>
      </Modal>

      {/* 登记流水弹窗（快捷表单 + 一句话/交割单智能导入） */}
      <Modal
        open={entryModalOpen}
        title="登记账本流水"
        subtitle={activeAccount ? `当前账本：${activeAccount.name}` : undefined}
        onClose={() => setEntryModalOpen(false)}
        maxWidth="max-w-2xl"
      >
        <div className="space-y-4 text-xs">
          <SlidingTabs
            options={ENTRY_MODAL_TABS}
            value={entryModalTab}
            onChange={setEntryModalTab}
            size="sm"
            ariaLabel="切换登记方式"
          />

          {recordEntryMut.error && (
            <ErrorBanner message={(recordEntryMut.error as Error).message} />
          )}

          {entryModalTab === "manual" ? (
            <form onSubmit={handleRecordEntrySubmit} className="space-y-4">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1.5 block font-medium text-secondary">业务类型</label>
                  <Select
                    value={entryKind}
                    onChange={(v) => {
                      setEntryKind(v as LedgerEntryKind);
                      setFeesTouched(false);
                    }}
                    ariaLabel="选择业务类型"
                    className="w-full"
                    options={[
                      { value: "BUY", label: "买入" },
                      { value: "SELL", label: "卖出" },
                      { value: "DEPOSIT", label: "入金" },
                      { value: "WITHDRAW", label: "出金" },
                      { value: "OPENING_POSITION", label: "期初持仓" },
                    ]}
                  />
                </div>

                <div>
                  <label className="mb-1.5 block font-medium text-secondary">发生时间</label>
                  <input
                    type="datetime-local"
                    value={entryOccurredAt}
                    onChange={(e) => setEntryOccurredAt(e.target.value)}
                    className="terminal-input mono w-full rounded-lg px-3 py-2 text-sm"
                  />
                </div>

                {isTradeKind && (
                  <>
                    <div>
                      <div className="mb-1.5 flex items-center justify-between gap-2">
                        <label className="font-medium text-accent">股票代码（6位）</label>
                        {loadingQuote ? (
                          <span className="inline-flex items-center gap-1 text-xs text-muted">
                            <Loader2 className="h-3 w-3 animate-spin" strokeWidth={1.5} />
                            <span>查询参考价…</span>
                          </span>
                        ) : quoteHint ? (
                          <button
                            type="button"
                            onClick={() => {
                              if (quoteHint.latest_price) {
                                setEntryPrice(Number(quoteHint.latest_price).toFixed(2));
                              }
                            }}
                            className="truncate text-xs font-medium text-accent hover:underline"
                            title="点击填入最新收盘价"
                          >
                            {quoteHint.stock_name ? `${quoteHint.stock_name} · ` : ""}
                            {quoteHint.latest_price ? `¥${Number(quoteHint.latest_price).toFixed(2)}` : ""}
                          </button>
                        ) : null}
                      </div>
                      <input
                        type="text"
                        required
                        value={entryCode}
                        onChange={(e) => setEntryCode(e.target.value)}
                        placeholder="如 600519"
                        className="terminal-input mono w-full rounded-lg px-3 py-2 text-sm"
                      />
                    </div>

                    <div>
                      <label className="mb-1.5 block font-medium text-accent">
                        {entryKind === "OPENING_POSITION" ? "期初成本单价" : "成交单价"}
                      </label>
                      <input
                        type="text"
                        required
                        value={entryPrice}
                        onChange={(e) => setEntryPrice(e.target.value)}
                        placeholder="输入代码自动带出最新价"
                        className="terminal-input mono w-full rounded-lg px-3 py-2 text-sm"
                      />
                    </div>

                    <div>
                      <div className="mb-1.5 flex items-center justify-between gap-2">
                        <label className="font-medium text-accent">
                          {entryKind === "OPENING_POSITION" ? "持仓股数" : "成交股数"}
                        </label>
                        {(entryKind === "BUY" || (entryKind === "SELL" && currentHoldingForEntryCode)) && (
                          <div className="flex items-center gap-1">
                            {(entryKind === "BUY"
                              ? [
                                  { label: "1/4仓", ratio: 0.25 },
                                  { label: "半仓", ratio: 0.5 },
                                  { label: "满仓", ratio: 0.99 },
                                ]
                              : [
                                  { label: "1/3", ratio: 1 / 3 },
                                  { label: "半仓", ratio: 0.5 },
                                  { label: "清仓", ratio: 1 },
                                ]
                            ).map((btn) => (
                              <button
                                key={btn.label}
                                type="button"
                                onClick={() => applyQuickPositionRatio(btn.ratio)}
                                className="rounded border border-subtle bg-surface-2 px-1.5 py-0.5 text-xs font-medium text-secondary transition-colors hover:border-accent/45 hover:bg-accent-soft hover:text-accent"
                              >
                                {btn.label}
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                      <input
                        type="number"
                        required
                        min={1}
                        step={entryKind === "BUY" ? 100 : 1}
                        value={entryQty}
                        onChange={(e) => setEntryQty(e.target.value)}
                        placeholder={
                          entryKind === "SELL" && currentHoldingForEntryCode
                            ? `当前可卖 ${currentHoldingForEntryCode.quantity} 股`
                            : "如 200（1手=100股）"
                        }
                        className="terminal-input mono w-full rounded-lg px-3 py-2 text-sm"
                      />
                    </div>

                    <div>
                      <div className="mb-1.5 flex items-center justify-between gap-2">
                        <label className="font-medium text-secondary">交易费用（自动估算）</label>
                        {feesTouched && (
                          <button
                            type="button"
                            onClick={() => setFeesTouched(false)}
                            className="text-xs text-accent hover:underline"
                          >
                            重新估算
                          </button>
                        )}
                      </div>
                      <input
                        type="text"
                        value={entryFees}
                        onChange={(e) => {
                          setFeesTouched(true);
                          setEntryFees(e.target.value);
                        }}
                        className="terminal-input mono w-full rounded-lg px-3 py-2 text-sm"
                      />
                    </div>
                  </>
                )}

                {isCashKind && (
                  <div className="sm:col-span-2">
                    <label className="mb-1.5 block font-medium text-accent">
                      {entryKind === "DEPOSIT" ? "入金金额（元）" : "出金金额（元）"}
                    </label>
                    <input
                      type="text"
                      required
                      value={entryAmount}
                      onChange={(e) => setEntryAmount(e.target.value)}
                      placeholder="例如 100000"
                      className="terminal-input mono w-full rounded-lg px-3 py-2 text-sm"
                    />
                  </div>
                )}
              </div>

              {(entryKind === "BUY" || entryKind === "SELL") &&
                (manualCandidateDecisions.length > 0 || entryDecisionId) && (
                  <div className="rounded-lg border border-subtle bg-surface-2/55 p-3">
                    <div className="mb-1.5 flex items-center justify-between gap-2">
                      <label className="font-medium text-secondary">
                        关联研判档案（同代码）
                      </label>
                      {entryDecisionId && (
                        <button
                          type="button"
                          onClick={() => navigate(`/reports/${entryDecisionId}`)}
                          className="inline-flex items-center gap-0.5 text-xs font-medium text-accent hover:underline"
                        >
                          <span>查看该档案</span>
                          <ArrowUpRight className="h-3 w-3" strokeWidth={1.5} />
                        </button>
                      )}
                    </div>
                    <Select
                      size="sm"
                      value={entryDecisionId}
                      onChange={(v) => {
                        setDecisionUserTouched(true);
                        setEntryDecisionId(v);
                      }}
                      ariaLabel="选择关联的同标的研判档案"
                      className="w-full"
                      options={[
                        { value: "", label: "不关联研判档案" },
                        ...(entryDecisionId &&
                        manualCandidateDecisions.every((c) => c.id !== entryDecisionId)
                          ? [
                              {
                                value: entryDecisionId,
                                label: `已选档案 · ${entryDecisionId.slice(0, 8)}`,
                              },
                            ]
                          : []),
                        ...manualCandidateDecisions.map((c, idx) => ({
                          value: c.id,
                          label: formatDecisionOptionLabel(c, idx === 0),
                        })),
                      ]}
                    />
                  </div>
                )}

              <div>
                <label className="mb-1.5 block font-medium text-secondary">备注（可选）</label>
                <input
                  type="text"
                  value={entryNote}
                  onChange={(e) => setEntryNote(e.target.value)}
                  placeholder="补充记录买入理由或资金来源"
                  className="terminal-input w-full rounded-lg px-3 py-2 text-sm"
                />
              </div>

              <div className="flex items-center justify-between gap-2 border-t border-subtle pt-4">
                <div className="mono text-xs text-muted">
                  {isTradeKind && Number(entryPrice) > 0 && Number(entryQty) > 0
                    ? `预计成交额 ${formatMoney(Number(entryPrice) * Number(entryQty))}`
                    : `当前可用现金 ${formatMoney(cashNum)}`}
                </div>
                <div className="flex gap-2">
                  <button
                    type="button"
                    onClick={() => setEntryModalOpen(false)}
                    className="btn-secondary rounded-lg px-4 py-2 text-xs font-medium"
                  >
                    取消
                  </button>
                  <button
                    type="submit"
                    disabled={recordEntryMut.isPending}
                    className="btn-primary rounded-lg px-4 py-2 text-xs"
                  >
                    {recordEntryMut.isPending ? "提交中…" : "确认记账"}
                  </button>
                </div>
              </div>
            </form>
          ) : (
            <div className="space-y-3.5">
              {parseEntriesMut.error && (
                <ErrorBanner message={(parseEntriesMut.error as Error).message} />
              )}
              {smartImageErr && <ErrorBanner message={smartImageErr} />}

              <div>
                <div className="mb-1.5 flex items-center justify-between gap-2">
                  <label className="font-medium text-secondary">
                    粘贴持仓/交割单截图（Ctrl+V），或输入自然语言描述
                  </label>
                  <button
                    type="button"
                    disabled={smartImages.length >= 4}
                    onClick={() => smartFileInputRef.current?.click()}
                    className="inline-flex items-center gap-1 rounded-md border border-subtle bg-surface-2 px-2 py-1 text-xs font-medium text-secondary transition-colors hover:border-accent/45 hover:bg-accent-soft hover:text-accent disabled:opacity-45"
                  >
                    <ImagePlus className="h-3.5 w-3.5 text-muted" strokeWidth={1.5} />
                    <span>上传截图 ({smartImages.length}/4)</span>
                  </button>
                  <input
                    ref={smartFileInputRef}
                    type="file"
                    accept="image/*"
                    multiple
                    className="hidden"
                    onChange={(e) => {
                      const list = Array.from(e.target.files ?? []);
                      e.target.value = "";
                      void appendSmartImages(list);
                    }}
                  />
                </div>
                <textarea
                  rows={3}
                  value={smartText}
                  onPaste={handleSmartPaste}
                  onChange={(e) => setSmartText(e.target.value)}
                  placeholder={"直接 Ctrl+V 粘贴同花顺/券商持仓或交割单截图，或输入文字：\n例如：今天 369.02 买了 200 股中际旭创，再转入 5 万现金"}
                  className="terminal-input w-full resize-y rounded-lg px-3 py-2.5 text-sm leading-relaxed"
                />
              </div>

              {smartImages.length > 0 && (
                <div className="flex flex-wrap gap-2">
                  {smartImages.map((img) => (
                    <div
                      key={img.id}
                      className="group relative h-20 w-24 overflow-hidden rounded-lg border border-strong bg-surface-2"
                    >
                      <img
                        src={img.dataUrl}
                        alt={img.name}
                        className="h-full w-full object-cover"
                      />
                      <button
                        type="button"
                        onClick={() =>
                          setSmartImages((prev) => prev.filter((item) => item.id !== img.id))
                        }
                        aria-label="移除截图"
                        className="absolute top-1 right-1 grid h-5 w-5 place-items-center rounded-full bg-black/65 text-white opacity-90 transition-opacity hover:bg-bull"
                      >
                        <X className="h-3 w-3" strokeWidth={1.5} />
                      </button>
                    </div>
                  ))}
                </div>
              )}

              <div className="flex justify-end">
                <button
                  type="button"
                  disabled={
                    (!smartText.trim() && smartImages.length === 0) || parseEntriesMut.isPending
                  }
                  onClick={() =>
                    parseEntriesMut.mutate({
                      text: smartText.trim(),
                      images: smartImages.map((i) => i.dataUrl),
                    })
                  }
                  className="btn-secondary inline-flex h-8 items-center gap-1.5 rounded-lg px-3.5 text-xs font-medium disabled:opacity-50"
                >
                  {parseEntriesMut.isPending ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" strokeWidth={1.5} />
                  ) : (
                    <FileSearch className="h-3.5 w-3.5 text-muted" strokeWidth={1.5} />
                  )}
                  <span>
                    {parseEntriesMut.isPending
                      ? "正在识别解析…"
                      : smartImages.length > 0
                        ? "识图解析明细"
                        : "解析交易明细"}
                  </span>
                </button>
              </div>

              {parseWarnings.length > 0 && (
                <div className="rounded-xl border border-amber/35 bg-amber-soft px-3.5 py-2.5 text-xs leading-relaxed text-amber">
                  {parseWarnings.join("；")}
                </div>
              )}

              {parsedDrafts.length > 0 && (
                <div className="overflow-hidden rounded-xl border border-subtle bg-surface">
                  <div className="border-b border-subtle bg-surface-2/75 px-3 py-2 text-xs font-medium text-secondary">
                    解析结果预览（共 {parsedDrafts.length} 笔，核对后一键入账）
                  </div>
                  <div className="max-h-72 divide-y divide-subtle overflow-y-auto">
                    {parsedDrafts.map((item, idx) => {
                      const canLinkDecision =
                        (item.kind === "BUY" || item.kind === "SELL") &&
                        Boolean(item.stock_code);
                      const candidates = item.candidate_decisions ?? [];
                      const selectedDecId = draftDecisions[idx] ?? "";
                      return (
                        <div key={idx} className="space-y-2 px-3 py-2.5 text-xs">
                          <div className="flex items-center justify-between gap-2">
                            <div className="flex min-w-0 flex-wrap items-center gap-2">
                              <LedgerKindBadge kind={item.kind} />
                              {item.stock_code && (
                                <span className="mono font-semibold text-primary">
                                  {item.stock_code}
                                  {item.stock_name ? ` ${item.stock_name}` : ""}
                                </span>
                              )}
                              {item.quantity != null && (
                                <span className="mono text-secondary">{item.quantity} 股</span>
                              )}
                              {item.price && (
                                <span className="mono text-secondary">
                                  ¥{formatNumber(item.price)}
                                </span>
                              )}
                              {item.amount && (
                                <span className="mono font-semibold text-primary">
                                  {formatMoney(item.amount)}
                                </span>
                              )}
                              {Number(item.fees) > 0 && (
                                <span className="mono text-xs text-muted">
                                  费 ¥{formatNumber(item.fees)}
                                </span>
                              )}
                              {item.note && (
                                <span className="truncate text-[11px] text-muted">
                                  {item.note}
                                </span>
                              )}
                            </div>
                            <div className="flex shrink-0 items-center gap-2">
                              <span
                                className={`mono text-[11px] ${
                                  item.occurred_at ? "text-muted" : "text-amber"
                                }`}
                                title={
                                  item.occurred_at
                                    ? "识别到的成交/发生时间"
                                    : "未识别到具体时间，入账时将使用当前时间"
                                }
                              >
                                {item.occurred_at ? formatDateTime(item.occurred_at) : "当前时间"}
                              </span>
                              <button
                                type="button"
                                onClick={() => {
                                  setParsedDrafts((prev) => prev.filter((_, i) => i !== idx));
                                  setDraftDecisions((prev) => {
                                    const next: Record<number, string> = {};
                                    let cursor = 0;
                                    parsedDrafts.forEach((_, i) => {
                                      if (i === idx) return;
                                      if (prev[i]) next[cursor] = prev[i];
                                      cursor += 1;
                                    });
                                    return next;
                                  });
                                }}
                                aria-label="移除该条"
                                className="shrink-0 rounded p-1 text-muted hover:bg-bull-soft hover:text-bull"
                              >
                                <Trash2 className="h-3.5 w-3.5" strokeWidth={1.5} />
                              </button>
                            </div>
                          </div>

                          {canLinkDecision && candidates.length > 0 && (
                            <div className="flex flex-wrap items-center gap-2 pl-1">
                              <span className="shrink-0 text-xs text-muted">
                                关联研判档案：
                              </span>
                              <Select
                                size="sm"
                                value={selectedDecId}
                                onChange={(val) =>
                                  setDraftDecisions((prev) => ({ ...prev, [idx]: val }))
                                }
                                ariaLabel={`选择 ${item.stock_code} 关联的研判档案`}
                                className="min-w-[200px] flex-1"
                                options={[
                                  { value: "", label: "不关联档案" },
                                  ...candidates.map((c, cIdx) => ({
                                    value: c.id,
                                    label: formatDecisionOptionLabel(c, cIdx === 0),
                                  })),
                                ]}
                              />
                              {selectedDecId && (
                                <button
                                  type="button"
                                  onClick={() => navigate(`/reports/${selectedDecId}`)}
                                  className="inline-flex shrink-0 items-center gap-0.5 text-xs font-medium text-accent hover:underline"
                                >
                                  <span>查看</span>
                                  <ArrowUpRight className="h-3 w-3" strokeWidth={1.5} />
                                </button>
                              )}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {smartCashShortfall && (
                <label className="flex cursor-pointer items-start gap-2.5 rounded-xl border border-accent/25 bg-accent-soft/40 px-3.5 py-2.5 text-xs leading-relaxed text-secondary">
                  <input
                    type="checkbox"
                    checked={autoFillInitialCash}
                    onChange={(e) => setAutoFillInitialCash(e.target.checked)}
                    className="mt-0.5 h-3.5 w-3.5 shrink-0 accent-[var(--accent)]"
                  />
                  <span>
                    检测到历史成交早于现有入金或现金不足（最大缺口{" "}
                    <strong className="mono font-semibold text-primary">
                      {formatMoney(smartCashShortfall.shortfall)}
                    </strong>
                    ），自动在首笔缺口前（
                    <span className="mono text-primary">
                      {formatDateTime(smartCashShortfall.depositAtIso)}
                    </span>
                    ）补记一笔等额期初入金
                  </span>
                </label>
              )}

              {recordEntryMut.error && (
                <ErrorBanner message={(recordEntryMut.error as Error).message} />
              )}

              <div className="flex justify-end gap-2 border-t border-subtle pt-4">
                <button
                  type="button"
                  onClick={() => setEntryModalOpen(false)}
                  className="btn-secondary rounded-lg px-4 py-2 text-xs font-medium"
                >
                  取消
                </button>
                <button
                  type="button"
                  disabled={parsedDrafts.length === 0 || recordEntryMut.isPending}
                  onClick={handleConfirmSmartImport}
                  className="btn-primary rounded-lg px-4 py-2 text-xs disabled:opacity-45"
                >
                  {recordEntryMut.isPending
                    ? "入账中…"
                    : `确认批量入账 (${parsedDrafts.length + (smartCashShortfall && autoFillInitialCash ? 1 : 0)})`}
                </button>
              </div>
            </div>
          )}
        </div>
      </Modal>

      {/* 一键作废确认弹窗 */}
      <Modal
        open={Boolean(voidTarget)}
        title="确认作废该笔流水"
        subtitle="将生成一条作废分录把该笔记录从持仓和资金计算中剔除"
        onClose={() => {
          if (!recordEntryMut.isPending) setVoidTarget(null);
        }}
        maxWidth="max-w-md"
      >
        {voidTarget && (
          <div className="space-y-4 text-xs">
            {recordEntryMut.error && (
              <ErrorBanner message={(recordEntryMut.error as Error).message} />
            )}
            <div className="rounded-xl border border-subtle bg-surface-2/70 p-3 leading-relaxed text-secondary">
              <div className="flex items-center justify-between">
                <span className="mono font-semibold text-primary">流水 #{voidTarget.sequence}</span>
                <LedgerKindBadge kind={voidTarget.kind} />
              </div>
              <div className="mono mt-1.5 text-xs">
                {voidTarget.stock_code
                  ? `${voidTarget.stock_code} · ${voidTarget.quantity ?? 0} 股 @ ¥${formatNumber(voidTarget.price)}`
                  : `金额 ${formatMoney(voidTarget.amount)}`}
              </div>
            </div>

            <div>
              <label className="mb-1.5 block font-medium text-secondary">作废原因</label>
              <input
                type="text"
                value={voidReason}
                onChange={(e) => setVoidReason(e.target.value)}
                placeholder="例如：录错数量 / 重复记账"
                className="terminal-input w-full rounded-lg px-3 py-2 text-sm"
              />
            </div>

            <div className="flex justify-end gap-2 border-t border-subtle pt-4">
              <button
                type="button"
                disabled={recordEntryMut.isPending}
                onClick={() => setVoidTarget(null)}
                className="btn-secondary rounded-lg px-4 py-2 text-xs font-medium"
              >
                取消
              </button>
              <button
                type="button"
                disabled={recordEntryMut.isPending}
                onClick={handleConfirmVoidEntry}
                className="inline-flex items-center gap-1.5 rounded-lg bg-amber px-4 py-2 text-xs font-medium text-white transition-opacity duration-150 hover:opacity-90 disabled:opacity-50 dark:text-[#141415]"
              >
                {recordEntryMut.isPending && (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={1.5} />
                )}
                <span>确认作废</span>
              </button>
            </div>
          </div>
        )}
      </Modal>

      {/* 删除账户确认弹窗 */}
      <Modal
        open={Boolean(deleteTarget)}
        title="确认删除持仓账户"
        subtitle="此操作不可恢复，请核对账户名称后再删除"
        onClose={() => {
          if (!deleteAccountMut.isPending) setDeleteTarget(null);
        }}
        maxWidth="max-w-md"
      >
        {deleteTarget && (
          <div className="space-y-4 text-xs">
            {deleteAccountMut.error && (
              <ErrorBanner message={(deleteAccountMut.error as Error).message} />
            )}
            <div className="rounded-xl border border-bull/25 bg-bull-soft/40 p-3.5 leading-relaxed text-secondary">
              将永久删除账户{" "}
              <strong className="font-semibold text-primary">
                {deleteTarget.name}（{ACCOUNT_MODE_LABEL[deleteTarget.mode]}）
              </strong>{" "}
              及其名下全部
              {deleteTarget.id === activeAccount?.id ? (
                <>
                  {" "}
                  <strong className="mono font-semibold text-primary">{entries.length}</strong>{" "}
                  笔账本流水记录
                </>
              ) : (
                "账本流水记录"
              )}
              。已归档的投研与决策报告不受影响。
            </div>
            <div className="flex justify-end gap-2 border-t border-subtle pt-4">
              <button
                type="button"
                disabled={deleteAccountMut.isPending}
                onClick={() => setDeleteTarget(null)}
                className="btn-secondary rounded-lg px-4 py-2 text-xs font-medium"
              >
                取消
              </button>
              <button
                type="button"
                disabled={deleteAccountMut.isPending}
                onClick={() => deleteAccountMut.mutate(deleteTarget.id)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-bull px-4 py-2 text-xs font-medium text-white transition-opacity duration-150 hover:opacity-90 disabled:opacity-50"
              >
                {deleteAccountMut.isPending && (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={1.5} />
                )}
                <span>确认删除</span>
              </button>
            </div>
          </div>
        )}
      </Modal>
    </div>
  );
}
