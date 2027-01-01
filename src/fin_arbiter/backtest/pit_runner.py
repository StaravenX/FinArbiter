"""PIT 历史策略周期回测任务调度与产物读取模块。"""

from __future__ import annotations

import csv
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import uuid
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from fin_arbiter.core.config import SETTING_SPECS, settings

logger = logging.getLogger(__name__)

BENCHMARK_SPECS: dict[str, tuple[str, str]] = {
    "csi300": ("sh000300", "沪深 300"),
    "sse": ("sh000001", "上证指数"),
    "szse": ("sz399001", "深证成指"),
    "chinext": ("sz399006", "创业板指"),
    "csi500": ("sh000905", "中证 500"),
    "star50": ("sh000688", "科创 50"),
}
BenchmarkKey = Literal["csi300", "sse", "szse", "chinext", "csi500", "star50"]
BENCHMARK_KEYS: frozenset[str] = frozenset(BENCHMARK_SPECS.keys())

PIT_ALLOWED_ARMS: tuple[str, ...] = (
    *BENCHMARK_SPECS.keys(),
    "quant_only",
    "baseline_a_single_llm",
    "baseline_b_analysts_only",
    "full_memory_off",
    "full_memory_on",
)
_PREFERRED_PRIMARY_ORDER: tuple[str, ...] = (
    "full_memory_on",
    "full_memory_off",
    "baseline_b_analysts_only",
    "baseline_a_single_llm",
    "quant_only",
    *BENCHMARK_SPECS.keys(),
)
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,120}$")
_WEEK_PROGRESS_RE = re.compile(r"第\s*(\d+)\s*/\s*(\d+)\s*周|调仓日\s*(\d{4}-\d{2}-\d{2})")

PitRunStatus = Literal["RUNNING", "SUCCEEDED", "FAILED", "CANCELLED"]


class PitBacktestCreateRequest(BaseModel):
    """创建 PIT 历史策略回测任务请求契约。"""

    model_config = ConfigDict(extra="forbid")

    start_date: date = Field(..., description="回测起始日期 (YYYY-MM-DD)")
    end_date: date = Field(..., description="回测结束日期 (YYYY-MM-DD)")
    initial_cash: float = Field(default=1_000_000.0, gt=0, description="初始资金（元）")
    arms: list[str] = Field(
        default_factory=lambda: ["csi300", "full_memory_on"],
        min_length=1,
        description="参与对比的实验臂列表",
    )
    benchmark: BenchmarkKey = Field(default="csi300", description="对比基准指数")
    rebalance_every: int = Field(default=5, ge=1, le=20, description="调仓周期（交易日）")
    max_holdings: int = Field(default=5, ge=1, le=20, description="最大持股只数")
    top_candidates: int = Field(default=5, ge=1, le=15, description="每期选股候选只数")
    screener_mode: Literal["static", "dynamic"] = Field(
        default="dynamic",
        description="选股模式（dynamic=动态周期选股 / static=静态固定因子）",
    )
    portfolio_manager: bool = Field(default=True, description="是否启用组合管理 PM 协调仓位")
    max_single_position_pct: float = Field(
        default=30.0,
        ge=5.0,
        le=100.0,
        description="单只标的最大仓位上限 (%)",
    )
    name: str | None = Field(default=None, max_length=64, description="可选自定义回测标签")

    @model_validator(mode="after")
    def validate_dates_and_arms(self) -> PitBacktestCreateRequest:
        if self.end_date <= self.start_date:
            raise ValueError("结束日期必须晚于开始日期")
        cleaned: list[str] = []
        for arm in self.arms:
            a = arm.strip()
            if a not in PIT_ALLOWED_ARMS:
                raise ValueError(f"不支持的实验臂: {a}")
            if a in BENCHMARK_KEYS:
                continue
            if a not in cleaned:
                cleaned.append(a)
        cleaned.insert(0, self.benchmark)
        self.arms = cleaned
        return self


class PitBenchmarkPoint(BaseModel):
    """基准指数单日归一化点位。"""

    trade_date: str
    close: float
    nav: float
    cumulative_return_pct: float
    drawdown_pct: float


class PitBenchmarkSeriesResponse(BaseModel):
    """指定时间区间的宽基指数基准净值序列。"""

    benchmark: BenchmarkKey
    symbol: str
    label: str
    start_date: str
    end_date: str
    total_return_pct: float | None = None
    max_drawdown_pct: float | None = None
    points: list[PitBenchmarkPoint] = Field(default_factory=list)


class PitEquityPoint(BaseModel):
    """多臂单日归一化净值点。"""

    trade_date: str
    values: dict[str, float]


class PitBacktestRunSummary(BaseModel):
    """PIT 策略回测列表摘要。"""

    run_id: str
    name: str | None = None
    status: PitRunStatus
    start_date: str | None = None
    end_date: str | None = None
    initial_cash: float = 1_000_000.0
    arms: list[str] = Field(default_factory=list)
    benchmark: str = "csi300"
    screener_mode: str = "dynamic"
    portfolio_manager: bool = True
    rebalance_count: int | None = None
    completed_weeks: int = 0
    primary_arm: str | None = None
    primary_return_pct: float | None = None
    benchmark_return_pct: float | None = None
    excess_return_pct: float | None = None
    max_drawdown_pct: float | None = None
    created_at: str | None = None
    completed_at: str | None = None
    error_message: str | None = None


class PitBacktestRunDetail(PitBacktestRunSummary):
    """PIT 策略回测完整详情（含多臂曲线、绩效、周度日志与逐笔成交）。"""

    config: dict[str, Any] = Field(default_factory=dict)
    meta: dict[str, Any] = Field(default_factory=dict)
    summaries: dict[str, dict[str, Any]] = Field(default_factory=dict)
    stats: dict[str, dict[str, Any]] = Field(default_factory=dict)
    equity_curves: list[PitEquityPoint] = Field(default_factory=list)
    weekly_logs: list[dict[str, Any]] = Field(default_factory=list)
    trades: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    log_tail: list[str] = Field(default_factory=list)


class PitBacktestNotFoundError(Exception):
    """指定 PIT 回测目录不存在。"""


class PitBacktestConflictError(Exception):
    """当前状态不允许执行该操作。"""


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _default_runs_root() -> Path:
    return _project_root() / "eval_runs"


def _validate_run_id(run_id: str) -> str:
    if not _RUN_ID_RE.match(run_id) or run_id in {".", ".."}:
        raise ValueError("非法回测标识")
    return run_id


def _build_subprocess_env() -> dict[str, str]:
    """继承当前进程环境并同步数据库热生效的运行时配置。"""
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    for spec in SETTING_SPECS:
        val = getattr(settings, spec.attr, None)
        if val is None:
            continue
        if isinstance(val, bool):
            env[spec.env_key] = "true" if val else "false"
        else:
            text = str(val)
            if text:
                env[spec.env_key] = text
    return env


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _read_log_tail(path: Path, max_lines: int = 120) -> list[str]:
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-max_lines:]
    except OSError:
        return []


def _read_equity_curves(path: Path) -> list[PitEquityPoint]:
    if not path.is_file():
        return []
    points: list[PitEquityPoint] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                trade_date = (row.get("trade_date") or "").strip()
                if not trade_date:
                    continue
                values: dict[str, float] = {}
                for k, v in row.items():
                    if k == "trade_date" or not k or v is None or v == "":
                        continue
                    try:
                        values[k] = float(v)
                    except ValueError:
                        continue
                points.append(PitEquityPoint(trade_date=trade_date, values=values))
    except OSError:
        return []
    return points


def _estimate_completed_weeks(run_dir: Path, log_tail: list[str]) -> int:
    cache_dir = run_dir / "cache"
    if cache_dir.is_dir():
        screen_files = list(cache_dir.glob("screen_*.json"))
        if screen_files:
            return len(screen_files)
    seen_dates: set[str] = set()
    max_week = 0
    for line in log_tail:
        m = _WEEK_PROGRESS_RE.search(line)
        if not m:
            continue
        if m.group(1):
            max_week = max(max_week, int(m.group(1)))
        elif m.group(3):
            seen_dates.add(m.group(3))
    return max(max_week, len(seen_dates))


def _pick_primary_arm(arms: list[str], summaries: dict[str, Any]) -> str | None:
    candidates = list(summaries.keys()) or list(arms)
    for arm in _PREFERRED_PRIMARY_ORDER:
        if arm in candidates:
            return arm
    return candidates[0] if candidates else None


def _build_cli_args(config: dict[str, Any], run_dir: Path) -> list[str]:
    benchmark = str(config.get("benchmark") or "csi300")
    arms = config.get("arms") or [benchmark, "full_memory_on"]
    cmd = [
        sys.executable,
        "-m",
        "eval.run_backtest",
        "--start-date",
        str(config["start_date"]),
        "--end-date",
        str(config["end_date"]),
        "--initial-cash",
        str(config.get("initial_cash", 1_000_000.0)),
        "--rebalance-every",
        str(config.get("rebalance_every", 5)),
        "--max-holdings",
        str(config.get("max_holdings", 5)),
        "--top-candidates",
        str(config.get("top_candidates", 5)),
        "--benchmark",
        benchmark,
        "--arms",
        ",".join(str(a) for a in arms),
        "--screener-mode",
        str(config.get("screener_mode", "dynamic")),
        "--max-single-position-pct",
        str(config.get("max_single_position_pct", 30.0)),
        "--run-dir",
        str(run_dir),
    ]
    if config.get("portfolio_manager", True):
        cmd.append("--portfolio-manager")
    return cmd


class PitBacktestManager:
    """管理 PIT 策略回测子进程与 eval_runs 产物目录。"""

    def __init__(self, runs_root: Path | None = None, project_root: Path | None = None) -> None:
        self._runs_root = runs_root or _default_runs_root()
        self._project_root = project_root or _project_root()
        self._lock = threading.Lock()
        self._procs: dict[str, subprocess.Popen[bytes]] = {}
        self._cancelled: set[str] = set()

    @property
    def runs_root(self) -> Path:
        return self._runs_root

    def _run_dir(self, run_id: str) -> Path:
        safe_id = _validate_run_id(run_id)
        root = self._runs_root.resolve()
        target = (root / safe_id).resolve()
        target.relative_to(root)
        return target

    def _write_job_meta(self, run_dir: Path, payload: dict[str, Any]) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "job.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _is_running(self, run_id: str) -> bool:
        with self._lock:
            proc = self._procs.get(run_id)
            return proc is not None and proc.poll() is None

    def _build_summary(self, run_dir: Path) -> PitBacktestRunSummary | None:
        run_id = run_dir.name
        job = _read_json_safe(run_dir / "job.json")
        summary_data = _read_json_safe(run_dir / "summary.json")
        if job is None and summary_data is None:
            return None

        meta = (summary_data or {}).get("meta") or {}
        summaries = (summary_data or {}).get("summaries") or {}
        config = (job or {}).get("config") or {}
        running = self._is_running(run_id)

        if running:
            status: PitRunStatus = "RUNNING"
        elif job is not None:
            raw_st = str(job.get("status") or "").upper()
            is_finished_summary = summary_data is not None and not bool(meta.get("in_progress"))
            if raw_st == "RUNNING":
                status = "SUCCEEDED" if is_finished_summary else "FAILED"
            elif raw_st in {"SUCCEEDED", "FAILED", "CANCELLED"}:
                status = raw_st  # type: ignore[assignment]
            else:
                status = "SUCCEEDED" if is_finished_summary else "FAILED"
        else:
            status = "RUNNING" if bool(meta.get("in_progress")) else "SUCCEEDED"

        arms = list(meta.get("arms") or config.get("arms") or list(summaries.keys()))
        benchmark = str(meta.get("benchmark") or config.get("benchmark") or "").strip()
        if not benchmark or benchmark not in BENCHMARK_SPECS:
            benchmark = next((a for a in arms if a in BENCHMARK_KEYS), "csi300")
        primary_arm = _pick_primary_arm(arms, summaries)
        primary_summary = summaries.get(primary_arm or "") or {}
        bench_summary = summaries.get(benchmark) or summaries.get("csi300") or {}

        log_tail = _read_log_tail(run_dir / "run.log", max_lines=60) if running else []
        completed_weeks = (
            len((summary_data or {}).get("weekly_logs") or [])
            if summary_data is not None
            else _estimate_completed_weeks(run_dir, log_tail)
        )

        mtime_iso: str | None = None
        ref_file = (
            run_dir / "summary.json"
            if (run_dir / "summary.json").is_file()
            else run_dir / "job.json"
        )
        if ref_file.is_file():
            mtime_iso = datetime.fromtimestamp(ref_file.stat().st_mtime, tz=UTC).isoformat()

        return PitBacktestRunSummary(
            run_id=run_id,
            name=(job or {}).get("name") or config.get("name"),
            status=status,
            start_date=str(meta.get("start_date") or config.get("start_date") or "") or None,
            end_date=str(meta.get("end_date") or config.get("end_date") or "") or None,
            initial_cash=float(meta.get("initial_cash") or config.get("initial_cash") or 1_000_000.0),
            arms=arms,
            benchmark=benchmark,
            screener_mode=str(meta.get("screener_mode") or config.get("screener_mode") or "dynamic"),
            portfolio_manager=bool(
                meta.get("portfolio_manager")
                if "portfolio_manager" in meta
                else config.get("portfolio_manager", True)
            ),
            rebalance_count=meta.get("rebalance_count"),
            completed_weeks=completed_weeks,
            primary_arm=primary_arm,
            primary_return_pct=primary_summary.get("total_return_pct"),
            benchmark_return_pct=bench_summary.get("total_return_pct"),
            excess_return_pct=primary_summary.get("excess_return_pct"),
            max_drawdown_pct=primary_summary.get("max_drawdown_pct"),
            created_at=(job or {}).get("created_at") or mtime_iso,
            completed_at=(job or {}).get("completed_at") or (mtime_iso if status == "SUCCEEDED" else None),
            error_message=(job or {}).get("error_message"),
        )

    def list_runs(self) -> list[PitBacktestRunSummary]:
        if not self._runs_root.is_dir():
            return []
        items: list[PitBacktestRunSummary] = []
        for entry in self._runs_root.iterdir():
            if not entry.is_dir():
                continue
            summary = self._build_summary(entry)
            if summary is not None:
                items.append(summary)
        items.sort(key=lambda x: x.created_at or "", reverse=True)
        return items

    def get_run(self, run_id: str) -> PitBacktestRunDetail:
        run_dir = self._run_dir(run_id)
        if not run_dir.is_dir():
            raise PitBacktestNotFoundError(f"回测记录不存在: {run_id}")
        summary = self._build_summary(run_dir)
        if summary is None:
            raise PitBacktestNotFoundError(f"回测记录缺少有效数据: {run_id}")

        job = _read_json_safe(run_dir / "job.json") or {}
        summary_data = _read_json_safe(run_dir / "summary.json") or {}
        return PitBacktestRunDetail(
            **summary.model_dump(),
            config=job.get("config") or {},
            meta=summary_data.get("meta") or {},
            summaries=summary_data.get("summaries") or {},
            stats=summary_data.get("stats") or {},
            equity_curves=_read_equity_curves(run_dir / "equity_curves.csv"),
            weekly_logs=summary_data.get("weekly_logs") or [],
            trades=summary_data.get("trades") or {},
            log_tail=_read_log_tail(run_dir / "run.log", max_lines=120),
        )

    def _spawn(self, run_id: str, run_dir: Path, job_payload: dict[str, Any]) -> PitBacktestRunSummary:
        config = job_payload["config"]
        cmd = _build_cli_args(config, run_dir)
        log_path = run_dir / "run.log"
        run_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_path.open("ab")

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(self._project_root),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=_build_subprocess_env(),
            )
        except Exception as exc:
            log_file.close()
            job_payload["status"] = "FAILED"
            job_payload["error_message"] = f"启动回测进程失败: {exc}"
            job_payload["completed_at"] = datetime.now(UTC).isoformat()
            self._write_job_meta(run_dir, job_payload)
            raise

        job_payload["status"] = "RUNNING"
        job_payload["pid"] = proc.pid
        job_payload["started_at"] = datetime.now(UTC).isoformat()
        job_payload["completed_at"] = None
        job_payload["error_message"] = None
        self._write_job_meta(run_dir, job_payload)

        with self._lock:
            self._cancelled.discard(run_id)
            self._procs[run_id] = proc

        def _watch() -> None:
            try:
                rc = proc.wait()
            finally:
                log_file.close()
                with self._lock:
                    was_cancelled = run_id in self._cancelled
                    self._cancelled.discard(run_id)
                    if self._procs.get(run_id) is proc:
                        self._procs.pop(run_id, None)

            latest_job = _read_json_safe(run_dir / "job.json") or dict(job_payload)
            latest_job["completed_at"] = datetime.now(UTC).isoformat()
            if was_cancelled:
                latest_job["status"] = "CANCELLED"
                latest_job["error_message"] = "已手动停止，可随时点击断点续跑"
            elif rc == 0 and (run_dir / "summary.json").is_file():
                final_summary = _read_json_safe(run_dir / "summary.json") or {}
                if not (final_summary.get("meta") or {}).get("in_progress"):
                    latest_job["status"] = "SUCCEEDED"
                    latest_job["error_message"] = None
                else:
                    latest_job["status"] = "FAILED"
                    latest_job["error_message"] = "回测未完整结束，可点击断点续跑"
            else:
                tail = _read_log_tail(log_path, max_lines=6)
                latest_job["status"] = "FAILED"
                latest_job["error_message"] = (
                    tail[-1] if tail else f"回测进程异常退出 (exit={rc})"
                )
            self._write_job_meta(run_dir, latest_job)

        threading.Thread(target=_watch, name=f"pit-bt-{run_id}", daemon=True).start()
        summary = self._build_summary(run_dir)
        assert summary is not None
        return summary

    def start_run(self, request: PitBacktestCreateRequest) -> PitBacktestRunSummary:
        self._runs_root.mkdir(parents=True, exist_ok=True)
        suffix = uuid.uuid4().hex[:6]
        run_id = f"backtest_{request.start_date.isoformat()}_{request.end_date.isoformat()}_{suffix}"
        run_dir = self._run_dir(run_id)
        now_iso = datetime.now(UTC).isoformat()
        job_payload: dict[str, Any] = {
            "run_id": run_id,
            "name": request.name.strip() if request.name else None,
            "status": "RUNNING",
            "config": request.model_dump(mode="json"),
            "created_at": now_iso,
            "started_at": now_iso,
            "completed_at": None,
            "error_message": None,
        }
        return self._spawn(run_id, run_dir, job_payload)

    def resume_run(self, run_id: str) -> PitBacktestRunSummary:
        run_dir = self._run_dir(run_id)
        if not run_dir.is_dir():
            raise PitBacktestNotFoundError(f"回测记录不存在: {run_id}")
        if self._is_running(run_id):
            raise PitBacktestConflictError("该回测任务正在运行中")
        job = _read_json_safe(run_dir / "job.json")
        if job is None or not job.get("config"):
            raise PitBacktestConflictError("该历史记录缺少启动参数，请新建回测任务")
        return self._spawn(run_id, run_dir, job)

    def cancel_run(self, run_id: str) -> PitBacktestRunSummary:
        run_dir = self._run_dir(run_id)
        if not run_dir.is_dir():
            raise PitBacktestNotFoundError(f"回测记录不存在: {run_id}")
        with self._lock:
            proc = self._procs.get(run_id)
            if proc is not None and proc.poll() is None:
                self._cancelled.add(run_id)
                proc.terminate()
        job = _read_json_safe(run_dir / "job.json")
        if job is not None:
            job["status"] = "CANCELLED"
            job["error_message"] = "已手动停止，可随时点击断点续跑"
            job["completed_at"] = datetime.now(UTC).isoformat()
            self._write_job_meta(run_dir, job)
        summary = self._build_summary(run_dir)
        assert summary is not None
        return summary

    def delete_run(self, run_id: str) -> None:
        run_dir = self._run_dir(run_id)
        if not run_dir.is_dir():
            raise PitBacktestNotFoundError(f"回测记录不存在: {run_id}")
        if self._is_running(run_id):
            raise PitBacktestConflictError("运行中的回测任务不可删除，请先停止")
        shutil.rmtree(run_dir)

    def shutdown(self) -> None:
        with self._lock:
            running = list(self._procs.items())
        for run_id, proc in running:
            if proc.poll() is None:
                with self._lock:
                    self._cancelled.add(run_id)
                try:
                    proc.terminate()
                except OSError:
                    pass


def load_pit_benchmark_series(
    benchmark: BenchmarkKey,
    start_date: date,
    end_date: date,
) -> PitBenchmarkSeriesResponse:
    """获取指定时间区间的宽基指数归一化基准曲线（历史区间自动落盘缓存）。"""
    from fin_arbiter.research.data.market_data import fetch_index_daily_kline

    if benchmark not in BENCHMARK_SPECS:
        raise ValueError(f"不支持的基准指数: {benchmark}")
    if end_date < start_date:
        raise ValueError("结束日期不能早于开始日期")

    symbol, label = BENCHMARK_SPECS[benchmark]
    cache_dir = _project_root() / "cache" / "benchmarks"
    cache_file = cache_dir / f"{benchmark}_{start_date.isoformat()}_{end_date.isoformat()}.json"

    raw_series: list[tuple[str, float]] = []
    if end_date < date.today() and cache_file.is_file():
        cached = _read_json_safe(cache_file)
        if isinstance(cached, list) and cached:
            raw_series = [(str(item[0]), float(item[1])) for item in cached if len(item) >= 2]

    if not raw_series:
        span_days = max((date.today() - start_date).days, (end_date - start_date).days) + 60
        span_days = max(span_days, 120)
        idx_df = fetch_index_daily_kline(symbol, days=span_days)
        if idx_df is not None and not idx_df.empty:
            idx_df = idx_df.sort_values("date", kind="stable")
            for _, row in idx_df.iterrows():
                d_str = str(row["date"])[:10]
                try:
                    d_obj = date.fromisoformat(d_str)
                    close_p = float(row["close"])
                except (TypeError, ValueError):
                    continue
                if start_date <= d_obj <= end_date and close_p > 0:
                    raw_series.append((d_str, close_p))
        if raw_series and end_date < date.today():
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(
                json.dumps([[d, c] for d, c in raw_series], ensure_ascii=False),
                encoding="utf-8",
            )

    points: list[PitBenchmarkPoint] = []
    if raw_series:
        base_close = raw_series[0][1]
        peak_nav = 1.0
        for d_str, close_p in raw_series:
            nav = close_p / base_close if base_close > 0 else 1.0
            peak_nav = max(peak_nav, nav)
            dd = (nav / peak_nav - 1.0) * 100.0 if peak_nav > 0 else 0.0
            points.append(
                PitBenchmarkPoint(
                    trade_date=d_str,
                    close=round(close_p, 4),
                    nav=round(nav, 6),
                    cumulative_return_pct=round((nav - 1.0) * 100.0, 2),
                    drawdown_pct=round(dd, 2),
                )
            )

    total_ret = points[-1].cumulative_return_pct if points else None
    max_dd = round(min((p.drawdown_pct for p in points), default=0.0), 2) if points else None
    return PitBenchmarkSeriesResponse(
        benchmark=benchmark,
        symbol=symbol,
        label=label,
        start_date=start_date.isoformat(),
        end_date=end_date.isoformat(),
        total_return_pct=total_ret,
        max_drawdown_pct=max_dd,
        points=points,
    )


_pit_backtest_manager = PitBacktestManager()


def get_pit_backtest_manager() -> PitBacktestManager:
    """获取全局 PIT 策略回测管理器单例。"""
    return _pit_backtest_manager
