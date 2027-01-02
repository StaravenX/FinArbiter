"""轻量 Docker 隔离计算与绘图沙箱模块。"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

import pandas as pd
from pydantic import BaseModel, Field

from fin_arbiter.core.config import settings
from fin_arbiter.core.execution import check_execution_active, get_current_execution_context
from fin_arbiter.research.data.financial_data import fetch_fundamental_fact
from fin_arbiter.research.data.market_data import fetch_daily_kline, normalize_stock_code

logger = logging.getLogger(__name__)

_MAX_STOCK_CODES = 5
_MAX_DATASETS_BYTES = 2 * 1024 * 1024
_MAX_RESULT_JSON_BYTES = 64 * 1024
_MAX_CHART_BYTES = 5 * 1024 * 1024
_MAX_CHARTS = 5
_MAX_STDOUT_CHARS = 8000
_MAX_STDERR_CHARS = 4000
_DATASET_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")
_RESERVED_DATASET_KEYS = frozenset({"manifest", "_script", "_runner"})
_CHART_MIME_TYPES: dict[str, Literal["image/png", "image/svg+xml"]] = {
    ".png": "image/png",
    ".svg": "image/svg+xml",
}
_SANDBOX_BUILD_HINT = "docker build -f docker/sandbox.Dockerfile -t fin-arbiter-sandbox:latest ."
_HOST_ENV_ALLOWLIST = (
    "PATH",
    "DOCKER_HOST",
    "DOCKER_CONTEXT",
    "DOCKER_TLS_VERIFY",
    "DOCKER_CERT_PATH",
    "DOCKER_CONFIG",
    "HOME",
    "USERPROFILE",
    "LOCALAPPDATA",
    "APPDATA",
    "ProgramData",
    "SystemRoot",
    "WINDIR",
    "COMSPEC",
    "TEMP",
    "TMP",
)

_MPL_STYLE_SETUP = """
try:
    import matplotlib
    from cycler import cycler

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.sans-serif": [
                "WenQuanYi Zen Hei",
                "Noto Sans CJK SC",
                "Microsoft YaHei",
                "SimHei",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "figure.figsize": (8.5, 4.4),
            "figure.facecolor": "#F8FAFC",
            "savefig.facecolor": "#F8FAFC",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.2,
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.labelcolor": "#334155",
            "text.color": "#0F172A",
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.45,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "axes.prop_cycle": cycler(
                color=["#2563EB", "#64748B", "#DC2626", "#16A34A", "#D97706", "#0D9488"]
            ),
        }
    )
except Exception:
    pass
"""

_CONTAINER_RUNNER_CODE = (
    """import os
import runpy
from pathlib import Path

os.environ.setdefault("HOME", "/tmp")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
"""
    + _MPL_STYLE_SETUP
    + """
os.chdir("/output")
runpy.run_path("/data/_script.py", run_name="__main__")
"""
)

_LOCAL_RUNNER_TEMPLATE = (
    """import os
import runpy
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", {mpl_dir!r})
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
"""
    + _MPL_STYLE_SETUP.replace("{", "{{").replace("}", "}}")
    + """
os.chdir({output_dir!r})
runpy.run_path({script_path!r}, run_name="__main__")
"""
)


class SandboxUnavailableError(RuntimeError):
    """Docker CLI 缺失、守护进程未启动或沙箱镜像未构建异常。"""


class SandboxChartArtifact(BaseModel):
    """沙箱计算产出的持久化图表引用。"""

    filename: str
    path: str
    mime_type: Literal["image/png", "image/svg+xml"]
    size_bytes: int


class PythonAnalysisResult(BaseModel):
    """隔离沙箱数值计算与绘图结果。"""

    title: str = Field(default="量化计算分析")
    code: str = Field(default="")
    status: Literal["SUCCEEDED", "FAILED", "TIMEOUT"]
    exit_code: int | None = None
    stdout: str = Field(default="")
    stderr: str = Field(default="")
    structured_output: dict[str, Any] | list[Any] | None = None
    charts: list[SandboxChartArtifact] = Field(default_factory=list)
    staged_files: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    elapsed: float = Field(default=0.0)


def _truncate_text(text: str | bytes | None, limit: int) -> str:
    if text is None:
        return ""
    raw = text.decode("utf-8", errors="replace") if isinstance(text, bytes) else str(text)
    if len(raw) <= limit:
        return raw
    return f"{raw[:limit]}\n...[已截断，原始长度 {len(raw)} 字符]"


def _minimal_host_env() -> dict[str, str]:
    """构造最小化宿主机子进程环境变量，避免向 docker CLI 传递密钥或数据库凭据。"""
    return {k: v for k in _HOST_ENV_ALLOWLIST if (v := os.environ.get(k)) is not None}


def build_docker_run_command(
    *,
    image: str,
    container_name: str,
    input_dir: Path,
    output_dir: Path,
    memory_limit: str | None = None,
    cpu_limit: str | None = None,
    pids_limit: int | None = None,
) -> list[str]:
    """构建一次性只读断网、禁提权且资源受限的 Docker 容器运行命令。"""
    mem = (memory_limit or settings.sandbox_memory_limit or "512m").strip()
    cpu = (cpu_limit or settings.sandbox_cpu_limit or "1.0").strip()
    pids = pids_limit if pids_limit is not None else settings.sandbox_pids_limit

    return [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--memory",
        mem,
        "--memory-swap",
        mem,
        "--cpus",
        cpu,
        "--pids-limit",
        str(max(16, pids)),
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m",
        "-e",
        "HOME=/tmp",
        "-e",
        "MPLCONFIGDIR=/tmp/matplotlib",
        "-e",
        "MPLBACKEND=Agg",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "PYTHONUTF8=1",
        "-e",
        "DATA_DIR=/data",
        "-e",
        "OUTPUT_DIR=/output",
        "-v",
        f"{input_dir.resolve()}:/data:ro",
        "-v",
        f"{output_dir.resolve()}:/output:rw",
        image,
        "python",
        "-I",
        "/data/_runner.py",
    ]


def _stage_datasets(
    datasets: dict[str, Any] | None,
    input_dir: Path,
    manifest: dict[str, Any],
    staged_files: list[str],
) -> None:
    if not datasets:
        return

    encoded: list[tuple[str, str]] = []
    total_bytes = 0
    for key, value in datasets.items():
        if key in _RESERVED_DATASET_KEYS or not _DATASET_KEY_RE.match(key):
            raise ValueError(
                f"非法数据集名称 '{key}'：仅允许字母开头及字母/数字/下划线/短横线，且不能为保留名"
            )
        text = json.dumps(value, ensure_ascii=False, indent=2, default=str)
        total_bytes += len(text.encode("utf-8"))
        if total_bytes > _MAX_DATASETS_BYTES:
            raise ValueError("预置数据集总大小超过 2MB 上限")
        encoded.append((key, text))

    for key, text in encoded:
        filename = f"{key}.json"
        (input_dir / filename).write_text(text, encoding="utf-8")
        staged_files.append(f"/data/{filename}")
        manifest["datasets"][key] = f"/data/{filename}"


def _stage_stock_data(
    normalized_codes: list[str],
    kline_days: int,
    include_financials: bool,
    input_dir: Path,
    manifest: dict[str, Any],
    staged_files: list[str],
    warnings: list[str],
    kline_fetcher: Callable[..., pd.DataFrame],
    fundamental_fetcher: Callable[..., Any],
    has_datasets: bool,
) -> None:
    if not normalized_codes:
        return

    staged_any_kline = False
    for code in normalized_codes:
        check_execution_active()
        try:
            df = kline_fetcher(code, days=kline_days, adjust="qfq")
            if df is None or df.empty:
                raise ValueError(f"{code} K线数据为空")
            csv_name = f"kline_{code}.csv"
            df.to_csv(input_dir / csv_name, index=False, encoding="utf-8")
            staged_files.append(f"/data/{csv_name}")
            staged_any_kline = True
            date_range = (
                [str(df["date"].iloc[0]), str(df["date"].iloc[-1])]
                if "date" in df.columns
                else []
            )
            manifest["klines"][code] = {
                "path": f"/data/{csv_name}",
                "rows": len(df),
                "columns": [str(col) for col in df.columns],
                "date_range": date_range,
            }
        except Exception as exc:
            warnings.append(f"{code} 日K线预置失败: {exc}")

        if include_financials:
            try:
                fact = fundamental_fetcher(code)
                payload = fact.model_dump(mode="json") if isinstance(fact, BaseModel) else fact
                json_name = f"fundamental_{code}.json"
                (input_dir / json_name).write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8",
                )
                staged_files.append(f"/data/{json_name}")
                manifest["fundamentals"][code] = f"/data/{json_name}"
            except Exception as exc:
                warnings.append(f"{code} 基本面预置失败: {exc}")

    if not staged_any_kline and not has_datasets:
        raise ValueError("全部请求标的的行情数据预置失败，无法启动沙箱计算")


def _rewrite_local_paths(code: str, input_dir: Path, output_dir: Path) -> str:
    """将脚本中的 /data 与 /output 容器路径映射为当前临时隔离目录路径。"""
    in_posix = input_dir.resolve().as_posix().rstrip("/")
    out_posix = output_dir.resolve().as_posix().rstrip("/")
    rewritten = code.replace("/data/", f"{in_posix}/").replace("/output/", f"{out_posix}/")
    rewritten = re.sub(r'(["\'])/data\1', lambda m: f"{m.group(1)}{in_posix}{m.group(1)}", rewritten)
    rewritten = re.sub(
        r'(["\'])/output\1', lambda m: f"{m.group(1)}{out_posix}{m.group(1)}", rewritten
    )
    return rewritten


def _ensure_docker_sandbox_ready(
    image: str,
    host_env: dict[str, str],
) -> None:
    """在拉取行情与预置数据之前快速检测 Docker CLI、守护进程与沙箱镜像。"""
    if shutil.which("docker") is None:
        raise SandboxUnavailableError(
            f"未检测到 docker CLI，请安装并启动 Docker（{_SANDBOX_BUILD_HINT}），"
            "或在配置中切换 SANDBOX_MODE=local"
        )
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=3.0,
            env=host_env,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SandboxUnavailableError(
            f"未检测到 docker CLI，请安装并启动 Docker：{_SANDBOX_BUILD_HINT}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise SandboxUnavailableError("Docker 守护进程响应超时，请确认 Docker 服务正常运行") from exc

    if proc.returncode != 0:
        detail = _detect_docker_unavailable(proc.returncode, proc.stderr or "")
        raise SandboxUnavailableError(
            detail or f"未找到沙箱镜像 {image}，请执行：{_SANDBOX_BUILD_HINT}"
        )


def _stage_inputs(
    *,
    code: str,
    stock_codes: list[str] | None,
    kline_days: int,
    include_financials: bool,
    datasets: dict[str, Any] | None,
    input_dir: Path,
    output_dir: Path,
    kline_fetcher: Callable[..., pd.DataFrame],
    fundamental_fetcher: Callable[..., Any],
    mode: Literal["docker", "local"] = "docker",
    before_fetch_hook: Callable[[], None] | None = None,
) -> tuple[list[str], list[str]]:
    staged_files: list[str] = []
    warnings: list[str] = []
    manifest: dict[str, Any] = {"klines": {}, "fundamentals": {}, "datasets": {}}

    _stage_datasets(datasets, input_dir, manifest, staged_files)
    normalized_codes = (
        list(dict.fromkeys(normalize_stock_code(c) for c in stock_codes))
        if stock_codes
        else []
    )
    if len(normalized_codes) > _MAX_STOCK_CODES:
        raise ValueError(f"单次沙箱分析最多支持 {_MAX_STOCK_CODES} 只股票")

    if before_fetch_hook is not None:
        before_fetch_hook()

    _stage_stock_data(
        normalized_codes,
        kline_days,
        include_financials,
        input_dir,
        manifest,
        staged_files,
        warnings,
        kline_fetcher,
        fundamental_fetcher,
        has_datasets=bool(datasets),
    )

    if mode == "local":
        in_posix = input_dir.resolve().as_posix().rstrip("/")
        for kline_meta in manifest["klines"].values():
            kline_meta["path"] = str(kline_meta["path"]).replace("/data/", f"{in_posix}/")
        manifest["fundamentals"] = {
            k: str(v).replace("/data/", f"{in_posix}/")
            for k, v in manifest["fundamentals"].items()
        }
        manifest["datasets"] = {
            k: str(v).replace("/data/", f"{in_posix}/")
            for k, v in manifest["datasets"].items()
        }
        script_text = _rewrite_local_paths(code, input_dir, output_dir)
        runner_text = _LOCAL_RUNNER_TEMPLATE.format(
            mpl_dir=str((output_dir.parent / ".mpl").resolve()),
            output_dir=str(output_dir.resolve()),
            script_path=str((input_dir / "_script.py").resolve()),
        )
    else:
        script_text = code
        runner_text = _CONTAINER_RUNNER_CODE

    (input_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    staged_files.append("/data/manifest.json")
    (input_dir / "_script.py").write_text(script_text, encoding="utf-8")
    (input_dir / "_runner.py").write_text(runner_text, encoding="utf-8")
    return staged_files, warnings


def _detect_docker_unavailable(returncode: int, stderr: str) -> str | None:
    lowered = stderr.lower()
    if any(
        hint in lowered
        for hint in (
            "cannot connect to the docker daemon",
            "is the docker daemon running",
            "docker daemon is not running",
            "the system cannot find the file specified",
            "error during connect",
        )
    ):
        return f"Docker 守护进程未启动或不可连接，请先启动 Docker 后重试；首次使用需构建沙箱镜像：{_SANDBOX_BUILD_HINT}"
    if any(
        hint in lowered
        for hint in (
            "unable to find image",
            "pull access denied",
            "manifest unknown",
            "no such image",
        )
    ):
        return f"沙箱镜像不存在或未构建，请先执行构建命令：{_SANDBOX_BUILD_HINT}"
    if returncode == 125:
        detail = stderr.strip() or "docker run 启动失败"
        return f"Docker 容器启动失败（{detail}）。若未构建镜像请执行：{_SANDBOX_BUILD_HINT}"
    return None


def _collect_outputs(
    *,
    temp_output_dir: Path,
    persist_dir: Path,
    run_id: str,
    warnings: list[str],
) -> tuple[dict[str, Any] | list[Any] | None, list[SandboxChartArtifact]]:
    structured_output: dict[str, Any] | list[Any] | None = None
    charts: list[SandboxChartArtifact] = []
    resolved_out = temp_output_dir.resolve()

    for entry in sorted(temp_output_dir.iterdir(), key=lambda p: p.name):
        if entry.is_symlink() or not entry.is_file():
            continue
        try:
            resolved_entry = entry.resolve(strict=True)
            resolved_entry.relative_to(resolved_out)
        except (OSError, ValueError):
            continue

        if entry.name == "result.json":
            size = resolved_entry.stat().st_size
            if size > _MAX_RESULT_JSON_BYTES:
                warnings.append(f"result.json 超过 {_MAX_RESULT_JSON_BYTES // 1024}KB 上限，已忽略")
                continue
            try:
                parsed = json.loads(
                    resolved_entry.read_text(encoding="utf-8"),
                    parse_constant=lambda _: None,
                )
                if isinstance(parsed, (dict, list)):
                    structured_output = parsed
                else:
                    warnings.append("result.json 顶层必须为 JSON 对象或数组，已忽略")
            except (OSError, json.JSONDecodeError) as exc:
                warnings.append(f"result.json 解析失败: {exc}")
            continue

        suffix = entry.suffix.lower()
        mime_type = _CHART_MIME_TYPES.get(suffix)
        if mime_type is None or len(charts) >= _MAX_CHARTS:
            continue

        size = resolved_entry.stat().st_size
        if size > _MAX_CHART_BYTES:
            warnings.append(f"图表 {entry.name} 超过 5MB 上限，已忽略")
            continue

        safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", entry.stem).strip("_") or "chart"
        persist_dir.mkdir(parents=True, exist_ok=True)
        dest_name = f"{run_id}_{safe_stem}{suffix}"
        dest_path = (persist_dir / dest_name).resolve()
        shutil.copyfile(resolved_entry, dest_path)
        charts.append(
            SandboxChartArtifact(
                filename=dest_name,
                path=str(dest_path),
                mime_type=mime_type,
                size_bytes=size,
            )
        )

    return structured_output, charts


def _force_remove_container(
    container_name: str,
    command_runner: Callable[..., subprocess.CompletedProcess[str]],
    env: dict[str, str],
) -> None:
    try:
        command_runner(
            ["docker", "rm", "-f", container_name],
            capture_output=True,
            text=True,
            timeout=10,
            env=env,
            check=False,
        )
    except Exception as exc:
        logger.warning("清理超时沙箱容器 %s 失败: %s", container_name, exc)


def run_python_analysis(
    code: str,
    *,
    title: str = "量化计算分析",
    stock_codes: list[str] | None = None,
    kline_days: int = 250,
    include_financials: bool = False,
    datasets: dict[str, Any] | None = None,
    timeout_seconds: int | None = None,
    output_dir: str | Path | None = None,
    image: str | None = None,
    mode: Literal["docker", "local"] | None = None,
    kline_fetcher: Callable[..., pd.DataFrame] | None = None,
    fundamental_fetcher: Callable[..., Any] | None = None,
    command_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> PythonAnalysisResult:
    """在隔离沙箱（Docker 容器或受限本地子进程）中执行 Python 数值计算与图表绘制。"""
    if not code or not code.strip():
        raise ValueError("沙箱 Python 脚本不能为空")

    check_execution_active()
    started = time.perf_counter()

    raw_mode = (mode or settings.sandbox_mode or "docker").strip().lower()
    resolved_mode: Literal["docker", "local"] = "local" if raw_mode == "local" else "docker"

    effective_timeout = float(
        timeout_seconds if timeout_seconds is not None else settings.sandbox_timeout_seconds
    )
    ctx = get_current_execution_context()
    if ctx is not None:
        remaining = ctx.remaining_timeout()
        if remaining is not None:
            effective_timeout = min(effective_timeout, remaining)

    run_id = uuid.uuid4().hex[:12]
    container_name = f"fin-arbiter-sbx-{run_id}"
    resolved_image = (image or settings.sandbox_docker_image).strip()
    persist_dir = Path(output_dir or settings.sandbox_output_dir)
    runner = command_runner or subprocess.run
    host_env = _minimal_host_env()

    precheck_hook = (
        (lambda: _ensure_docker_sandbox_ready(resolved_image, host_env))
        if (resolved_mode == "docker" and command_runner is None)
        else None
    )

    with tempfile.TemporaryDirectory(prefix="fin_arbiter_sbx_") as tmp_root:
        root = Path(tmp_root)
        input_dir = root / "input"
        temp_output_dir = root / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        temp_output_dir.mkdir(parents=True, exist_ok=True)

        staged_files, warnings = _stage_inputs(
            code=code,
            stock_codes=stock_codes,
            kline_days=kline_days,
            include_financials=include_financials,
            datasets=datasets,
            input_dir=input_dir,
            output_dir=temp_output_dir,
            kline_fetcher=kline_fetcher or fetch_daily_kline,
            fundamental_fetcher=fundamental_fetcher or fetch_fundamental_fact,
            mode=resolved_mode,
            before_fetch_hook=precheck_hook,
        )

        if resolved_mode == "local":
            cmd = [sys.executable, str((input_dir / "_runner.py").resolve())]
        else:
            cmd = build_docker_run_command(
                image=resolved_image,
                container_name=container_name,
                input_dir=input_dir,
                output_dir=temp_output_dir,
            )

        check_execution_active()
        try:
            proc = runner(
                cmd,
                capture_output=True,
                text=True,
                timeout=max(1.0, effective_timeout),
                env=host_env,
                check=False,
            )
        except FileNotFoundError as exc:
            if resolved_mode == "local":
                raise SandboxUnavailableError(f"无法启动本地 Python 沙箱子进程：{exc}") from exc
            raise SandboxUnavailableError(
                f"未检测到 docker CLI，请安装并启动 Docker，然后获取镜像：{_SANDBOX_BUILD_HINT}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            if resolved_mode == "docker":
                _force_remove_container(container_name, runner, host_env)
            structured_output, charts = _collect_outputs(
                temp_output_dir=temp_output_dir,
                persist_dir=persist_dir,
                run_id=run_id,
                warnings=warnings,
            )
            return PythonAnalysisResult(
                title=title.strip() or "量化计算分析",
                code=code,
                status="TIMEOUT",
                exit_code=None,
                stdout=_truncate_text(exc.stdout, _MAX_STDOUT_CHARS),
                stderr=_truncate_text(exc.stderr, _MAX_STDERR_CHARS)
                or f"沙箱计算超时（限制 {effective_timeout:.0f}s），执行已终止。",
                structured_output=structured_output,
                charts=charts,
                staged_files=staged_files,
                warnings=warnings,
                elapsed=round(time.perf_counter() - started, 2),
            )

        raw_stdout = proc.stdout or ""
        raw_stderr = proc.stderr or ""
        if resolved_mode == "docker" and (
            unavailable_msg := _detect_docker_unavailable(proc.returncode, raw_stderr)
        ):
            raise SandboxUnavailableError(unavailable_msg)

        structured_output, charts = _collect_outputs(
            temp_output_dir=temp_output_dir,
            persist_dir=persist_dir,
            run_id=run_id,
            warnings=warnings,
        )

        stderr_text = _truncate_text(raw_stderr, _MAX_STDERR_CHARS)
        if proc.returncode == 137:
            oom_note = "容器因内存超限被终止（exit code 137）。"
            stderr_text = f"{oom_note}\n{stderr_text}" if stderr_text else oom_note

        return PythonAnalysisResult(
            title=title.strip() or "量化计算分析",
            code=code,
            status="SUCCEEDED" if proc.returncode == 0 else "FAILED",
            exit_code=proc.returncode,
            stdout=_truncate_text(raw_stdout, _MAX_STDOUT_CHARS),
            stderr=stderr_text,
            structured_output=structured_output,
            charts=charts,
            staged_files=staged_files,
            warnings=warnings,
            elapsed=round(time.perf_counter() - started, 2),
        )


def format_python_analysis_summary(result: PythonAnalysisResult) -> str:
    """将沙箱执行结果格式化为调度模型可读摘要。"""
    lines = [f"【沙箱计算: {result.title}】状态: {result.status}，耗时: {result.elapsed}s"]
    if result.staged_files:
        lines.append("预置只读文件: " + ", ".join(result.staged_files))
    if result.structured_output is not None:
        encoded = json.dumps(result.structured_output, ensure_ascii=False)
        if len(encoded) > 1500:
            encoded = encoded[:1500] + "..."
        lines.append(f"结构化输出: {encoded}")
    if result.stdout.strip():
        lines.append(f"标准输出:\n{result.stdout.strip()}")
    if result.charts:
        lines.append(
            "生成图表（正文对应段落可直接原位嵌入以下 Markdown 图片语法）:\n"
            + "\n".join(
                f"- {c.filename} ({c.mime_type}, {c.size_bytes} bytes): {c.path} | "
                f"Markdown: ![{result.title or c.filename}](/api/v1/dispatch/sandbox-charts/{quote(c.filename)})"
                for c in result.charts
            )
        )
    if result.stderr.strip():
        lines.append(f"标准错误:\n{result.stderr.strip()}")
    if result.warnings:
        lines.append("提示: " + "; ".join(result.warnings))
    return "\n".join(lines)
