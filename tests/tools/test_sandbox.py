"""轻量 Docker 隔离计算与绘图沙箱单元测试。"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from fin_arbiter.agent.tools import DispatchToolExecutor
from fin_arbiter.core.execution import (
    BudgetExhaustedError,
    ExecutionContext,
    TaskCancelledError,
    execution_context_scope,
)
from fin_arbiter.research.analysts.schema import FundamentalFact
from fin_arbiter.research.sandbox import (
    PythonAnalysisResult,
    SandboxChartArtifact,
    SandboxUnavailableError,
    _collect_outputs,
    _minimal_host_env,
    build_docker_run_command,
    format_python_analysis_summary,
    run_python_analysis,
)


def _sample_kline_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"date": "2026-10-10", "open": 1500.0, "high": 1520.0, "low": 1495.0, "close": 1510.0, "volume": 10000},
            {"date": "2026-10-13", "open": 1512.0, "high": 1530.0, "low": 1505.0, "close": 1525.0, "volume": 12000},
        ]
    )


def _sample_fundamental_fact(stock_code: str = "600519") -> FundamentalFact:
    return FundamentalFact(
        stock_code=stock_code,
        report_period="2026Q3",
        roe=28.5,
        pe_ttm=22.4,
        summary="贵州茅台财务稳健",
    )


def _extract_mount_dir(cmd: list[str], container_mount: str) -> Path:
    for idx, token in enumerate(cmd):
        if token == "-v" and idx + 1 < len(cmd):
            spec = cmd[idx + 1]
            if container_mount in spec:
                host_part, _rest = spec.split(":", 1)
                # Windows 盘符可能包含冒号（如 C:\...）
                if len(host_part) == 1 and spec[1] == ":":
                    prefix, _mount, _mode = spec.rsplit(":", 2)
                    return Path(prefix)
                return Path(host_part)
    raise AssertionError(f"未找到容器挂载 {container_mount}: {cmd}")


def test_build_docker_run_command_and_minimal_env(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost/db")
    monkeypatch.setenv("WEB_SEARCH_API_KEY", "ws-secret")

    env = _minimal_host_env()
    assert "OPENAI_API_KEY" not in env
    assert "DATABASE_URL" not in env
    assert "WEB_SEARCH_API_KEY" not in env

    cmd = build_docker_run_command(
        image="fin-arbiter-sandbox:latest",
        container_name="fin-arbiter-sbx-test",
        input_dir=tmp_path / "in",
        output_dir=tmp_path / "out",
        memory_limit="512m",
        cpu_limit="1.0",
        pids_limit=64,
    )
    joined = " ".join(cmd)
    assert "--rm" in cmd
    assert "--network none" in joined
    assert "--read-only" in cmd
    assert "--cap-drop ALL" in joined
    assert "--security-opt no-new-privileges:true" in joined
    assert "--memory 512m" in joined
    assert "--memory-swap 512m" in joined
    assert "--cpus 1.0" in joined
    assert "--pids-limit 64" in joined
    assert ":/data:ro" in joined
    assert ":/output:rw" in joined
    assert "OPENAI_API_KEY" not in joined
    assert "DATABASE_URL" not in joined


def test_run_python_analysis_stages_data_and_collects_artifacts(tmp_path: Path):
    captured: dict[str, object] = {}

    def _fake_runner(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs["env"]
        in_dir = _extract_mount_dir(cmd, ":/data:ro")
        out_dir = _extract_mount_dir(cmd, ":/output:rw")

        assert (in_dir / "kline_600519.csv").is_file()
        assert (in_dir / "fundamental_600519.json").is_file()
        assert (in_dir / "custom_metrics.json").is_file()
        manifest = json.loads((in_dir / "manifest.json").read_text(encoding="utf-8"))
        assert "600519" in manifest["klines"]
        assert "600519" in manifest["fundamentals"]
        assert "custom_metrics" in manifest["datasets"]
        assert "print('ok')" in (in_dir / "_script.py").read_text(encoding="utf-8")

        (out_dir / "result.json").write_text(
            json.dumps({"max_drawdown_pct": -12.34, "corr": 0.68}),
            encoding="utf-8",
        )
        (out_dir / "drawdown.png").write_bytes(b"\x89PNG\r\n\x1a\nfake-png")
        (out_dir / "notes.txt").write_text("ignored non-image", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="max_drawdown=-12.34%\n", stderr="")

    chart_dir = tmp_path / "persisted_charts"
    res = run_python_analysis(
        "print('ok')",
        title="回撤与相关性计算",
        stock_codes=["600519.SH"],
        include_financials=True,
        datasets={"custom_metrics": {"threshold": 0.2}},
        output_dir=chart_dir,
        kline_fetcher=lambda code, **_kwargs: _sample_kline_df(),
        fundamental_fetcher=lambda code: _sample_fundamental_fact(code),
        command_runner=_fake_runner,
    )

    assert res.status == "SUCCEEDED"
    assert res.code == "print('ok')"
    assert res.exit_code == 0
    assert res.structured_output == {"max_drawdown_pct": -12.34, "corr": 0.68}
    assert "max_drawdown=-12.34%" in res.stdout
    assert "/data/kline_600519.csv" in res.staged_files
    assert "/data/fundamental_600519.json" in res.staged_files
    assert "/data/custom_metrics.json" in res.staged_files
    assert len(res.charts) == 1
    assert res.charts[0].mime_type == "image/png"
    persisted_path = Path(res.charts[0].path)
    assert persisted_path.parent == chart_dir.resolve()
    assert persisted_path.read_bytes().startswith(b"\x89PNG")

    summary = format_python_analysis_summary(res)
    assert "回撤与相关性计算" in summary
    assert "max_drawdown_pct" in summary
    assert str(persisted_path) in summary


def test_run_python_analysis_validation_and_partial_warning(tmp_path: Path):
    with pytest.raises(ValueError, match="非法数据集名称"):
        run_python_analysis(
            "print(1)",
            datasets={"../escape": {"a": 1}},
            output_dir=tmp_path,
        )

    with pytest.raises(ValueError, match="非法数据集名称"):
        run_python_analysis(
            "print(1)",
            datasets={"manifest": {"a": 1}},
            output_dir=tmp_path,
        )

    with pytest.raises(ValueError, match="全部请求标的的行情数据预置失败"):
        run_python_analysis(
            "print(1)",
            stock_codes=["600519"],
            output_dir=tmp_path,
            kline_fetcher=MagicMock(side_effect=RuntimeError("network error")),
            command_runner=MagicMock(),
        )

    def _partial_kline(code: str, **_kwargs):
        if code == "000858":
            raise RuntimeError("no data")
        return _sample_kline_df()

    res = run_python_analysis(
        "print('partial ok')",
        stock_codes=["600519", "000858"],
        output_dir=tmp_path,
        kline_fetcher=_partial_kline,
        command_runner=lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 0, stdout="partial ok", stderr=""),
    )
    assert res.status == "SUCCEEDED"
    assert any("000858" in w for w in res.warnings)


def test_run_python_analysis_timeout_oom_and_docker_unavailable(tmp_path: Path):
    calls: list[list[str]] = []

    def _timeout_runner(cmd, **kwargs):
        calls.append(cmd)
        if cmd[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"], output=b"partial line")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    timeout_res = run_python_analysis(
        "import time; time.sleep(60)",
        datasets={"x": [1, 2, 3]},
        timeout_seconds=2,
        output_dir=tmp_path,
        command_runner=_timeout_runner,
    )
    assert timeout_res.status == "TIMEOUT"
    assert timeout_res.code == "import time; time.sleep(60)"
    assert "partial line" in timeout_res.stdout
    assert any(c[:3] == ["docker", "rm", "-f"] for c in calls)

    with pytest.raises(SandboxUnavailableError, match="未检测到 docker CLI"):
        run_python_analysis(
            "print(1)",
            datasets={"x": [1]},
            output_dir=tmp_path,
            command_runner=MagicMock(side_effect=FileNotFoundError("docker")),
        )

    with pytest.raises(SandboxUnavailableError, match="沙箱镜像不存在"):
        run_python_analysis(
            "print(1)",
            datasets={"x": [1]},
            output_dir=tmp_path,
            command_runner=lambda cmd, **_kwargs: subprocess.CompletedProcess(
                cmd, 125, stdout="", stderr="Unable to find image 'fin-arbiter-sandbox:latest' locally"
            ),
        )

    oom_res = run_python_analysis(
        "a = 'x' * (10**9)",
        datasets={"x": [1]},
        output_dir=tmp_path,
        command_runner=lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 137, stdout="", stderr="Killed"),
    )
    assert oom_res.status == "FAILED"
    assert oom_res.exit_code == 137
    assert "内存超限" in oom_res.stderr

    err_res = run_python_analysis(
        "1/0",
        datasets={"x": [1]},
        output_dir=tmp_path,
        command_runner=lambda cmd, **_kwargs: subprocess.CompletedProcess(
            cmd, 1, stdout="A" * 9000, stderr="ZeroDivisionError"
        ),
    )
    assert err_res.status == "FAILED"
    assert err_res.exit_code == 1
    assert "已截断" in err_res.stdout
    assert "ZeroDivisionError" in err_res.stderr


def test_run_python_analysis_respects_execution_context(tmp_path: Path):
    cancelled_ctx = ExecutionContext(task_id="sbx-cancel")
    cancelled_ctx.mark_cancelled()
    with execution_context_scope(cancelled_ctx), pytest.raises(TaskCancelledError):
        run_python_analysis("print(1)", datasets={"x": [1]}, output_dir=tmp_path)

    expired_ctx = ExecutionContext(
        task_id="sbx-expired",
        deadline=datetime.now(UTC) - timedelta(seconds=1),
    )
    with execution_context_scope(expired_ctx), pytest.raises(BudgetExhaustedError):
        run_python_analysis("print(1)", datasets={"x": [1]}, output_dir=tmp_path)


def test_collect_outputs_skips_invalid_json_oversize_and_symlink(tmp_path: Path):
    out_dir = tmp_path / "out"
    persist_dir = tmp_path / "persist"
    out_dir.mkdir()
    secret = tmp_path / "secret.png"
    secret.write_bytes(b"\x89PNGsecret")
    (out_dir / "result.json").write_text("{bad json", encoding="utf-8")
    (out_dir / "too_big.png").write_bytes(b"0" * (5 * 1024 * 1024 + 10))
    (out_dir / "ok.svg").write_text("<svg/>", encoding="utf-8")
    symlink_path = out_dir / "leak.png"
    try:
        symlink_path.symlink_to(secret)
    except OSError:
        pass

    warnings: list[str] = []
    structured, charts = _collect_outputs(
        temp_output_dir=out_dir,
        persist_dir=persist_dir,
        run_id="r1",
        warnings=warnings,
    )
    assert structured is None
    assert [c.mime_type for c in charts] == ["image/svg+xml"]
    assert any("result.json" in w for w in warnings)
    assert any("too_big.png" in w for w in warnings)


def test_collect_outputs_normalizes_nan_and_infinity_to_none(tmp_path: Path):
    out_dir = tmp_path / "out"
    persist_dir = tmp_path / "persist"
    out_dir.mkdir()
    (out_dir / "result.json").write_text(
        '{"rows": [{"date": "2025-11-27", "close": 521.81, "chg_pct": NaN, "inf": Infinity, "ninf": -Infinity}]}',
        encoding="utf-8",
    )

    warnings: list[str] = []
    structured, _charts = _collect_outputs(
        temp_output_dir=out_dir,
        persist_dir=persist_dir,
        run_id="r2",
        warnings=warnings,
    )
    assert structured == {
        "rows": [{"date": "2025-11-27", "close": 521.81, "chg_pct": None, "inf": None, "ninf": None}]
    }
    assert json.dumps(structured, allow_nan=False)
    assert warnings == []


@pytest.mark.asyncio
async def test_tool_executor_run_python_analysis_success_and_unavailable():
    ok_result = PythonAnalysisResult(
        title="区间回撤",
        status="SUCCEEDED",
        exit_code=0,
        stdout="drawdown=-5.2%",
        structured_output={"max_drawdown_pct": -5.2},
        charts=[
            SandboxChartArtifact(
                filename="r1_chart.png",
                path="C:/charts/sandbox/r1_chart.png",
                mime_type="image/png",
                size_bytes=512,
            )
        ],
        staged_files=["/data/kline_600519.csv"],
        elapsed=0.8,
    )
    ok_executor = DispatchToolExecutor(python_analysis_handler=MagicMock(return_value=ok_result))
    ok_summary, ok_artifact = await ok_executor.run_python_analysis(
        title="区间回撤",
        code="print(1)",
        stock_codes=["600519"],
    )
    assert "区间回撤" in ok_summary
    assert "drawdown=-5.2%" in ok_summary
    assert ok_artifact == ok_result

    mock_handler = MagicMock(
        side_effect=SandboxUnavailableError("Docker 未启动，请构建 fin-arbiter-sandbox:latest")
    )
    executor = DispatchToolExecutor(python_analysis_handler=mock_handler)

    summary, artifact = await executor.run_python_analysis(
        title="区间回撤",
        code="print(1)",
        stock_codes=["600519"],
    )
    assert "【隔离计算沙箱不可用】" in summary
    assert artifact is None


def test_docker_precheck_fails_fast_before_fetching_market_data(monkeypatch, tmp_path: Path):
    """未检测到 Docker 或镜像缺失时，前置快速失败且不触发行情数据拉取。"""
    kline_fetcher = MagicMock(return_value=_sample_kline_df())
    monkeypatch.setattr("fin_arbiter.research.sandbox.shutil.which", lambda _name: None)

    with pytest.raises(SandboxUnavailableError, match="未检测到 docker CLI"):
        run_python_analysis(
            "print(1)",
            stock_codes=["600519"],
            output_dir=tmp_path / "out",
            mode="docker",
            kline_fetcher=kline_fetcher,
        )
    kline_fetcher.assert_not_called()

    monkeypatch.setattr("fin_arbiter.research.sandbox.shutil.which", lambda _name: "/usr/bin/docker")
    monkeypatch.setattr(
        "fin_arbiter.research.sandbox.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=args[0],
            returncode=1,
            stdout="",
            stderr="Error: No such image: fin-arbiter-sandbox:latest",
        ),
    )
    with pytest.raises(SandboxUnavailableError, match="镜像不存在"):
        run_python_analysis(
            "print(1)",
            stock_codes=["600519"],
            output_dir=tmp_path / "out",
            mode="docker",
            kline_fetcher=kline_fetcher,
        )
    kline_fetcher.assert_not_called()


def test_local_sandbox_mode_executes_script_and_isolates_env(monkeypatch, tmp_path: Path):
    """验证 SANDBOX_MODE=local 子进程隔离环境变量、映射 /data 与 /output 并产出图表。"""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-must-not-leak")
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@localhost/db")

    script = """
import json
import os
import pandas as pd
import matplotlib.pyplot as plt

assert "OPENAI_API_KEY" not in os.environ
assert "DATABASE_URL" not in os.environ

with open("/data/manifest.json", "r", encoding="utf-8") as f:
    manifest = json.load(f)
df = pd.read_csv("/data/kline_600519.csv")
last_close = float(df["close"].iloc[-1])

plt.figure(figsize=(3, 2))
plt.plot(df["close"].tolist())
plt.savefig("/output/trend.png")
plt.close()

with open("/output/result.json", "w", encoding="utf-8") as f:
    json.dump({"last_close": last_close, "rows": len(df), "has_manifest": "600519" in manifest["klines"]}, f)
print("local_ok")
"""
    res = run_python_analysis(
        script,
        title="本地子进程测试",
        stock_codes=["600519"],
        output_dir=tmp_path / "charts",
        mode="local",
        kline_fetcher=lambda code, days=250, adjust="qfq": _sample_kline_df(),
    )
    assert res.status == "SUCCEEDED", f"stderr={res.stderr}"
    assert "local_ok" in res.stdout
    assert res.structured_output == {"last_close": 1525.0, "rows": 2, "has_manifest": True}
    assert len(res.charts) == 1
    assert res.charts[0].filename.endswith("_trend.png")
    assert Path(res.charts[0].path).is_file()


def test_local_sandbox_applies_publication_matplotlib_style(tmp_path: Path):
    """验证本地沙箱 runner 预置研报级 Matplotlib 视觉基线且可被脚本覆盖。"""
    script = """
import json
import matplotlib.pyplot as plt

with open("/output/result.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "dpi": plt.rcParams["figure.dpi"],
            "spine_top": plt.rcParams["axes.spines.top"],
            "spine_right": plt.rcParams["axes.spines.right"],
            "bbox": plt.rcParams["savefig.bbox"],
            "facecolor": plt.rcParams["figure.facecolor"],
        },
        f,
    )
"""
    res = run_python_analysis(
        script,
        title="样式基线校验",
        output_dir=tmp_path / "charts",
        mode="local",
    )
    assert res.status == "SUCCEEDED", f"stderr={res.stderr}"
    assert res.structured_output == {
        "dpi": 150.0,
        "spine_top": False,
        "spine_right": False,
        "bbox": "tight",
        "facecolor": "#F8FAFC",
    }
