"""每日盘后自动结算与进化调度器。

在每个 A 股交易日收盘后按配置时间自动扫描到期或触线的待结算记忆，
执行批量结算、高信息量样本复盘与投资准则草案提炼；支持断电重启补跑、
单日幂等防重与随时手动触发或关闭。
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from datetime import UTC, datetime, time
from typing import Any

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from fin_arbiter.core.config import settings
from fin_arbiter.core.database import (
    DatabaseUnavailableError,
    DatabaseUnconfiguredError,
    get_db_session,
)
from fin_arbiter.core.models import AppSetting
from fin_arbiter.memory.batch import settle_due_memories
from fin_arbiter.memory.schema import BatchSettleRequest
from fin_arbiter.memory.settlement import SHANGHAI, is_exchange_trading_day

logger = logging.getLogger(__name__)

_STATE_LAST_DATE_KEY = "_AUTO_SETTLE_LAST_DATE"
_STATE_LAST_SUMMARY_KEY = "_AUTO_SETTLE_LAST_SUMMARY"


class AutoSettleLastResult(BaseModel):
    """最近一次自动/手动巡检的简要结果。"""

    run_date: str
    ran_at: str
    trigger: str
    scanned_count: int = 0
    settled_count: int = 0
    reflected_count: int = 0
    distilled_count: int = 0
    error: str | None = None


class AutoSettleStatusResponse(BaseModel):
    """每日盘后自动结算状态视图。"""

    enabled: bool
    schedule_time: str
    auto_approve_playbook: bool
    running: bool
    last_result: AutoSettleLastResult | None = None


def _parse_schedule_time(raw: str | None) -> time:
    text = (raw or "15:30").strip()
    parts = text.split(":")
    if len(parts) == 2:
        try:
            hh, mm = int(parts[0]), int(parts[1])
            if 0 <= hh <= 23 and 0 <= mm <= 59:
                return time(hh, mm)
        except ValueError:
            pass
    return time(15, 30)


def _read_persisted_state(session: Session) -> tuple[str | None, AutoSettleLastResult | None]:
    rows = {
        row.key: row.value
        for row in session.scalars(
            select(AppSetting).where(
                AppSetting.key.in_([_STATE_LAST_DATE_KEY, _STATE_LAST_SUMMARY_KEY])
            )
        ).all()
    }
    last_date = rows.get(_STATE_LAST_DATE_KEY) or None
    raw_summary = rows.get(_STATE_LAST_SUMMARY_KEY)
    last_result: AutoSettleLastResult | None = None
    if raw_summary:
        try:
            last_result = AutoSettleLastResult.model_validate(json.loads(raw_summary))
        except Exception:
            last_result = None
    return last_date, last_result


def _write_persisted_state(
    session: Session,
    *,
    run_date: str | None,
    result: AutoSettleLastResult,
) -> None:
    now = datetime.now(UTC)
    payloads: dict[str, str] = {
        _STATE_LAST_SUMMARY_KEY: json.dumps(result.model_dump(mode="json"), ensure_ascii=False),
    }
    if run_date is not None:
        payloads[_STATE_LAST_DATE_KEY] = run_date

    existing = {
        row.key: row
        for row in session.scalars(
            select(AppSetting).where(AppSetting.key.in_(list(payloads.keys())))
        ).all()
    }
    for key, val in payloads.items():
        row = existing.get(key)
        if row is None:
            session.add(AppSetting(key=key, value=val, updated_at=now))
        else:
            row.value = val
            row.updated_at = now


class DailyEvolutionScheduler:
    """每日盘后自动结算与进化后台调度器。"""

    def __init__(self, poll_interval_seconds: float = 60.0) -> None:
        self._poll_interval = poll_interval_seconds
        self._task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None
        self._run_lock = threading.Lock()
        self._is_running = False
        self._last_result_cache: AutoSettleLastResult | None = None

    async def startup(self) -> None:
        loop = asyncio.get_running_loop()
        if self._task is not None and not self._task.done() and self._task.get_loop() is loop:
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._loop(), name="finarbiter-daily-evolution")

    async def shutdown(self) -> None:
        task = self._task
        stop_event = self._stop_event
        self._task = None
        self._stop_event = None
        if task is None:
            return
        try:
            loop = asyncio.get_running_loop()
            same_loop = task.get_loop() is loop
        except RuntimeError:
            same_loop = False
        if same_loop:
            if stop_event is not None:
                stop_event.set()
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def _loop(self) -> None:
        assert self._stop_event is not None
        # 启动后稍作延迟，避开冷启动瞬时竞争
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=5.0)
            return
        except TimeoutError:
            pass

        while not self._stop_event.is_set():
            try:
                await asyncio.to_thread(self.tick_sync)
            except Exception as exc:
                logger.warning("每日自动进化巡检异常: %s", exc)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._poll_interval)
                return
            except TimeoutError:
                continue

    def get_status(self, session: Session | None = None) -> AutoSettleStatusResponse:
        last_result = self._last_result_cache
        if session is not None:
            try:
                _, persisted = _read_persisted_state(session)
                if persisted is not None:
                    last_result = persisted
                    self._last_result_cache = persisted
            except Exception as exc:
                logger.debug("读取自动结算持久化状态失败: %s", exc)
        else:
            try:
                gen = get_db_session()
                s = next(gen)
                try:
                    _, persisted = _read_persisted_state(s)
                    if persisted is not None:
                        last_result = persisted
                        self._last_result_cache = persisted
                finally:
                    try:
                        next(gen)
                    except StopIteration:
                        pass
            except (DatabaseUnconfiguredError, DatabaseUnavailableError):
                pass
            except Exception as exc:
                logger.debug("读取自动结算持久化状态失败: %s", exc)

        return AutoSettleStatusResponse(
            enabled=bool(settings.auto_settle_enabled),
            schedule_time=settings.auto_settle_time or "15:30",
            auto_approve_playbook=bool(settings.auto_settle_auto_approve),
            running=self._is_running,
            last_result=last_result,
        )

    def tick_sync(
        self,
        *,
        now_utc: datetime | None = None,
        session: Session | None = None,
        force: bool = False,
        trigger: str = "SCHEDULED",
        settle_fn: Any = None,
    ) -> AutoSettleLastResult | None:
        """执行单次巡检；非强制模式下按开关、交易日、时间窗口与当日幂等标记判断是否运行。"""
        if not force and not settings.auto_settle_enabled:
            return None

        now = now_utc or datetime.now(UTC)
        now_cn = now.astimezone(SHANGHAI)
        today_str = now_cn.date().isoformat()

        if not force:
            if not is_exchange_trading_day(now_cn.date()):
                return None
            target_t = _parse_schedule_time(settings.auto_settle_time)
            if now_cn.time() < target_t:
                return None

        if not self._run_lock.acquire(blocking=False):
            return self._last_result_cache

        self._is_running = True
        try:
            if session is not None:
                return self._execute_in_session(
                    session,
                    now=now,
                    today_str=today_str,
                    force=force,
                    trigger=trigger,
                    commit=False,
                    settle_fn=settle_fn,
                )

            try:
                gen = get_db_session()
                s = next(gen)
            except (DatabaseUnconfiguredError, DatabaseUnavailableError):
                return None
            try:
                return self._execute_in_session(
                    s,
                    now=now,
                    today_str=today_str,
                    force=force,
                    trigger=trigger,
                    commit=True,
                    settle_fn=settle_fn,
                )
            finally:
                try:
                    next(gen)
                except StopIteration:
                    pass
        finally:
            self._is_running = False
            self._run_lock.release()

    def _execute_in_session(
        self,
        session: Session,
        *,
        now: datetime,
        today_str: str,
        force: bool,
        trigger: str,
        commit: bool,
        settle_fn: Any = None,
    ) -> AutoSettleLastResult | None:
        last_date, last_summary = _read_persisted_state(session)
        if not force and last_date == today_str:
            if last_summary is not None:
                self._last_result_cache = last_summary
            return None

        runner = settle_fn or settle_due_memories
        req = BatchSettleRequest(
            as_of=now,
            limit=50,
            auto_reflect=True,
            auto_distill=True,
            auto_approve_playbook=bool(settings.auto_settle_auto_approve),
        )
        try:
            batch_res = runner(session, req)
            result = AutoSettleLastResult(
                run_date=today_str,
                ran_at=now.isoformat(),
                trigger=trigger,
                scanned_count=batch_res.scanned_count,
                settled_count=batch_res.settled_count,
                reflected_count=len(batch_res.reflected_memory_ids),
                distilled_count=len(batch_res.distilled_playbook_rule_ids),
                error=None,
            )
            _write_persisted_state(session, run_date=today_str, result=result)
            if commit:
                session.commit()
            else:
                session.flush()
            self._last_result_cache = result
            logger.info(
                "每日进化巡检完成 (%s): 扫描 %d / 结算 %d / 反思 %d / 提炼准则 %d",
                trigger,
                result.scanned_count,
                result.settled_count,
                result.reflected_count,
                result.distilled_count,
            )
            return result
        except Exception as exc:
            if commit:
                session.rollback()
            err_result = AutoSettleLastResult(
                run_date=today_str,
                ran_at=now.isoformat(),
                trigger=trigger,
                error=str(exc),
            )
            try:
                _write_persisted_state(session, run_date=None, result=err_result)
                if commit:
                    session.commit()
                else:
                    session.flush()
            except Exception:
                if commit:
                    session.rollback()
            self._last_result_cache = err_result
            logger.warning("每日进化巡检执行失败 (%s): %s", trigger, exc)
            return err_result


_scheduler = DailyEvolutionScheduler()


def get_evolution_scheduler() -> DailyEvolutionScheduler:
    """获取全局每日进化调度器单例。"""
    return _scheduler
