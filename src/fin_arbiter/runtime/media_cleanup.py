"""会话关联本地配图（charts/sandbox）与上传附件（charts/uploads）生命周期清理工具。"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from sqlalchemy import distinct, select
from sqlalchemy.orm import Session, sessionmaker

from fin_arbiter.core.config import settings
from fin_arbiter.runtime.checkpointer import get_thread_messages
from fin_arbiter.runtime.models import LangGraphCheckpoint, ResearchTask
from fin_arbiter.runtime.service import _thread_task_condition

logger = logging.getLogger(__name__)

_SANDBOX_CHART_RE = re.compile(r"/api/v1/dispatch/sandbox-charts/([^/\s)\"'<>]+)")
_ATTACHMENT_URL_RE = re.compile(r"/api/v1/dispatch/attachments/([^/\s)\"'<>]+)")
_MEDIA_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"}


def _resolve_media_dirs(
    sandbox_dir: str | Path | None = None,
    uploads_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    sbx = Path(sandbox_dir or settings.sandbox_output_dir).resolve()
    upl = Path(uploads_dir).resolve() if uploads_dir is not None else (sbx.parent / "uploads").resolve()
    return sbx, upl


def _safe_filename(raw: str | None) -> str | None:
    if not raw or not isinstance(raw, str):
        return None
    name = unquote(raw.strip().split("?", 1)[0].split("#", 1)[0])
    if (
        not name
        or "/" in name
        or "\\" in name
        or name in {".", ".."}
        or Path(name).name != name
        or Path(name).suffix.lower() not in _MEDIA_EXTENSIONS
    ):
        return None
    return name


def _extract_from_text(text: str, sandbox_files: set[str], upload_files: set[str]) -> None:
    for match in _SANDBOX_CHART_RE.finditer(text):
        if fname := _safe_filename(match.group(1)):
            sandbox_files.add(fname)
    for match in _ATTACHMENT_URL_RE.finditer(text):
        if fname := _safe_filename(match.group(1)):
            upload_files.add(fname)


def extract_media_from_messages(messages: Sequence[dict[str, Any]]) -> tuple[set[str], set[str]]:
    """从序列化会话消息列表中提取引用的沙箱配图与上传附件文件名集合。"""
    sandbox_files: set[str] = set()
    upload_files: set[str] = set()
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str) and content:
            _extract_from_text(content, sandbox_files, upload_files)
        images = msg.get("images")
        if isinstance(images, list):
            for img in images:
                if not isinstance(img, str):
                    continue
                _extract_from_text(img, sandbox_files, upload_files)
                if fname := _safe_filename(img):
                    upload_files.add(fname)
    return sandbox_files, upload_files


def extract_media_from_tasks(tasks: Sequence[ResearchTask]) -> tuple[set[str], set[str]]:
    """从任务请求与结果载荷中提取引用的沙箱配图与上传附件文件名集合。"""
    sandbox_files: set[str] = set()
    upload_files: set[str] = set()
    for task in tasks:
        req_payload = task.request_payload if isinstance(task.request_payload, dict) else {}
        for img in req_payload.get("images") or ():
            if isinstance(img, str):
                _extract_from_text(img, sandbox_files, upload_files)
                if fname := _safe_filename(img):
                    upload_files.add(fname)

        res_payload = task.result_payload if isinstance(task.result_payload, dict) else None
        if res_payload is not None:
            artifacts = res_payload.get("artifacts")
            if isinstance(artifacts, dict):
                for item in artifacts.get("analysis_results") or ():
                    if not isinstance(item, dict):
                        continue
                    for chart in item.get("charts") or ():
                        if isinstance(chart, dict) and (
                            fname := _safe_filename(chart.get("filename"))
                        ):
                            sandbox_files.add(fname)
            try:
                blob = json.dumps(res_payload, ensure_ascii=False, default=str)
                _extract_from_text(blob, sandbox_files, upload_files)
            except Exception as exc:
                logger.debug("扫描任务载荷媒体引用失败: %s", exc)
    return sandbox_files, upload_files


def collect_thread_media(
    db: Session,
    thread_id: str,
    *,
    session_factory: sessionmaker[Session] | None = None,
) -> tuple[set[str], set[str]]:
    """汇总指定会话在检查点消息与任务表中关联的全部本地配图与上传附件。"""
    sandbox_files: set[str] = set()
    upload_files: set[str] = set()

    try:
        msgs = get_thread_messages(thread_id, session_factory=session_factory)
        m_sbx, m_upl = extract_media_from_messages(msgs)
        sandbox_files |= m_sbx
        upload_files |= m_upl
    except Exception as exc:
        logger.debug("提取会话 %s 检查点媒体引用失败: %s", thread_id, exc)

    try:
        tasks = list(db.scalars(select(ResearchTask).where(_thread_task_condition(thread_id))).all())
        t_sbx, t_upl = extract_media_from_tasks(tasks)
        sandbox_files |= t_sbx
        upload_files |= t_upl
    except Exception as exc:
        logger.debug("提取会话 %s 任务媒体引用失败: %s", thread_id, exc)

    return sandbox_files, upload_files


def delete_media_files(
    sandbox_files: Iterable[str],
    upload_files: Iterable[str],
    *,
    sandbox_dir: str | Path | None = None,
    uploads_dir: str | Path | None = None,
) -> tuple[int, int]:
    """安全删除指定的本地沙箱配图与上传附件文件，返回 (删除配图数, 删除附件数)。"""
    sbx_dir, upl_dir = _resolve_media_dirs(sandbox_dir, uploads_dir)
    deleted_charts = _unlink_in_dir(sbx_dir, sandbox_files)
    deleted_uploads = _unlink_in_dir(upl_dir, upload_files)
    return deleted_charts, deleted_uploads


def _unlink_in_dir(base_dir: Path, filenames: Iterable[str]) -> int:
    if not base_dir.is_dir():
        return 0
    count = 0
    for raw in set(filenames):
        fname = _safe_filename(raw)
        if not fname:
            continue
        target = (base_dir / fname).resolve()
        try:
            target.relative_to(base_dir)
        except ValueError:
            continue
        if target.is_file():
            try:
                target.unlink()
                count += 1
            except OSError as exc:
                logger.debug("删除本地媒体文件 %s 失败: %s", target, exc)
    return count


def purge_orphan_media(
    db: Session,
    *,
    session_factory: sessionmaker[Session] | None = None,
    max_age_days: int = 30,
    sandbox_dir: str | Path | None = None,
    uploads_dir: str | Path | None = None,
    now_ts: float | None = None,
) -> tuple[int, int]:
    """回收超过保留期且无任何存量会话或任务引用的孤儿配图与上传附件。"""
    sbx_dir, upl_dir = _resolve_media_dirs(sandbox_dir, uploads_dir)
    if not sbx_dir.is_dir() and not upl_dir.is_dir():
        return 0, 0

    cutoff = (now_ts if now_ts is not None else time.time()) - max(0, max_age_days) * 86400.0
    referenced_sbx: set[str] = set()
    referenced_upl: set[str] = set()

    tasks = list(db.scalars(select(ResearchTask)).all())
    t_sbx, t_upl = extract_media_from_tasks(tasks)
    referenced_sbx |= t_sbx
    referenced_upl |= t_upl

    thread_ids = list(db.scalars(select(distinct(LangGraphCheckpoint.thread_id))).all())
    for tid in thread_ids:
        try:
            msgs = get_thread_messages(tid, session_factory=session_factory)
            m_sbx, m_upl = extract_media_from_messages(msgs)
            referenced_sbx |= m_sbx
            referenced_upl |= m_upl
        except Exception as exc:
            logger.debug("扫描会话 %s 检查点媒体引用失败: %s", tid, exc)
            continue

    removed_sbx = _purge_dir_orphans(sbx_dir, referenced_sbx, cutoff)
    removed_upl = _purge_dir_orphans(upl_dir, referenced_upl, cutoff)
    return removed_sbx, removed_upl


def _purge_dir_orphans(base_dir: Path, referenced: set[str], cutoff_ts: float) -> int:
    if not base_dir.is_dir():
        return 0
    removed = 0
    for path in list(base_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in _MEDIA_EXTENSIONS:
            continue
        if path.name in referenced:
            continue
        try:
            if path.stat().st_mtime <= cutoff_ts:
                path.unlink()
                removed += 1
        except OSError:
            continue
    return removed
