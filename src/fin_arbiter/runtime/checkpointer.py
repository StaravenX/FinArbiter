"""基于 SQLAlchemy 的 LangGraph 持久化 Checkpointer 实现。
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Iterator, Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
    writes_sort_key,
)
from sqlalchemy import delete, select

from fin_arbiter.core.database import get_session_factory
from fin_arbiter.runtime.models import LangGraphCheckpoint, LangGraphCheckpointWrite

if TYPE_CHECKING:
    from sqlalchemy.orm import Session, sessionmaker


def _strip_tool_artifacts(value: Any) -> Any:
    """持久化检查点前剥离 ToolMessage.artifact 浅拷贝。"""
    if isinstance(value, ToolMessage) and value.artifact is not None:
        return value.model_copy(update={"artifact": None})
    if isinstance(value, list):
        return [_strip_tool_artifacts(item) for item in value]
    if isinstance(value, dict):
        return {k: _strip_tool_artifacts(v) for k, v in value.items()}
    return value


class SqlAlchemyCheckpointSaver(BaseCheckpointSaver[str]):
    """基于 SQLAlchemy 持久化表的 LangGraph Checkpointer。"""

    def __init__(
        self,
        session_factory: sessionmaker[Session] | None = None,
    ) -> None:
        super().__init__()
        self._session_factory = session_factory
        self._lock = threading.Lock()

    def _get_factory(self) -> sessionmaker[Session]:
        return self._session_factory or get_session_factory()

    def _load_writes(
        self,
        session: Session,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
    ) -> list[tuple[str, str, Any]]:
        rows = list(
            session.scalars(
                select(LangGraphCheckpointWrite).where(
                    LangGraphCheckpointWrite.thread_id == thread_id,
                    LangGraphCheckpointWrite.checkpoint_ns == checkpoint_ns,
                    LangGraphCheckpointWrite.checkpoint_id == checkpoint_id,
                )
            ).all()
        )
        rows.sort(key=lambda r: writes_sort_key(r.task_path, r.task_id, r.idx))
        return [
            (r.task_id, r.channel, self.serde.loads_typed((r.value_type, r.value_blob)))
            for r in rows
        ]

    def _row_to_tuple(
        self,
        session: Session,
        row: LangGraphCheckpoint,
    ) -> CheckpointTuple:
        checkpoint: Checkpoint = self.serde.loads_typed((row.checkpoint_type, row.checkpoint_blob))
        metadata: CheckpointMetadata = self.serde.loads_typed((row.metadata_type, row.metadata_blob))
        pending_writes = self._load_writes(
            session, row.thread_id, row.checkpoint_ns, row.checkpoint_id
        )
        parent_config: RunnableConfig | None = (
            {
                "configurable": {
                    "thread_id": row.thread_id,
                    "checkpoint_ns": row.checkpoint_ns,
                    "checkpoint_id": row.parent_checkpoint_id,
                }
            }
            if row.parent_checkpoint_id
            else None
        )
        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": row.thread_id,
                    "checkpoint_ns": row.checkpoint_ns,
                    "checkpoint_id": row.checkpoint_id,
                }
            },
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_config,
            pending_writes=pending_writes,
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)

        with self._lock, self._get_factory()() as session:
            stmt = select(LangGraphCheckpoint).where(
                LangGraphCheckpoint.thread_id == thread_id,
                LangGraphCheckpoint.checkpoint_ns == checkpoint_ns,
            )
            if checkpoint_id:
                stmt = stmt.where(LangGraphCheckpoint.checkpoint_id == checkpoint_id)
            else:
                stmt = stmt.order_by(LangGraphCheckpoint.checkpoint_id.desc()).limit(1)

            row = session.scalar(stmt)
            if row is None:
                return None
            return self._row_to_tuple(session, row)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        with self._lock, self._get_factory()() as session:
            stmt = select(LangGraphCheckpoint)
            if config is not None:
                configurable = config.get("configurable") or {}
                if "thread_id" in configurable:
                    stmt = stmt.where(LangGraphCheckpoint.thread_id == configurable["thread_id"])
                if "checkpoint_ns" in configurable:
                    stmt = stmt.where(
                        LangGraphCheckpoint.checkpoint_ns == configurable["checkpoint_ns"]
                    )
                if checkpoint_id := get_checkpoint_id(config):
                    stmt = stmt.where(LangGraphCheckpoint.checkpoint_id == checkpoint_id)

            if before is not None and (before_id := get_checkpoint_id(before)):
                stmt = stmt.where(LangGraphCheckpoint.checkpoint_id < before_id)

            stmt = stmt.order_by(LangGraphCheckpoint.checkpoint_id.desc())
            rows = list(session.scalars(stmt).all())

            results: list[CheckpointTuple] = []
            for row in rows:
                cp_tuple = self._row_to_tuple(session, row)
                if filter and not all(
                    cp_tuple.metadata.get(k) == v for k, v in filter.items()
                ):
                    continue
                results.append(cp_tuple)
                if limit is not None and len(results) >= limit:
                    break

        yield from results

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        del new_versions
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        parent_checkpoint_id: str | None = config["configurable"].get("checkpoint_id")

        sanitized_checkpoint = _strip_tool_artifacts(checkpoint)
        cp_type, cp_blob = self.serde.dumps_typed(sanitized_checkpoint)
        meta_type, meta_blob = self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))

        with self._lock, self._get_factory()() as session:
            existing = session.get(
                LangGraphCheckpoint,
                (thread_id, checkpoint_ns, checkpoint["id"]),
            )
            if existing is not None:
                existing.parent_checkpoint_id = parent_checkpoint_id
                existing.checkpoint_type = cp_type
                existing.checkpoint_blob = bytes(cp_blob)
                existing.metadata_type = meta_type
                existing.metadata_blob = bytes(meta_blob)
            else:
                session.add(
                    LangGraphCheckpoint(
                        thread_id=thread_id,
                        checkpoint_ns=checkpoint_ns,
                        checkpoint_id=checkpoint["id"],
                        parent_checkpoint_id=parent_checkpoint_id,
                        checkpoint_type=cp_type,
                        checkpoint_blob=bytes(cp_blob),
                        metadata_type=meta_type,
                        metadata_blob=bytes(meta_blob),
                        created_at=datetime.now(UTC),
                    )
                )
            session.commit()

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id: str = config["configurable"]["checkpoint_id"]
        path_str = str(task_path)

        with self._lock, self._get_factory()() as session, session.no_autoflush:
            for seq_idx, (channel, value) in enumerate(writes):
                idx = WRITES_IDX_MAP.get(channel, seq_idx)
                existing = session.get(
                    LangGraphCheckpointWrite,
                    (thread_id, checkpoint_ns, checkpoint_id, task_id, idx),
                )
                if existing is not None and idx >= 0:
                    continue

                val_type, val_blob = self.serde.dumps_typed(_strip_tool_artifacts(value))
                if existing is not None:
                    existing.channel = channel
                    existing.value_type = val_type
                    existing.value_blob = bytes(val_blob)
                    existing.task_path = path_str
                else:
                    session.add(
                        LangGraphCheckpointWrite(
                            thread_id=thread_id,
                            checkpoint_ns=checkpoint_ns,
                            checkpoint_id=checkpoint_id,
                            task_id=task_id,
                            idx=idx,
                            channel=channel,
                            value_type=val_type,
                            value_blob=bytes(val_blob),
                            task_path=path_str,
                        )
                    )
            session.commit()

    def delete_thread(self, thread_id: str) -> None:
        with self._lock, self._get_factory()() as session:
            session.execute(
                delete(LangGraphCheckpointWrite).where(
                    LangGraphCheckpointWrite.thread_id == thread_id
                )
            )
            session.execute(
                delete(LangGraphCheckpoint).where(LangGraphCheckpoint.thread_id == thread_id)
            )
            session.commit()

    def truncate_thread_to_turns(self, thread_id: str, keep_turns: int) -> None:
        """将线程检查点回滚至仅保留前 keep_turns 轮完整对话的状态。"""
        if keep_turns <= 0:
            self.delete_thread(thread_id)
            return

        with self._lock, self._get_factory()() as session:
            rows = list(
                session.scalars(
                    select(LangGraphCheckpoint)
                    .where(
                        LangGraphCheckpoint.thread_id == thread_id,
                        LangGraphCheckpoint.checkpoint_ns == "",
                    )
                    .order_by(LangGraphCheckpoint.checkpoint_id.desc())
                ).all()
            )
            if not rows:
                return

            target_row: LangGraphCheckpoint | None = None
            for row in rows:
                cp: Checkpoint = self.serde.loads_typed((row.checkpoint_type, row.checkpoint_blob))
                msgs = (cp.get("channel_values") or {}).get("messages") or []
                human_count = sum(1 for m in msgs if isinstance(m, HumanMessage))
                if human_count == keep_turns:
                    target_row = row
                    break

            if target_row is not None:
                drop_ids = [
                    r.checkpoint_id for r in rows if r.checkpoint_id > target_row.checkpoint_id
                ]
                if drop_ids:
                    session.execute(
                        delete(LangGraphCheckpointWrite).where(
                            LangGraphCheckpointWrite.thread_id == thread_id,
                            LangGraphCheckpointWrite.checkpoint_id.in_(drop_ids),
                        )
                    )
                    session.execute(
                        delete(LangGraphCheckpoint).where(
                            LangGraphCheckpoint.thread_id == thread_id,
                            LangGraphCheckpoint.checkpoint_id.in_(drop_ids),
                        )
                    )
                session.execute(
                    delete(LangGraphCheckpointWrite).where(
                        LangGraphCheckpointWrite.thread_id == thread_id,
                        LangGraphCheckpointWrite.checkpoint_ns != "",
                    )
                )
                session.execute(
                    delete(LangGraphCheckpoint).where(
                        LangGraphCheckpoint.thread_id == thread_id,
                        LangGraphCheckpoint.checkpoint_ns != "",
                        LangGraphCheckpoint.created_at > target_row.created_at,
                    )
                )
                session.commit()
                return

            # 兜底：无精确匹配检查点时，在最新检查点上按第 keep_turns 条用户消息截断
            latest = rows[0]
            latest_cp: Checkpoint = self.serde.loads_typed(
                (latest.checkpoint_type, latest.checkpoint_blob)
            )
            channel_values = dict(latest_cp.get("channel_values") or {})
            msgs = list(channel_values.get("messages") or [])
            seen_humans = 0
            cut_idx = len(msgs)
            for idx, msg in enumerate(msgs):
                if isinstance(msg, HumanMessage):
                    if seen_humans == keep_turns:
                        cut_idx = idx
                        break
                    seen_humans += 1
            channel_values["messages"] = msgs[:cut_idx]
            patched_cp = dict(latest_cp)
            patched_cp["channel_values"] = channel_values
            cp_type, cp_blob = self.serde.dumps_typed(_strip_tool_artifacts(patched_cp))
            latest.checkpoint_type = cp_type
            latest.checkpoint_blob = bytes(cp_blob)
            session.commit()

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        items = await asyncio.to_thread(
            lambda: list(self.list(config, filter=filter, before=before, limit=limit))
        )
        for item in items:
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)


def _serialize_message(msg: Any) -> dict[str, Any]:
    """将 LangChain 消息对象转换为前端可读的统一字典结构。"""
    if isinstance(msg, HumanMessage):
        role = "user"
    elif isinstance(msg, AIMessage):
        role = "assistant"
    elif isinstance(msg, ToolMessage):
        role = "tool"
    elif isinstance(msg, SystemMessage):
        role = "system"
    else:
        role = str(getattr(msg, "type", "unknown"))

    raw_content = getattr(msg, "content", "")
    images: list[str] = []
    if isinstance(raw_content, str):
        content = raw_content
    elif isinstance(raw_content, list):
        text_parts: list[str] = []
        for part in raw_content:
            if isinstance(part, str):
                text_parts.append(part)
            elif isinstance(part, dict):
                if part.get("type") == "text" and isinstance(part.get("text"), str):
                    text_parts.append(part["text"])
                elif part.get("type") == "image_url":
                    img_obj = part.get("image_url")
                    img_url = img_obj.get("url") if isinstance(img_obj, dict) else None
                    if isinstance(img_url, str) and img_url:
                        images.append(img_url)
        content = "\n".join(text_parts)
    else:
        content = str(raw_content)

    # 优先使用轻量持久化附件 URL 供前端回显，避免返回巨大 data URL
    extra = getattr(msg, "additional_kwargs", None)
    if isinstance(extra, dict):
        saved_urls = extra.get("attachment_urls")
        if isinstance(saved_urls, list) and saved_urls:
            images = [str(u) for u in saved_urls if isinstance(u, str) and u]

    item: dict[str, Any] = {"role": role, "content": content}
    if images:
        item["images"] = images
    if isinstance(msg, AIMessage) and msg.tool_calls:
        item["tool_calls"] = [
            {"id": tc.get("id", ""), "name": tc.get("name", ""), "args": tc.get("args") or {}}
            for tc in msg.tool_calls
        ]
    if isinstance(msg, ToolMessage):
        item["tool_call_id"] = msg.tool_call_id
        if msg.name:
            item["name"] = msg.name
    return item


def get_thread_messages(
    thread_id: str,
    *,
    session_factory: sessionmaker[Session] | None = None,
) -> list[dict[str, Any]]:
    """读取指定会话线程最新检查点中的多轮对话消息序列。"""
    saver = SqlAlchemyCheckpointSaver(session_factory=session_factory)
    cp_tuple = saver.get_tuple({"configurable": {"thread_id": thread_id}})
    if cp_tuple is None:
        return []
    raw_messages = (cp_tuple.checkpoint.get("channel_values") or {}).get("messages") or []
    return [_serialize_message(m) for m in raw_messages]
