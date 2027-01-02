"""会话删除、截断重生成联动清理本地配图/附件与孤儿文件回收单元测试。"""

from __future__ import annotations

import os
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from fin_arbiter.core.database import Base
from fin_arbiter.runtime.checkpointer import SqlAlchemyCheckpointSaver, get_thread_messages
from fin_arbiter.runtime.media_cleanup import (
    collect_thread_media,
    delete_media_files,
    extract_media_from_messages,
    purge_orphan_media,
)
from fin_arbiter.runtime.models import ResearchTask, TaskStatus


@pytest.fixture()
def session_factory():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    yield factory
    engine.dispose()


def _put_checkpoint_messages(factory: sessionmaker[Session], thread_id: str, messages: list) -> None:
    saver = SqlAlchemyCheckpointSaver(session_factory=factory)
    saver.put(
        {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}},
        {
            "v": 1,
            "id": str(uuid.uuid4()),
            "ts": datetime.now(UTC).isoformat(),
            "channel_values": {"messages": messages},
            "channel_versions": {"messages": 1},
            "versions_seen": {},
        },
        {"step": 1, "source": "loop"},
        {"messages": 1},
    )


def test_collect_and_delete_thread_media_with_traversal_protection(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    sbx_dir = tmp_path / "sandbox"
    upl_dir = tmp_path / "uploads"
    sbx_dir.mkdir()
    upl_dir.mkdir()

    chart_a = sbx_dir / "run1_chart.png"
    chart_keep = sbx_dir / "other_chart.png"
    upl_a = upl_dir / "att1.jpg"
    outside = tmp_path / "secret.png"
    for f in (chart_a, chart_keep, upl_a, outside):
        f.write_bytes(b"img")

    tid = "thread-cleanup-1"
    _put_checkpoint_messages(
        session_factory,
        tid,
        [
            HumanMessage(
                content="看看截图",
                additional_kwargs={"attachment_urls": ["/api/v1/dispatch/attachments/att1.jpg"]},
            ),
            AIMessage(
                content="![走势图](/api/v1/dispatch/sandbox-charts/run1_chart.png)\n![非法](/api/v1/dispatch/sandbox-charts/../secret.png)"
            ),
        ],
    )
    with session_factory() as db:
        db.add(
            ResearchTask(
                id=uuid.uuid4(),
                idempotency_key="idem-1",
                thread_id=tid,
                request_payload={"query": "看看截图", "images": ["att1.jpg"]},
                result_payload={
                    "artifacts": {
                        "analysis_results": [{"charts": [{"filename": "run1_chart.png"}]}]
                    }
                },
                status=TaskStatus.SUCCEEDED.value,
                created_at=datetime.now(UTC),
            )
        )
        db.commit()

        sbx_files, upl_files = collect_thread_media(db, tid, session_factory=session_factory)
        assert sbx_files == {"run1_chart.png"}
        assert upl_files == {"att1.jpg"}

        del_sbx, del_upl = delete_media_files(
            sbx_files | {"../secret.png"},
            upl_files,
            sandbox_dir=sbx_dir,
            uploads_dir=upl_dir,
        )
        assert (del_sbx, del_upl) == (1, 1)
        assert not chart_a.exists()
        assert not upl_a.exists()
        assert chart_keep.exists()
        assert outside.exists()


def test_truncate_media_diff_only_deletes_dropped_turns(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    sbx_dir = tmp_path / "sandbox"
    upl_dir = tmp_path / "uploads"
    sbx_dir.mkdir()
    upl_dir.mkdir()

    turn1_chart = sbx_dir / "t1.png"
    turn2_chart = sbx_dir / "t2.png"
    turn1_chart.write_bytes(b"1")
    turn2_chart.write_bytes(b"2")

    tid = "thread-trunc-1"
    _put_checkpoint_messages(
        session_factory,
        tid,
        [
            HumanMessage(content="第一问"),
            AIMessage(content="![图1](/api/v1/dispatch/sandbox-charts/t1.png)"),
            HumanMessage(content="第二问"),
            AIMessage(content="![图2](/api/v1/dispatch/sandbox-charts/t2.png)"),
        ],
    )
    before_sbx, before_upl = extract_media_from_messages(
        get_thread_messages(tid, session_factory=session_factory)
    )
    SqlAlchemyCheckpointSaver(session_factory=session_factory).truncate_thread_to_turns(tid, 1)
    after_sbx, after_upl = extract_media_from_messages(
        get_thread_messages(tid, session_factory=session_factory)
    )
    delete_media_files(
        before_sbx - after_sbx,
        before_upl - after_upl,
        sandbox_dir=sbx_dir,
        uploads_dir=upl_dir,
    )
    assert turn1_chart.exists()
    assert not turn2_chart.exists()


def test_purge_orphan_media_removes_only_stale_unreferenced_files(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    sbx_dir = tmp_path / "sandbox"
    upl_dir = tmp_path / "uploads"
    sbx_dir.mkdir()
    upl_dir.mkdir()

    now = time.time()
    old_ts = now - 40 * 86400

    referenced_old = sbx_dir / "referenced_old.png"
    orphan_old = sbx_dir / "orphan_old.png"
    orphan_fresh = sbx_dir / "orphan_fresh.png"
    orphan_upload_old = upl_dir / "orphan_old.jpg"

    for f in (referenced_old, orphan_old, orphan_fresh, orphan_upload_old):
        f.write_bytes(b"data")
    for f in (referenced_old, orphan_old, orphan_upload_old):
        os.utime(f, (old_ts, old_ts))

    _put_checkpoint_messages(
        session_factory,
        "active-thread",
        [AIMessage(content="![保留](/api/v1/dispatch/sandbox-charts/referenced_old.png)")],
    )

    with session_factory() as db:
        del_sbx, del_upl = purge_orphan_media(
            db,
            session_factory=session_factory,
            max_age_days=30,
            sandbox_dir=sbx_dir,
            uploads_dir=upl_dir,
            now_ts=now,
        )
    assert (del_sbx, del_upl) == (1, 1)
    assert referenced_old.exists()
    assert orphan_fresh.exists()
    assert not orphan_old.exists()
    assert not orphan_upload_old.exists()
