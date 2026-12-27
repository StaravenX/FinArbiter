"""基于 PostgreSQL pgvector、BM25 与 RRF 倒数秩融合的点时（PIT）记忆检索引擎。"""

from __future__ import annotations

import logging
import math
import re
import warnings
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=SyntaxWarning, module="jieba")
    import jieba

from pgvector.sqlalchemy import Vector
from rank_bm25 import BM25Okapi
from sqlalchemy import and_, func, select, type_coerce
from sqlalchemy.orm import Session

from fin_arbiter.core.config import settings
from fin_arbiter.memory.models import AgentMemory
from fin_arbiter.memory.schema import (
    AgentMemoryResponse,
    MemorySearchItem,
    MemorySearchQuery,
    MemorySearchResponse,
    MemoryStatus,
    ReflectionType,
)
from fin_arbiter.records.ledger import ensure_utc

jieba.setLogLevel(logging.WARNING)
logger = logging.getLogger(__name__)

EmbedderFn = Callable[[list[str]], list[list[float]]]

RRF_K = 60
_WEIGHT_VECTOR = 1.0
_WEIGHT_BM25 = 1.0
_WEIGHT_META = 0.8
_ANALYZED_BOOST = 1.15
_VECTOR_SIM_THRESHOLD = 0.30
_RECALL_TOP_K = 30
_TOKEN_VALID_RE = re.compile(r"[a-z0-9_\u4e00-\u9fff]+")
_STOP_WORDS = frozenset({"的", "了", "和", "与", "或", "在", "是", "及", "将", "对", "并", "等"})


def _build_memory_search_text(mem: AgentMemory) -> str:
    """拼接情景记忆的可检索语义文本（标的、行业、策略、复盘摘要及结构化教训）。"""
    parts = [mem.stock_code, mem.rating]
    if mem.industry and mem.industry != "UNKNOWN":
        parts.append(mem.industry)
    if mem.strategy and mem.strategy != "UNKNOWN":
        parts.append(mem.strategy)
    if mem.summary:
        parts.append(mem.summary)

    analysis = mem.structured_analysis or {}
    if isinstance(analysis, dict):
        for lesson in analysis.get("reusable_lessons") or []:
            if not isinstance(lesson, dict):
                continue
            if txt := str(lesson.get("lesson") or "").strip():
                parts.append(txt)
            conds = lesson.get("applicability_conditions") or []
            if conds:
                parts.append(" ".join(str(c) for c in conds if c))
        for hyp in analysis.get("causal_hypotheses") or []:
            if isinstance(hyp, dict) and (htxt := str(hyp.get("hypothesis") or "").strip()):
                parts.append(htxt)
    return " ".join(p for p in parts if p)


def _tokenize_bm25(text: str) -> list[str]:
    """使用 jieba 搜索引擎模式切分中英文词元，保留词频供 BM25 统计。"""
    cleaned = text.strip().lower()
    if not cleaned:
        return []
    tokens: list[str] = []
    for raw in jieba.lcut_for_search(cleaned):
        tok = raw.strip()
        if not tok or tok in _STOP_WORDS:
            continue
        if _TOKEN_VALID_RE.search(tok):
            tokens.append(tok)
    return tokens


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """计算向量余弦相似度并裁剪到 [-1, 1]。"""
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(float(a) * float(a) for a in vec_a))
    norm_b = math.sqrt(sum(float(b) * float(b) for b in vec_b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def _resolve_embedding_config() -> tuple[str, str, str | None] | None:
    model_name = settings.embedding_model.strip()
    api_key = settings.embedding_api_key.strip() or settings.openai_api_key.strip()
    if not model_name or not api_key:
        return None
    base_url = settings.embedding_api_base.strip() or (settings.openai_api_base or "").strip() or None
    return model_name, api_key, base_url


def _compute_embeddings(
    texts: list[str],
    *,
    embedder: EmbedderFn | None = None,
) -> tuple[list[list[float]] | None, str | None]:
    """调用自定义或 OpenAI 兼容 Embedding 接口生成向量，不可用时安全降级返回 (None, None)。"""
    if not texts:
        return None, None
    if embedder is not None:
        try:
            vectors = embedder(texts)
            if len(vectors) == len(texts):
                return [[float(x) for x in v] for v in vectors], "custom"
        except Exception as exc:
            logger.warning("自定义 Embedding 调用失败，降级为 BM25 检索: %s", exc)
        return None, None

    cfg = _resolve_embedding_config()
    if cfg is None:
        return None, None
    model_name, api_key, base_url = cfg
    try:
        from langchain_openai import OpenAIEmbeddings

        client = OpenAIEmbeddings(
            model=model_name,
            api_key=api_key,  # type: ignore[arg-type]
            base_url=base_url,
            check_embedding_ctx_length=False,
        )
        vectors = client.embed_documents(texts)
        if len(vectors) == len(texts):
            return [[float(x) for x in v] for v in vectors], model_name
    except Exception as exc:
        logger.warning("Embedding 接口调用失败，自动降级为 BM25 检索: %s", exc)
    return None, None


def refresh_memory_embedding(
    mem: AgentMemory,
    *,
    embedder: EmbedderFn | None = None,
) -> bool:
    """按记忆当前可检索文本同步计算并更新持久化向量列。"""
    text = _build_memory_search_text(mem).strip()
    if not text:
        return False
    vectors, model_name = _compute_embeddings([text], embedder=embedder)
    if not vectors or model_name is None:
        return False
    mem.embedding = vectors[0]
    mem.embedding_model = model_name
    return True


def _pit_conditions(as_of: datetime) -> list[Any]:
    return [
        AgentMemory.status == MemoryStatus.SETTLED.value,
        AgentMemory.available_at.is_not(None),
        AgentMemory.available_at <= as_of,
        AgentMemory.settled_at.is_not(None),
        AgentMemory.settled_at <= as_of,
        AgentMemory.due_at <= as_of,
    ]


def _build_vector_recall_stmt(
    base_conditions: list[Any],
    query_vec: list[float],
    model_name: str,
    top_k: int,
) -> Any:
    """构造 PostgreSQL pgvector 原生 <=> 余弦距离召回查询（与 PIT 硬过滤同表执行）。"""
    distance_expr = type_coerce(AgentMemory.embedding, Vector()).cosine_distance(query_vec).label("cosine_distance")
    return (
        select(AgentMemory, distance_expr)
        .where(
            *base_conditions,
            AgentMemory.embedding.is_not(None),
            AgentMemory.embedding_model == model_name,
        )
        .order_by(distance_expr.asc(), AgentMemory.available_at.desc(), AgentMemory.id.desc())
        .limit(top_k)
    )


def _recall_by_vector(
    session: Session,
    base_conditions: list[Any],
    q_text: str,
    *,
    embedder: EmbedderFn | None = None,
) -> list[tuple[AgentMemory, float]]:
    vectors, vec_model = _compute_embeddings([q_text], embedder=embedder)
    if not vectors or vec_model is None:
        return []
    query_vec = vectors[0]

    bind = session.get_bind()
    dialect_name = bind.dialect.name if bind is not None else ""
    if dialect_name == "postgresql":
        stmt = _build_vector_recall_stmt(base_conditions, query_vec, vec_model, _RECALL_TOP_K)
        rows = session.execute(stmt).all()
        hits: list[tuple[AgentMemory, float]] = []
        for mem, dist in rows:
            sim = 1.0 - float(dist)
            if sim >= _VECTOR_SIM_THRESHOLD:
                hits.append((mem, sim))
        return hits

    rows_non_pg = (
        session.execute(
            select(AgentMemory)
            .where(
                *base_conditions,
                AgentMemory.embedding.is_not(None),
                AgentMemory.embedding_model == vec_model,
            )
            .order_by(AgentMemory.available_at.desc(), AgentMemory.id.desc())
        )
        .scalars()
        .all()
    )
    scored: list[tuple[float, datetime, Any, AgentMemory]] = []
    for mem in rows_non_pg:
        if not isinstance(mem.embedding, list):
            continue
        sim = _cosine_similarity(query_vec, mem.embedding)
        if sim >= _VECTOR_SIM_THRESHOLD:
            avail_ts = ensure_utc(mem.available_at) or datetime.min.replace(tzinfo=UTC)
            scored.append((sim, avail_ts, mem.id, mem))
    scored.sort(key=lambda it: (it[0], it[1], it[2]), reverse=True)
    return [(mem, sim) for sim, _ts, _mid, mem in scored[:_RECALL_TOP_K]]


def _recall_by_bm25(
    candidates: list[AgentMemory],
    q_text: str,
) -> list[tuple[AgentMemory, float]]:
    q_tokens = _tokenize_bm25(q_text)
    if not q_tokens or not candidates:
        return []

    indexed_mems: list[AgentMemory] = []
    corpus_tokens: list[list[str]] = []
    for mem in candidates:
        toks = _tokenize_bm25(_build_memory_search_text(mem))
        if toks:
            indexed_mems.append(mem)
            corpus_tokens.append(toks)
    if not corpus_tokens:
        return []

    bm25 = BM25Okapi(corpus_tokens)
    for term, orig_idf in list(bm25.idf.items()):
        if orig_idf <= 0.0:
            df = sum(1 for df_map in bm25.doc_freqs if term in df_map)
            if bm25.corpus_size < 4 or (df / bm25.corpus_size) <= 0.6:
                bm25.idf[term] = math.log(1.0 + (bm25.corpus_size - df + 0.5) / (df + 0.5))
            else:
                bm25.idf[term] = 0.0

    scores = bm25.get_scores(q_tokens)
    scored: list[tuple[float, datetime, Any, AgentMemory]] = []
    for mem, raw_score in zip(indexed_mems, scores, strict=True):
        score = float(raw_score)
        if score <= 0.0:
            continue
        avail_ts = ensure_utc(mem.available_at) or datetime.min.replace(tzinfo=UTC)
        scored.append((score, avail_ts, mem.id, mem))

    scored.sort(key=lambda it: (it[0], it[1], it[2]), reverse=True)
    return [(mem, score) for score, _ts, _mid, mem in scored[:_RECALL_TOP_K]]


def _recall_by_metadata(
    candidates: list[AgentMemory],
    query: MemorySearchQuery,
) -> list[tuple[AgentMemory, list[str]]]:
    if not (query.stock_code or query.industry or query.strategy):
        return []

    scored: list[tuple[int, datetime, Any, AgentMemory, list[str]]] = []
    for mem in candidates:
        weight = 0
        tags: list[str] = []
        if query.stock_code and mem.stock_code == query.stock_code:
            weight += 3
            tags.append(f"标的代码匹配({mem.stock_code})")
        if query.industry and mem.industry == query.industry and mem.industry != "UNKNOWN":
            weight += 2
            tags.append(f"同行业匹配({mem.industry})")
        if query.strategy and mem.strategy == query.strategy and mem.strategy != "UNKNOWN":
            weight += 1
            tags.append(f"同策略匹配({mem.strategy})")
        if weight > 0:
            avail_ts = ensure_utc(mem.available_at) or datetime.min.replace(tzinfo=UTC)
            scored.append((weight, avail_ts, mem.id, mem, tags))

    scored.sort(key=lambda it: (it[0], it[1], it[2]), reverse=True)
    return [(mem, tags) for _w, _ts, _mid, mem, tags in scored[:_RECALL_TOP_K]]


def _exact_match_reasons(m: AgentMemory, query: MemorySearchQuery) -> list[str]:
    reasons: list[str] = []
    if query.stock_code and m.stock_code == query.stock_code:
        reasons.append(f"标的代码匹配({m.stock_code})")
    if query.industry and m.industry == query.industry and m.industry != "UNKNOWN":
        reasons.append(f"同行业匹配({m.industry})")
    if query.strategy and m.strategy == query.strategy and m.strategy != "UNKNOWN":
        reasons.append(f"同策略匹配({m.strategy})")
    return reasons or ["历史观察结算事实证据"]


def _search_memories_hybrid(
    session: Session,
    query: MemorySearchQuery,
    *,
    to_response: Callable[[AgentMemory], AgentMemoryResponse],
    embedder: EmbedderFn | None = None,
) -> MemorySearchResponse:
    """在严格 Point-in-Time 过滤下执行结构化精确检索或 pgvector + BM25 + RRF 混合检索。"""
    as_of = ensure_utc(query.as_of) or datetime.now(UTC)
    base_conditions = _pit_conditions(as_of)

    q_text = (query.query_text or "").strip()
    if not q_text:
        conditions = list(base_conditions)
        if query.stock_code:
            conditions.append(AgentMemory.stock_code == query.stock_code)
        if query.industry:
            conditions.append(AgentMemory.industry == query.industry)
        if query.strategy:
            conditions.append(AgentMemory.strategy == query.strategy)
        where_clause = and_(*conditions)
        total = session.execute(select(func.count(AgentMemory.id)).where(where_clause)).scalar() or 0
        rows = (
            session.execute(
                select(AgentMemory)
                .where(where_clause)
                .order_by(AgentMemory.available_at.desc(), AgentMemory.id.desc())
                .offset(query.offset)
                .limit(query.limit)
            )
            .scalars()
            .all()
        )
        items = [
            MemorySearchItem(memory=to_response(r), match_reasons=_exact_match_reasons(r, query))
            for r in rows
        ]
        return MemorySearchResponse(items=items, total=total, as_of=as_of)

    candidates = list(
        session.execute(
            select(AgentMemory)
            .where(and_(*base_conditions))
            .order_by(AgentMemory.available_at.desc(), AgentMemory.id.desc())
        )
        .scalars()
        .all()
    )

    vec_hits = _recall_by_vector(session, base_conditions, q_text, embedder=embedder)
    bm25_hits = _recall_by_bm25(candidates, q_text)
    meta_hits = _recall_by_metadata(candidates, query)

    if not vec_hits and not bm25_hits and not meta_hits:
        return MemorySearchResponse(items=[], total=0, as_of=as_of)

    mem_by_id: dict[Any, AgentMemory] = {}
    rrf_scores: dict[Any, float] = {}
    reasons_by_id: dict[Any, list[str]] = {}

    for rank, (mem, sim) in enumerate(vec_hits, start=1):
        mem_by_id[mem.id] = mem
        rrf_scores[mem.id] = rrf_scores.get(mem.id, 0.0) + _WEIGHT_VECTOR / (RRF_K + rank)
        reasons_by_id.setdefault(mem.id, []).append(f"pgvector向量召回(#{rank}, sim={sim:.2f})")

    for rank, (mem, b_score) in enumerate(bm25_hits, start=1):
        mem_by_id[mem.id] = mem
        rrf_scores[mem.id] = rrf_scores.get(mem.id, 0.0) + _WEIGHT_BM25 / (RRF_K + rank)
        reasons_by_id.setdefault(mem.id, []).append(f"BM25召回(#{rank}, score={b_score:.2f})")

    for rank, (mem, tags) in enumerate(meta_hits, start=1):
        mem_by_id[mem.id] = mem
        rrf_scores[mem.id] = rrf_scores.get(mem.id, 0.0) + _WEIGHT_META / (RRF_K + rank)
        reasons_by_id.setdefault(mem.id, []).extend(tags)

    ranked: list[tuple[float, datetime, Any, AgentMemory, list[str]]] = []
    for mid, base_rrf in rrf_scores.items():
        mem = mem_by_id[mid]
        reasons = reasons_by_id[mid]
        final_score = base_rrf
        if mem.reflection_type == ReflectionType.ANALYZED.value:
            final_score *= _ANALYZED_BOOST
            reasons.append("深度可追溯复盘")
        avail_ts = ensure_utc(mem.available_at) or as_of
        ranked.append((final_score, avail_ts, mid, mem, list(dict.fromkeys(reasons))))

    ranked.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    total = len(ranked)
    sliced = ranked[query.offset : query.offset + query.limit]
    items = [
        MemorySearchItem(memory=to_response(mem), match_reasons=reasons, score=round(score, 6))
        for score, _ts, _mid, mem, reasons in sliced
    ]
    return MemorySearchResponse(items=items, total=total, as_of=as_of)
