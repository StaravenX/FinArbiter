"""基于行情快照行业与概念字段的本地板块匹配工具。"""

from __future__ import annotations

import re

import pandas as pd

_SUFFIX_PATTERN = re.compile(r"(?:行业|板块|概念)+$")


class IndustryLookupError(RuntimeError):
    """行业或概念板块不存在或存在歧义。"""


def match_industry_mask(
    df: pd.DataFrame,
    target_industry: str,
) -> tuple[pd.Series, str]:
    """根据快照中的行业与概念列构造过滤掩码并返回匹配到的板块名称。"""
    cleaned = target_industry.strip()
    if not cleaned:
        raise IndustryLookupError("行业名称不能为空")

    stripped = _SUFFIX_PATTERN.sub("", cleaned).strip()
    query_term = stripped or cleaned

    has_ind = "industry" in df.columns
    has_concepts = "concept_sectors" in df.columns
    if not has_ind and not has_concepts:
        raise IndustryLookupError(f"当前行情快照缺少行业与概念字段，无法筛选 '{target_industry}'")

    ind_names: set[str] = set()
    if has_ind:
        ind_names = {
            str(v).strip()
            for v in df["industry"].dropna()
            if str(v).strip()
        }

    concept_names: set[str] = set()
    if has_concepts:
        for val in df["concept_sectors"].dropna():
            if isinstance(val, (list, tuple, set)):
                for item in val:
                    s = str(item).strip()
                    if s:
                        concept_names.add(s)

    # 优先精确匹配行业名，其次精确匹配概念名
    if cleaned in ind_names or stripped in ind_names:
        matched = cleaned if cleaned in ind_names else stripped
        mask = df["industry"].fillna("").astype(str).str.strip().eq(matched)
        return mask, matched

    if cleaned in concept_names or stripped in concept_names:
        matched = cleaned if cleaned in concept_names else stripped
        mask = df["concept_sectors"].apply(
            lambda items: isinstance(items, (list, tuple, set)) and matched in {str(x).strip() for x in items}
        )
        return mask, matched

    # 模糊子串匹配（行业列优先）
    ind_mask = (
        df["industry"].fillna("").astype(str).str.contains(query_term, case=False, na=False, regex=False)
        if has_ind
        else pd.Series(False, index=df.index)
    )
    concept_mask = (
        df["concept_sectors"].apply(
            lambda items: isinstance(items, (list, tuple, set))
            and any(query_term.lower() in str(x).lower() for x in items)
        )
        if has_concepts
        else pd.Series(False, index=df.index)
    )
    combined = ind_mask | concept_mask
    if not combined.any():
        raise IndustryLookupError(f"未找到与 '{target_industry}' 对应的行业或概念板块")
    return combined, query_term
