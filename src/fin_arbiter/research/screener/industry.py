"""东方财富行业板块与成份股检索服务。

提供行业板块目录与成份股代码集的查询、标准化匹配及线程安全 TTL 缓存。
"""

import logging
import math
import re
import threading
import time
from typing import Any

import requests

from fin_arbiter.research.data.market_data import normalize_stock_code

_CATALOG_URL = "https://17.push2.eastmoney.com/api/qt/clist/get"
_CONSTITUENTS_URL = "https://29.push2.eastmoney.com/api/qt/clist/get"
_DEFAULT_TIMEOUT = (5.0, 15.0)
_DEFAULT_HEADERS = {"User-Agent": "Mozilla/5.0", "Connection": "close"}
_DEFAULT_PAGE_SIZE = 100
_MAX_CATALOG_PAGES = 20
_MAX_CONSTITUENTS_PAGES = 50
_BK_CODE_PATTERN = re.compile(r"^BK\d+$")
_SUFFIX_PATTERN = re.compile(r"(?:行业|板块)+$")

logger = logging.getLogger(__name__)


class IndustryLookupError(RuntimeError):
    """行业分类板块查询失败或行业不存在/存在歧义。"""


def _extract_diff_items(diff: Any) -> list[dict[str, Any]]:
    """从接口 diff 字段解析列表或映射格式的条目。"""
    if isinstance(diff, list):
        return [item for item in diff if isinstance(item, dict)]
    if isinstance(diff, dict):
        return [item for item in diff.values() if isinstance(item, dict)]
    return []


class EastmoneyIndustryProvider:
    """基于东方财富公共接口的行业板块与成份股查询提供器。"""

    source_name: str = "东方财富"

    def __init__(
        self,
        session: requests.Session | None = None,
        timeout: float | tuple[float, float] = _DEFAULT_TIMEOUT,
        cache_ttl_seconds: float = 86400.0,
    ) -> None:
        self.session = session
        self.timeout = timeout
        self.cache_ttl = cache_ttl_seconds
        self._catalog_cache: tuple[float, dict[str, str]] | None = None
        self._board_constituents_cache: dict[str, tuple[float, set[str]]] = {}
        self._lock = threading.Lock()

    def clear_cache(self) -> None:
        """清空内存中的行业目录与成份股缓存。"""
        with self._lock:
            self._catalog_cache = None
            self._board_constituents_cache.clear()

    def get_catalog(self) -> dict[str, str]:
        """获取全量行业板块名称与板块代码映射字典。"""
        with self._lock:
            now = time.monotonic()
            if self._catalog_cache is not None and (now - self._catalog_cache[0]) < self.cache_ttl:
                return dict(self._catalog_cache[1])

            catalog = self._fetch_full_catalog()
            self._catalog_cache = (time.monotonic(), catalog)
            return dict(catalog)

    def _fetch_paginated_diff(
        self,
        url: str,
        fs: str,
        max_pages: int,
        label: str,
        allow_empty: bool = False,
    ) -> list[dict[str, Any]]:
        """从东方财富分页接口拉取全量 diff 条目列表。"""
        requester = self.session or requests
        page = 1
        all_items: list[dict[str, Any]] = []
        total_count: int | None = None

        while True:
            params = {
                "pn": str(page),
                "pz": str(_DEFAULT_PAGE_SIZE),
                "po": "1",
                "np": "1",
                "ut": "bd1d9ddb04089700cf9c27f6f7426281",
                "fltt": "2",
                "invt": "2",
                "fid": "f12",
                "fs": fs,
                "fields": "f12,f14",
            }
            payload: Any = None
            for attempt in range(3):
                try:
                    req_kwargs: dict[str, Any] = {"params": params, "timeout": self.timeout}
                    if self.session is None:
                        req_kwargs["headers"] = _DEFAULT_HEADERS
                    resp = requester.get(url, **req_kwargs)
                    resp.raise_for_status()
                    payload = resp.json()
                    break
                except (requests.Timeout, requests.ConnectionError) as exc:
                    if attempt == 2:
                        raise IndustryLookupError(f"{label}请求失败: {exc}") from exc
                    logger.warning("%s请求连接中断，正在重试 (%s/3): %s", label, attempt + 1, exc)
                    time.sleep(0.3 * (attempt + 1))
                except Exception as exc:
                    raise IndustryLookupError(f"{label}请求失败: {exc}") from exc

            if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
                raise IndustryLookupError(f"{label}响应结构异常")

            data = payload["data"]
            if total_count is None:
                try:
                    total_count = int(data["total"])
                except (KeyError, ValueError, TypeError) as exc:
                    raise IndustryLookupError(f"{label}总数格式非法") from exc
                if total_count > _DEFAULT_PAGE_SIZE * max_pages or (
                    total_count < 0 if allow_empty else total_count <= 0
                ):
                    raise IndustryLookupError(f"{label}总数超出有效范围: {total_count}")
                if total_count == 0:
                    return []

            items = _extract_diff_items(data.get("diff"))
            if not items:
                break
            all_items.extend(items)

            total_pages = math.ceil(total_count / _DEFAULT_PAGE_SIZE)
            if page >= total_pages or page >= max_pages:
                break
            page += 1

        return all_items

    def _fetch_full_catalog(self) -> dict[str, str]:
        """拉取全量行业板块目录，跳过异常条目。"""
        items = self._fetch_paginated_diff(
            _CATALOG_URL,
            fs="m:90 t:2 f:!50",
            max_pages=_MAX_CATALOG_PAGES,
            label="东方财富行业目录",
        )
        catalog: dict[str, str] = {}
        for item in items:
            code = str(item.get("f12", "")).strip()
            name = str(item.get("f14", "")).strip()
            if not _BK_CODE_PATTERN.match(code) or not name:
                logger.warning("跳过格式异常行业板块项: code=%s, name=%s", code, name)
                continue
            catalog[name] = code

        if not catalog:
            raise IndustryLookupError("行业板块目录为空，无法执行行业筛选")
        return catalog

    def match_industry(self, target_industry: str) -> tuple[str, str]:
        """将目标行业名称匹配至标准化板块代码与板块名称。"""
        cleaned = target_industry.strip()
        if not cleaned:
            raise IndustryLookupError("行业名称不能为空")

        catalog = self.get_catalog()
        if cleaned in catalog:
            return catalog[cleaned], cleaned

        stripped = _SUFFIX_PATTERN.sub("", cleaned).strip()
        if stripped and stripped in catalog:
            return catalog[stripped], stripped

        query_term = stripped or cleaned
        fuzzy_matches = [name for name in catalog if query_term in name]
        if len(fuzzy_matches) == 1:
            matched_name = fuzzy_matches[0]
            return catalog[matched_name], matched_name
        if len(fuzzy_matches) > 1:
            raise IndustryLookupError(
                f"行业关键词 '{target_industry}' 存在多个匹配板块: "
                f"{', '.join(sorted(fuzzy_matches))}，请明确指定具体行业"
            )

        raise IndustryLookupError(f"未找到与 '{target_industry}' 对应的行业板块，该行业暂不支持")

    def get_members_by_board(self, board_code: str, board_name: str = "") -> set[str]:
        """获取指定板块代码对应的成份股标准化代码集合。"""
        if not _BK_CODE_PATTERN.match(board_code):
            raise IndustryLookupError(f"板块代码格式非法: {board_code}")

        with self._lock:
            now = time.monotonic()
            cached = self._board_constituents_cache.get(board_code)
            if cached is not None and (now - cached[0]) < self.cache_ttl:
                return set(cached[1])

            members = self._fetch_board_members(board_code, board_name)
            self._board_constituents_cache[board_code] = (time.monotonic(), members)
            return set(members)

    def _fetch_board_members(self, board_code: str, board_name: str = "") -> set[str]:
        """拉取指定板块成份股代码集合，跳过异常股票条目。"""
        label = f"板块 '{board_name or board_code}' 成份股"
        items = self._fetch_paginated_diff(
            _CONSTITUENTS_URL,
            fs=f"b:{board_code} f:!50",
            max_pages=_MAX_CONSTITUENTS_PAGES,
            label=label,
            allow_empty=True,
        )
        member_codes: set[str] = set()
        for item in items:
            raw_code = str(item.get("f12", "")).strip()
            if not re.fullmatch(r"\d{6}", raw_code):
                logger.warning("跳过 %s 中的非六位代码: %s", label, raw_code)
                continue
            try:
                member_codes.add(normalize_stock_code(raw_code))
            except ValueError:
                logger.warning("跳过 %s 中的非法股票代码: %s", label, raw_code)
        return member_codes

    def get_industry_members(self, target_industry: str) -> tuple[str, set[str]]:
        """根据目标行业名称返回标准化板块名称与成份股代码集合。"""
        board_code, board_name = self.match_industry(target_industry)
        members = self.get_members_by_board(board_code, board_name=board_name)
        return board_name, members
