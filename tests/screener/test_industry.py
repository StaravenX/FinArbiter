"""东方财富行业板块与成份股检索单元测试。"""

from unittest.mock import MagicMock

import pytest

import fin_arbiter.research.screener.industry as industry_module
from fin_arbiter.research.screener.industry import (
    EastmoneyIndustryProvider,
    IndustryLookupError,
)


def _mock_response(payload):
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.json.return_value = payload
    return resp


def test_catalog_pagination_matching_and_dirty_item_skip():
    """验证目录分页、三级行业匹配及异常条目跳过逻辑。"""
    session = MagicMock()
    session.get.side_effect = [
        _mock_response(
            {
                "data": {
                    "total": 102,
                    "diff": [
                        {"f12": "BK1036", "f14": "半导体"},
                        {"f12": "INVALID", "f14": "坏代码"},
                        {"f12": "BK1029", "f14": "电子元件"},
                        {"f12": "BK1030", "f14": ""},
                    ],
                }
            }
        ),
        _mock_response(
            {
                "data": {
                    "total": 102,
                    "diff": {
                        "0": {"f12": "BK1040", "f14": "消费电子"},
                        "1": {"f12": "BK0475", "f14": "银行"},
                    },
                }
            }
        ),
    ]
    provider = EastmoneyIndustryProvider(session=session)

    catalog = provider.get_catalog()
    assert catalog == {
        "半导体": "BK1036",
        "电子元件": "BK1029",
        "消费电子": "BK1040",
        "银行": "BK0475",
    }
    assert provider.match_industry("半导体") == ("BK1036", "半导体")
    assert provider.match_industry("银行板块") == ("BK0475", "银行")
    assert provider.match_industry("消费") == ("BK1040", "消费电子")

    with pytest.raises(IndustryLookupError, match="存在多个匹配板块"):
        provider.match_industry("电子")

    with pytest.raises(IndustryLookupError, match="未找到"):
        provider.match_industry("不存在行业")


def test_industry_members_tolerate_invalid_or_duplicate_codes_and_cache(
    monkeypatch: pytest.MonkeyPatch,
):
    """验证成份股分页拉取、脏代码/重复去重及 TTL 缓存与清空行为。"""
    now = 100.0
    monkeypatch.setattr(industry_module.time, "monotonic", lambda: now)

    session = MagicMock()
    session.get.side_effect = [
        _mock_response({"data": {"total": 2, "diff": [{"f12": "BK1036", "f14": "半导体"}]}}),
        _mock_response(
            {
                "data": {
                    "total": 4,
                    "diff": [
                        {"f12": "688981", "f14": "中芯国际"},
                        {"f12": "bad_code", "f14": "坏代码"},
                        {"f12": "688981", "f14": "中芯国际重复"},
                        {"f12": "002371", "f14": "北方华创"},
                    ],
                }
            }
        ),
    ]
    provider = EastmoneyIndustryProvider(session=session, cache_ttl_seconds=60.0)

    name, members = provider.get_industry_members("半导体行业")
    assert name == "半导体"
    assert members == {"688981", "002371"}
    assert session.get.call_count == 2

    # 缓存期内重复查询不触发网络请求
    now = 130.0
    name_cached, members_cached = provider.get_industry_members("半导体")
    assert (name_cached, members_cached) == ("半导体", {"688981", "002371"})
    assert session.get.call_count == 2

    provider.clear_cache()
    session.get.side_effect = [
        _mock_response({"data": {"total": 1, "diff": [{"f12": "BK1036", "f14": "半导体"}]}}),
        _mock_response({"data": {"total": 0, "diff": []}}),
    ]
    assert provider.get_industry_members("半导体") == ("半导体", set())


def test_industry_provider_errors():
    """验证网络异常、非法板块代码与非法响应结构抛出 IndustryLookupError。"""
    session = MagicMock()
    session.get.side_effect = ConnectionError("network failure")
    provider = EastmoneyIndustryProvider(session=session)

    with pytest.raises(IndustryLookupError, match="请求失败"):
        provider.get_catalog()

    with pytest.raises(IndustryLookupError, match="板块代码格式非法"):
        provider.get_members_by_board("INVALID")

    bad_session = MagicMock()
    bad_session.get.return_value = _mock_response({"data": None})
    bad_provider = EastmoneyIndustryProvider(session=bad_session)
    with pytest.raises(IndustryLookupError, match="响应结构异常"):
        bad_provider.get_catalog()
