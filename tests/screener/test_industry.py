"""本地行业与概念板块匹配工具单元测试。"""

import pandas as pd
import pytest

from fin_arbiter.research.screener.industry import IndustryLookupError, match_industry_mask


def test_match_industry_exact_and_suffix() -> None:
    df = pd.DataFrame(
        {
            "stock_code": ["300308", "600519", "000001"],
            "industry": ["通信设备", "白酒", "股份制银行"],
            "concept_sectors": [["光模块", "CPO"], ["消费", "核心资产"], ["银行"]],
        }
    )
    mask, name = match_industry_mask(df, "白酒板块")
    assert name == "白酒"
    assert df.loc[mask, "stock_code"].tolist() == ["600519"]

    c_mask, c_name = match_industry_mask(df, "光模块概念")
    assert c_name == "光模块"
    assert df.loc[c_mask, "stock_code"].tolist() == ["300308"]


def test_match_industry_fuzzy_and_missing() -> None:
    df = pd.DataFrame(
        {
            "stock_code": ["000001", "600519"],
            "industry": ["股份制银行Ⅲ", "白酒"],
            "concept_sectors": [["高股息"], ["消费"]],
        }
    )
    mask, name = match_industry_mask(df, "银行")
    assert name == "银行"
    assert df.loc[mask, "stock_code"].tolist() == ["000001"]

    with pytest.raises(IndustryLookupError):
        match_industry_mask(df, "不存在的板块")
    with pytest.raises(IndustryLookupError):
        match_industry_mask(df, "   ")
