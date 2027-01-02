"""A 股与场内 ETF 标的代码标准化、品种识别与交易所前缀映射。"""

from __future__ import annotations

import re
from typing import Literal

_SH_STOCK_PREFIXES = ("60", "68", "90")
_SZ_STOCK_PREFIXES = ("00", "30", "20")
_SH_ETF_PREFIXES = ("50", "51", "56", "58")
_SZ_ETF_PREFIXES = ("15", "16")


def normalize_stock_code(stock_code: str) -> str:
    """标准化 6 位证券代码（A 股或沪深场内 ETF/基金），去除市场前缀后缀与空白。"""
    cleaned = re.sub(r"\D", "", str(stock_code or "").strip())
    if len(cleaned) != 6:
        raise ValueError(f"无效的证券代码: {stock_code}，必须包含6位数字")
    return cleaned


def is_etf_code(stock_code: str) -> bool:
    """判断 6 位代码是否属于沪深交易所场内 ETF/LOF 等场内基金品种。"""
    code = normalize_stock_code(stock_code)
    return code.startswith(_SH_ETF_PREFIXES) or code.startswith(_SZ_ETF_PREFIXES)


def get_exchange_prefix(stock_code: str) -> Literal["sh", "sz", "bj"]:
    """返回证券代码对应的交易所小写前缀（sh / sz / bj）。"""
    code = normalize_stock_code(stock_code)
    if code.startswith((*_SH_STOCK_PREFIXES, *_SH_ETF_PREFIXES)):
        return "sh"
    if code.startswith((*_SZ_STOCK_PREFIXES, *_SZ_ETF_PREFIXES)):
        return "sz"
    return "bj"


def to_market_symbol(stock_code: str) -> str:
    """转换为带交易所前缀的代码（如 sh600519、sh510300、sz159915、bj830832）。"""
    code = normalize_stock_code(stock_code)
    return f"{get_exchange_prefix(code)}{code}"


def to_ftshare_symbol(stock_code: str) -> str:
    """转换为带交易所后缀的标准代码（如 300308.SZ、510300.SH）。"""
    code = normalize_stock_code(stock_code)
    return f"{code}.{get_exchange_prefix(code).upper()}"


def price_decimals(stock_code: str) -> int:
    """返回标的价格保留小数位（场内 ETF 为 3 位，股票为 2 位）。"""
    try:
        return 3 if is_etf_code(stock_code) else 2
    except ValueError:
        return 2
