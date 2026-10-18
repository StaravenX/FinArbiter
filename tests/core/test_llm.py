"""LLM 模块 JSON 解析与截断修复能力测试。"""

from fin_arbiter.core.llm import _safe_parse_json, extract_json_block, repair_json


def test_extract_json_block():
    """测试不同包装形式下的 JSON 代码块提取。"""
    md_text = "```json\n{\"stock_code\": \"600036\"}\n```"
    assert extract_json_block(md_text) == '{"stock_code": "600036"}'

    surrounding_text = "分析如下：\n{\"stock_code\": \"600036\"}\n请查收。"
    assert extract_json_block(surrounding_text) == '{"stock_code": "600036"}'


def test_repair_json_truncated():
    """测试对截断与语法未闭合的 JSON 进行自愈修复。"""
    # 截断在字符串中
    truncated_in_str = '{"stock_code": "600036", "bullish_arguments": ["论据A", "论据B'
    fixed = repair_json(truncated_in_str)
    parsed = _safe_parse_json(fixed)
    assert parsed is not None
    assert parsed["stock_code"] == "600036"
    assert len(parsed["bullish_arguments"]) == 2

    # 包含尾随逗号与悬空冒号
    truncated_dangling = '{"stock_code": "600036", "score": 90, "note": '
    fixed_dangling = repair_json(truncated_dangling)
    parsed_dangling = _safe_parse_json(fixed_dangling)
    assert parsed_dangling is not None
    assert parsed_dangling["stock_code"] == "600036"
    assert parsed_dangling["score"] == 90


def test_safe_parse_json():
    """测试统一安全解析函数。"""
    valid = '{"a": 1, "b": [2, 3]}'
    assert _safe_parse_json(valid) == {"a": 1, "b": [2, 3]}

    invalid = "This is not json at all."
    assert _safe_parse_json(invalid) is None


def test_generate_structured_output_retry_on_validation_error():
    """测试首次输出截断缺失字段时，能够触发二次重试并成功反序列化。"""
    from unittest.mock import MagicMock

    from fin_arbiter.core.llm import generate_structured_output
    from fin_arbiter.debate.schema import DebateMemo

    mock_client = MagicMock()
    # 第一次输出被截断，只包含 stock_code 和 bullish_arguments
    first_resp = MagicMock(
        choices=[
            MagicMock(
                message=MagicMock(
                    content='{"stock_code": "600036", "bullish_arguments": ["论据A", "论据B'
                )
            )
        ]
    )
    # 第二次重试输出完整结构
    second_resp = MagicMock(
        choices=[
            MagicMock(
                message=MagicMock(
                    content='{"stock_code": "600036", "bullish_arguments": ["论据A"], "bearish_arguments": ["风险A"], "dominant_side": "BULL_DOMINANT", "debate_verdict": "多方占优"}'
                )
            )
        ]
    )
    mock_client.chat.completions.create.side_effect = [first_resp, second_resp]

    memo = generate_structured_output(
        system_prompt="sys",
        user_prompt="【标的代码】: 600036",
        response_model=DebateMemo,
        model_name="mock-model",
        client=mock_client,
    )
    assert memo.stock_code == "600036"
    assert memo.dominant_side == "BULL_DOMINANT"
    assert mock_client.chat.completions.create.call_count == 2

