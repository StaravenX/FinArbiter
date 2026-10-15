import os
import pytest

# 确保无 .env 的纯净环境与 CI 下测试正常运行
os.environ.setdefault("OPENAI_API_KEY", "mock-test-key")
os.environ.setdefault("QUICK_MODEL_NAME", "mock-quick-model")
os.environ.setdefault("DEEP_MODEL_NAME", "mock-deep-model")


@pytest.fixture
def sample_stock_code():
    return "600519"
