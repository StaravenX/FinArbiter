"""配置管理模块。"""

import os

from dotenv import load_dotenv

load_dotenv()

# 国内金融数据接口直连配置
os.environ.setdefault("NO_PROXY", "*")


class Settings:
    openai_api_base: str | None = os.getenv("OPENAI_API_BASE")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    quick_model: str = os.getenv("QUICK_MODEL_NAME", "")
    deep_model: str = os.getenv("DEEP_MODEL_NAME", "")

    # 持仓账本与数据库配置
    database_url: str | None = os.getenv("DATABASE_URL")
    portfolio_account_id: str | None = os.getenv("PORTFOLIO_ACCOUNT_ID")


settings = Settings()
