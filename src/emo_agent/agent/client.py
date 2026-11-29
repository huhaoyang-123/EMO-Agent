"""DeepSeek's native function calling over its Chat Completions endpoint."""
import os

from dotenv import dotenv_values
from openai import OpenAI

DEEPSEEK_BASE_URL = "https://api.deepseek.com"


def deepseek_settings(root):
    """Read the project's local settings without injecting variables into the process."""
    local = dotenv_values(root / ".env", encoding="utf-8-sig", interpolate=False)

    def value(name):
        return os.getenv(name, "").strip() or (local.get(name) or "").strip()

    return value("DEEPSEEK_API_KEY"), value("DEEPSEEK_MODEL")


def create_client(config, *, api_key=None):
    key = (api_key or os.getenv("DEEPSEEK_API_KEY", "")).strip()
    if not key:
        raise ValueError("请在项目根目录的 .env 中设置 DEEPSEEK_API_KEY，或使用工具直查。")
    return OpenAI(base_url=DEEPSEEK_BASE_URL, api_key=key,
                  timeout=config["api_timeout_seconds"], max_retries=0)
