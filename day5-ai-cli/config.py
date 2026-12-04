import os
from dataclasses import dataclass
from dotenv import load_dotenv


@dataclass(frozen=True) # 实例创建之后，不能再修改它的字段，变成只读对象
class Config:
    api_key: str
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    timeout: int = 60
    max_turns: int = 10


def load_config() -> Config:
    load_dotenv()
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise SystemExit("缺少 DEEPSEEK_API_KEY：复制 .env.example 为 .env 并填入密钥") # 直接退出进程
    return Config(
        api_key=key,
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        timeout=int(os.getenv("DEEPSEEK_TIMEOUT", "60")),
    )
