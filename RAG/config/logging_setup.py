import logging
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

def setup_logging(verbose: bool = False) -> None:
    # 日志配置
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-5s %(name)s | %(message)s")

    # 打印在屏幕上的日志配置
    screen = logging.StreamHandler()
    screen.setLevel(logging.DEBUG if verbose else logging.WARNING)
    screen.setFormatter(fmt)

    # 日志文件
    log_dir = BASE / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    file = logging.FileHandler(log_dir / "ai-cli.log", encoding="utf-8")
    file.setLevel(logging.DEBUG)
    file.setFormatter(fmt)

    root.handlers[:] = [screen, file]
    attach_uvicorn_logging()


def attach_uvicorn_logging() -> None:
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers = []
        lg.propagate = True
