import logging
from pathlib import Path

BASE = Path(__file__).resolve().parent


# logging.basicConfig(level=logging.INFO, format="...")
# 问题；basicConfig 只在「root 还没有 handler」的时候生效
# 而如果之前import的文件中有调用过了basicConfig，root就已经有handler了，此时这里的handler装不上，就会用到别人的规则格式
# logger日志器（产生日志），根是root，其他都是子logger，propagate: 是否将日志传播给父logger
# handler处理器（输出日志）    StreamHandler输出到终端   FileHandler输出到文件
# Formatter格式化器
def setup_logging(verbose: bool = False) -> None:
    # 日志配置
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-5s %(name)s | %(message)s")

    # 打印在屏幕上的日志配置
    screen = logging.StreamHandler()
    screen.setLevel(logging.DEBUG if verbose else logging.WARNING)  # 屏幕只报问题
    screen.setFormatter(fmt)

    # 日志文件
    log_dir = BASE / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    file = logging.FileHandler(log_dir / "ai-cli.log", encoding="utf-8")
    file.setLevel(logging.DEBUG)  # 文件全都要
    file.setFormatter(fmt)

    root.handlers[:] = [screen, file]  # 先清空，避免重复添加导致日志打印多遍
    attach_uvicorn_logging()


def attach_uvicorn_logging() -> None:
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers = []  # 丢掉 uvicorn 自己装的 handler
        lg.propagate = True  # 往 root 冒，被我们的 file handler 接住
