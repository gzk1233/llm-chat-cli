import logging
from pathlib import Path

BASE = Path(__file__).resolve().parent

# logging.basicConfig(level=logging.INFO, format="...")
# 问题；basicConfig 只在「root 还没有 handler」的时候生效
# 而如果之前import的文件中有调用过了basicConfig，root就已经有handler了，此时这里的handler装不上，就会用到别人的规则格式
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
    file.setLevel(logging.DEBUG) # 文件全都要
    file.setFormatter(fmt)

    root.handlers[:] = [screen, file]  # 先清空，避免重复添加导致日志打印多遍

