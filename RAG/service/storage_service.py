import json, logging
import time
from pathlib import Path
from json import JSONDecodeError

log = logging.getLogger(__name__)
BASE = Path(__file__).resolve().parent.parent # __file__是这个文件本身的相对路径，resolve()是变成绝对路径
DATA = BASE / "data"
MAX_TURNS = 10  # 一问一答算一轮


def load_history(session: str) -> list[dict]:
    path = DATA / f"{session}.json"
    if not path.exists():  # 边界①：首次使用，正常情况
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except JSONDecodeError as e:  # 边界②：文件被写坏
        log.warning("历史损坏（%s），已备份并重置：%s", e.msg, path)
        path.replace(path.with_suffix(".json.bak"))
        return []


def save_history(session: str, history: list[dict]) -> None:
    DATA.mkdir(parents=True, exist_ok=True)  # parents=True如果上级文件夹不存在，一并创建
    path = DATA / f"{session}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(history, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    tmp.replace(path)  # 原子替换：要么是旧文件，要么是新文件，不存在半截
    # replace 的原子性依赖于同一文件系统内的目录项替换，也就是需要在同一目录下
    # open("w") 会先把文件清空再写。如果写到一半进程被杀，原来的json全没了，只剩下一个写到一般的json


def trim(history: list[dict], max_turns: int = MAX_TURNS) -> list[dict]:
    """保留最近 max_turns 轮对话。history 不含 system，system 由调用方拼在前面。"""
    tail = list(history)[-(max_turns * 2):]
    # 如果切出来的第一条是 assistant，说明切在轮中间，往后挪一条
    while tail and tail[0]["role"] != "user":
        tail = tail[1:]
    return tail

def save_failure(question: str, raw: str, err: str) -> None:
    """一行一条 JSON，方便后面统计「哪种失败最多」"""
    DATA.mkdir(parents=True, exist_ok=True)
    rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
           "question": question, "raw": raw[:500], "err": err}
    with open(DATA / "failures.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")