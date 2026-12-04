import json

CATS = ("缺陷", "体验", "内容", "建议")
SCHEMA = {"cat": CATS, "conf": (0.0, 1.0)}

SYSTEM_PROMPT = "你是一个简洁的中文助手。回答尽量短，不要用 Markdown 标题。"

JSON_PROMPT = """你是客服质检员，把用户反馈归入四类。
- 缺陷：功能报错、无法使用、结果错误
- 体验：能用但不好用（慢、丑、字小、步骤多）
- 内容：回答或文案本身有错、有误导
- 建议：提出新增功能或改进方向，且当前没有明显故障

conf 取 0.0 到 1.0，两位小数；判不准给 0.5 以下。

只输出一个 json 对象。不要解释、不要代码块、不要开场白。
字段固定：{"cat": "缺陷", "conf": 0.85}

待分类文本：
'''
{text}
'''
"""


def build_json_messages(text: str) -> list[dict]:
    return [{"role": "user", "content": JSON_PROMPT.replace("{text}", text)}]


def validate(raw: str) -> tuple[str, str]:
    """返回 "" 表示合规，否则返回失败原因。"""
    s = raw.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s[3:]
        s = s.rsplit("```", 1)[0].strip()
    if not s:
        return "空输出", s
    try:
        obj = json.loads(s)
    except json.JSONDecodeError as e:
        return f"非JSON({e.msg}@{e.pos}): {s[:40]!r}", s
    if not isinstance(obj, dict):
        return f"非对象: {type(obj).__name__}", s
    if obj.get("cat") not in CATS:
        return f"cat非法: {obj.get('cat')!r}", s
    conf = obj.get("conf")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not (0 <= conf <= 1):
        return f"conf非法: {conf!r}", s
    return "", s