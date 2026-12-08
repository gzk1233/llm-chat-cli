# check_clean.py —— 03 节那个「删多了」的实验，不用改 parse.py
# 跑法（在 day8 目录下）：..\..\.venv\Scripts\python.exe check_clean.py
# 看哪里：屏幕上【宽规则】那一段；如果终端中文乱码，用记事本打开同一目录下的 _check_clean.txt
from pathlib import Path

import re

from pypdf import PdfReader

PAGE_NUM = re.compile(r"^\d{1,2}$")
HEADER_MARKS = ("中国信息通信研究院", "人工智能发展白皮书-产业应用篇")
# 页眉那一行的真实开头（整行就是页眉的情况）
HEADER_PREFIX = ("中国信息通信研究院&", "人工智能发展白皮书-产业应用篇")


def clean_wide(raw: str) -> str:
    """宽规则 = parse.py 现在这版：行里**包含**页眉词就整行扔掉。"""
    kept = []
    for line in raw.splitlines():
        text = line.strip()
        if not text:
            continue
        if any(mark in text for mark in HEADER_MARKS):
            continue
        if PAGE_NUM.match(text):
            continue
        kept.append(text)
    return "".join(kept)


def clean_narrow(raw: str) -> str:
    """窄规则 = 只删「整行以页眉开头」的行，正文里提到页眉词不删。"""
    kept = []
    for line in raw.splitlines():
        text = line.strip()
        if not text:
            continue
        if text.startswith(HEADER_PREFIX):
            continue
        if PAGE_NUM.match(text):
            continue
        kept.append(text)
    return "".join(kept)


if __name__ == "__main__":
    pdf = Path(__file__).parent / "corpus" / "caict_2018.pdf"
    raw = PdfReader(str(pdf)).pages[2].extract_text() or ""   # 第 3 页 = 版权声明

    wide = clean_wide(raw)
    narrow = clean_narrow(raw)
    key = "本白皮书版权属于"

    lines = []
    lines.append("原始第 3 页（前 50 字）: " + repr(raw.strip()[:50]))
    lines.append("")
    lines.append("【宽规则：包含页眉词就删】")
    lines.append("结果: " + wide[:60])
    lines.append(f"字数: {len(wide)}")
    lines.append(f"「{key}」还在吗 -> {key in wide}")
    lines.append("")
    lines.append("【窄规则：以页眉开头才删】")
    lines.append("结果: " + narrow[:60])
    lines.append(f"字数: {len(narrow)}")
    lines.append(f"「{key}」还在吗 -> {key in narrow}")

    out = "\n".join(lines)
    (Path(__file__).parent / "_check_clean.txt").write_text(out, encoding="utf-8")
    print(out)
    print()
    print("（同样内容已写入 _check_clean.txt，乱码就用记事本开它）")
