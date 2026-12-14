# parse.py —— 把一份 PDF 变成一段「干净的长文本」
# 只做两件事：把每页文字抽出来，把页眉页码这类噪声去掉。
from pathlib import Path

import re

from pypdf import PdfReader

# 噪声规则：这三类行在读出来的文本里反复出现，但它们不属于正文
HEADER_MARKS = ("中国信息通信研究院", "人工智能发展白皮书-产业应用篇")
PAGE_NUM = re.compile(r"^\d{1,2}$") # ^表示开头 $表示结尾 这里意思是从头到尾只有1个或2个数字


def read_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """读出每一页的原始文本，返回 [(页码, 文本), ...]。"""
    reader = PdfReader(str(pdf_path))
    pages: list[tuple[int, str]] = []
    for page_no, page in enumerate(reader.pages, start=1): # 注意页码从1开始
        # page是一个dict，len(page)拿到的是key的数量，需要用page.extract_text()把文本抽出来
        pages.append((page_no, page.extract_text() or ""))
    return pages


def clean_lines(raw: str) -> list[str]:
    """按行清洗：去空行、去页眉、去纯页码行。"""
    kept: list[str] = []
    for line in raw.splitlines(): # 把一页拆成视觉行（PDF是按排版换行，而非段落）
        text = line.strip()
        if not text: # 跳过空行
            continue
        if text.startswith(HEADER_MARKS): # 页眉
            continue
        if PAGE_NUM.match(text): # 页码
            continue
        kept.append(text)
    return kept


def to_text(pages: list[tuple[int, str]]) -> str:
    """把清洗后的行重新拼成连续文本。

    PDF 只有「视觉行」，没有段落。硬拼回去会有两个坑：
    1. 一行被切成两半的句子，拼的时候不能加空格；
    2. 跨页的句子，页与页之间要直接接上。
    所以这里一律直接相连，不插入任何分隔符。
    """
    pieces: list[str] = []
    for _, raw in pages:
        # extend(可迭代对象) 把里面的每一个元素append
        pieces.extend(clean_lines(raw))
    return "".join(pieces)

def page_at(bounds: list[tuple[int, int]], start: int):
    page = None
    for pno, pos in bounds:
        if start >= pos:
            page = pno
        else:
            break
    return page

def get_chunk_pages(chunks: list[str], overlap: int, pages: list[tuple[int, str]])-> list[int]:
    """拿到每一块的页数"""
    bounds = []
    full = ""
    for pno,page in pages:
        bounds.append((pno,len(full)))
        full += to_text([(pno, page)])
    pos = 0
    chunk_pages = []
    for c in chunks:
        over = overlap
        if pos == 0:
            over = 0
        start = full.find(c[over:], pos) # 从pos开始往后搜索，找到文本c["text"]，返回下标
        if start == -1:
            raise ValueError(f"块在全文里找不到，前 40 字：{c[:40]}")
        pos = start + len(c[over:])
        chunk_pages.append(page_at(bounds, start))
    return chunk_pages


def load(pdf_path: Path) -> tuple[list[tuple[int, str]], str]:
    """读 + 洗，一次拿到「原始页」和「干净全文」。"""
    pages = read_pages(pdf_path)
    full_text = to_text(pages)
    return pages, full_text


if __name__ == "__main__":
    corpus = Path(__file__).parent / "corpus" / "caict_2018.pdf"
    pages, text = load(corpus)
    print("页数:", len(pages))
    print("清洗后字符数:", len(text))
    print("平均每页字符数:", len(text) // len(pages))
    print("前 120 字:", text[:120])
