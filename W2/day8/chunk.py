# chunk.py —— 两种切块策略：定长切、按句切
# 目标：把一段长文本切成一堆小块，交给后面的检索用。
import re

SENT_END = "。！？；"

def chunk_fixed(text: str, size: int = 300, overlap: int = 0) -> list[str]:
    """定长切：不管句子，每 size 个字一刀。
    overlap > 0 时，相邻两块会重叠 overlap 个字，防止答案正好落在切口上。
    """
    if size <= 0:
        raise ValueError("size 必须大于 0")
    if overlap >= size:
        raise ValueError("overlap 必须小于 size，否则会退化成原地打转")
    step = size - overlap
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += step
    return chunks

def split_sentences(text: str) -> list[str]:
    """把文本切成句子，标点留在句尾。
    中文的一「句」在本文件里指的是：以 。！？； 结尾的一段。
    缺点：正文里的英文缩写、小数点会被误伤。
    """
    # rf: raw + fstring     raw原始字符串，不转义\
    # (?<=...) 在分隔之后，不会吃掉分隔符，而是把分隔符留在前面的那一段里
    parts = re.split(rf"(?<=[{SENT_END}])", text)
    return [p.strip() for p in parts if p.strip()]

def chunk_by_sentence(text: str, size: int = 300, overlap: int = 0) -> list[str]:
    """按句切：句子是原子，只能整句往里塞，塞满 size 就封块。"""
    if size <= 0:
        raise ValueError("size 必须大于 0")
    # 先直接按标点符号切成一个个句子
    sentences = split_sentences(text)
    chunks: list[str] = []
    buf: list[str] = []
    length = 0
    for sent in sentences:
        # 处理超长单句
        if len(sent) > size:
            if buf:
                chunks.append("".join(buf))
                buf = []
                length = 0
            for i in range(0, len(sent), size):
                chunks.append(sent[i:i + size])
            continue
        if length + len(sent) > size and buf:
            chunks.append("".join(buf))
            if overlap > 0:                  # 保留末尾 overlap 个字作为下一块的开头
                tail = "".join(buf)[-overlap:]
                buf = [tail]
                length = len(tail)
            else:
                buf = []
                length = 0
        buf.append(sent)
        length += len(sent)
    if buf:
        chunks.append("".join(buf))
    return chunks


def cut_ratio(chunks: list[str]) -> float:
    """句子被切断的比例：块的结尾不是句号，就算切断了。"""
    if not chunks:
        return 0.0
    bad = sum(1 for c in chunks if c and c[-1] not in SENT_END)
    return round(bad / len(chunks), 3)


def stats(chunks: list[str]) -> dict:
    """一组块的基本体检数据。"""
    lengths = [len(c) for c in chunks]
    return {
        "块数": len(chunks),
        "平均字数": round(sum(lengths) / len(lengths)) if lengths else 0,
        "最大字数": max(lengths) if lengths else 0,
        "切断率": cut_ratio(chunks),
    }
