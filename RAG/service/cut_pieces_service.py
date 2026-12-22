import re

SENT_END = "。！？；"

# 定长切块
def chunk_fixed(text: str, size: int = 300, overlap: int = 0) -> list[str]:
    """定长切：text整个文本  size块长  overlap重叠长度"""
    if size <= 0:
        raise ValueError("size 必须大于 0")
    if overlap >= size:
        raise ValueError("overlap 必须小于 size")
    step = size - overlap
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += step
    return chunks

# 按句切块
def chunk_by_sentence(text: str, size: int = 300, overlap: int = 0) -> list[str]:
    """按句切：text整个文本  size块长  overlap重叠长度"""
    if size <= 0:
        raise ValueError("size 必须大于 0")
    # 先直接按标点符号切成一个个句子
    parts = re.split(rf"(?<=[{SENT_END}])", text)
    sentences = [p.strip() for p in parts if p.strip()]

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