import json
import math
import re
from collections import Counter
from pathlib import Path

CJK = re.compile(r"[\u4e00-\u9fff]+")
WORD = re.compile(r"[a-z0-9]+")

# 文本分词：将一段文本切成一个个词token
def tokenize(text: str) -> list[str]:
    """把一段文本切成「可比较的最小单位」。
    中文不做分词（没装 jieba），退一步用**双字滑窗**：
    「人工智能」→ 人工 / 工智 / 智能。牺牲一点精度，换零依赖。
    英文和数字按整词切，顺手转小写。
    """
    text = text.lower()
    tokens: list[str] = []
    for run in CJK.findall(text):
        # 单字中文
        if len(run) == 1:
            tokens.append(run)
        # 双字滑窗
        else:
            tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    tokens.extend(WORD.findall(text))
    return tokens

# 接收所有文档块，统计每个词在多个块中出现过，然后计算出逆文档频率idf = ln((N + 1) / (df + 1)) + 1
def build_idf(docs: list[str]) -> dict[str, float]:
    """算 IDF：一个词在多个块里面出现：一个词在越少的块里出现，它越有区分度。
    idf = ln((N + 1) / (df + 1)) + 1 —— 加 1 是为了不让没出现过的词变成负数。
    """
    # 文档数
    n = len(docs)
    # 文档频率
    df: Counter[str] = Counter() # Counter：统计可迭代对象元素出现次数，本身是一个字典
    for doc in docs:
        df.update(set(tokenize(doc))) # 一个块只计一次
    return {t: math.log((n + 1) / (d + 1)) + 1 for t, d in df.items()}

# 统计每个词在本文出现的次数，并计算权重   text当前文档
def vectorize(text: str, idf: dict[str, float]) -> dict[str, float]:
    """把文本变成稀疏向量：{词: 权重}。
    权重 = (1 + ln(tf)) * idf。出现次数越多的词权重越高，但被 ln 压过，
    防止一个词刷屏把其它词淹掉。idf 里没有的词直接丢掉（没见过的词没法算）。
    """
    tf = Counter(tokenize(text))
    vec: dict[str, float] = {}
    for token, count in tf.items():
        if token not in idf: # 不存在的词直接跳过
            continue
        vec[token] = (1 + math.log(count)) * idf[token]
    return vec

# 问题的权重 文档块的权重
def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    """余弦相似度：只看方向不看长度。0 表示毫无重叠，1 表示方向完全一致。"""
    if not a or not b:
        return 0.0
    dot = sum(w * b[t] for t, w in a.items() if t in b)  # 点积：A、B都有的token，权重相乘，然后相加
    if dot == 0:
        return 0.0
    # 向量模，权重平方和后开方
    na = math.sqrt(sum(w * w for w in a.values()))
    nb = math.sqrt(sum(w * w for w in b.values()))
    return dot / (na * nb)

# json文件内容转py对象
def load_chunks(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

# 计算问题和每一个块的余弦相似度，然后比较出相似度最高的几个
def search(query: str, chunks: list[dict], idf: dict[str, float], k: int = 3) -> list[tuple[float, dict]]:
    """给一句话，返回最像的 k 个块（分数从高到低）。"""
    qv = vectorize(query, idf)
    scored = [(cosine(qv, vectorize(c["text"], idf)), c) for c in chunks] # 比对问题和每一个文档块的权重
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:k]


if __name__ == "__main__":
    base = Path(r"D:\python代码\study\W2\day8")
    chunks = load_chunks(base / "chunks_best.jsonl")
    idf = build_idf([c["text"] for c in chunks])
    print("块数:", len(chunks), "| 词表:", len(idf))
    for score, c in search("人工智能是哪一年提出的", chunks, idf, 3):
        print(round(score, 3), c["id"], c["text"][:80])
