import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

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

def to_rank(np_array)-> list[int]:
    arr_sorted = np.argsort(-np_array) # 逆序排序，存储对应元素的下标
    rank = np.empty(len(arr_sorted), dtype=int) # 创建一个空数组，长度和sorted一样，类型是int
    # rank[sims_sorted] 遍历sims_sorted，把里面每一个元素的值都当成rank的位置（下标），然后赋值
    # arange(start, stop, step) 连续整数序列，这里表示从0到len(sims_sorted)的整数列表
    rank[arr_sorted] = np.arange(len(arr_sorted)) + 1
    return rank

# 计算tf-idf的排名
def rank_by_tfidf(q: str, tvs: list[dict[str, float]], idf: dict[str, float])-> list[int]:
    qv = vectorize(q, idf)
    scores = []
    for tv in tvs:
        scores.append(cosine(qv, tv))
    return to_rank(np.array(scores))

# 计算bge的排名
def rank_by_vector(q, model, mat)-> list[int]:
    qv = model.encode([q], normalize_embeddings=True)[0]
    sims = mat @ qv
    return to_rank(sims)

# RRF融合
def fuse_ranks(score1: list[int], score2: list[int], k: int = 60)-> list[float]:
    if len(score1) != len(score2):
        raise ValueError('score1 and score2 must have same length')
    n = len(score1)
    rrf_list = []
    for i in range(0, n):
        rrf = (1 / (k + score1[i])) + (1 / (k + score2[i]))
        rrf_list.append(rrf)
    return rrf_list

