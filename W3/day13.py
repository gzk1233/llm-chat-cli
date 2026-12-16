import json
import math
import re
from collections import Counter
from pathlib import Path
import numpy as np

CJK = re.compile(r"[\u4e00-\u9fff]+")
WORD = re.compile(r"[a-z0-9]+")
DEFAULT_MODEL = Path(__file__).parent / "models" / "bge-small"
QUESTIONS = [
    {"q": "人工智能这个概念是哪一年、在什么会议上被正式提出的？",
     "target": "1956 年夏天在美国达特茅斯大学"},
    {"q": "哪一年哪台机器战胜了国际象棋世界冠军，被视为里程碑？",
     "target": "1997 年，IBM 深蓝战胜了国际象棋世界冠军"},
    {"q": "谁提出了机器学习，把人工智能推进第一个高潮期？",
     "target": "提出了机器学习，推动人工智能进入第一个发展高潮期"},
    {"q": "业内目前大概有多少个 AI 学习框架？",
     "target": "目前业内已有近 40 个各类 AI 学习框架"},
    {"q": "2017 年国内人工智能市场规模是多少？",
     "target": "2017 年国内人工智能市场规模达到 237.4 亿元"},
    {"q": "AMD 发布的那款 GPU 芯片是什么制程、为谁设计的？",
     "target": "专为人工智能任务设计的 GPU 芯片产品"},
    {"q": "第一个主流工业级深度学习工具是谁在 2013 年开源的？",
     "target": "伯克利大学贾清阳博士宣布开源深度学习框架 Caffe"},
    {"q": "百度是哪一年开源了自己的深度学习平台？",
     "target": "百度开源其深度学习平台 PaddlePaddle"},
    {"q": "腾讯在 2017 年开源的那个分布式计算平台叫什么？",
     "target": "腾讯和北京大学、香港科技大学联合开发的高性能分布式计算平台 Angel"},
    {"q": "IDC 预测到 2020 年有多少比例的人工智能应用跑在开源平台上？",
     "target": "60%的人工智能应用程序将在开源平台上运行"},
    {"q": "语音识别目前达到了多少准确度？",
     "target": "目前语音识别的技术成熟度较高，已达到 95%的准确度"},
    {"q": "科大讯飞的语音识别成功率是多少？",
     "target": "科大讯飞语音识别成功率达到 97%"},
    {"q": "商汤科技 2017 年那轮融资是多少钱？",
     "target": "商汤科技宣布完成 4.1 亿美元 B 轮融资"},
    {"q": "云从科技的 B 轮一共拿了多少资金？",
     "target": "云从科技正式完成 B 轮融资，总计获得 25 亿元人民币"},
    {"q": "虹膜识别的认假率是多少？",
     "target": "虹膜识别的认假率为 1/1500000"},
    {"q": "2017 年全球 ADAS 市场规模大概多少？",
     "target": "2017 年全球ADAS 市场规模在 300 亿美元左右"},
    {"q": "到 2020 年全球 ADAS 渗透率预计能到多少？",
     "target": "全球 ADAS 渗透率有望达到 25%"},
    {"q": "工业机器人在全球机器人市场里占多少份额？",
     "target": "工业机器人在全球机器人市场中占据高达 63.4%的市场份额"},
    {"q": "中国 2017 年工业机器人销量是多少台？",
     "target": "其中中国工业机器人销量达到 13.8 万台"},
    {"q": "花旗银行预计 2025 年智能投顾管理的资产规模有多大？",
     "target": "花旗银行预计到 2025 年智能投顾管理的资产总规模"},
    {"q": "这门学科是在哪次学术会议上被确立的？", "target": "1956 年夏天在美国达特茅斯大学"},
    {"q": "哪台计算机在国际象棋上赢过世界冠军？", "target": "1997 年，IBM 深蓝战胜了国际象棋世界冠军"},
    {"q": "哪一个开源工具是第一个真正被工业界用起来的？", "target": "伯克利大学贾清阳博士宣布开源深度学习框架 Caffe"},
    {"q": "听觉交互目前能做到多准？", "target": "目前语音识别的技术成熟度较高，已达到 95% 的准确度"},
    {"q": "哪种生物特征的误识率最低？", "target": "虹膜识别的认假率为 1/1500000"},
    {"q": "造车和造机器人，哪个市场更集中？", "target": "工业机器人在全球机器人市场中占据高达 63.4%的市场份额"},
]

def load_chunks(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def load_model(model_path: str | Path = DEFAULT_MODEL):
    """加载本地模型。第一次会慢（torch 导入 + 读权重），之后是秒级。"""
    # 内部 import：不导入时不会提前加载 torch，减少启动开销
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(str(model_path), device="cpu")

def build_idf(docs: list[str]) -> dict[str, float]:
    n = len(docs)
    df: Counter[str] = Counter()
    for doc in docs:
        df.update(set(tokenize(doc)))
    return {t: math.log((n + 1) / (d + 1)) + 1 for t, d in df.items()}

def tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens: list[str] = []
    for run in CJK.findall(text):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    tokens.extend(WORD.findall(text))
    return tokens

def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(w * b[t] for t, w in a.items() if t in b)
    if dot == 0:
        return 0.0
    na = math.sqrt(sum(w * w for w in a.values()))
    nb = math.sqrt(sum(w * w for w in b.values()))
    return dot / (na * nb)

def vectorize(text: str, idf: dict[str, float]) -> dict[str, float]:
    tf = Counter(tokenize(text))
    vec: dict[str, float] = {}
    for token, count in tf.items():
        if token not in idf:
            continue
        vec[token] = (1 + math.log(count)) * idf[token]
    return vec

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

# 返回排名前k的块的下标
def search_mixed(q, tvs, idf, model, mat, k)-> list[int]:
    tf_ranks = rank_by_tfidf(q, tvs, idf)
    vec_ranks = rank_by_vector(q, model, mat)
    rrf_list = fuse_ranks(tf_ranks, vec_ranks)
    # np.lexsort(次键,主键) 排序[0...n]的下标数组，排序规则是先比较主键做排序，相同时再比较次键，从小到大排序
    # 这里要选择RRF大的，tf排名小的，所以rrf_list要取负
    order = np.lexsort((tf_ranks, -np.array(rrf_list)))
    return order[:k]

if __name__ == '__main__':
    base = Path(__file__).parent / "data"
    chunks = load_chunks(base / "chunks_best.jsonl")

    texts = [chunk["text"] for chunk in chunks]
    idf = build_idf(texts)
    model = load_model()
    k = 3
    tvs = []
    for text in texts:
        tvs.append(vectorize(text, idf))
    mat = model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)

    hit1 = hit3 = 0
    ranks = []
    n = len(QUESTIONS)
    for item in QUESTIONS:
        q = item["q"]
        top = search_mixed(q, tvs, idf, model, mat, k)
        top_texts = [texts[i] for i in top]
        idx = next((j for j, t in enumerate(top_texts) if item["target"] in t), None)
        if idx == 0:
            hit1 += 1
        if idx is not None:
            hit3 += 1
            ranks.append(idx + 1)
        else:
            ranks.append(None)
    print(f"块数 {len(chunks)} | hit@1 {round(hit1 / n, 2)} | hit@3 {round(hit3 / n, 2)}")
    print(" 名次:", ranks)



