import json
from pathlib import Path
import numpy as np

DEFAULT_MODEL = Path(__file__).parent / "models" / "bge-small"
QUESTIONS_1 = [["虹膜识别的认假率是多少", "听觉交互目前能做到多准"]]

QUESTIONS_2 = [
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

# ndarray多维数组，里面存放同类型数字，专门给数值计算设计的，计算速度快于普通列表
# 这里ndarray是二维(块数, 维度)，每一块都对应512个数字
def encode_chunks(model, chunks: list[dict], batch_size: int = 32) -> np.ndarray:
    """把每个块编码成向量，返回 (块数, 维度) 的矩阵"""
    texts = [c["text"] for c in chunks]
    # normalize_embeddings=True 向量归一化成长度 1，之后两个向量的点积就直接等于余弦，不用再除长度
    # batch_size 一次喂多条文本给模型，控制显存 / 内存压力
    # show_progress_bar=False 不打印进度条
    return model.encode(texts, normalize_embeddings=True,
                        batch_size=batch_size, show_progress_bar=False)

# 接收一个问题、model、答案块的向量矩阵、所有的块、k
# 返回一个列表（相似度，对应的块）
def search_vec(query: str, model, mat: np.ndarray, chunks: list[dict],
               k: int = 3) -> list[tuple[float, dict]]:
    """给一句话，返回最像的 k 个块（分数从高到低）。
    qv @ mat.T 一次算出「问题对所有块」的相似度：
    矩阵乘法把 59 次循环压成一次运算，这就是向量库的基本原理。
    """
    qv = model.encode([query], normalize_embeddings=True)[0]
    # 矩阵乘法@  计算相似度
    sims = mat @ qv
    # argsort: 返回排序之后下标，不改动原列表，这里-是为了降序排列，然后拿到前k个，也就是相似度最高的
    order = np.argsort(-sims)[:k]
    return [(float(sims[i]), chunks[i]) for i in order]


if __name__ == "__main__":
    base = Path(__file__).parent
    chunks = load_chunks(base / "data" / "chunks_best.jsonl")
    model = load_model()
    mat = encode_chunks(model, chunks)
    print("块数:", len(chunks), "| 矩阵:", mat.shape)
    for item in QUESTIONS_2:
        q = item["q"]
        print("\n 问：", q)
        for score, c in search_vec(q, model, mat, chunks, 3):
            print(f" {score:.3f} 块{c['id']} {c['text'][:40]}")
