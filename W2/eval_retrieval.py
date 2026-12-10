import random
import sys
from pathlib import Path

DAY8 = Path(r"D:\python代码\study\W2\day8")
sys.path.insert(0, str(DAY8))
sys.path.insert(0, str(Path(__file__).parent))
from day8.eval_20q import QUESTIONS  # 昨天那 20 题，原样复用
from day9 import build_idf, load_chunks, search

# 换个说法再问一遍：不出现原文那些专有词，看字面匹配还灵不灵
PARAPHRASE = [
    {"q": "这门学科是在哪次学术会议上被确立的？", "target": "1956 年夏天在美国达特茅斯大学"},
    {"q": "哪台计算机在国际象棋上赢过世界冠军？", "target": "1997 年，IBM 深蓝战胜了国际象棋世界冠军"},
    {"q": "哪一个开源工具是第一个真正被工业界用起来的？", "target": "伯克利大学贾清阳博士宣布开源深度学习框架 Caffe"},
    {"q": "听觉交互目前能做到多准？", "target": "目前语音识别的技术成熟度较高，已达到 95% 的准确度"},
    {"q": "哪种生物特征的误识率最低？", "target": "虹膜识别的认假率为 1/1500000"},
    {"q": "造车和造机器人，哪个市场更集中？", "target": "工业机器人在全球机器人市场中占据高达 63.4%的市场份额"},
]

# chunks已经切好的文档块列表      items问题列表
def run(chunks: list[dict], items: list[dict], k: int = 3) -> dict:
    idf = build_idf([c["text"] for c in chunks])
    hit1 = hit3 = 0
    ranks = []
    for item in items:
        # 拿到相似度前k个的块
        top = search(item["q"], chunks, idf, k)
        # 提取文本
        texts = [c["text"] for _, c in top]
        # next(iterator,default)拿迭代器的第一个值，不存在返回默认值
        # enumerate(texts)同时遍历下标和元素
        # 拿到文本中第一个和答案匹配的文本块的下标
        idx = next((j for j, t in enumerate(texts) if item["target"] in t), None)
        if idx == 0:
            hit1 += 1
        if idx is not None:
            hit3 += 1
            ranks.append(idx + 1)
        else:
            ranks.append(None)
    n = len(items)
    # 问题数   hit@1占比   hit@3占比   每个问题答案块的位置
    return {"n": n, "hit1": round(hit1 / n, 2), "hit3": round(hit3 / n, 2), "ranks": ranks}


if __name__ == "__main__":
    for name, path in [("按句 600(59 块)", "chunks_best.jsonl"), ("定长 300(110 块)", "chunks_100.jsonl")]:
        chunks = load_chunks(DAY8 / path)
        r = run(chunks, QUESTIONS)
        print(f"{name}: 块数 {len(chunks)} | hit@1 {r['hit1']} | hit@3 {r['hit3']}")
        print(" 名次:", r["ranks"])
    chunks = load_chunks(DAY8 / "chunks_best.jsonl")
    r = run(chunks, PARAPHRASE)
    print(f"\n 改写问句({r['n']} 题, 按句 600): hit@1 {r['hit1']} | hit@3 {r['hit3']}")
    print(" 名次:", r["ranks"])
