# eval_20q.py —— 20 题的「最小评测集」
# 每题 = 一个自然语言问题 + 一段必须在原文里独一无二出现的答案片段。
# 切块好不好，不靠感觉，靠这两个能算出来的数字：
#   完整率 = 答案片段有没有被完整地包在某一个块里（被切断就算丢）
#   噪声   = 命中那个块里塞了多少句无关的话
import json
from pathlib import Path

from W2.day8.chunk import split_sentences
from W2.day8.parse import load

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
]


def check_targets(text: str) -> list[str]:
    """先验证评测集本身：每个答案片段必须在这份语料里「只出现一次」。

    这一步不通过，后面的数字全是假的——题目自己就有歧义。
    """
    problems: list[str] = []
    for i, item in enumerate(QUESTIONS, start=1):
        n = text.count(item["target"])
        if n != 1:
            problems.append(f"Q{i} 出现 {n} 次: {item['target'][:30]}")
    return problems


def evaluate(chunks: list[str], text: str) -> dict:
    """对一组块算：完整率、噪声（命中块里的句子数）、平均字长。"""
    hit = 0
    noises: list[int] = []
    missed: list[int] = []
    for i, item in enumerate(QUESTIONS, start=1):
        target = item["target"]
        hit_chunk = next((c for c in chunks if target in c), None)
        if hit_chunk is None:
            missed.append(i)
            continue
        hit += 1
        noises.append(len(split_sentences(hit_chunk)))
    noises.sort()
    median = noises[len(noises) // 2] if noises else 0
    return {
        "命中": hit,
        "总题数": len(QUESTIONS),
        "完整率": round(hit / len(QUESTIONS), 3),
        "命中块句数中位数": median,
        "丢题": missed,
    }


if __name__ == "__main__":
    corpus = Path(__file__).parent / "corpus" / "caict_2018.pdf"
    _, text = load(corpus)
    bad = check_targets(text)
    if bad:
        print("评测集有问题，先修题目：")
        for line in bad:
            print("  -", line)
    else:
        print(f"评测集自检通过：{len(QUESTIONS)} 题，每题答案片段唯一")
    print(json.dumps({"字符数": len(text)}, ensure_ascii=False))
