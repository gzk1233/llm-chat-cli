import json
import re
import sys
from collections import Counter
from pathlib import Path

from W2.config import load_config
from W2.day8.eval_20q import QUESTIONS
from W2.day9 import load_chunks, build_idf, search
from W2.fake_llm import Oracle, Lazy, Half, Liar
from W2.llm import LLMClient

DAY8 = Path(r"D:\python代码\study\W2\day8")
sys.path.insert(0, str(DAY8)) # .insert(0, ...) 插到最前面
sys.path.insert(0, str(Path(__file__).parent)) # __file__表示当前文件

CITE = re.compile(r"\[资料\s*(\d+)]") # 匹配 [资料 1]、[资料3] 这类引用标记
NUM = re.compile(r"\d+(?:\.\d+)?") # 匹配整数或小数
REFUSE = ("资料中没有提到", "资料里没有", "无法回答", "没有相关内容") # 拒绝词

SYSTEM = (
    "你是知识库助手。规则：\n"
    "1. 只能依据用户给你的【资料】回答，不许用资料以外的知识。\n"  # 防止模型用训练知识编
    "2. 资料里没有答案，就回答『资料中没有提到』，不要猜。\n"  # 防止模型硬编
    "3. 每句结论后面必须标注来源，格式 [资料 1]。\n"  # 核对来源
    "4. 不要复述资料全文，只给结论和来源。"  # 防止回答冗长
)


# 将返回的答案块组装成文本
def build_context(blocks: list[dict]) -> str:
    parts = []
    for i, block in enumerate(blocks, start=1): # 注意编号从1开始
        parts.append(f"[资料{i}]: {block["text"]}")
    return "\n\n".join(parts)


# 资料放 user、指令放 system
def make_messages(question: str, blocks: list[dict]) -> list[dict]:
    context = build_context(blocks)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"资料：\n{context}\n\n 问题：{question}"},
    ]

# 调用模型
def ask(client, question: str, blocks: list[dict]) -> str:
    """调一次模型，返回纯文本回答。client 只要有 .chat(messages) 就行。"""
    return client.chat(make_messages(question, blocks))

# 数字幻觉检测
def check_numbers(answer: str, cited_texts: list[str]) -> list[str]:
    """数字级幻觉检测：回答里出现的每个数字，必须在它引用的块里找得到。
    注意第一行：先把 [资料 1] 这种引用标记删掉再找数字，
    否则引用里的「1」会被当成答案里的数字去核对，永远对不上。
    """
    # 先把 [资料 1] 这类标记删掉
    body = CITE.sub("", answer)
    # 抓出所有数字（含小数）
    joined = "".join(cited_texts)
    bad = []
    for num in NUM.findall(body):
        if num not in joined:
            bad.append(num)
    return bad

# 提取回答的所有的引用编号
def extract_citations(answer: str) -> list[int]:
    """把回答里的 [资料 3] 抠成 [3]。"""
    return [int(n) for n in CITE.findall(answer)]

def norm(s: str) -> str:
    return re.sub(r"\s+", "", s).lower()

def coverage(target: str, answer: str) -> float:
    """target 的双字窗口，有多大比例在 answer 里出现过。"""
    t = norm(target)
    a = norm(answer)
    grams = [t[i:i + 2] for i in range(len(t) - 1)]
    if not grams:
        return 0.0
    hit = sum(1 for g in grams if g in a)
    return hit / len(grams)

# 判分
def classify(answer: str, blocks: list[dict], target: str) -> str:
    """ 对 / 拒答 / 无引用 / 引用越界 /数字幻觉 / 答非所问 / """
    if not answer.strip():
        return "空回答"
    if any(k in answer for k in REFUSE):
        return "拒答"
    cites = extract_citations(answer)
    if not cites:
        return "无引用"
    # 有引用编号小于 1，或者大于知识库块总数
    if any(c < 1 or c > len(blocks) for c in cites):
        return "引用越界"
    # 拿出引用到的chunk文本，对比回答里出现的数字是否在原文中有
    cited = [blocks[c - 1]["text"] for c in cites]
    if check_numbers(answer, cited):
        return "数字幻觉"
    if coverage(target, answer) >= 0.6:
        return "对"
    return "答非所问"

K = 3

def main() -> None:
    chunks = load_chunks(DAY8 / "chunks_best.jsonl")
    idf = build_idf([c["text"] for c in chunks])
    rows = []
    # client_name = ["Oracle", "Lazy", "Liar", "Half", "Real"]
    client_name = ["Real"]
    out_path = Path("eval_result.jsonl")
    out_path.unlink(missing_ok=True)
    for name in client_name:
        counter = Counter()
        for item in QUESTIONS:
            blocks = [c for _, c in search(item["q"], chunks, idf, K)]
            if name == "Oracle":
                client = Oracle(blocks, item["target"])
            elif name == "Lazy":
                client = Lazy()
            elif name == "Liar":
                client = Liar()
            elif name == "Half":
                client = Half(blocks, item["target"])
            else:
                client = LLMClient(load_config())
            answer = ask(client, item["q"], blocks)
            label = classify(answer, blocks, item["target"])
            counter[label] += 1

            # 写入 jsonl
            record = {
                "model": name,
                "question": item["q"],
                "target": item["target"],
                "answer": answer,
                "label": label,
                "retrieved_chunks": blocks
            }
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

            if name == "Real":
                client.close()
        rows.append((name, counter))
    labels = ["对", "拒答", "数字幻觉", "答非所问", "无引用", "引用越界"]
    print("| 模型 | " + " | ".join(labels) + " |")
    for name, c in rows:
        print(f"| {name} | " + " | ".join(str(c.get(l, 0)) for l in labels) + " |")

    p = r"D:\python代码\study\W2\eval_result.jsonl"
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

    # 人工标记
    for i, r in enumerate(rows, 1):
        print(f"\n--- Q{i} ---")
        print("问：", r["question"])
        print("应含：", r["target"][:50])
        print("答：", r["answer"][:160].replace("\n", " "))
        r["gold"] = input("这题答对了吗？(y/n) ").strip().lower() == "y"
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("标完了")

    # 比对
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    gold = sum(1 for r in rows if r.get("gold"))
    agree = sum(1 for r in rows if r.get("gold") == (r["label"] == "对"))
    print(f"人判对 {gold}/20 | 机器判对 {sum(1 for r in rows if r['label'] == '对')}/20 | 一致 {agree}/20")

if __name__ == "__main__":
    main()
