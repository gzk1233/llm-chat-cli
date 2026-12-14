# run_matrix.py —— 六组参数，一张对比表
# 这是今天真正的交付物：不是「我切好了」，而是「我知道哪组参数更好，好多少」。
import json
from pathlib import Path

from chunk import chunk_by_sentence, chunk_fixed, stats
from eval_20q import QUESTIONS, check_targets, evaluate
from parse import load, get_chunk_pages

# 方式、size、overlap
CONFIGS = [
    ("定长", 300, 0),
    ("定长", 600, 0),
    ("定长", 600, 100),
    ("按句", 300, 0),
    ("按句", 600, 0),
    ("按句", 600, 100),
]


def build(text: str, strategy: str, size: int, overlap: int) -> list[str]:
    if strategy == "定长":
        return chunk_fixed(text, size, overlap)
    return chunk_by_sentence(text, size, overlap)


def main() -> None:
    base = Path(__file__).parent
    # 解析、清洗原文
    pages, text = load(base / "corpus" / "caict_2018.pdf")

    # 校验测评集是否合规
    problems = check_targets(text)
    if problems:
        raise SystemExit("评测集不合格：" + "；".join(problems))

    rows = []
    best = None
    for strategy, size, overlap in CONFIGS:
        chunks = build(text, strategy, size, overlap)
        row = {"策略": strategy, "size": size, "overlap": overlap}
        row.update(stats(chunks))
        row.update(evaluate(chunks, text))
        rows.append(row)

        # 推荐配置的判据：完整率最高 → 块数最少（同样的完整率，块少更省检索）
        key = (row["完整率"], -row["块数"])
        if best is None or key > best[0]: # 元组比较是按序从前往后比较
            best = (key, strategy, size, overlap, chunks)

    lines = ["| 策略 | size | overlap | 块数 | 平均字数 | 切断率 | 完整率 | 命中块句数 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['策略']} | {r['size']} | {r['overlap']} | {r['块数']} | "
            f"{r['平均字数']} | {r['切断率']} | {r['完整率']} | {r['命中块句数中位数']} |"
        )
    report = "\n".join(lines)

    (base / "report.md").write_text(report + "\n", encoding="utf-8")
    (base / "report.json").write_text(
        json.dumps({"总字符数": len(text), "行": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    _, best_strategy, best_size, best_overlap, best_chunks = best

    # 交付物一：100 块量级的切块结果（定长 300，110 块）
    with (base / "chunks_100.jsonl").open("w", encoding="utf-8") as f:
        size = 300
        overlap = 0
        chunks = chunk_fixed(text, size, overlap)
        chunk_pages = get_chunk_pages(chunks, overlap, pages)
        for i, c in enumerate(chunks, start=1):
            f.write(json.dumps({"id": i, "text": c, "chars": len(c), "page": chunk_pages[i-1]}, ensure_ascii=False) + "\n")

    # 交付物二：评测后的推荐配置（按句 600，58 块）
    with (base / "chunks_best.jsonl").open("w", encoding="utf-8") as f:
        chunk_pages = get_chunk_pages(best_chunks, best_overlap, pages)
        for i, c in enumerate(best_chunks, start=1):
            f.write(json.dumps({"id": i, "text": c, "chars": len(c), "page": chunk_pages[i-1]}, ensure_ascii=False) + "\n")

    print(report)
    print()
    for r in rows:
        if r["丢题"]:
            print(f"{r['策略']} {r['size']}/{r['overlap']} 丢的题：{r['丢题']}")
    print()
    print(f"推荐配置：{best_strategy} size={best_size} overlap={best_overlap}，"
          f"块数 {len(best_chunks)} → chunks_best.jsonl；"
          f"定长 300 的 110 块 → chunks_100.jsonl")


if __name__ == "__main__":
    main()
