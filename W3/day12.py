import json
import sqlite3
from pathlib import Path

import numpy as np

DB = Path(__file__).parent.parent / "DataSource"/ "ragdatav1.sqlite"

def init_db(db: Path = DB) -> sqlite3.Connection:
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db)
    # doc_id 标识哪份文档，用于按文档过滤
    # page 标识第几页，用于给用户看出处
    # text 原文
    # vector 向量，512 个 float32，共 2048 字节
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id INTEGER PRIMARY KEY, 
            doc_id TEXT NOT NULL,
            page INTEGER,
            text TEXT NOT NULL,
            vector BLOB NOT NULL)
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_doc ON chunks (doc_id)")
    conn.commit()
    return conn

def save(conn: sqlite3.Connection, doc_id: str,  chunks: list[dict], mat: np.ndarray) -> int:
    """批量写入。用 INSERT OR REPLACE，同一份文档重传不会重复入库（幂等）"""
    # astype(np.float32) 转float32类型，减少一半存储
    rows = [(c["id"], doc_id, c["page"], c["text"], mat[i].astype(np.float32).tobytes()) for i, c in enumerate(chunks)]
    # executemany 是一次性提交多行, 比循环execute快很多
    # INSERT OR REPLACE主键冲突就覆盖，实现幂等性（同一份文档传两次，库里不能出现两份）
    conn.executemany("INSERT OR REPLACE INTO chunks (chunk_id, doc_id, page, text, vector) VALUES (?, ?, ?, ?, ?)", rows)
    conn.commit()
    return len(rows)

def search(conn: sqlite3.Connection, qvec: np.ndarray, k: int = 3,doc_id: str | None = None) -> list[tuple[float, dict]]:
    """把全部向量读出来算余弦再排序"""
    # 真实向量库会把这一步下推到数据库里（pgvector 用 ORDER BY vec <-> q）
    sql = "SELECT chunk_id, doc_id, page, text, vector FROM chunks"
    args = tuple()
    if doc_id:
        sql += " WHERE doc_id = ?"
        args = (doc_id,)
    rows = conn.execute(sql, args).fetchall() # fetchall取出查询结果，是一个list[tuple]

    scored = []
    for cid, did, page, text, blob in rows:
        # 向量转回float32，接着矩阵乘法算相似度
        vec = np.frombuffer(blob, dtype = np.float32)   
        scored.append((float(vec @ qvec), {"id": cid, "doc_id": did, "page": page, "text": text}))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:k]

# random随机生成向量
def test_run(conn: sqlite3.Connection):
    rng = np.random.default_rng(0)  # 随机数生成器，0是随机种子，固定种子每次运行程序生成的随机数会一样
    mat = rng.normal(size=(len(chunks), 512))  # 生成正态分布随机浮点数，指定矩阵行列数
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)  # 向量归一化

    n = save(conn, "caict_2018", chunks, mat)
    print("写入行数：", n)

    t0 = time.time()
    hits = search(conn, mat[0], k=3)
    print("检索耗时: %.4f 秒" % (time.time() - t0), "| top1 分数:", round(hits[0][0], 3))
    print("按文档过滤:", len(search(conn, mat[0], doc_id="不存在的文档")), "条（应为 0）")

# 用bge计算向量
def real_run(conn: sqlite3.Connection):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(Path(__file__).parent/ "models" / "bge-small", device="cpu")
    mat = m.encode([c["text"] for c in chunks], normalize_embeddings=True)
    save(conn, "caict_2018", chunks, mat)

    qv = m.encode(["虹膜识别的认假率是多少"], normalize_embeddings=True)[0]
    for s, c in search(conn, qv, k=3):
        print(f"{s:.3f} 块{c['id']}  {c['text'][:40]}")

if __name__ == "__main__":
    import time

    base = Path(__file__).parent/ "data"
    chunks = [json.loads(l) for l in open(base / "chunks_best.jsonl", encoding="utf-8") if l.strip()]
    conn = init_db(DB)

    # test_run(conn)
    real_run(conn)

    conn.close()













