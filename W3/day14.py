import hashlib
import json
import sqlite3
from pathlib import Path

from pypdf import PdfReader

import numpy as np

from W3.chunk import chunk_by_sentence
from W3.day13 import load_model, build_idf, rank_by_tfidf, rank_by_vector, fuse_ranks, vectorize, QUESTIONS
from W3.parse import load, get_chunk_pages


def init_db():
    db = Path(__file__).parent.parent / "DataSource" / "ragdatav2.sqlite"
    conn = sqlite3.connect(db)
    return conn


def save(conn: sqlite3.Connection, doc_id: str) -> int:
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(Path(__file__).parent / "models" / "bge-small", device="cpu")
    base = Path(__file__).parent / "data"
    chunks = [json.loads(l) for l in open(base / "chunks_best.jsonl", encoding="utf-8") if l.strip()]
    mat = m.encode([c["text"] for c in chunks], normalize_embeddings=True)

    rows = [(f"{doc_id}:{i + 1}", doc_id, i + 1, c["page"], c["text"], mat[i].astype(np.float32).tobytes()) for i, c in
            enumerate(chunks)]
    conn.executemany(
        "INSERT OR REPLACE INTO chunks (chunk_id, doc_id, seq, page, text, vector) VALUES (?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    return len(rows)


# pdf文档切块 解析-清洗-切块-页码-元数据
def make_chunks(pdf_path: Path, doc_id: str, size: int = 600) -> tuple[list[dict], dict]:
    overlap = 0
    pages, text = load(pdf_path)
    chunks_text = chunk_by_sentence(text, size)
    chunk_pages = get_chunk_pages(chunks_text, overlap, pages)
    n = len(chunks_text)
    # chunks: {seq, page, text, chars} 块序号、页码、文本、字符数
    chunks = [{"seq": i + 1, "page": chunk_pages[i], "text": chunks_text[i], "chars": len(chunks_text[i])} for i in
              range(n)]
    # meta:{doc_id, source, sha256, size, n_chunks, n_chars} 文档id、原始文件名、SHA-256指纹、块长、块数、总文本长度
    # sha256是一种哈希算法，将任意长度的文本输出为256位的一串指纹，文本改一点点指纹就会大变
    meta = {"doc_id": doc_id, "source": pdf_path.name, "sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
            "size": size, "n_chunks": n, "n_chars": len(text)}
    total_text_len = sum(chunk["chars"] for chunk in chunks)
    assert total_text_len == meta["n_chars"]
    return chunks, meta


# 传入文档，切块、计算向量、入库，返回该文档的元数据
def ingest_document(conn, doc_id: str, pdf_path: Path, model) -> dict:
    chunks, meta = make_chunks(pdf_path, doc_id)
    mat = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    with conn:
        conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        conn.executemany("INSERT INTO chunks (chunk_id, doc_id, seq, page, text, vector) VALUES (?, ?, ?, ?, ?, ?)",
                         [(f"{doc_id}:{c['seq']}", doc_id, c['seq'], c['page'], c['text'],
                           mat[i].astype(np.float32).tobytes()) for i, c in enumerate(chunks)])
        conn.execute(
            "INSERT OR REPLACE INTO documents (doc_id, source, sha256, size, n_chunks, n_chars) VALUES (?, ?, ?, ?, ?, ?)",
            (meta["doc_id"], meta["source"], meta["sha256"], meta["size"], meta["n_chunks"], meta["n_chars"]))
    return meta


# 获取指定文档id的块
def load_corpus(conn, doc_id=None) -> list[dict]:
    with conn:
        if doc_id is None:
            cur = conn.execute("SELECT * FROM chunks")
        else:
            cur = conn.execute("SELECT * FROM chunks WHERE doc_id = ?", (doc_id,))
        keys = [col[0] for col in cur.description]
        rows = cur.fetchall()
    chunks = [dict(zip(keys, r)) for r in rows]
    return chunks


# 指定文档作为资料，询问问题，RRF融合检索，返回前k个块的下标
def search_docs(conn, q, model, doc_id=None, k=3):
    chunks = load_corpus(conn, doc_id)
    if not chunks:
        return []
    texts = [chunk["text"] for chunk in chunks]
    idf = build_idf(texts)
    tvs = [vectorize(text, idf) for text in texts]
    mat = np.array([np.frombuffer(c["vector"], dtype=np.float32) for c in chunks], dtype=np.float32)
    tf_ranks = rank_by_tfidf(q, tvs, idf)
    vec_ranks = rank_by_vector(q, model, mat)
    rrf_list = fuse_ranks(tf_ranks, vec_ranks)
    order = np.lexsort((tf_ranks, -np.array(rrf_list)))
    return [chunks[i] for i in order[:k]]


def list_documents(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT doc_id, source, n_chunks, n_chars FROM documents ORDER BY doc_id"
    ).fetchall()
    keys = ["doc_id", "source", "n_chunks", "n_chars"]
    return [dict(zip(keys, row)) for row in rows]


if __name__ == "__main__":
    conn = init_db()
    model = load_model()

    doc_id = "caict_2018"
    corpus = Path(__file__).parent / "corpus" / "caict_2018.pdf"
    # doc_id = "resume"
    # corpus = Path(__file__).parent / "corpus" / "resume.pdf"

    # save(conn, doc_id)

    # meta = ingest_document(conn, doc_id, corpus, model)
    # print(f"doc_id\t{meta['doc_id']}\nsource\t{meta['source']}\nsha256\t{meta['sha256']}\n"
    #       f"size\t{meta['size']}\nn_chunks\t{meta['n_chunks']}\nn_chars\t{meta['n_chars']}\n")

    q = "人工智能这个概念是哪一年、在什么会议上被正式提出的？"
    top = search_docs(conn, q, model, doc_id)
    for t in top:
        print(f"text:{t['text']} doc_id:{t['doc_id']} seq:{t['seq']}")
