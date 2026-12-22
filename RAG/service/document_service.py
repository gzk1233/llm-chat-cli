import hashlib
import sqlite3
from pathlib import Path
import numpy as np
from RAG.service.cut_pieces_service import chunk_by_sentence
from RAG.service.db_service import init_db
from RAG.service.parse_service import load, get_chunk_pages
from RAG.service.retrieval_service import build_idf, vectorize, rank_by_tfidf, rank_by_vector, fuse_ranks

# pdf文档切块 解析-清洗-切块-页码-元数据
def make_chunks(pdf_path: Path, doc_id: str, size: int = 600, overlap: int = 0) -> tuple[list[dict], dict]:
    pages, text = load(pdf_path)
    chunks_text = chunk_by_sentence(text, size, overlap)
    chunk_pages = get_chunk_pages(chunks_text, overlap, pages)
    n = len(chunks_text)
    # chunks: {seq, page, text, chars} 块序号、页码、文本、字符数
    chunks = [{"seq": i + 1, "page": chunk_pages[i], "text": chunks_text[i], "chars": len(chunks_text[i])} for i in range(n)]
    # meta:{doc_id, source, sha256, size, n_chunks, n_chars} 文档id、原始文件名、SHA-256指纹、块长、块数、总文本长度
    # sha256是一种哈希算法，将任意长度的文本输出为256位的一串指纹，文本改一点点指纹就会大变
    meta = {"doc_id": doc_id, "source": pdf_path.name, "sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
            "size": size, "n_chunks": n, "n_chars": len(text)}
    total_text_len = sum(chunk["chars"] for chunk in chunks)
    if total_text_len != meta["n_chars"]:
        raise ValueError("所有块的文本总和长度和元数据不匹配!")
    return chunks, meta

# 传入文档，切块、计算向量、入库，返回该文档的元数据
def ingest_document(conn, doc_id: str, pdf_path: Path, model, size: int, overlap: int) -> dict:
    chunks, meta = make_chunks(pdf_path, doc_id, size, overlap)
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

# 获取文档列表
def list_documents(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT doc_id, source, n_chunks, n_chars FROM documents ORDER BY doc_id"
    ).fetchall()
    keys = ["doc_id", "source", "n_chunks", "n_chars"]
    return [dict(zip(keys, row)) for row in rows]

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

# 根据问题和文档id，拿到最相关的top块(RRF)
def search_top_blocks(question: str, doc_id: str, top: int, model) -> list[dict]:
    conn = init_db()
    try:
        chunks = load_corpus(conn, doc_id)
        if not chunks:
            return []
        texts = [chunk["text"] for chunk in chunks]
        idf = build_idf(texts)
        tvs = [vectorize(text, idf) for text in texts]
        mat = np.array([np.frombuffer(c["vector"], dtype=np.float32) for c in chunks], dtype=np.float32)
        tf_ranks = rank_by_tfidf(question, tvs, idf)
        vec_ranks = rank_by_vector(question, model, mat)
        rrf_list = fuse_ranks(tf_ranks, vec_ranks)
        order = np.lexsort((tf_ranks, -np.array(rrf_list)))
        return [chunks[i] for i in order[:top]]
    finally:
        conn.close()
