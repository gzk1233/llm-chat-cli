import logging
from contextlib import asynccontextmanager
from pathlib import Path
from pydantic import BaseModel, Field
from fastapi import Depends, FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse, JSONResponse

from W3.day14 import init_db, ingest_document, list_documents, search_docs

log = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    from sentence_transformers import SentenceTransformer
    log.info("服务启动")
    app.state.model = SentenceTransformer(Path(__file__).parent / "models" / "bge-small", device="cpu")
    yield
    log.info("服务关闭")
app = FastAPI(title="ai-service", lifespan=lifespan)

class SearchRequest(BaseModel):
    q: str = Field(min_length=1, max_length=2000)
    doc_id: str
    k: int = 3

@app.get("/health")
def health() -> dict:
    return {"ok": True}

@app.post("/documents")
async def upload(file: UploadFile , doc_id: str = Form(...) ):
    # Form(...)表示该字段从表单字段获取（multipart格式），(...)表示必填
    # multipart : 一种http数据格式 每个参数放一个part
    # 文件传输一般用multipart，文件是二进制数据，multipart能直接把它作为一个文件发送
    data: bytes = await file.read()
    UPLOAD_DIR = Path(__file__).resolve().parent / "data" / "uploads"
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = UPLOAD_DIR / f"{doc_id}.pdf"
    pdf_path.write_bytes(data)

    conn = init_db()
    m = app.state.model
    meta = ingest_document(conn, doc_id, pdf_path, m)
    return {"doc_id": doc_id, "source": meta["source"], "n_chunks": meta["n_chunks"],"n_chars":meta["n_chars"]}

@app.get("/documents")
def get_documents():
    conn = init_db()
    try:
        return list_documents(conn)
    finally:
        conn.close()

@app.post("/search")
def search(req: SearchRequest):
    conn = init_db()
    try:
        chunks = search_docs(conn, req.q, app.state.model, req.doc_id, req.k)
        # 去掉chunks里的向量
        clean = []
        for pos, c in enumerate(chunks, start=1):
            item = {k: v for k, v in c.items() if k != "vector"}
            item["rank"] = pos
            clean.append(item)
        return clean
    finally:
        conn.close()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("rag_controller:app", host="127.0.0.1", port=8000, reload=True)