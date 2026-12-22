import json
from pathlib import Path
import logging
from contextlib import asynccontextmanager
import threading
from contextlib import contextmanager
from fastapi import Depends, FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field

from RAG.clients.llm import LLMClient, UpstreamError
from RAG.config.config import load_config
from RAG.config.logging_setup import setup_logging
from RAG.service.db_service import init_db
from RAG.service.document_service import ingest_document, list_documents
from RAG.service.prompt_service import build_messages, build_doc_message
from RAG.service.storage_service import load_history, save_history, trim

log = logging.getLogger(__name__)

_locks: dict[str, threading.Lock] = {}
_guard = threading.Lock()

SIZE = 600
OVERLAP = 0

@contextmanager
def session_lock(session_id: str):
    with _guard:
        lock = _locks.setdefault(session_id, threading.Lock())
    with lock:
        yield

@asynccontextmanager
async def lifespan(app: FastAPI):
    from sentence_transformers import SentenceTransformer
    setup_logging()
    app.state.cfg = load_config()
    app.state.client = LLMClient(app.state.cfg)
    app.state.model = SentenceTransformer(Path(__file__).parent.parent / "models" / "bge-small", device="cpu")
    log.info("服务启动")
    yield
    app.state.client.close()
    log.info("服务关闭")

app = FastAPI(title="ai-service", lifespan=lifespan)

# 其他异常的统一处理
@app.exception_handler(Exception)
async def unhandled_exception(request: Request, exc: Exception):
    log.error(
        "未处理异常 %s %s | %s: %s",
        request.method, request.url.path,
        type(exc).__name__, str(exc)[:300],
        exc_info=exc,
    )
    return JSONResponse(status_code=500, content={"detail": "服务器内部错误"})

# 上游失败统一处理
@app.exception_handler(UpstreamError)
async def upstream_error(request: Request, exc: UpstreamError):
    log.error("上游失败: %s", exc)
    return JSONResponse(status_code=502, content={"detail": str(exc)[:200]})

class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=2000)
    doc_id: str | None = Field(default=None, min_length=1, max_length=100)
    top: int = 3

def get_client(request: Request):
    return request.app.state.client

@app.get("/health")
def health() -> dict:
    return {"ok": True}

# 多轮对话，历史，流式输出，文档，入库
@app.post("/chat/stream")
def chat_stream(req: ChatRequest, client: LLMClient = Depends(get_client)):
    def sse_iter():
        with session_lock(req.session_id):
            history = load_history(req.session_id)
            if req.doc_id is None:
                message = req.message
            else:
                message = build_doc_message(
                    req.doc_id, req.message, req.top, app.state.model
                )
            history.append({"role": "user", "content": message})
            msgs = build_messages(history)

            buf = []
            try:
                for piece in client.stream_chat(msgs):
                    buf.append(piece)
                    payload = json.dumps({"delta": piece}, ensure_ascii=False)
                    yield f"data: {payload}\n\n"
                text = "".join(buf)
                history.append({"role": "assistant", "content": text})
                save_history(req.session_id, trim(history, 10))
                yield "data: [DONE]\n\n"
            except UpstreamError as e:
                log.error("流式中断: %s", e)
                err = json.dumps({"error": str(e)[:200]}, ensure_ascii=False)
                yield f"data: {err}\n\n"
            except Exception:
                log.exception("流式异常")
                err = json.dumps({"error": "服务器内部错误"}, ensure_ascii=False)
                yield f"data: {err}\n\n"

    return StreamingResponse(
        sse_iter(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

# 上传文档，计算向量并入库
@app.post("/documents")
async def upload(file: UploadFile , doc_id: str = Form(...) ):
    conn = init_db()
    try:
        # Form(...)表示该字段从表单字段获取（multipart格式），(...)表示必填
        # multipart : 一种http数据格式 每个参数放一个part
        # 文件传输一般用multipart，文件是二进制数据，multipart能直接把它作为一个文件发送
        data: bytes = await file.read()
        UPLOAD_DIR = Path(__file__).resolve().parent.parent / "data" / "uploads"
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        pdf_path = UPLOAD_DIR / f"{doc_id}.pdf"
        pdf_path.write_bytes(data)
        m = app.state.model
        meta = ingest_document(conn, doc_id, pdf_path, m, SIZE, OVERLAP)
        return {"doc_id": doc_id, "source": meta["source"], "n_chunks": meta["n_chunks"],"n_chars":meta["n_chars"]}
    finally:
        conn.close()

# 获取文档列表
@app.get("/documents")
def get_documents():
    conn = init_db()
    try:
        return list_documents(conn)
    finally:
        conn.close()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("chat_controller:app", host="127.0.0.1", port=8000, reload=True)