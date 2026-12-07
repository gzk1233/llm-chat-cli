import json
from prompts import SYSTEM_PROMPT
from storage import load_history, trim, save_history
from llm import LLMClient, UpstreamError
import logging
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse
from config import load_config
from logging_setup import setup_logging
from pydantic import BaseModel, Field
import threading
from contextlib import contextmanager

log = logging.getLogger(__name__)

# 启动：uvicorn day6:app --reload --port 8000
# --reload: 改代码自动重启，只在开发时用

_locks: dict[str, threading.Lock] = {}  # 每个session_id一把锁
_guard = threading.Lock()  # 保护 _locks 这个字典本身，两个请求同时首次访问同一会话时，避免把锁建两次


# threading.Lock()只在一个进程内有效，多进程需要使用分布式锁，或者直接用数据库的追加写
@contextmanager
def session_lock(session_id: str):
    with _guard:  # 取锁的动作要串行 这里面是纯内存操作，很快
        # setdefault: 存在就取值，不存在就写入
        lock = _locks.setdefault(session_id, threading.Lock())
    with lock:  # 真正干活时按会话串行
        yield

@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    # app.state 是挂全局变量的地方
    app.state.cfg = load_config()
    app.state.client = LLMClient(app.state.cfg)
    log.info("服务启动")
    yield
    app.state.client.close()
    log.info("服务关闭")


app = FastAPI(title="ai-service", lifespan=lifespan)

@app.exception_handler(Exception)
async def unhandled_exception(request: Request, exc: Exception):
    # log.exception附带完整traceback，但是依赖于上下文，调用时程序必须还在except块里面
    # 使用log.error显式传就不用依赖上下文
    log.error(
        "未处理异常 %s %s | %s: %s",
        request.method, request.url.path,
        type(exc).__name__, str(exc)[:300],  # 异常类名字  异常消息
        exc_info=exc,  # 异常实例本身
    )
    # 内部异常信息可能泄露文件路径、SQL、内网地址，故不把exc返回给客户端
    return JSONResponse(status_code=500, content={"detail": "服务器内部错误"})


@app.exception_handler(UpstreamError)
async def upstream_error(request: Request, exc: UpstreamError):
    log.error("上游失败: %s", exc)
    return JSONResponse(status_code=502, content={"detail": str(exc)[:200]})


# FastAPI会把收到的json自动转为python对象
class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    stream: bool = True

class AskResponse(BaseModel):
    answer: str

class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=2000)

class ChatResponse(BaseModel):
    session_id: str
    answer: str

def get_client(request: Request):
    return request.app.state.client

@app.get("/health")
def health() -> dict:
    return {"ok": True}

@app.post("/ask")
# Depends(get_client) 相当于 request.app.state.client
# 通过默认参数实现自动注入全局变量app.state.client，不过每次请求都会调用一次函数get_client
def ask(req: AskRequest, client: LLMClient = Depends(get_client)):
    messages = [{"role": "user", "content": req.question}]

    if not req.stream:
        try:
            text = client.chat(messages)
        except UpstreamError as e:
            log.error("上游失败: %s", e)
            raise HTTPException(status_code=502, detail=str(e)[:200])
        return AskResponse(answer=text)

    def token_iter():
        try:
            for piece in client.stream_chat(messages):
                yield piece
        except UpstreamError as e:
            log.error("流式中断: %s", e)
            yield f"\n[错误] {e}"

    # 流式输出，StreamingResponse接受一个迭代器
    return StreamingResponse(token_iter(), media_type="text/plain; charset=utf-8")


def build_messages(history: list[dict]) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}] + trim(history, 10)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, client: LLMClient = Depends(get_client)):
    with session_lock(req.session_id):
        history = load_history(req.session_id)
        history.append({"role": "user", "content": req.message})
        try:
            text = client.chat(build_messages(history))
        except UpstreamError as e:
            log.error("上游失败: %s", e)
            raise HTTPException(status_code=502, detail=str(e)[:200])
        history.append({"role": "assistant", "content": text})
        save_history(req.session_id, trim(history, 10))
    return ChatResponse(req.session_id, answer=text)


@app.post("/chat/stream")
def chat_stream(req: ChatRequest, client: LLMClient = Depends(get_client)):
    history = load_history(req.session_id)
    history.append({"role": "user", "content": req.message})
    msgs = build_messages(history)

    def sse_iter():
        buf = []
        try:
            # 拼接SSE格式的数据
            # data: 开头，空行分隔，[DONE]结尾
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

    # media_type是HTTP里Content-Type的值，不改变内容格式，只是作为一个标签供对方解读
    # text/plain: 纯文本     text/event-stream: SSE
    # Cache-Control: no-cache —— 防止浏览器或中间层把流缓存住
    # X-Accel-Buffering: no —— 关掉 Nginx的响应缓冲
    return StreamingResponse(sse_iter(),
                             media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("day6:app", host="127.0.0.1", port=8000, reload=True)