from llm import LLMClient, UpstreamError
import logging
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from config import load_config
from logging_setup import setup_logging

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

# 启动：uvicorn day6:app --reload --port 8000
# --reload: 改代码自动重启，只在开发时用

# FastAPI会把收到的json自动转为python对象
class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    stream: bool = True

class AskResponse(BaseModel):
    answer: str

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

app = FastAPI(title = "ai-service", lifespan = lifespan)

def get_client(request: Request):
    return request.app.state.client

@app.get("/health")
def health()-> dict:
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
            log.error("上游失败: %s",e)
            raise HTTPException(status_code=502, detail=str(e)[:200])
        return AskResponse(answer=text)

    def token_iter():
        try:
            for piece in client.stream_chat(messages):
                yield piece
        except UpstreamError as e:
            log.error("流式中断: %s",e)
            yield f"\n[错误] {e}"

    # 流式输出，StreamingResponse接受一个迭代器
    return StreamingResponse(token_iter(), media_type="text/plain; charset=utf-8")


