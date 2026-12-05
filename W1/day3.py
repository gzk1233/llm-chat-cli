import copy
import logging
import os, json, requests
import time

from dotenv import load_dotenv

load_dotenv()
url = "https://api.deepseek.com/chat/completions"
headers = {
    "Authorization": f"Bearer {os.getenv('DEEPSEEK_API_KEY')}",
    "Content-Type": "application/json",
}
basic_body = {
    "model": "deepseek-chat",
    "messages": [{"role": "user", "content": "用一句话解释什么是 RAG"}],
    "temperature": 0.7, # 模型输出随机性、创造力参数，一般0-2，越小越保守，确定，越大越天马行空，但更容易幻觉
    "stream": False,
}

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

MAX_TURNS = 10

def non_streaming(msg: list):
    """非流式输出"""
    # 结果要模型全部生成完才返回
    # url、请求头、请求体、超时时间
    new_body = copy.deepcopy(basic_body)
    if msg:
        new_body["messages"] = msg
    resp = requests.post(
        url=url,
        headers=headers,
        json=new_body,
        timeout=30,
    )
    print(resp.status_code)
    data = resp.json()
    print(resp)
    print(data)
    print(data["choices"][0]["message"]["content"])
    print("消耗 token:", data["usage"]["total_tokens"])
    return data["choices"][0]["message"]["content"]


def streaming(msg: list):
    """流式输出"""
    # 结果是模型生成一个字就推一个字，打字机效果
    # 原理：SSE，服务端不断下推data里的行，客户端逐行阅读
    # stream = True 一次在json body里告诉模型 一次在req参数里告诉客户端
    new_body = copy.deepcopy(basic_body)
    if msg:
        new_body["messages"] = msg
    with requests.post(url, headers=headers, json={**new_body, "stream": True},
                       stream=True, timeout=60) as r: # 注意流式输出要用with，因为会保持连接，需要关闭资源
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text}")
        for line in r.iter_lines(): # r.iter_lines()是一个迭代器，持续消费长连接的数据
            if not line: # SSE 规定了消息格式，用空行分隔事件，所以要判空
                continue
            text = line.decode("utf-8") # line是bytes，要先decode
            if not text.startswith("data: "): # 每行以data开头
                continue
            payload = text[6:]
            if payload == "[DONE]": # 最后一行会发送 data:[DONE]表示结束
                break
            chunk = json.loads(payload)
            delta = chunk["choices"][0]["delta"].get("content", "") # 增量文本，可能是空串（首尾包）
            if delta:
                yield delta # 使用yield，函数就会返回生成器对象

def history_cut():
    """多轮对话与历史裁剪"""
    # http是无状态的，模型不会记忆之前的内容，全靠自己维护history列表
    history = [{"role": "system", "content": "你是简洁的中文助手"}]
    while True:
        q = input("你：").strip()
        if q in ("exit", "quit"):
            break
        if q == "/clear":
            history = history[:1]  # 只保留 system
            continue
        history.append({"role": "user", "content": q})
        # 裁剪
        if len(history) > MAX_TURNS * 2 + 1:
            history = history[:1] + history[-(MAX_TURNS * 2):] # 取第1条和最后20条

        # 非流式
        # reply = non_streaming(history)  # 非流式版，返回完整字符串
        # print("AI：", reply)

        reply = ""
        print("AI：", end="", flush=True)
        for piece in streaming(history): # 不断next生成器拿到一段一段的流式输出
            print(piece, end="", flush=True) # flush = True 是立即输出，不加会攒着一起显示
            reply += piece # 把流式输出的一点点碎片拼成完整的输出
        print()  # 流式结束换行

        history.append({"role": "assistant", "content": reply})

# 封装LLMClient
class LLMError(Exception): # 继承父类Exception
    pass

class LLMClient:
    def __init__(self, api_key: str, base_url: str, model: str = "deepseek-chat"):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")  # 去除末尾所有的/
        self.model = model
        self.session = requests.Session()  # 会话对象，内部持有连接池；连接池可以管理多个 socket
        # socket 用来建立 TCP 连接，请求结束后 socket 不立刻关闭、TCP 连接保持空闲一段时间，后续可以复用，省去重复三次握手，提升性能

    # 函数名以_开头，表示这是一个私有方法
    def _post(self, body: dict, stream: bool = False, retries: int = 2):
        """发送post请求，返回响应结果"""
        last = None
        for attempt in range(retries):
            try:
                resp = self.session.post(
                    self.base_url + "/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=body, stream=stream, timeout=60
                )
            except requests.RequestException as e:
                last = e
                time.sleep(2 ** attempt)
                continue
            if resp.status_code == 200:
                return resp
            if resp.status_code in (429, 500, 502, 503):
                last = LLMError(f"HTTP {resp.status_code}")
                time.sleep(2 ** attempt)
                continue
            raise LLMError(f"HTTP {resp.status_code}:{resp.text[:200]}")
        raise LLMError(f"重试次数达到上限{retries}次，失败原因{last}")

    def chat(self, msg: list) -> str:
        """非流式输出"""
        body = {"model": self.model, "messages": msg, "stream": False}
        reply = self._post(body)
        return reply.json()["choices"][0]["message"]["content"]

    def stream_chat(self, msg: list):
        """流式输出"""
        body = {"model": self.model, "messages": msg, "stream": True}
        reply = self._post(body, True)
        # 一样的写法
        for line in reply.iter_lines():
            if not line:
                continue
            text = line.decode("utf-8")
            if not text.startswith("data: "):
                continue
            payload = text[6:]
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            delta = chunk["choices"][0]["delta"].get("content", "")
            if delta:
                yield delta

if __name__ == "__main__":
    # non_streaming()
    # streaming()
    history_cut()