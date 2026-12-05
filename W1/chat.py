import os, json, logging
import requests
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)
API_KEY = os.getenv("DEEPSEEK_API_KEY")
URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"


def stream_chat(messages, usage_out=None):
    """流式调用，逐段 yield 文本"""
    try:
        with requests.post(URL, headers={"Authorization": f"Bearer {API_KEY}"},
                              json={"messages": messages, "stream": True, "stream_options": {"include_usage": True}, # 开usage
                                    "model": MODEL}, stream=True, timeout=60) as reply:
            if reply.status_code != 200:
                log.error("请求错误：%s", reply.status_code)
                return
            for line in reply.iter_lines():
                if not line:
                    continue
                text = line.decode("utf-8")
                if not text.startswith("data: "):
                    continue
                payload = text[6:]
                if payload == "[DONE]":  # 最后一行会发送 data:[DONE]表示结束
                    break
                chunk = json.loads(payload)
                if chunk.get("usage"):  # 这是 usage 包，不是文本
                    usage_out.update(chunk["usage"])
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0]["delta"].get("content", "")
                if delta:
                    yield delta
    except Exception as e:
        log.error("失败：%s",e)
        raise Exception("失败")


def main():
    if not API_KEY:
        log.error("请配置 DEEPSEEK_API_KEY")
        return

    history = [{"role": "system", "content": "你是简洁的中文助手"}]
    log.info("chat started")
    while True:
        q = input("输入问题:")
        if q == "/exit":
            break
        if q == '/clear':
            history = history[:1]
            continue
        history.append({"role": "user", "content": q})
        reply = ""
        print("AI：", end="", flush=True)
        usage = {}
        for piece in stream_chat(history, usage):
            print(piece, end="", flush=True)
            reply += piece
        print()
        history.append({"role": "assistant", "content": reply})
        print("本轮 token:", usage.get("total_tokens", "未知"))


if __name__ == "__main__":
    main()
