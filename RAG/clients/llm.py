import json
import logging
import time
import requests

log = logging.getLogger(__name__)


class UpstreamError(Exception):
    """上游（模型 API）失败。调用方只需要认识这一种异常。"""


class LLMClient:
    def __init__(self, cfg):
        self.cfg = cfg
        self.session = requests.Session()

    def close(self):
        self.session.close()

    def _post(self, body, stream=False, retries=3):
        last = None
        for attempt in range(retries):
            try:
                resp = self.session.post(
                    self.cfg.base_url + "/chat/completions",
                    headers={"Authorization": f"Bearer {self.cfg.api_key}"},
                    json=body, stream=stream, timeout=self.cfg.timeout,
                )
            except requests.RequestException as e:
                last = e
                log.warning("网络异常，第 %d 次重试：%s", attempt + 1, e)
                time.sleep(2 ** attempt)
                continue

            if resp.status_code == 200:
                return resp
            if resp.status_code in (429, 500, 502, 503):
                last = UpstreamError(f"{resp.status_code}: {resp.text[:200]}")
                log.warning("可重试状态码 %s，第 %d 次", resp.status_code, attempt + 1)
                resp.close()
                time.sleep(2 ** attempt)
                continue

            raise UpstreamError(f"{resp.status_code}: {resp.text[:300]}")

        raise UpstreamError(f"重试 {retries} 次仍失败：{last}") from last

    def stream_chat(self, messages, usage_out=None):
        body = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        resp = self._post(body, stream=True)
        with resp:
            for line in resp.iter_lines():
                if not line:
                    continue
                text = line.decode("utf-8")
                if not text.startswith("data: "):
                    continue
                payload = text[6:]
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                if chunk.get("usage"):
                    if usage_out is not None:
                        usage_out.update(chunk["usage"])
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta", {}).get("content", "")
                if delta:
                    yield delta

    def chat(self, messages, json_mode=False):
        body = {"model": self.cfg.model, "messages": messages, "stream": False}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
            body["temperature"] = 0
        resp = self._post(body, stream=False)
        return resp.json()["choices"][0]["message"]["content"]

    def chat_message(self, messages, tools=None):
        body = {"model": self.cfg.model, "messages": messages, "stream": False}
        if tools:
            body["tools"] = tools
        resp = self._post(body, stream=False)
        return resp.json()["choices"][0]["message"]