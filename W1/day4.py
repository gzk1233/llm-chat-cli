import json
import os
import time
from json import JSONDecodeError

import requests
from requests import RequestException

from dotenv import load_dotenv

load_dotenv()

PROMPTS = {
 "A": "这句话属于什么类型？",
 "B": "你是客服质检员，把下面这句话归到「缺陷/体验/内容/建议」四类。",
 "C": "你是客服质检员。把下面这句话归到「缺陷/体验/内容/建议」四类，"
      "只输出 JSON：{\"cat\":\"...\",\"conf\":0.0}",
}
SAMPLES = ["你们这个功能根本用不了，点了没反应","界面挺好看的，就是字有点小",
"回答里有一半是错的，还不如我自己查","能不能加个导出功能"]
API_KEY = os.getenv('DEEPSEEK_API_KEY')
BASE_URL = "https://api.deepseek.com"
MODEL = "deepseek-chat"

class LLMError(Exception):
    pass

class LLMClient:
     def __init__(self, api_key: str, base_url : str, model : str):
         self.api_key = api_key
         self.base_url = base_url.rstrip("/")
         self.model = model
         self.session = requests.Session()

     def _post(self, body : dict, stream : bool = True, retries : int = 3):
         last = None
         for attempt in range(retries):
             try:
                 reply = self.session.post(self.base_url + "/chat/completions", headers = {"Authorization": "Bearer " + self.api_key},
                                           json=body, stream=stream, timeout = 60)
                 if reply.status_code == 200:
                     return reply
                 else:
                     last = LLMError(f"HTTP Error:{reply.status_code}")
                     time.sleep(2 ** attempt)
                     continue
             except RequestException as e:
                 last = e
                 time.sleep(2 ** attempt)
                 continue
             except Exception as e:
                 last = e
                 time.sleep(2 ** attempt)
                 continue
         raise last

     def streaming_chat(self, message : list, name : str, usage_out = None):
         if usage_out is None:
            raise LLMError("set the usage_out parameter!")
         body = {"messages": message, "stream": True, "stream_options": {"include_usage": True}, "model": self.model}
         if name == 'C':
             body["response_format"] = {"type": "json_object"} # JSON模式
         reply = self._post(body)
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
             if chunk.get("usage"):
                  usage_out.update(chunk["usage"])
                  continue
             choices = chunk.get("choices") or []
             if not choices:
                  continue
             delta = choices[0]["delta"].get("content", "")
             if delta:
                  yield delta

CLIENT = LLMClient(API_KEY, BASE_URL, MODEL)
count = {"C" : 0}

def run(prompt: str, text: str, name : str) -> tuple[str, int]:
    """返回 (输出, token)"""
    out = ""
    usage = {}
    for piece in CLIENT.streaming_chat([{"role": "user", "content": f"{text}\n{prompt}"}], name, usage):
        out += piece
    if name == 'C':
        try:
            obj = json.loads(out)
            assert obj['cat'] in ("缺陷","体验","内容","建议")
            count["C"]+=1
        except (JSONDecodeError, KeyError, AssertionError) as e:
            pass
            # raise LLMError("error", e)
    return out, usage.get("total_tokens", -1)

if __name__ == "__main__":
    for name, prompt in PROMPTS.items():
        for text in SAMPLES:
            cost_time = time.time()
            out, tokens = run(prompt, text, name)
            cost_time = time.time() - cost_time
            print(name, text[:10], out, cost_time, tokens)
    print(f"{count['C']/4:.1%}")