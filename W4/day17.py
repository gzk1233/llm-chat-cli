import json

from pydantic import BaseModel, Field, ValidationError

from RAG.clients.llm import LLMClient
from RAG.config.config import load_config
from W4.day16 import TOOLS_SCHEMA, execute_tool

def run_agent(client, question, max_steps=5):
    messages = [
        {
            "role": "system",
            "content": "查询工单状态必须调用 get_ticket_status;需要负责人联系方式时调用get_user;只能根据工具结果回答，不知道就说不知道。",
        },
        {"role": "user", "content": question},
    ]
    trace = []
    for step in range(1, max_steps + 1):
        message = client.chat_message(messages, TOOLS_SCHEMA)
        if not message.get("tool_calls"):
            return {"answer": message.get("content"), "steps": step, "trace": trace}
        messages.append(message)
        tools = []
        for call in message["tool_calls"]:
            result = execute_tool(call["function"]["name"], call["function"]["arguments"])
            messages.append({"role": "tool", "tool_call_id": call["id"],
                            "content": json.dumps(result, ensure_ascii=False)})
            tools.append({"name": call["function"]["name"], "arguments": call["function"]["arguments"], "result": result})
        ok = all("error" not in item["result"] for item in tools)
        if step == max_steps:
            trace.append({"step": step, "tools": tools,"success": ok})
        else:
            trace.append({"step": step, "tools": tools,"success": ok})
    return {
        "answer": None,
        "steps": max_steps,
        "trace": trace,
        "error": f"达到 max_steps={max_steps} 仍未得到最终回答",
    }

if __name__ == "__main__":
    client = LLMClient(load_config())
    try:
        res = run_agent(client, "工单 1001 的负责人是谁，怎么联系？")
        print(res)
    finally:
        client.close()