import json
from pydantic import BaseModel, Field, ValidationError
from RAG.clients.llm import LLMClient
from RAG.config.config import load_config

TICKETS = {"1001": {"status": "处理中", "assignee_id": "u3"},
           "1002": {"status": "已完成", "assignee_id": "u4"}}

USERS = {
    "u3": {"name": "张三", "phone": "138-0000-0003"},
    "u4": {"name": "李四", "phone": "138-0000-0004"},
}

TOOLS_SCHEMA = [{
    "type": "function",  # 告诉 API 这是一个普通函数工具
    "function": {
        "name": "get_ticket_status",  # 函数名
        "description": "按工单号查询工单当前状态和负责人；用户问工单状态、进度或负责人时调用",  # 函数说明，模型根据这个判断什么时候调用
        "parameters": {  # 参数信息
            "type": "object",
            "properties": {
                "ticket_id": {"type": "string", "minLength": 1, "maxLength": 32,"description": "工单号，例如 1001"}
            },
            "required": ["ticket_id"],
            "additionalProperties": False  # 不允许多余字段
        }
    }
},
    {
        "type": "function",
        "function": {
            "name": "get_user",
            "description": "需要负责人联系方式时调用",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {"type": "string", "minLength": 1, "maxLength": 32, "description": "负责人 id，例如 u3"}
                },
                "required": ["user_id"],
                "additionalProperties": False
            }
        }
    }
]

class TicketArgs(BaseModel):
    ticket_id: str = Field(min_length=1, max_length=32)

def get_ticket_status(ticket_id: str) -> dict:
    return TICKETS.get(ticket_id, {"error": "工单不存在"})

class UserArgs(BaseModel):
    user_id: str = Field(min_length=1, max_length=32)

def get_user(user_id: str) -> dict:
    return USERS.get(user_id, {"error": "用户不存在"})

# 函数名 映射 “参数模型 + 函数”
TOOLS = {
    "get_ticket_status": (TicketArgs, get_ticket_status),
    "get_user": (UserArgs, get_user),
}

def execute_tool(name: str, arguments_json: str) -> dict:
    """校验模型请求的工具名和参数；通过后才执行函数。"""
    if name not in TOOLS:
        return {"error": f"unknown tool: {name}"}
    args_model, fn = TOOLS[name]
    try:
        args = json.loads(arguments_json)
        parsed = args_model.model_validate(args)
    except (json.JSONDecodeError, ValidationError) as e:
        return {"error": "参数校验失败", "detail": str(e)}
    return fn(**parsed.model_dump())


def run_turn(client: LLMClient, question: str) -> dict:
    """跑一轮：模型请求工具 -> 程序执行 -> 工具结果回传 -> 模型最终回答。"""
    messages = [
        {
            "role": "system",
            "content": "查询工单状态必须调用 get_ticket_status；只能根据工具结果回答，不知道就说不知道。",
        },
        {"role": "user", "content": question},
    ]
    first = client.chat_message(messages, TOOLS_SCHEMA)
    print("[1] 模型第一次返回：", json.dumps(first, ensure_ascii=False))
    if not first.get("tool_calls"):
        print("[final] 模型直接回答：", first.get("content"))
        return {"answer": first.get("content"), "tool_results": []}

    # 关键：把 assistant 的 tool_calls 消息原样追加回去。
    messages.append(first)
    tool_results = []

    for call in first["tool_calls"]:
        name = call["function"]["name"]
        arguments_json = call["function"]["arguments"]
        print("[tool call]", name, arguments_json)
        result = execute_tool(name, arguments_json)
        tool_results.append(result)
        print("[tool result]", json.dumps(result, ensure_ascii=False))
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(result, ensure_ascii=False),
            }
        )
    final = client.chat_message(messages, TOOLS_SCHEMA)
    if final.get("tool_calls"):
        print("模型还想调用工具")
    print("[2] 模型最终返回：", json.dumps(final, ensure_ascii=False))
    return {"answer": final.get("content"), "tool_results": tool_results}


if __name__ == "__main__":
    client = LLMClient(load_config())
    try:
        run_turn(client, "工单 1001 现在是什么状态？")
    finally:
        client.close()
