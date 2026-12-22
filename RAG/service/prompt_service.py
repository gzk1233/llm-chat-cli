from RAG.service.document_service import search_top_blocks
from RAG.service.storage_service import trim

SYSTEM_PROMPT = (
    "你是知识库助手。规则：\n"
    "1. 只能依据用户给你的【资料】回答，不许用资料以外的知识。\n"  # 防止模型用训练知识编
    "2. 资料里没有答案，就回答『资料中没有提到』，不要猜。\n"  # 防止模型硬编
    "3. 每句结论后面必须标注来源，格式 [资料 1]。\n"  # 核对来源
    "4. 不要复述资料全文，只给结论和来源。"  # 防止回答冗长
)

QUESTION = []

def build_messages(history: list[dict]) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}] + trim(history, 10)

def build_doc_message(doc_id: str, question: str, top: int, model) -> str:
    blocks = search_top_blocks(question, doc_id, top, model)
    parts = []
    for i, block in enumerate(blocks, start=1):  # 注意编号从1开始
        parts.append(f"[资料{i}]: {block["text"]}")
    context = "\n\n".join(parts)
    return f"资料：\n{context}\n\n 问题：{question}"