"""Unified Generator for Direct LLM and 4 RAG methods using DeepSeek API."""

from typing import Any, Dict, List, Optional

from llm_client import call_chat


REFUSAL_PREFIX = "无法从现有文物知识库中确认该问题的答案。"

RAG_SYSTEM_PROMPT = (
    "你是一名严谨的青铜器文物知识问答助手。请严格遵循以下规则：\n"
    "1. 你只能依据下方提供的【参考文物档案】作答，严禁使用档案以外的外部记忆或主观推测。\n"
    "2. 回答中每个关键事实句末尾必须使用 `[chunk_id]` 格式标注证据来源（例如 `[QT0012_c01]`）。\n"
    f"3. 如果【参考文物档案】中没有包含回答该问题所需的足够依据，必须严格以固定语句开头：`{REFUSAL_PREFIX}`，并简要说明缺失了哪些信息，不要强行作答。"
)

DIRECT_SYSTEM_PROMPT = (
    "你是一名严谨的青铜器文物知识问答助手。当前处于无外部检索（Direct LLM）模式：\n"
    "1. 请基于你的知识准确、简明地回答用户关于青铜器文物的问题。\n"
    f"2. 如果你对某件冷门文物的具体馆藏细节、尺寸、拍卖价格或未公开信息不确定或缺乏可靠依据，请严格以固定语句开头：`{REFUSAL_PREFIX}`，并简要说明原因，不要编造。"
)


def format_context(chunks: List[Dict[str, Any]], max_chars: int = 3000) -> str:
    blocks = []
    total = 0
    for c in chunks:
        block = f"[{c['chunk_id']}]\n{c['text']}"
        if total + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        total += len(block) + 2
    return "\n\n".join(blocks)


def generate_answer(
    client: Any,
    question: str,
    method: str,
    retriever: Optional[Any] = None,
    top_k: int = 5,
    max_context_chars: int = 3000,
    model: str = "deepseek-chat",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
) -> Dict[str, Any]:
    if method == "direct":
        messages = [
            {"role": "system", "content": DIRECT_SYSTEM_PROMPT},
            {"role": "user", "content": f"问题：{question}"},
        ]
        answer, meta = call_chat(
            client,
            messages=messages,
            model=model,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )
        return {
            "answer": answer,
            "retrieved_chunk_ids": [],
            "retrieved_scores": [],
            **meta,
        }

    if retriever is None:
        raise ValueError(f"Retriever must be provided for RAG method: {method}")

    retrieved = retriever.retrieve(question, top_k=top_k)
    context_str = format_context(retrieved, max_chars=max_context_chars)
    user_prompt = f"【参考文物档案】\n{context_str}\n\n【问题】\n{question}"
    messages = [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    answer, meta = call_chat(
        client,
        messages=messages,
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    return {
        "answer": answer,
        "retrieved_chunk_ids": [c["chunk_id"] for c in retrieved],
        "retrieved_scores": [round(float(c["score"]), 6) for c in retrieved],
        **meta,
    }
