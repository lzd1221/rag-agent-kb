"""Prompt 构建：上下文编号、token 预算裁剪、拒答指令。

RAG 的答案质量有很大一部分不取决于模型，而取决于**把什么、以什么格式喂进去**。
这里把 prompt 单独抽象，方便做 prompt 版本的 A/B 对比。
"""

from __future__ import annotations

from ..schema import Chunk, Hit
from ..textutil import estimate_tokens

SYSTEM_PROMPT = """你是一个严谨的企业知识库问答助手。规则：
1. 只能依据"参考资料"回答，不得使用资料之外的知识，不得编造。
2. 每个结论后必须标注来源编号，格式如 [1]、[2]。
3. 如果参考资料不足以回答问题，必须明确回答"根据已有资料无法回答"，不要猜测。
4. 回答简洁，先给结论，再给要点。
"""


def build_context(hits: list[Hit], budget_tokens: int = 2400) -> tuple[str, list[Hit]]:
    """按预算裁剪上下文，返回 (上下文字符串, 实际使用的 hits)。

    裁剪顺序即排序顺序，因此这里隐含一个假设：检索排序质量可信。
    若排序很差，应改用"按相关度分桶 + 去冗余"的策略。
    """
    used: list[Hit] = []
    blocks: list[str] = []
    spent = 0
    for i, hit in enumerate(hits, start=1):
        text = hit.chunk.context_text()
        cost = estimate_tokens(text)
        if spent + cost > budget_tokens and used:
            break
        blocks.append(f"[{i}] {text}")
        used.append(hit)
        spent += cost
    return "\n\n".join(blocks), used


def build_messages(question: str, context: str, history: list[dict[str, str]] | None = None) -> list[dict[str, str]]:
    user = (
        f"参考资料：\n{context}\n\n"
        f"问题：{question}\n\n"
        "请依据参考资料作答，并标注引用编号。"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        *(history or []),
        {"role": "user", "content": user},
    ]


def pick_citations(answer_text: str, hits: list[Hit]) -> list[str]:
    """从答案里抽取被引用的 chunk_id，用于计算引用准确率。"""
    import re

    nums = {int(n) for n in re.findall(r"\[(\d+)\]", answer_text)}
    return [hits[n - 1].chunk.chunk_id for n in sorted(nums) if 1 <= n <= len(hits)]


__all__ = ["SYSTEM_PROMPT", "build_context", "build_messages", "pick_citations", "Chunk"]
