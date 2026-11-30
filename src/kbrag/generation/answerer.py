"""答案生成器：检索 → 上下文预算 → LLM → 引用解析。"""

from __future__ import annotations

import time

from ..config import Settings, settings as default_settings
from ..schema import Answer, Hit
from .llm import LLM, build_llm
from .prompts import build_context, build_messages, pick_citations


class Answerer:
    def __init__(self, llm: LLM | None = None, cfg: Settings = default_settings) -> None:
        self.cfg = cfg
        self.llm = llm or build_llm(cfg)

    def generate(
        self,
        question: str,
        hits: list[Hit],
        history: list[dict[str, str]] | None = None,
    ) -> Answer:
        t0 = time.perf_counter()
        if not hits:
            return Answer(
                text="根据已有资料无法回答该问题。",
                refused=True,
                latency_ms=(time.perf_counter() - t0) * 1000,
            )

        context, used = build_context(hits, budget_tokens=2400)
        messages = build_messages(question, context, history)
        resp = self.llm.chat(messages)
        citations = pick_citations(resp.text, used)
        return Answer(
            text=resp.text,
            citations=citations,
            hits=used,
            refused=("无法回答" in resp.text) or not citations,
            latency_ms=(time.perf_counter() - t0) * 1000,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
        )


__all__ = ["Answerer"]
