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
        max_scores: tuple[float, float] | None = None,
    ) -> Answer:
        t0 = time.perf_counter()
        if not hits:
            return Answer(
                text="根据已有资料无法回答该问题。",
                refused=True,
                latency_ms=(time.perf_counter() - t0) * 1000,
            )

        # 相关性门限：两路原始分数都过低时不调用模型，直接拒答。
        # 放在这里而不是 prompt 里，是因为模型无法可靠判断"检索结果是否真的相关"。
        if max_scores is not None:
            d1, b1 = max_scores
            if d1 < self.cfg.min_dense_score and b1 < self.cfg.min_bm25_score:
                return Answer(
                    text="根据已有资料无法回答该问题。",
                    refused=True,
                    hits=hits,
                    latency_ms=(time.perf_counter() - t0) * 1000,
                )

        context, used = build_context(hits, budget_tokens=2400)
        messages = build_messages(question, context, history)
        resp = self.llm.chat(messages)
        citations = pick_citations(resp.text, used)
        # 拒答判定只看"有没有给出可溯源引用"，不做字符串匹配。
        # 踩过的坑：有用问题是"系统查不到资料时该怎么回答"，正确答案里本身就包含
        # "根据已有资料无法回答"这句话，用子串匹配会把正确答案误判成拒答。
        return Answer(
            text=resp.text,
            citations=citations,
            hits=used,
            refused=not citations,
            latency_ms=(time.perf_counter() - t0) * 1000,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
        )


__all__ = ["Answerer"]
