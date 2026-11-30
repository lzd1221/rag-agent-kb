"""端到端问答管线：检索 → 生成。

Agent 与 API 都复用这一层，避免逻辑分叉。
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Settings, settings as default_settings
from .generation.answerer import Answerer
from .retrieval.retriever import HybridRetriever
from .schema import Answer


@dataclass
class Pipeline:
    retriever: HybridRetriever
    answerer: Answerer

    @classmethod
    def from_index(cls, cfg: Settings = default_settings) -> "Pipeline":
        if not cfg.index_path.exists():
            raise FileNotFoundError(
                f"索引不存在：{cfg.index_path}\n先运行：python scripts/build_index.py"
            )
        retriever = HybridRetriever.load(cfg.index_path, cfg)
        return cls(retriever=retriever, answerer=Answerer(cfg=cfg))

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        hits = self.retriever.retrieve(question, top_k=top_k)
        return self.answerer.generate(question, hits, max_scores=self.retriever.last_max_scores)


__all__ = ["Pipeline"]
