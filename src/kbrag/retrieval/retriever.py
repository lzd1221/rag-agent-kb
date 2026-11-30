"""检索器：把 embedding / BM25 / 融合 / 重排串成一个可配置对象。

对外只暴露 `retrieve(query, top_k)`，这样替换底层实现（换向量库、换 reranker）
不会影响 Agent 与评测代码——这是做架构实验的基础。
"""

from __future__ import annotations

from pathlib import Path

from ..config import Settings, settings as default_settings
from ..schema import Chunk, Hit
from .bm25 import BM25
from .embedders import build_embedder
from .fusion import CrossEncoderReranker, rrf_fuse, weighted_fuse
from .vector_index import VectorIndex


class HybridRetriever:
    def __init__(
        self,
        vindex: VectorIndex,
        bm25: BM25,
        cfg: Settings = default_settings,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.vindex = vindex
        self.bm25 = bm25
        self.cfg = cfg
        self.reranker = reranker
        self.last_retrieval_debug: dict = {}

    @classmethod
    def build(cls, chunks: list[Chunk], cfg: Settings = default_settings) -> "HybridRetriever":
        embedder = build_embedder(cfg.embedder, cfg.embedder_model, cfg.embed_dim)
        vindex = VectorIndex(embedder).build(chunks)
        bm25 = BM25().fit(chunks)
        reranker = None
        if cfg.rerank:
            reranker = CrossEncoderReranker(cfg.reranker_model)
        return cls(vindex, bm25, cfg, reranker)

    @classmethod
    def load(cls, index_path: Path, cfg: Settings = default_settings) -> "HybridRetriever":
        embedder = build_embedder(cfg.embedder, cfg.embedder_model, cfg.embed_dim)
        vindex = VectorIndex.load(index_path, embedder)
        bm25 = BM25().fit(vindex.chunks)
        reranker = CrossEncoderReranker(cfg.reranker_model) if cfg.rerank else None
        return cls(vindex, bm25, cfg, reranker)

    def retrieve(self, query: str, top_k: int | None = None) -> list[Hit]:
        top_k = top_k or self.cfg.top_k_final
        dense = self.vindex.search(query, self.cfg.top_k_dense)
        sparse = self.bm25.search(query, self.cfg.top_k_bm25)

        if self.cfg.fusion == "rrf":
            fused = rrf_fuse([dense, sparse], k=self.cfg.rrf_k)
        else:
            fused = weighted_fuse(
                [dense, sparse], [self.cfg.dense_weight, 1 - self.cfg.dense_weight]
            )

        if self.reranker is not None:
            fused = self.reranker.rerank(query, fused[: self.cfg.top_k_dense], top_k)
        else:
            fused = fused[:top_k]

        # 调试信息：定位"是召回问题还是排序问题"时非常有用
        self.last_retrieval_debug = {
            "n_dense": len(dense),
            "n_sparse": len(sparse),
            "n_fused": len(fused),
            "fusion": self.cfg.fusion,
            "rerank": self.reranker is not None,
        }
        return fused[:top_k]


def expand_query(query: str) -> str:
    """查询改写占位：真实项目里可接 LLM 做 query expansion / HyDE。

    注意：Query 改写必须用评测证明有正向收益再保留，负收益的技巧要记进报告——
    这是面试时区分"真调过"和"抄教程"的关键细节。
    """
    return query.strip()


__all__ = ["HybridRetriever", "expand_query"]
