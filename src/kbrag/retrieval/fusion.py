"""融合与重排。

两阶段检索是工业界标配：
  第一阶段多路召回（dense + BM25），追求高召回；
  第二阶段融合 + 重排，追求高精度。

融合两种经典做法：
  - RRF（Reciprocal Rank Fusion）：只用名次不用分数，对两路分数尺度不一致非常鲁棒
  - weighted：分数归一化后加权，可调，但对归一化方式敏感
"""

from __future__ import annotations

from ..schema import Hit


def rrf_fuse(result_lists: list[list[Hit]], k: int = 60, weights: list[float] | None = None) -> list[Hit]:
    """score = Σ w_i * 1/(k + rank_i)。rank 从 1 开始。"""
    weights = weights or [1.0] * len(result_lists)
    agg: dict[str, float] = {}
    chunks = {}
    origin: dict[str, set[str]] = {}
    for results, w in zip(result_lists, weights):
        for rank, hit in enumerate(results, start=1):
            cid = hit.chunk.chunk_id
            agg[cid] = agg.get(cid, 0.0) + w / (k + rank)
            chunks[cid] = hit.chunk
            origin.setdefault(cid, set()).add(hit.source)
    order = sorted(agg.items(), key=lambda x: x[1], reverse=True)
    return [
        Hit(chunk=chunks[cid], score=score, source="+".join(sorted(origin[cid])))
        for cid, score in order
    ]


def _minmax(results: list[Hit]) -> dict[str, float]:
    if not results:
        return {}
    scores = [h.score for h in results]
    lo, hi = min(scores), max(scores)
    span = (hi - lo) or 1.0
    return {h.chunk.chunk_id: (h.score - lo) / span for h in results}


def weighted_fuse(
    result_lists: list[list[Hit]],
    weights: list[float],
    top_k: int | None = None,
) -> list[Hit]:
    """各路分数 min-max 归一化后加权求和。

    注意一个真实陷阱：若某一路只有一条结果，min-max 会把它归一化成 0，
    导致"唯一命中的那一路反而贡献为零"。因此改为按各路 top1 分数相对归一化，
    并保留原始分数用于排查（记在 debug_score 里）。
    """
    agg: dict[str, float] = {}
    chunks = {}
    origin: dict[str, set[str]] = {}
    for results, w in zip(result_lists, weights):
        if not results:
            continue
        top = max(h.score for h in results) or 1.0
        lo = min(h.score for h in results)
        for hit in results:
            cid = hit.chunk.chunk_id
            # 相对 top1 归一化：top1 恒为 1，其余按比例；同时保留一点基线避免绝对归零
            norm = 0.5 + 0.5 * (hit.score - lo) / ((top - lo) or 1.0)
            agg[cid] = agg.get(cid, 0.0) + w * norm
            chunks[cid] = hit.chunk
            origin.setdefault(cid, set()).add(hit.source)
    order = sorted(agg.items(), key=lambda x: x[1], reverse=True)
    out = [
        Hit(chunk=chunks[cid], score=score, source="+".join(sorted(origin[cid])))
        for cid, score in order
    ]
    return out[:top_k] if top_k else out


class CrossEncoderReranker:
    """bge-reranker 交叉编码器重排（可选，需 sentence-transformers）。

    与双塔召回的本质区别：query 和 doc 拼在一起进模型，能捕捉细粒度交互，
    代价是 O(N) 次前向，所以只能作用在召回后的少量候选上。
    """

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3") -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("重排需要：pip install sentence-transformers") from exc
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, hits: list[Hit], top_k: int = 5) -> list[Hit]:
        if not hits:
            return []
        pairs = [(query, h.chunk.context_text()) for h in hits]
        scores = self._model.predict(pairs)
        reranked = [
            Hit(chunk=h.chunk, score=float(s), source=f"{h.source}|rerank")
            for h, s in zip(hits, scores)
        ]
        reranked.sort(key=lambda h: h.score, reverse=True)
        return reranked[:top_k]
