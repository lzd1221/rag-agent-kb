"""Embedding 后端。

- HashEmbedder: 零依赖、可离线、确定性。用 hashing trick + 二元组特征，
  对中文短文本的召回已经可用，足以跑通全链路与评测。
- BGEEmbedder: 生产级中文 embedding（sentence-transformers），需额外安装。

设计成同一协议，是为了能"离线开发 + 上线换模型"而不用改检索代码。
"""

from __future__ import annotations

import hashlib
import math
from typing import Protocol, Sequence

from ..textutil import bigrams, tokenize


class Embedder(Protocol):
    dim: int
    name: str

    def encode(self, texts: Sequence[str]) -> list[list[float]]: ...


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    h = hashlib.md5(feature.encode("utf-8")).digest()
    idx = int.from_bytes(h[:4], "little") % dim
    sign = 1.0 if h[4] % 2 == 0 else -1.0
    return idx, sign


class HashEmbedder:
    """基于 hashing trick 的稀疏→稠密投影。

    对每个 token 与中文二元组做哈希落桶，再 L2 归一化。
    本质上等价于一个随机投影的 TF 向量，能提供真实的余弦相似度排序。
    """

    def __init__(self, dim: int = 4096) -> None:
        self.dim = dim
        self.name = f"hash-{dim}"

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        toks = tokenize(text)
        feats = toks + bigrams(toks)
        for f in feats:
            idx, sign = _hash_feature(f, self.dim)
            # 二元组给更高权重：区分度更强
            vec[idx] += sign * (1.0 if len(f) > 1 else 0.8)
        # 标题/数字特征：对"编号""年份""金额"这类精确匹配很关键
        for num in {w for w in toks if any(c.isdigit() for c in w)}:
            idx, sign = _hash_feature("#num:" + num, self.dim)
            vec[idx] += sign * 1.5
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]


class BGEEmbedder:
    """sentence-transformers + bge 系列，生产建议用这个。"""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "使用 bge embedding 需要：pip install sentence-transformers"
            ) from exc
        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())
        self.name = model_name

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        # bge 官方建议查询侧加指令前缀，段落侧不加
        vecs = self._model.encode(list(texts), normalize_embeddings=True)
        return [list(map(float, v)) for v in vecs]


def build_embedder(name: str, model: str = "", dim: int = 4096) -> Embedder:
    if name == "hash":
        return HashEmbedder(dim=dim)
    if name == "bge":
        return BGEEmbedder(model or "BAAI/bge-small-zh-v1.5")
    raise ValueError(f"未知 embedder：{name}（可选 hash | bge）")


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """向量已归一化时直接点积即可；这里保留通用实现。"""
    return sum(x * y for x, y in zip(a, b))
