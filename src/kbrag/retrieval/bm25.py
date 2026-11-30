"""BM25 稀疏检索（自实现，零依赖）。

为什么不用向量库自带的：面试必问 "BM25 的 k1/b 是什么、为什么这样取值"，
自己实现一遍才答得出来。同时稀疏检索负责精确词匹配（编号、术语、数字），
是弥补 dense 检索在专有名词上"语义漂移"的关键一路。
"""

from __future__ import annotations

import math
from collections import Counter

from ..schema import Chunk, Hit
from ..textutil import index_tokens


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunks: list[Chunk] = []
        self._tf: list[Counter[str]] = []
        self._len: list[int] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 0.0
        self._n: int = 0

    def fit(self, chunks: list[Chunk]) -> "BM25":
        self.chunks = chunks
        self._tf = []
        self._len = []
        self._df = Counter()
        for c in chunks:
            toks = index_tokens(c.context_text())
            tf = Counter(toks)
            self._tf.append(tf)
            self._len.append(len(toks))
            for t in tf:
                self._df[t] += 1
        self._n = len(chunks)
        self._avgdl = (sum(self._len) / self._n) if self._n else 0.0
        return self

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        # BM25+ 风格，避免 df=n 时 idf<=0 导致长文档劣势
        return math.log(1 + (self._n - df + 0.5) / (df + 0.5))

    def score(self, query: str, idx: int) -> float:
        tf = self._tf[idx]
        dl = self._len[idx]
        s = 0.0
        for term in set(index_tokens(query)):
            f = tf.get(term, 0)
            if not f:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * dl / (self._avgdl or 1.0))
            s += self._idf(term) * (f * (self.k1 + 1)) / denom
        return s

    def search(self, query: str, top_k: int = 20) -> list[Hit]:
        scored = [(self.score(query, i), i) for i in range(self._n)]
        scored = [x for x in scored if x[0] > 0]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [Hit(chunk=self.chunks[i], score=s, source="bm25") for s, i in scored[:top_k]]
