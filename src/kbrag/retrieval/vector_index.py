"""向量索引（内存 + JSON 持久化）。

刻意不引入 FAISS/pgvector：先用最朴素的方式跑通，才能说清"向量库到底解决了什么"
（分片、索引类型如 HNSW/IVF、过滤检索、增量更新）。骨架稳定后再平滑替换，
标准做法是在 retriever 层只依赖 `search()` 这一个方法。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from ..schema import Chunk, Hit
from ..retrieval.embedders import Embedder, cosine


class VectorIndex:
    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.vectors: list[list[float]] = []

    def build(self, chunks: list[Chunk]) -> "VectorIndex":
        self.chunks = chunks
        # 索引侧用带标题路径的文本，检索侧用纯 query
        self.vectors = self.embedder.encode([c.context_text() for c in chunks])
        return self

    def search(self, query: str, top_k: int = 20) -> list[Hit]:
        if not self.vectors:
            return []
        qv = self.embedder.encode([query])[0]
        scored = [(cosine(qv, v), i) for i, v in enumerate(self.vectors)]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [Hit(chunk=self.chunks[i], score=s, source="dense") for s, i in scored[:top_k]]

    # ---------------- 持久化 ----------------
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "embedder": {"name": self.embedder.name, "dim": self.embedder.dim},
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "text": c.text,
                    "heading_path": c.heading_path,
                    "char_start": c.char_start,
                    "char_end": c.char_end,
                    "metadata": c.metadata,
                }
                for c in self.chunks
            ],
            "vectors": self.vectors,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, embedder: Embedder) -> "VectorIndex":
        payload = json.loads(path.read_text(encoding="utf-8"))
        idx = cls(embedder)
        idx.chunks = [Chunk(**c) for c in payload["chunks"]]
        idx.vectors = payload["vectors"]
        return idx


def load_chunks(path: Path) -> list[Chunk]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [Chunk(**c) for c in payload["chunks"]]


__all__ = ["VectorIndex", "load_chunks", "Sequence"]
