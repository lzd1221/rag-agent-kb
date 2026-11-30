"""全链路共用的数据结构。

约定：Document -> Chunk -> Hit -> Answer。评测与 Agent 都只依赖这四类对象。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    source: str = ""          # 来源文件路径
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_text(cls, text: str, source: str, title: str = "") -> "Document":
        return cls(doc_id=_sha1(source + text)[:12], title=title or source, text=text, source=source)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    # 结构化元信息：标题路径，例如 ["2. 检索", "2.3 融合排序"]
    heading_path: list[str] = field(default_factory=list)
    # 原文中的字符区间，评测时可用它做"是否命中原文位置"的判定
    char_start: int = 0
    char_end: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def build(cls, doc_id: str, text: str, **kwargs: Any) -> "Chunk":
        chunk_id = _sha1(f"{doc_id}:{kwargs.get('char_start', 0)}:{text}")[:16]
        return cls(chunk_id=chunk_id, doc_id=doc_id, text=text, **kwargs)

    @property
    def heading(self) -> str:
        return " > ".join(self.heading_path)

    def context_text(self) -> str:
        """喂给 LLM / 检索时带上标题路径，缓解"切分导致的语义断层"。"""
        return f"{self.heading}\n{self.text}" if self.heading_path else self.text


@dataclass
class Hit:
    chunk: Chunk
    score: float
    source: str = "dense"      # 该结果来自哪一路召回，方便排查归因

    def as_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "score": round(self.score, 6),
            "source": self.source,
            "heading": self.chunk.heading,
            "text": self.chunk.text[:200],
        }


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    refused: bool = False
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def citation_text(self) -> str:
        return "".join(f"[{i}]" for i in range(1, len(self.hits) + 1))
