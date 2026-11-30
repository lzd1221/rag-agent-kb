"""构建索引：解析语料 → 切分 → embedding → 持久化。

用法：
  python scripts/build_index.py
  python scripts/build_index.py --chunker fixed --chunk-size 256
  python scripts/build_index.py --embedder bge
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kbrag.chunking import chunk_corpus  # noqa: E402
from kbrag.config import settings  # noqa: E402
from kbrag.ingest import load_corpus  # noqa: E402
from kbrag.retrieval import HybridRetriever  # noqa: E402
from kbrag.retrieval.vector_index import VectorIndex  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunker", default=settings.chunker, choices=["fixed", "recursive", "prefix"])
    ap.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    ap.add_argument("--chunk-overlap", type=int, default=settings.chunk_overlap)
    ap.add_argument("--embedder", default=settings.embedder, choices=["hash", "bge"])

    args = ap.parse_args()

    cfg = settings
    cfg.chunker, cfg.chunk_size, cfg.chunk_overlap, cfg.embedder = (
        args.chunker,
        args.chunk_size,
        args.chunk_overlap,
        args.embedder,
    )

    docs = load_corpus(cfg.raw_dir)
    chunks = chunk_corpus(docs, cfg.chunker, cfg.chunk_size, cfg.chunk_overlap)
    print(f"文档 {len(docs)} 篇 → 切片 {len(chunks)} 个（策略={cfg.chunker}, size={cfg.chunk_size}）")

    # 给每个 chunk 打上来源文件名，评测时用于判断是否命中正确文档
    for c in chunks:
        src = next((d.source for d in docs if d.doc_id == c.doc_id), "")
        c.metadata["source"] = src

    retriever = HybridRetriever.build(chunks, cfg)
    retriever.vindex.save(cfg.index_path)
    print(f"索引已保存：{cfg.index_path}")
    print(f"embedder={retriever.vindex.embedder.name}  vectors={len(retriever.vindex.vectors)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
