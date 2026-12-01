"""项目实现 vs 手算：BM25 在真实中文语料上的分解。"""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kbrag.chunking import chunk_corpus  # noqa: E402
from kbrag.config import settings  # noqa: E402
from kbrag.ingest import load_corpus  # noqa: E402
from kbrag.retrieval.bm25 import BM25  # noqa: E402
from kbrag.textutil import index_tokens  # noqa: E402

docs = load_corpus(settings.raw_dir)
chunks = chunk_corpus(docs, "prefix", 200, 40)

QUERY = "BM25 k1 参数"

print("=" * 76)
print(f"查询：{QUERY}")
print("=" * 76)
q_terms = sorted(set(index_tokens(QUERY)))
print(f"分词结果（中文单字 + 二元组）：{q_terms}\n")

print("注意：中英文混排时，'BM25' 是一个完整 token，'参数' 会被拆成")
print("      单字 参/数 加 二元组 参数 —— 单字给召回，二元组给区分度\n")

bm25 = BM25().fit(chunks)
print(f"文档数 N={bm25._n}   avgdl={bm25._avgdl:.1f} tokens\n")

scored = [(bm25.score(QUERY, i), i) for i in range(bm25._n)]
scored.sort(reverse=True)

print("=" * 76)
print("Top-3 的逐词贡献分解")
print("=" * 76)
for rank, (total, idx) in enumerate(scored[:3], 1):
    c = chunks[idx]
    tf = bm25._tf[idx]
    dl = bm25._len[idx]
    print(f"\n第{rank}名  {c.heading}")
    print(f"  total={total:.4f}   dl={dl} (avgdl={bm25._avgdl:.1f})")
    print(f"  {'词':<10}{'f':>4}{'df':>4}{'idf':>9}{'贡献':>10}")
    print("  " + "-" * 40)
    parts = []
    for term in q_terms:
        f = tf.get(term, 0)
        if not f:
            continue
        df = bm25._df.get(term, 0)
        idf = bm25._idf(term)
        K = bm25.k1 * (1 - bm25.b + bm25.b * dl / (bm25._avgdl or 1.0))
        contrib = idf * (f * (bm25.k1 + 1)) / (f + K)
        parts.append((contrib, term, f, df, idf))
    parts.sort(reverse=True)
    for contrib, term, f, df, idf in parts:
        print(f"  {term:<10}{f:>4}{df:>4}{idf:>9.3f}{contrib:>10.3f}")

print("\n" + "=" * 76)
print("为什么查询里的虚词不影响结果")
print("=" * 76)
for term in ("的", "参", "参数"):
    df = bm25._df.get(term, 0)
    print(f"  '{term}': df={df:>2}/{bm25._n}  idf={bm25._idf(term):.3f}"
          f"  {'← 几乎每篇都有，权重接近 0' if df > bm25._n * 0.8 else ''}")
