import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kbrag.config import settings
from kbrag.pipeline import Pipeline

QUESTIONS = [
    ("A 原文措辞", "BM25 的 k1 参数作用是什么，一般取多少"),
    ("B 口语改写", "那个控制词频饱和速度的参数是啥"),
    ("C 语料内推理", "为什么加权融合容易把唯一命中的结果干掉"),
    ("D 语料外", "今天上海天气怎么样"),
    ("E 语料外·技术", "怎么用 PyTorch 训练一个 CNN"),
]

pipe = Pipeline.from_index(settings)

for tag, q in QUESTIONS:
    print("=" * 72)
    print(f"[{tag}] {q}")
    # 走 Pipeline.ask，才能触发相关性门限（直接调 answerer 会绕过）
    ans = pipe.ask(q, top_k=3)
    for i, h in enumerate(ans.hits, 1):
        print(f"   top{i} {h.chunk.heading}")
    d1, b1 = pipe.retriever.last_max_scores
    gate = "拒答" if pipe.retriever.is_low_relevance() else "放行"
    print(f"   原始分 max_dense={d1:.4f} max_bm25={b1:7.3f} → 门限判定: {gate}")
    print(f"   -> 答案: {ans.text[:90]}")
    print(f"   -> refused={ans.refused}  citations={len(ans.citations)}")
