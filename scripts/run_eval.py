"""跑评测：一次跑完一组配置，输出指标与逐题明细。

用法：
  python scripts/run_eval.py                      # 用当前配置跑一次
  python scripts/run_eval.py --full               # 额外评估生成层（stub 或真实 LLM）
  python scripts/run_eval.py --ablation           # 跑切分/融合消融对比，输出表格
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kbrag.chunking import chunk_corpus  # noqa: E402
from kbrag.config import settings  # noqa: E402
from kbrag.eval import evaluate, load_eval_set  # noqa: E402
from kbrag.eval.report import report_row, save_run, to_markdown  # noqa: E402
from kbrag.generation.answerer import Answerer  # noqa: E402
from kbrag.ingest import load_corpus  # noqa: E402
from kbrag.retrieval import HybridRetriever  # noqa: E402

EVAL_SET = settings.eval_dir / "eval_set.json"
OUT_DIR = settings.eval_dir / "runs"


def _build(chunker: str, size: int, overlap: int, fusion: str, rerank: bool = False) -> HybridRetriever:
    cfg = settings
    cfg.chunker, cfg.chunk_size, cfg.chunk_overlap, cfg.fusion, cfg.rerank = (
        chunker, size, overlap, fusion, rerank,
    )
    docs = load_corpus(cfg.raw_dir)
    chunks = chunk_corpus(docs, chunker, size, overlap)
    for c in chunks:
        c.metadata["source"] = next((d.source for d in docs if d.doc_id == c.doc_id), "")
    return HybridRetriever.build(chunks, cfg)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="同时评估生成层")
    ap.add_argument("--ablation", action="store_true", help="跑消融对比")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    if not EVAL_SET.exists():
        print(f"评测集不存在：{EVAL_SET}", file=sys.stderr)
        return 1
    items = load_eval_set(EVAL_SET)
    print(f"评测集：{len(items)} 题")

    if args.ablation:
        configs = [
            ("fixed-200", dict(chunker="fixed", size=200, overlap=40, fusion="rrf")),
            ("recursive-200", dict(chunker="recursive", size=200, overlap=40, fusion="rrf")),
            ("prefix-120", dict(chunker="prefix", size=120, overlap=30, fusion="rrf")),
            ("prefix-200-rrf", dict(chunker="prefix", size=200, overlap=40, fusion="rrf")),
            ("prefix-200-weighted", dict(chunker="prefix", size=200, overlap=40, fusion="weighted")),
            ("prefix-400-rrf", dict(chunker="prefix", size=400, overlap=80, fusion="rrf")),
        ]
        rows = []
        for name, kw in configs:
            print(f"-- {name}")
            retriever = _build(**kw)
            report = evaluate(items, retriever.retrieve, None, config=kw, k=args.k)
            save_run(OUT_DIR, name, report)
            rows.append(report_row(name, report))
        print()
        print(to_markdown(rows))
        print("\n提示：若 Recall@5 已饱和（接近 1.0），继续加 k 已无区分度——"
              "此时应改用 MRR / P@3 或更难的评测题（多跳、否定）。")
        return 0

    retriever = HybridRetriever.load(settings.index_path, settings) if settings.index_path.exists() else _build(
        settings.chunker, settings.chunk_size, settings.chunk_overlap, settings.fusion
    )
    answerer = Answerer(cfg=settings) if args.full else None
    cfg = dict(
        chunker=settings.chunker, size=settings.chunk_size, overlap=settings.chunk_overlap,
        fusion=settings.fusion, embedder=settings.embedder, llm=settings.llm,
    )
    # max_scores 必须透传：拒答门限用的是原始分数，
    # evaluate 内部先调 retrieve_fn 再调 answer_fn，所以此刻 last_max_scores 是本次检索的。
    report = evaluate(
        items,
        retriever.retrieve,
        (lambda q, hits: answerer.generate(q, hits, max_scores=retriever.last_max_scores))
        if answerer
        else None,
        config=cfg,
        k=args.k,
    )
    # 文件名必须带 k，否则不同 k 的实验会互相覆盖
    name = f"run-{settings.chunker}-{settings.fusion}-{settings.embedder}-{args.k}-{'gen' if args.full else 'ret'}"
    save_run(OUT_DIR, name, report)
    print(to_markdown([report_row(name, report)]))
    print(f"\n逐题明细：{OUT_DIR / (name + '.json')}")

    # 失败清单：按层归因，直接指出下一步该攻哪一层
    failures = []
    for r in report.per_item:
        reasons = []
        if r.get("recall") is not None and r["recall"] < 1.0:
            reasons.append(f"未召回(recall={r['recall']:.2f})")
        if r.get("refusal_ok") is not None and r["refusal_ok"] < 1.0:
            reasons.append("拒答判定错误")
        if r.get("citation_acc") is not None and r["citation_acc"] < 1.0:
            reasons.append(f"引用不准({r['citation_acc']:.2f})")
        if reasons:
            failures.append((r, reasons))

    if failures:
        print(f"\n未达标 {len(failures)} 题：")
        for r, reasons in failures:
            print(f"  - [{r['category']}] {r['question']}")
            print(f"      {' / '.join(reasons)}")
            if r.get("answer"):
                print(f"      实际答案：{r['answer'][:70]}")
    else:
        # 区分度分析：若所有题都排第一，说明评测集太容易、需要加难
        ranks = [1.0 / r["mrr"] for r in report.per_item if r.get("mrr")]
        n_first = sum(1 for x in ranks if x == 1.0)
        print(f"\n{len(ranks)} 道有答案题中 {n_first} 道第一次命中即第 1 名。"
              "若比例接近 100%，说明题目区分度不足，应加入更难的问法（改写、口语化、多跳）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
