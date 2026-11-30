"""命令行问答：适合快速冒烟与演示。

用法：
  python scripts/ask.py "BM25 的 k1 参数控制什么"
  python scripts/ask.py "..." --top-k 3 --debug
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kbrag.config import settings  # noqa: E402
from kbrag.pipeline import Pipeline  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--debug", action="store_true", help="打印召回详情")
    args = ap.parse_args()

    pipe = Pipeline.from_index(settings)
    if args.debug:
        hits = pipe.retriever.retrieve(args.question, top_k=args.top_k)
        for i, h in enumerate(hits, 1):
            print(f"[{i}] score={h.score:.4f} src={h.source}  {h.chunk.heading}")
            print(f"    {h.chunk.text[:160].replace(chr(10), ' ')}")
        print("-" * 60)
        print("debug:", pipe.retriever.last_retrieval_debug)
        print("-" * 60)

    ans = pipe.ask(args.question, top_k=args.top_k)
    print(ans.text)
    print()
    print(f"引用: {ans.citations or '无'}  refused={ans.refused}  latency={ans.latency_ms:.1f}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
