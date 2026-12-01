"""命令行问答：单次提问 或 交互模式。

用法：
  python scripts/ask.py                                  # 交互模式（推荐，索引只加载一次）
  python scripts/ask.py "BM25 的 k1 参数控制什么"          # 单次提问
  python scripts/ask.py "..." --debug --top-k 3          # 单次 + 打印召回详情

交互模式里的命令：
  :q 或 :quit   退出
  :debug        切换是否打印召回详情
  :k N          设置 top-k
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kbrag.config import settings  # noqa: E402
from kbrag.pipeline import Pipeline  # noqa: E402


def show_debug(pipe: Pipeline, question: str, top_k: int | None) -> None:
    hits = pipe.retriever.retrieve(question, top_k=top_k)
    for i, h in enumerate(hits, 1):
        print(f"  [{i}] score={h.score:.4f} src={h.source}  {h.chunk.heading}")
        print(f"      {h.chunk.text[:140].replace(chr(10), ' ')}")
    d = pipe.retriever.last_retrieval_debug
    print(
        f"  原始分 max_dense={d['max_dense']} max_bm25={d['max_bm25']}"
        f"  门限判定={'拒答' if pipe.retriever.is_low_relevance() else '放行'}"
    )


def answer_once(pipe: Pipeline, question: str, top_k: int | None, debug: bool) -> None:
    if debug:
        show_debug(pipe, question, top_k)
        print()
    ans = pipe.ask(question, top_k=top_k)
    print(ans.text)
    print()
    flag = "（已拒答：语料中无相关内容）" if ans.refused else ""
    print(
        f"引用: {ans.citations or '无'}  "
        f"latency={ans.latency_ms:.1f}ms  tokens={ans.prompt_tokens}+{ans.completion_tokens}{flag}"
    )


def repl(pipe: Pipeline, top_k: int | None, debug: bool) -> int:
    print("交互模式。直接输入问题回车；:q 退出，:debug 切换召回详情，:k N 改 top-k")
    print("当前配置：embedder=%s  llm=%s  fusion=%s  top_k=%s\n"
          % (settings.embedder, settings.llm, settings.fusion, top_k or settings.top_k_final))
    while True:
        try:
            line = input("问> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in (":q", ":quit", ":exit"):
            break
        if line == ":debug":
            debug = not debug
            print(f"召回详情：{'开' if debug else '关'}")
            continue
        if line.startswith(":k"):
            parts = line.split()
            if len(parts) == 2 and parts[1].isdigit():
                top_k = int(parts[1])
                print(f"top-k = {top_k}")
            else:
                print("用法：:k 5")
            continue
        if line.startswith(":"):
            print("未知命令。可用：:q  :debug  :k N")
            continue
        print()
        answer_once(pipe, line, top_k, debug)
        print()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default=None, help="不传则进入交互模式")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--debug", action="store_true", help="打印召回详情")
    args = ap.parse_args()

    pipe = Pipeline.from_index(settings)

    if args.question is None:
        return repl(pipe, args.top_k, args.debug)

    answer_once(pipe, args.question, args.top_k, args.debug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
