"""把仓库里的 docs/RAG原理全景.md 同步为 Hugo 博客文章。

做两件事：
1. 给代码路径套上 GitHub 链接（博客里没有相对路径上下文）
2. 加 Hugo front matter

用法：python scripts/sync_doc_to_blog.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "RAG原理全景.md"
BLOG = Path(r"D:\dSH_project\_blog-hugo\content\rag\02-RAG原理全景.md")
REPO = "https://github.com/lzd1221/rag-agent-kb/blob/main"

FRONT_MATTER = """---
title: "02 · RAG 原理全景"
date: "2026-12-01"
weight: 2
tags: ["RAG", "LLM", "检索", "原理"]
repo: "rag-agent-kb"
---

> 源文档：[rag-agent-kb/docs/RAG原理全景.md](https://github.com/lzd1221/rag-agent-kb/blob/main/docs/RAG原理全景.md)
> 所有数字都来自该仓库的实际运行结果，不是抄来的结论。

"""


def link_code_paths(text: str) -> str:
    """把表格里的裸路径 `src/kbrag/xxx.py` 换成 GitHub 链接。"""

    def repl(m: re.Match[str]) -> str:
        path = m.group(1)
        return f"[`{path}`]({REPO}/{path})"

    # 只处理反引号包裹且看起来像文件路径的
    return re.sub(r"`((?:src|scripts|tests|data)/[\w\u4e00-\u9fff./-]+)`", repl, text)


def main() -> int:
    if not SRC.exists():
        print(f"源文件不存在：{SRC}", file=sys.stderr)
        return 1
    body = SRC.read_text(encoding="utf-8")

    # 去掉源文档的一级标题（Hugo 用 front matter 的 title）
    lines = body.split("\n")
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    body = "\n".join(lines).lstrip("\n")

    body = link_code_paths(body)

    BLOG.parent.mkdir(parents=True, exist_ok=True)
    BLOG.write_text(FRONT_MATTER + body, encoding="utf-8")
    print(f"已写入：{BLOG}")
    print(f"字数：{len(body)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
