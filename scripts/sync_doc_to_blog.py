"""把仓库 docs/ 下的文档同步为 Hugo 博客文章。

处理三件事：
1. 去掉源文档的一级标题（Hugo 用 front matter 的 title）
2. 把裸代码路径套上 GitHub 链接（博客里没有仓库相对路径上下文）
3. 把文档间相对链接改写成站内绝对路径

用法：python scripts/sync_doc_to_blog.py
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOG_DIR = Path(r"D:\dSH_project\_blog-hugo\content\rag")
REPO = "https://github.com/lzd1221/rag-agent-kb/blob/main"


@dataclass
class Doc:
    src: str          # 仓库内相对路径
    slug: str         # 博客文件名（不含 .md），决定 URL
    title: str
    date: str
    weight: int
    tags: list[str]


DOCS = [
    Doc(
        src="docs/RAG原理全景.md",
        slug="02-RAG原理全景",
        title="02 · RAG 原理全景",
        date="2026-12-01",
        weight=2,
        tags=["RAG", "LLM", "检索", "原理"],
    ),
    Doc(
        src="docs/架构图.md",
        slug="03-架构图",
        title="03 · 架构地图（一页纸）",
        date="2026-12-01",
        weight=3,
        tags=["RAG", "架构", "图解"],
    ),
    Doc(
        src="docs/BM25详解.md",
        slug="05-BM25详解",
        title="05 · BM25 详解",
        date="2026-12-02",
        weight=5,
        tags=["RAG", "BM25", "检索", "原理"],
    ),
    Doc(
        src="docs/能力地图.md",
        slug="06-大模型岗能力地图",
        title="06 · 大模型岗能力地图",
        date="2026-12-05",
        weight=6,
        tags=["学习路线", "能力地图", "面试"],
    ),
]

# 文档间相对链接 → 博客站内路径
CROSS_LINKS = {
    "RAG原理全景.md": "/rag/02-RAG原理全景/",
    "架构图.md": "/rag/03-架构图/",
}


def front_matter(d: Doc) -> str:
    tags = ", ".join(f'"{t}"' for t in d.tags)
    return (
        "---\n"
        f'title: "{d.title}"\n'
        f'date: "{d.date}"\n'
        f"weight: {d.weight}\n"
        f"tags: [{tags}]\n"
        'repo: "rag-agent-kb"\n'
        "---\n\n"
        f"> 源文档：[{d.src}]({REPO}/{d.src})\n"
        "> 所有数字都来自该仓库的实际运行结果，不是抄来的结论。\n\n"
    )


def link_code_paths(text: str) -> str:
    """把表格里的裸路径换成本仓库的 GitHub 链接。

    注意 `(?<!\\[)`：源文档里已经写成 [`` `path` ``](url) 的链接要跳过，
    否则会套娃成 [[`path`](url)](url)，渲染成坏链接。
    """

    def repl(m: re.Match[str]) -> str:
        path = m.group(1)
        return f"[`{path}`]({REPO}/{path})"

    return re.sub(r"(?<!\[)`((?:src|scripts|tests|data)/[\w\u4e00-\u9fff./-]+)`", repl, text)


def rewrite_cross_links(text: str) -> str:
    for name, url in CROSS_LINKS.items():
        text = text.replace(f"]({name})", f"]({url})")
    return text


def convert(d: Doc) -> int:
    src = ROOT / d.src
    if not src.exists():
        print(f"源文件不存在：{src}", file=sys.stderr)
        return 1

    body = src.read_text(encoding="utf-8")
    lines = body.split("\n")
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    body = "\n".join(lines).lstrip("\n")

    body = link_code_paths(body)
    body = rewrite_cross_links(body)

    BLOG_DIR.mkdir(parents=True, exist_ok=True)
    out = BLOG_DIR / f"{d.slug}.md"
    out.write_text(front_matter(d) + body, encoding="utf-8")
    n_mermaid = body.count("```mermaid")
    print(f"✓ {d.src} → {out.name}  ({len(body)} 字符, {n_mermaid} 张图)")
    return 0


def main() -> int:
    for d in DOCS:
        if convert(d) != 0:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
