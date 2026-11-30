"""语料解析：md / txt 直接读，pdf 可选（需要 pypdf）。

解析层是 RAG 最容易被低估的一环——PDF 表格、多级标题一旦丢失，
后面无论怎么调检索都救不回来。所以这一层单独成模块、单独写测试。
"""

from __future__ import annotations

import re
from pathlib import Path

from .schema import Document

SUPPORTED = {".md", ".markdown", ".txt", ".pdf"}


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader  # 可选依赖
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            f"解析 PDF 需要 pypdf：pip install pypdf（文件：{path}）"
        ) from exc

    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        # 页边界插入分隔符，避免跨页句子被粘在一起
        pages.append(f"\n\n<!-- page {i + 1} -->\n{text}")
    return "".join(pages)


def extract_title(text: str, fallback: str) -> str:
    """优先取首个 H1，其次首个非空行。"""
    for line in text.split("\n"):
        s = line.strip()
        if s.startswith("# "):
            return s[2:].strip()
    for line in text.split("\n"):
        if line.strip():
            return line.strip()[:80]
    return fallback


def clean(text: str) -> str:
    """清洗：去掉重复空行、行尾空格；保留表格与列表结构。"""
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_document(path: Path) -> Document:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"不支持的文件类型：{path.suffix}（支持 {sorted(SUPPORTED)}）")

    text = _read_pdf(path) if suffix == ".pdf" else _read_text(path)
    text = clean(text)
    title = extract_title(text, path.stem)
    return Document.from_text(text=text, source=str(path), title=title)


def load_corpus(raw_dir: Path) -> list[Document]:
    if not raw_dir.exists():
        raise FileNotFoundError(f"语料目录不存在：{raw_dir}")
    docs = []
    for path in sorted(raw_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            docs.append(load_document(path))
    if not docs:
        raise FileNotFoundError(f"{raw_dir} 下没有找到可解析的文件（md/txt/pdf）")
    return docs
