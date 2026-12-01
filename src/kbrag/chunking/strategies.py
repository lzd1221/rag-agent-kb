"""切分策略。

三个实现放在一起就是为了方便做对比实验（评测脚本会逐个跑）：
- fixed:     定长滑动窗口，最常用也最粗糙
- recursive: 递归分隔符（段落 → 句子 → 字符），比 fixed 更贴合语义边界
- prefix:    按 Markdown/编号标题切，并保留 "一级 > 二级" 的标题路径

结论先行（可作为你的实验记录起点）：
本项目的语料是带编号前缀的结构化文档，prefix 策略在 Recall@5 上通常明显优于 fixed，
因为标题路径本身就是极强的先验信号，且能避免"答案被切在两段之间"。
"""

from __future__ import annotations

import re
from typing import Callable

from ..schema import Chunk, Document
from ..textutil import estimate_tokens

# 标题识别：Markdown ##、或 "1.2.3 标题"、"二、标题"、"（三）标题"
_HEADING_RE = re.compile(
    r"^(#{1,6})\s+(?P<md>.+)$"
    r"|^(?P<num>\d+(?:\.\d+)*)[.、\s]\s*(?P<numtitle>.+)$"
    r"|^(?P<cn>[一二三四五六七八九十]+)[、.]\s*(?P<cntitle>.+)$"
)


def _heading_level(line: str) -> tuple[int, str] | None:
    m = _HEADING_RE.match(line.strip())
    if not m:
        return None
    if m.group("md"):
        return len(m.group(1)), m.group("md").strip()
    if m.group("numtitle"):
        level = m.group("num").count(".") + 1
        return level, line.strip()
    if m.group("cntitle"):
        return 1, line.strip()
    return None


# ---------------------------------------------------------------- fixed
def chunk_fixed(doc: Document, size: int = 320, overlap: int = 60) -> list[Chunk]:
    """按"估算 token"定长滑窗。中文语境下 1 字 ≈ 1 token。"""
    step = max(1, size - overlap)
    chunks: list[Chunk] = []
    i = 0
    while i < len(doc.text):
        piece = doc.text[i : i + size]
        if piece.strip():
            chunks.append(
                Chunk.build(
                    doc.doc_id,
                    piece.strip(),
                    heading_path=[doc.title],
                    char_start=i,
                    char_end=i + len(piece),
                )
            )
        if i + size >= len(doc.text):
            break
        i += step
    return chunks


# ------------------------------------------------------------ recursive
_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]


def _split_recursive(text: str, size: int, seps: list[str]) -> list[str]:
    if len(text) <= size:
        return [text] if text.strip() else []
    if not seps:
        return [text[i : i + size] for i in range(0, len(text), size)]

    sep, rest = seps[0], seps[1:]
    parts = text.split(sep) if sep else list(text)
    out: list[str] = []
    buf = ""
    for p in parts:
        # 纯空白/纯标点的碎片（例如按 "。" 切完后剩下的 "\n"）不能再补分隔符，
        # 否则会产出 "\n。" 这种噪声污染切片正文——真实踩过，见回归测试。
        if sep:
            piece = (p + sep) if p.strip() else ""
        else:
            piece = p
        if not piece:
            continue
        if len(buf) + len(piece) <= size:
            buf += piece
        else:
            if buf.strip():
                out.append(buf)
            if len(piece) > size:
                out.extend(_split_recursive(piece, size, rest))
                buf = ""
            else:
                buf = piece
    if buf.strip():
        out.append(buf)
    return out


def chunk_recursive(doc: Document, size: int = 320, overlap: int = 60) -> list[Chunk]:
    pieces = _split_recursive(doc.text, size, _SEPARATORS)
    chunks: list[Chunk] = []
    cursor = 0
    for idx, p in enumerate(pieces):
        text = p.strip()
        if not text:
            continue
        # 用原文偏移定位，保证 char_start 可用于评测
        pos = doc.text.find(text, cursor)
        start = pos if pos >= 0 else cursor
        cursor = start + len(text)
        # 重叠：把上一段尾部拼进来，缓解边界信息丢失
        body = text
        if overlap > 0 and idx > 0:
            prev_tail = chunks[-1].text[-overlap:]
            body = f"{prev_tail}…\n{text}"
        chunks.append(
            Chunk.build(
                doc.doc_id,
                body,
                heading_path=[doc.title],
                char_start=start,
                char_end=start + len(text),
            )
        )
    return chunks


# --------------------------------------------------------------- prefix
def chunk_prefix(doc: Document, size: int = 320, overlap: int = 60) -> list[Chunk]:
    """按标题切分，并维护标题栈得到 heading_path。

    若某节过长，再在该节内部递归切分，但标题路径保持不变——
    这样每个 chunk 都自带"它属于哪一节"的信息。
    """
    lines = doc.text.split("\n")
    # 先按行扫描，收集 (heading_path, 起始行, 结束行)
    sections: list[tuple[list[str], int, int]] = []
    stack: list[tuple[int, str]] = []
    current_start = 0
    current_path = [doc.title]

    for i, line in enumerate(lines):
        h = _heading_level(line)
        if h is None:
            continue
        level, title = h
        # 文档第一个标题通常是文档标题本身（与 doc.title 重复），跳过它以免路径出现两层同名；
        # 同时把起点推到该行之后，否则 H1 那一行会单独变成一个只含标题的垃圾块
        if not stack and title.strip() == doc.title.strip():
            current_start = i + 1
            continue
        # 关键顺序：先用"当前（旧的）标题路径"收尾上一段，再更新路径。
        # 反过来写会把上一段的内容错标成下一个标题——典型的 off-by-one 归属错误。
        sections.append((current_path, current_start, i))
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        current_path = [doc.title] + [t for _, t in stack]
        current_start = i + 1
    sections.append((current_path, current_start, len(lines)))

    chunks: list[Chunk] = []
    offset = 0
    line_offsets: list[int] = []
    for line in lines:
        line_offsets.append(offset)
        offset += len(line) + 1

    for path, start_line, end_line in sections:
        body = "\n".join(lines[start_line:end_line]).strip()
        if not body:
            continue
        base = line_offsets[start_line]
        if len(body) <= size:
            chunks.append(
                Chunk.build(
                    doc.doc_id,
                    body,
                    heading_path=path,
                    char_start=base,
                    char_end=base + len(body),
                )
            )
        else:
            # 超长小节在内部递归切分，但复用同一条标题路径，并保留 overlap 缓解边界丢失
            pieces = _split_recursive(body, size, _SEPARATORS)
            prev_tail = ""
            for piece in pieces:
                piece = piece.strip()
                if not piece:
                    continue
                pos = doc.text.find(piece, base)
                s = pos if pos >= 0 else base
                text = f"{prev_tail}…\n{piece}" if prev_tail else piece
                chunks.append(
                    Chunk.build(
                        doc.doc_id,
                        text,
                        heading_path=path,
                        char_start=s,
                        char_end=s + len(piece),
                    )
                )
                prev_tail = piece[-overlap:] if overlap > 0 else ""
    return chunks


CHUNKERS: dict[str, Callable[..., list[Chunk]]] = {
    "fixed": chunk_fixed,
    "recursive": chunk_recursive,
    "prefix": chunk_prefix,
}


def chunk_doc(doc: Document, strategy: str = "prefix", size: int = 320, overlap: int = 60) -> list[Chunk]:
    if strategy not in CHUNKERS:
        raise ValueError(f"未知切分策略：{strategy}，可选 {list(CHUNKERS)}")
    return CHUNKERS[strategy](doc, size=size, overlap=overlap)


def chunk_corpus(docs: list[Document], strategy: str = "prefix", size: int = 320, overlap: int = 60) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunk_doc(doc, strategy, size, overlap))
    return chunks


__all__ = ["chunk_doc", "chunk_corpus", "CHUNKERS", "estimate_tokens"]
