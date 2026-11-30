"""文本处理小工具：中英文混合分词、分句、token 估算。"""

from __future__ import annotations

import re

# 中文/日文按字切，英文/数字按词切 —— 不依赖 jieba，保证零额外依赖也能跑通
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")
# 只保留"有意义"的英文停用词过滤（中文单字不去停用词，因为字本身承载语义）
STOPWORDS = {
    "the", "a", "an", "of", "to", "and", "or", "in", "on", "for", "is", "are",
    "was", "were", "be", "with", "as", "by", "at", "it", "this", "that", "from",
}

_SENT_SPLIT = re.compile(r"(?<=[。！？；!?;\n])|(?<=\.)\s+")


def tokenize(text: str) -> list[str]:
    """轻量分词：英文词 + 中文单字，用于 BM25 与哈希 embedding。

    生产环境应换成 jieba / 模型自带 tokenizer，这里为了"离线零依赖跑通"做了简化。
    """
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    out = []
    for t in tokens:
        if t in STOPWORDS:
            continue
        # 中文单字信息量低，但组合出二元组能显著提升召回，见 bigrams()
        out.append(t)
    return out


def bigrams(tokens: list[str]) -> list[str]:
    """把连续中文单字拼成二元组，弥补单字粒度太细的问题。"""
    out: list[str] = []
    for a, b in zip(tokens, tokens[1:]):
        if len(a) == 1 and len(b) == 1:
            out.append(a + b)
    return out


def index_tokens(text: str) -> list[str]:
    """索引侧分词：单字 + 中文二元组。"""
    toks = tokenize(text)
    return toks + bigrams(toks)


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_SPLIT.split(text)]
    return [p for p in parts if p]


def estimate_tokens(text: str) -> int:
    """粗略 token 估算：中文约 1 字 ≈ 1 token，英文约 4 字符 ≈ 1 token。

    真实成本统计请用 tokenizer；这里用于上下文预算裁剪的快速估算。
    """
    cn = len(re.findall(r"[\u4e00-\u9fff]", text))
    other = len(text) - cn
    return cn + other // 4 + 1
