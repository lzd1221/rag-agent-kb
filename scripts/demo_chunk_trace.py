"""对比 chunk_prefix 中 sections.append 与标题栈更新的顺序差异。

同一份文档、同一份代码结构，只调换两行的先后，看切片归属如何变化。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kbrag.chunking.strategies import _heading_level  # noqa: E402
from kbrag.schema import Document  # noqa: E402

MD = """# 检索手册

## 1. 切分
切分粒度决定召回上限。

### 1.1 粒度
推荐 200 到 500 字。

## 2. 检索
BM25 负责字面匹配。

### 2.1 稀疏检索
k1 控制词频饱和。
"""

doc = Document.from_text(MD, source="demo.md", title="检索手册")
lines = doc.text.split("\n")


def scan(buggy: bool) -> list[tuple[list[str], int, int]]:
    sections: list[tuple[list[str], int, int]] = []
    stack: list[tuple[int, str]] = []
    current_start = 0
    current_path = [doc.title]

    for i, line in enumerate(lines):
        h = _heading_level(line)
        if h is None:
            continue
        level, title = h
        if not stack and title.strip() == doc.title.strip():
            current_start = i + 1
            continue

        if buggy:
            # 错误顺序：先更新路径，再用新路径收尾上一段
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            current_path = [doc.title] + [t for _, t in stack]
            sections.append((current_path, current_start, i))
            current_start = i + 1
        else:
            # 正确顺序：先用旧路径收尾上一段，再更新路径
            sections.append((current_path, current_start, i))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            current_path = [doc.title] + [t for _, t in stack]
            current_start = i + 1

    sections.append((current_path, current_start, len(lines)))
    return sections


def describe(sections, label):
    print(f"\n### {label}")
    out = []
    for path, s, e in sections:
        body = "\n".join(lines[s:e]).strip()
        if not body:
            continue
        out.append((path, body))
        print(f"  行 {s:>2}~{e - 1:<2} | {' > '.join(path)}")
        print(f"           | {body}")
    return out


correct = describe(scan(buggy=False), "正确顺序（当前代码）")
buggy = describe(scan(buggy=True), "错误顺序（修复前）")

print("\n" + "=" * 74)
print("逐块对比：正文相同，标签不同")
print("=" * 74)
print(f"{'正文':<24} | {'正确标签':<28} | 错误标签")
print("-" * 74)
for (cp, body), (bp, _) in zip(correct, buggy):
    c_tag = " > ".join(cp[1:]) or "(文档根)"
    b_tag = " > ".join(bp[1:]) or "(文档根)"
    flag = "" if c_tag == b_tag else "  ← 错了"
    print(f"{body[:22]:<24} | {c_tag:<28} | {b_tag}{flag}")
