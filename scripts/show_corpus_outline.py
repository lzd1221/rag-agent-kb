"""列出语料文件与标题大纲，方便按章节出题。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kbrag.config import settings  # noqa: E402
from kbrag.ingest import load_corpus  # noqa: E402

print("=" * 70)
print("语料目录")
print("=" * 70)
print(f"  {settings.raw_dir}")
for p in sorted(settings.raw_dir.rglob("*")):
    if p.is_file():
        print(f"    {p.name}   ({p.stat().st_size:,} 字节)")

print("\n" + "=" * 70)
print("标题大纲（行号 | 标题）")
print("=" * 70)
docs = load_corpus(settings.raw_dir)
for doc in docs:
    print(f"\n【{doc.title}】  共 {len(doc.text)} 字符\n")
    for i, line in enumerate(doc.text.split("\n")):
        s = line.strip()
        if s.startswith("#"):
            depth = len(s) - len(s.lstrip("#"))
            print(f"  {i:>4} | {'  ' * (depth - 1)}{s}")

print("\n" + "=" * 70)
print("评测集里现有题目的样子（拿一条做模板）")
print("=" * 70)
data = json.loads((settings.eval_dir / "eval_set.json").read_text(encoding="utf-8"))
items = data["items"]
print(f"  文件：{settings.eval_dir / 'eval_set.json'}   现有 {len(items)} 题\n")
print(json.dumps(items[0], ensure_ascii=False, indent=2))
print("\n  无答案题（没有 gold_snippets，用 expects_refusal 标记）：\n")
refusal = [x for x in items if x.get("expects_refusal")]
if refusal:
    print(json.dumps(refusal[0], ensure_ascii=False, indent=2))
