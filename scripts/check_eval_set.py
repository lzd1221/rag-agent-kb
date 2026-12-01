"""评测集体检：在跑实验之前，先确认评测集本身没坏。

为什么需要这个：评测集写错的代价极高，而且**不会报错**。
例如 gold_snippets 有一个错别字，该题就永远命中不了，Recall 被悄悄拉低——
你会误以为是检索算法的问题，去调一堆无关参数。

检查项：
1. 必填字段与格式
2. doc 指向的文件是否真实存在
3. gold_snippets 能否在语料原文中逐字找到（抓错别字/改写）
4. keywords 是否在语料中出现过（抓拼写错误）
5. 分类分布是否均衡（无答案题太少会导致拒答阈值无法标定）
6. 难度启发式：问题措辞与原文的重合度（太高说明过于直白）
7. 重复题检测

用法：python scripts/check_eval_set.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kbrag.config import settings  # noqa: E402
from kbrag.ingest import load_corpus  # noqa: E402

EVAL_SET = settings.eval_dir / "eval_set.json"

# 问题与原文的重合度超过这个值，判定为"过于直白"
TOO_EASY_RATIO = 0.55
# 每类题少于这个数量，给出提醒
MIN_PER_CATEGORY = 3
# 无答案题建议下限（标定拒答阈值需要的负样本量）
MIN_REFUSAL = 8

REQUIRED = {"qid", "question"}
_PUNCT = re.compile(r"[\s，。！？、；：“”‘’（）《》·…—\-,.!?;:()\[\]\"']+")


def bigrams(s: str) -> set[str]:
    s = _PUNCT.sub("", s)
    return {s[i : i + 2] for i in range(len(s) - 1)}


def main() -> int:
    if not EVAL_SET.exists():
        print(f"评测集不存在：{EVAL_SET}", file=sys.stderr)
        return 1

    data = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    items = data["items"] if isinstance(data, dict) else data

    docs = load_corpus(settings.raw_dir)
    corpus_text = "\n".join(d.text for d in docs)
    doc_names = {Path(d.source).stem for d in docs}

    errors: list[str] = []
    warnings: list[str] = []
    cats: Counter[str] = Counter()
    qids: Counter[str] = Counter()
    questions: Counter[str] = Counter()
    too_easy: list[tuple[str, float]] = []
    n_refusal = 0

    for i, it in enumerate(items, start=1):
        tag = it.get("qid") or f"#{i}"
        missing = REQUIRED - set(it)
        if missing:
            errors.append(f"{tag}: 缺少字段 {sorted(missing)}")
            continue

        qids[it["qid"]] += 1
        questions[it["question"]] += 1
        cats[it.get("category") or "未分类"] += 1

        expects_refusal = bool(it.get("expects_refusal"))
        is_negation = "否定" in (it.get("category") or "") or "否定" in (it.get("tags") or [])
        if expects_refusal:
            n_refusal += 1
            if it.get("gold_snippets"):
                warnings.append(f"{tag}: 无答案题不应有 gold_snippets")
            if is_negation:
                warnings.append(
                    f"{tag}: 错误前提题（否定）被标成 expects_refusal。"
                    "正确行为通常是『纠正前提并给出来源』，不是拒答——"
                    "应改为有答案题并填 gold_snippets + keywords"
                )
            continue

        snippets = it.get("gold_snippets") or []
        if not snippets:
            warnings.append(f"{tag}: 有答案题没有 gold_snippets，只能按 doc 整篇算命中（容易虚高）")
            continue

        doc = it.get("doc") or ""
        if doc and doc not in doc_names:
            errors.append(f"{tag}: doc='{doc}' 在语料中不存在（实际有：{sorted(doc_names)}）")

        hit_any = False
        for sn in snippets:
            if sn in corpus_text:
                hit_any = True
                break
        if not hit_any:
            errors.append(
                f"{tag}: gold_snippets 在语料中找不到原文，该题永远不会被召回"
                f"（首句：{snippets[0][:40]}...）"
            )

        for kw in it.get("keywords") or []:
            # 关键词用于给生成层打分，只要在语料中出现过就有可达成性；
            # 不要求在 gold_snippet 里——答案可能引自同一节的其他句子。
            if kw not in corpus_text:
                warnings.append(f"{tag}: 关键词 '{kw}' 在整份语料中都找不到，模型无法产出")

        # 难度启发式：问题用词有多大比例直接复用了原文
        # 否定题除外：构造错误前提必须复述原文措辞，重合度高是正常的
        q_bi = bigrams(it["question"])
        if q_bi and not is_negation:
            gold_bi = bigrams("".join(snippets))
            ratio = len(q_bi & gold_bi) / len(q_bi)
            if ratio >= TOO_EASY_RATIO:
                too_easy.append((tag, ratio))

    for qid, c in qids.items():
        if c > 1:
            errors.append(f"qid 重复：{qid} 出现 {c} 次")
    for q, c in questions.items():
        if c > 1:
            warnings.append(f"问题重复 {c} 次：{q[:40]}")

    # ---------------- 输出 ----------------
    print(f"评测集：{len(items)} 题  ({EVAL_SET})")
    print(f"语料：{len(docs)} 篇  分类数：{len(cats)}\n")

    print("分类分布：")
    for cat, c in sorted(cats.items(), key=lambda x: -x[1]):
        mark = "" if c >= MIN_PER_CATEGORY else "  ← 偏少"
        print(f"  {cat:<8} {c:>3}{mark}")

    print(f"\n无答案题：{n_refusal} 题", end="")
    if n_refusal < MIN_REFUSAL:
        print(f"  ← 建议至少 {MIN_REFUSAL} 题，否则拒答阈值无法可靠标定")
    else:
        print("  ✓")

    if too_easy:
        print(f"\n过于直白（问题措辞与原文重合 ≥ {TOO_EASY_RATIO:.0%}，区分度低）：{len(too_easy)} 题")
        for tag, r in too_easy[:10]:
            print(f"  {tag}  重合度 {r:.2f}")

    if warnings:
        print(f"\n提醒（{len(warnings)}）：")
        for w in warnings:
            print(f"  ! {w}")

    if errors:
        print(f"\n错误（{len(errors)}）：")
        for e in errors:
            print(f"  ✗ {e}")
        print("\n先修掉错误再跑评测，否则结果不可信。")
        return 1

    print("\n✓ 未发现致命错误")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
