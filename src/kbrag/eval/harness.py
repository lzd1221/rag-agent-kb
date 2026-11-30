"""评测：自己实现指标，而不是全交给框架。

原因很直接：面试官一定会问"你的 Recall@5 具体怎么算的"。
自己实现一遍，才知道每个指标的边界条件和陷阱（比如"无答案问题"不能算进召回）。

指标定义
--------
检索层：
  Recall@k   —— top-k 中是否包含任一金标准片段（Hit@k 的宽松版；多跳题更合理）
  MRR@k      —— 第一个金标准片段出现的名次倒数
  P@k        —— top-k 中金标准片段占比
生成层：
  Citation Accuracy —— 答案引用的片段中，有多大比例确实是金标准片段
  Refusal Accuracy  —— 无答案题正确拒答 + 有答案题不误拒 的比例
  Keyword Coverage  —— 答案是否覆盖金标准关键词（无需 LLM 的廉价正确性代理）
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..schema import Answer, Hit


@dataclass
class EvalItem:
    qid: str
    question: str
    doc: str = ""                          # 金标准所在文件名（不含扩展名）
    expects_refusal: bool = False
    # 金标准片段可以用"原文中的一句/一段话"表示，评测时用包含判断匹配
    gold_snippets: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    category: str = ""


def load_eval_set(path: Path) -> list[EvalItem]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data["items"] if isinstance(data, dict) else data
    return [EvalItem(**it) for it in items]


def _norm(s: str) -> str:
    return " ".join(s.split()).lower()


def is_gold_chunk(item: EvalItem, hit: Hit) -> bool:
    """判定一个召回片段是不是金标准。

    双重条件：doc 必须对上（防止跨文档误判），且片段文本包含任一金标准句子。
    若 gold_snippets 为空，则退化为"命中该文档即算"。
    """
    if item.expects_refusal:
        return False  # 无答案题不存在金标准片段
    src = hit.chunk.metadata.get("source", "")
    # 没有携带 source 元数据（例如来自单测构造的 chunk）时不做文档过滤，避免假阴性
    if item.doc and src and item.doc != Path(src).stem:
        return False
    if not item.gold_snippets:
        return True
    text = _norm(hit.chunk.text).replace(" ", "")
    # 金标准句子可能被切分打断，因此同时做双向包含判断（长句包含短片段也算命中）
    return any(_norm(g).replace(" ", "") in text or text in _norm(g).replace(" ", "") for g in item.gold_snippets)


def recall_at_k(item: EvalItem, hits: list[Hit], k: int) -> float:
    return 1.0 if any(is_gold_chunk(item, h) for h in hits[:k]) else 0.0


def mrr_at_k(item: EvalItem, hits: list[Hit], k: int) -> float:
    for rank, h in enumerate(hits[:k], start=1):
        if is_gold_chunk(item, h):
            return 1.0 / rank
    return 0.0


def precision_at_k(item: EvalItem, hits: list[Hit], k: int) -> float:
    if not hits[:k]:
        return 0.0
    return sum(1 for h in hits[:k] if is_gold_chunk(item, h)) / min(k, len(hits))


def citation_accuracy(item: EvalItem, answer: Answer) -> float | None:
    """无引用返回 None（不计入分母）。"""
    if not answer.citations:
        return None
    gold_ids = {h.chunk.chunk_id for h in answer.hits if is_gold_chunk(item, h)}
    return sum(1 for c in answer.citations if c in gold_ids) / len(answer.citations)


def refusal_ok(item: EvalItem, answer: Answer) -> float:
    if item.expects_refusal:
        return 1.0 if answer.refused else 0.0
    return 0.0 if answer.refused else 1.0


def keyword_coverage(item: EvalItem, answer: Answer) -> float | None:
    if not item.keywords:
        return None
    text = _norm(answer.text)
    return sum(1 for kw in item.keywords if _norm(kw) in text) / len(item.keywords)


@dataclass
class EvalReport:
    config: dict[str, Any]
    n: int
    metrics: dict[str, float]
    per_item: list[dict[str, Any]] = field(default_factory=list)
    by_category: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(self.__dict__, ensure_ascii=False, indent=2)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def evaluate(
    items: list[EvalItem],
    retrieve_fn: Any,
    answer_fn: Any | None = None,
    config: dict[str, Any] | None = None,
    k: int = 5,
) -> EvalReport:
    """retrieve_fn(question) -> list[Hit]；answer_fn(question, hits) -> Answer|None。"""
    per_item: list[dict[str, Any]] = []
    buckets: dict[str, list[dict[str, float]]] = {}

    for item in items:
        hits = retrieve_fn(item.question)
        row: dict[str, Any] = {
            "qid": item.qid,
            "question": item.question,
            "category": item.category,
            "recall": recall_at_k(item, hits, k),
            "mrr": mrr_at_k(item, hits, k),
            "precision": precision_at_k(item, hits, k),
        }
        answer: Answer | None = None
        if answer_fn is not None:
            answer = answer_fn(item.question, hits)
            row["refusal_ok"] = refusal_ok(item, answer)
            ca = citation_accuracy(item, answer)
            if ca is not None:
                row["citation_acc"] = ca
            kc = keyword_coverage(item, answer)
            if kc is not None:
                row["keyword_cov"] = kc
            row["answer"] = answer.text[:300]
        # 无答案题不参与检索召回统计（金标准为空，召回无意义）
        if item.expects_refusal:
            row["recall"] = row["mrr"] = row["precision"] = None
        per_item.append(row)
        buckets.setdefault(item.category or "default", []).append(row)

    def agg(rows: list[dict[str, Any]], key: str) -> float:
        vals = [r[key] for r in rows if r.get(key) is not None]
        return _mean(vals) if vals else float("nan")

    metric_keys = ["recall", "mrr", "precision", "refusal_ok", "citation_acc", "keyword_cov"]
    metrics = {f"{m}@{k}": agg(per_item, m) for m in metric_keys}
    metrics = {kk: (round(v, 4) if not math.isnan(v) else -1.0) for kk, v in metrics.items()}
    metrics["n_items"] = len(items)

    by_cat = {cat: {m: round(agg(rows, m), 4) if not math.isnan(agg(rows, m)) else -1.0 for m in metric_keys}
              for cat, rows in buckets.items()}
    return EvalReport(config=config or {}, n=len(items), metrics=metrics, per_item=per_item, by_category=by_cat)


__all__ = [
    "EvalItem",
    "load_eval_set",
    "evaluate",
    "EvalReport",
    "is_gold_chunk",
    "recall_at_k",
    "mrr_at_k",
    "precision_at_k",
    "citation_accuracy",
    "refusal_ok",
    "keyword_coverage",
]
