"""实验结果对比表。

每个实验必须落到一张表里：假设 → 改动 → 指标 → 结论。
这是把"我做了一堆优化"变成"我知道每个改动值多少"的唯一办法。

注意：列名不能硬编码成 @5。早期版本把 COLS 写死成 recall@5 等，
用 --k 3 跑时报告里的键是 recall@3，查不到就静默显示 "-"——
指标工具坏了却没有任何报错，这是最危险的失败方式。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .harness import EvalReport


def _fmt(v: Any) -> str:
    # 负数表示该指标不适用（例如无答案题不参与召回），显示为 "-"
    if v is None or (isinstance(v, (int, float)) and v < 0):
        return "-"
    return f"{v:.3f}"


def metric_keys(metrics: dict[str, Any]) -> list[str]:
    """从 metrics 里取出指标列，保持定义顺序，跳过计数项。"""
    return [k for k in metrics if k != "n_items"]


def report_row(name: str, report: EvalReport) -> dict[str, Any]:
    row: dict[str, Any] = {"experiment": name, "n": report.n}
    for key in metric_keys(report.metrics):
        row[key] = _fmt(report.metrics[key])
    return row


def to_markdown(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    # 取所有行的列并集，兼容不同 k 的结果混排
    cols: list[str] = []
    for r in rows:
        for c in r:
            if c not in cols:
                cols.append(c)
    head = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    body = "\n".join("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows)
    return "\n".join([head, sep, body])


def save_run(out_dir: Path, name: str, report: EvalReport) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    path.write_text(report.to_json(), encoding="utf-8")
    return path


def load_all(out_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for p in sorted(out_dir.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        row: dict[str, Any] = {"experiment": p.stem, "n": data["n"]}
        for key in metric_keys(data.get("metrics", {})):
            row[key] = _fmt(data["metrics"][key])
        rows.append(row)
    return rows


__all__ = ["metric_keys", "report_row", "to_markdown", "save_run", "load_all"]
