"""实验结果对比表。

每个实验必须落到一张表里：假设 → 改动 → 指标 → 结论。
这是把"我做了一堆优化"变成"我知道每个改动值多少"的唯一办法。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .harness import EvalReport

COLS = ["recall@5", "mrr@5", "precision@5", "refusal_ok@5", "citation_acc@5", "keyword_cov@5"]


def report_row(name: str, report: EvalReport) -> dict[str, Any]:
    row: dict[str, Any] = {"experiment": name, "n": report.n}
    for c in COLS:
        v = report.metrics.get(c)
        row[c] = "-" if v is None or v < 0 else f"{v:.3f}"
    return row


def to_markdown(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    cols = list(rows[0].keys())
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
        rows.append(
            {
                "experiment": p.stem,
                "n": data["n"],
                **{
                    c: ("-" if data["metrics"].get(c, -1) < 0 else f"{data['metrics'][c]:.3f}")
                    for c in COLS
                },
            }
        )
    return rows


__all__ = ["COLS", "report_row", "to_markdown", "save_run", "load_all"]
