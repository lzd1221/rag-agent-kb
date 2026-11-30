"""最小 API 服务（FastAPI）。

接口：
  GET  /health          健康检查
  POST /ask             问答（含引用、延迟、token 统计）
  POST /agent           走 ReAct Agent（工具调用轨迹可返回）
  GET  /metrics         累计调用量 / 延迟 / 成本

设计要点：延迟与 token 在服务端统计而不是丢给客户端算，是为了能直接进监控。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    from fastapi import FastAPI
    from pydantic import BaseModel
except ImportError as exc:  # pragma: no cover
    raise SystemExit("需要安装：pip install fastapi uvicorn") from exc

from kbrag.agent import ReActAgent, build_default_tools  # noqa: E402
from kbrag.config import settings  # noqa: E402
from kbrag.generation.llm import build_llm  # noqa: E402
from kbrag.pipeline import Pipeline  # noqa: E402

app = FastAPI(title="kb-rag-agent", version="0.1.0")

_pipe: Pipeline | None = None
_agent: ReActAgent | None = None
_stats = {"requests": 0, "total_latency_ms": 0.0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0}


def get_pipe() -> Pipeline:
    global _pipe
    if _pipe is None:
        _pipe = Pipeline.from_index(settings)
    return _pipe


def get_agent() -> ReActAgent:
    global _agent
    if _agent is None:
        pipe = get_pipe()
        _agent = ReActAgent(llm=build_llm(settings), tools=build_default_tools(pipe.retriever), cfg=settings)
    return _agent


class AskRequest(BaseModel):
    question: str
    top_k: int | None = None


class AgentRequest(BaseModel):
    question: str
    with_trace: bool = False


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "llm": settings.llm, "embedder": settings.embedder}


@app.post("/ask")
def ask(req: AskRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    _stats["requests"] += 1
    try:
        ans = get_pipe().ask(req.question, top_k=req.top_k)
    except Exception:
        _stats["errors"] += 1
        raise
    _stats["total_latency_ms"] += (time.perf_counter() - t0) * 1000
    _stats["prompt_tokens"] += ans.prompt_tokens
    _stats["completion_tokens"] += ans.completion_tokens
    return {
        "answer": ans.text,
        "citations": ans.citations,
        "refused": ans.refused,
        "sources": [
            {"rank": i, "heading": h.chunk.heading, "score": round(h.score, 4), "source": h.source}
            for i, h in enumerate(ans.hits, 1)
        ],
        "latency_ms": round(ans.latency_ms, 2),
        "tokens": {"prompt": ans.prompt_tokens, "completion": ans.completion_tokens},
    }


@app.post("/agent")
def agent(req: AgentRequest) -> dict[str, Any]:
    result = get_agent().run(req.question)
    out: dict[str, Any] = {"answer": result.answer, "latency_ms": round(result.latency_ms, 2)}
    if req.with_trace:
        out["trace"] = result.trace()
    return out


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    n = max(_stats["requests"], 1)
    return {
        **_stats,
        "avg_latency_ms": round(_stats["total_latency_ms"] / n, 2),
        "error_rate": round(_stats["errors"] / n, 4),
    }


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
