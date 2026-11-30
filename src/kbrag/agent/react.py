"""Agent 层：工具注册 + 手写的 ReAct 风格循环。

设计取舍（面试常问）：
- 先手写控制流，再决定是否上 LangGraph。手写能保证你理解"框架到底解决了什么"。
- 框架真正解决的是：状态持久化、断点续跑、并行分支、轨迹可观测。
  本项目把这四点里最关键的两点（轨迹记录、最大步数保护）先实现出来。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ..config import Settings, settings as default_settings
from ..retrieval.retriever import HybridRetriever


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., Any]
    schema: dict[str, Any] = field(default_factory=dict)

    def run(self, **kwargs: Any) -> Any:
        return self.func(**kwargs)


@dataclass
class Step:
    thought: str
    action: str
    action_input: dict[str, Any]
    observation: str


@dataclass
class AgentResult:
    answer: str
    steps: list[Step] = field(default_factory=list)
    latency_ms: float = 0.0

    def trace(self) -> str:
        lines = []
        for i, s in enumerate(self.steps, 1):
            lines.append(f"Step {i}: thought={s.thought}")
            lines.append(f"         action={s.action} {json.dumps(s.action_input, ensure_ascii=False)}")
            lines.append(f"         observation={s.observation[:120]}")
        return "\n".join(lines)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"未知工具：{name}，可用：{list(self._tools)}")
        return self._tools[name]

    def describe(self) -> str:
        return "\n".join(f"- {t.name}: {t.description}" for t in self._tools.values())

    @property
    def names(self) -> list[str]:
        return list(self._tools)


def build_default_tools(retriever: HybridRetriever) -> ToolRegistry:
    reg = ToolRegistry()

    def search_knowledge(query: str, top_k: int = 5) -> str:
        hits = retriever.retrieve(query, top_k=top_k)
        if not hits:
            return "（无检索结果）"
        return "\n\n".join(
            f"[{i}] {h.chunk.context_text()}" for i, h in enumerate(hits, start=1)
        )

    def calculator(expression: str) -> str:
        """仅支持四则运算，避免 eval 带来的安全问题。"""
        import ast
        import operator

        ops = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.Pow: operator.pow,
            ast.USub: operator.neg,
        }

        def _eval(node: ast.AST) -> float:
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return float(node.value)
            if isinstance(node, ast.BinOp) and type(node.op) in ops:
                return ops[type(node.op)](_eval(node.left), _eval(node.right))
            if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
                return ops[type(node.op)](_eval(node.operand))
            raise ValueError(f"不支持的表达式节点：{ast.dump(node)}")

        return str(_eval(ast.parse(expression, mode="eval").body))

    reg.register(Tool("search_knowledge", "检索企业知识库，输入自然语言问题，返回相关原文片段", search_knowledge,
                      {"query": "str", "top_k": "int=5"}))
    reg.register(Tool("calculator", "计算四则运算表达式，如 (1200*3-500)/4", calculator, {"expression": "str"}))
    return reg


class ReActAgent:
    """最小可用的 Agent 循环。

    LLM 输出格式宽松解析（优先 JSON，失败再退回正则），
    这样 stub 与真实模型都能跑，同时避免"一换模型就崩"。
    """

    def __init__(
        self,
        llm: Any,
        tools: ToolRegistry,
        cfg: Settings = default_settings,
        max_steps: int = 4,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.cfg = cfg
        self.max_steps = max_steps

    def _plan(self, question: str, scratch: list[Step]) -> tuple[str, str, dict[str, Any]]:
        """决定下一步。真实 LLM 走 JSON 决策；stub 走规则。"""
        if getattr(self.llm, "name", "") == "stub":
            return self._stub_plan(question, scratch)

        history = "\n".join(
            f"Thought: {s.thought}\nAction: {s.action}\nInput: {json.dumps(s.action_input, ensure_ascii=False)}\n"
            f"Observation: {s.observation[:600]}"
            for s in scratch
        )
        prompt = (
            f"你可以使用的工具：\n{self.tools.describe()}\n\n"
            f"已回答过的步骤：\n{history or '（无）'}\n\n"
            f"用户问题：{question}\n\n"
            "输出 JSON：{\"thought\": \"...\", \"action\": \"工具名或 FINISH\", \"action_input\": {...}}。"
            "当信息足够时 action 用 FINISH，action_input 为 {\"answer\": \"...\"}。"
        )
        resp = self.llm.chat([{"role": "user", "content": prompt}])
        import re

        m = re.search(r"\{.*\}", resp.text, re.S)
        if not m:
            return "", "FINISH", {"answer": resp.text}
        data = json.loads(m.group(0))
        return data.get("thought", ""), data.get("action", "FINISH"), data.get("action_input", {}) or {}

    def _stub_plan(self, question: str, scratch: list[Step]) -> tuple[str, str, dict[str, Any]]:
        """规则版决策：先检索，拿到结果后结束。"""
        if not scratch:
            return "需要先在知识库中检索相关原文", "search_knowledge", {"query": question, "top_k": 5}
        return "已获得足够资料，可以作答", "FINISH", {"answer": scratch[-1].observation}

    def run(self, question: str) -> AgentResult:
        t0 = time.perf_counter()
        steps: list[Step] = []
        for _ in range(self.max_steps):
            thought, action, action_input = self._plan(question, steps)
            if action == "FINISH":
                return AgentResult(
                    answer=str(action_input.get("answer", "")),
                    steps=steps,
                    latency_ms=(time.perf_counter() - t0) * 1000,
                )
            try:
                obs = str(self.tools.get(action).run(**action_input))
            except Exception as exc:  # 工具失败要降级而不是整个崩掉
                obs = f"工具执行失败：{exc}"
            steps.append(Step(thought, action, action_input, obs))

        # 达到最大步数：用最后一次观测兜底
        last = steps[-1].observation if steps else ""
        return AgentResult(
            answer=f"（达到最大步数，以下为已获得信息）\n{last[:800]}",
            steps=steps,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )


__all__ = ["Tool", "Step", "AgentResult", "ToolRegistry", "ReActAgent", "build_default_tools"]
