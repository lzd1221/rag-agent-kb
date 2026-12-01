"""LLM 抽象层。

- StubLLM: 不联网、确定性输出，用来跑通链路和 CI（真实项目里"可离线评测"非常重要）
- OpenAICompatLLM: 兼容 OpenAI 协议的所有服务（DeepSeek / Qwen / vLLM / Ollama openai 端点）

统一成 `chat(messages) -> LLMResponse`，业务层完全不需要知道后面是谁。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from ..config import Settings, settings as default_settings
from ..textutil import index_tokens


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""


class LLM(Protocol := object):  # type: ignore[misc]
    """仅用于类型注解，运行时不做检查。"""

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse: ...


class StubLLM:
    """从上下文中抽取性回答：取与问题重合度最高的句子并附引用编号。

    它不是"假装智能"，而是**一个可控的基线**：任何真实 LLM 的效果提升，
    都可以对着这个基线做对比，从而知道"模型的贡献有多大"。
    """

    name = "stub"

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        user = next((m["content"] for m in messages if m["role"] == "user"), "")
        question = self._extract_question(user)
        context = self._extract_context(user)
        if not context.strip():
            return LLMResponse(text="根据已有资料无法回答该问题。", model=self.name)

        # 用与 BM25 相同的分词（含中文二元组）给句子打分，而不是粗糙的字符集合重合。
        # 字符级重合会把"是/的/么"这类虚词算作命中，导致挑错句子。
        q_tokens = set(index_tokens(question))
        best_sent, best_idx, best_score = "", 0, -1.0
        # 按名次加权：同样得分下优先采用排序更靠前的片段。
        # 不加权会出现"top1 明明命中了，却从 top3 里挑句子"的错误——抽取式基线必须尊重排序。
        for i, block in enumerate(re.split(r"\n(?=\[\d+\])", context), start=1):
            rank_weight = 1.0 / (1.0 + 0.5 * (i - 1))
            # 去掉 "[n] " 前缀，再丢掉紧随其后的标题行。
            # 标题行（如「3.2 加权融合」）和问题措辞高度重合，若参与打分
            # 经常直接把标题当成答案输出——真实踩过，见回归测试。
            body = re.sub(r"^\[\d+\]\s*", "", block)
            lines = body.split("\n", 1)
            body = lines[1] if len(lines) > 1 else body
            for sent in re.split(r"(?<=[。！？\n])", body):
                sent = sent.strip()
                if not sent:
                    continue
                s_tokens = set(index_tokens(sent))
                hit = q_tokens & s_tokens
                if not hit:
                    continue
                # 二元组信息量更高，给它更大权重
                weight = sum(2.0 if len(t) > 1 else 1.0 for t in hit)
                score = weight * rank_weight
                if score > best_score:
                    best_sent, best_idx, best_score = sent, i, score

        if best_score <= 0:
            return LLMResponse(text="根据已有资料无法回答该问题。", model=self.name)
        return LLMResponse(text=f"{best_sent.rstrip('。')}。[{best_idx}]", model=self.name)

    @staticmethod
    def _extract_question(user: str) -> str:
        """只取"问题："这一行。

        踩过的坑：早期用 `r"问题[:：]\\s*(.+)$"` + re.S，`$` 会一路匹配到文本末尾，
        把后面的"请依据参考资料作答，并标注引用编号。"也吞进来。
        结果问题 token 里混进了"编号""引用"等词，打分时把含"编号/型号"的错误句子顶了上来。
        """
        for line in user.split("\n"):
            s = line.strip()
            for prefix in ("问题：", "问题:"):
                if s.startswith(prefix):
                    return s[len(prefix) :].strip()
        return user.strip()

    @staticmethod
    def _extract_context(user: str) -> str:
        # 先切掉"问题："之后的部分，再从第一个 [n] 标记开始取。
        # 注意必须从 [1] 开始：若把"参考资料："这行也算进去，
        # 按 \n(?=\[\d+\]) 分块时它会自成一个块，导致引用编号整体偏移一位。
        head = user
        for marker in ("\n\n问题：", "\n\n问题:"):
            if marker in head:
                head = head[: head.index(marker)]
                break
        else:
            return ""
        m = re.search(r"\[\d+\]", head)
        return head[m.start() :].strip() if m else ""


class OpenAICompatLLM:
    """OpenAI 兼容协议的客户端，带重试。"""

    name = "openai"

    def __init__(self, cfg: Settings = default_settings) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("使用真实 LLM 需要：pip install openai") from exc
        self.cfg = cfg
        self._client = OpenAI(
            api_key=cfg.api_key or "EMPTY",
            base_url=cfg.llm_base_url or None,
            max_retries=2,
        )

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        resp = self._client.chat.completions.create(
            model=self.cfg.llm_model,
            messages=messages,  # type: ignore[arg-type]
            temperature=self.cfg.llm_temperature,
            max_tokens=self.cfg.llm_max_tokens,
        )
        usage = resp.usage
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            model=self.cfg.llm_model,
        )

    def chat_json(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """结构化输出（Agent 工具调用 / 评测打分用）。"""
        resp = self.chat(messages)  # type: ignore[arg-type]
        m = re.search(r"\{.*\}", resp.text, re.S)
        if not m:
            raise ValueError(f"模型未返回 JSON：{resp.text[:200]}")
        return json.loads(m.group(0))


def build_llm(cfg: Settings = default_settings) -> Any:
    if cfg.llm == "stub":
        return StubLLM()
    if cfg.llm == "openai":
        return OpenAICompatLLM(cfg)
    raise ValueError(f"未知 LLM 后端：{cfg.llm}（可选 stub | openai）")
