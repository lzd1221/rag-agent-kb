"""单元测试：覆盖切分、BM25、融合、评测指标、Agent 循环。

运行：python -m pytest -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kbrag.agent import ReActAgent, Tool, ToolRegistry, build_default_tools  # noqa: E402
from kbrag.chunking import chunk_doc  # noqa: E402
from kbrag.eval import (  # noqa: E402
    EvalItem,
    citation_accuracy,
    is_gold_chunk,
    recall_at_k,
    refusal_ok,
)
from kbrag.generation.answerer import Answerer  # noqa: E402
from kbrag.generation.llm import StubLLM  # noqa: E402
from kbrag.retrieval.bm25 import BM25  # noqa: E402
from kbrag.retrieval.embedders import HashEmbedder  # noqa: E402
from kbrag.retrieval.fusion import rrf_fuse, weighted_fuse  # noqa: E402
from kbrag.retrieval.retriever import HybridRetriever  # noqa: E402
from kbrag.retrieval.vector_index import VectorIndex  # noqa: E402
from kbrag.schema import Document, Hit  # noqa: E402
from kbrag.textutil import estimate_tokens, index_tokens, tokenize  # noqa: E402

SAMPLE_MD = """# 检索系统设计

## 1. 切分
切分粒度过大会导致上下文噪声，过小会丢失语义。建议 200-500 字。

## 2. 检索
### 2.1 稀疏检索
BM25 的 k1 参数控制词频饱和速度，取值范围通常在 1.2 到 2.0 之间。

### 2.2 稠密检索
dense 检索解决语义相似但字面不重合的问题。
"""


@pytest.fixture()
def doc() -> Document:
    return Document.from_text(SAMPLE_MD, source="检索系统设计.md", title="检索系统设计")


# ------------------------------------------------------------------ 切分
def test_prefix_chunker_keeps_heading_path(doc: Document) -> None:
    chunks = chunk_doc(doc, "prefix", size=200, overlap=0)
    assert len(chunks) >= 3
    paths = [c.heading_path for c in chunks]
    # 每个 chunk 必须带完整标题路径，且第三级是明确的编号标题
    assert any(len(p) >= 3 and p[1].startswith("2.") for p in paths), paths
    # 不得出现重复标题（标题层级回退时要正确弹栈）
    for p in paths:
        assert len(p) == len(set(p)), p
    assert all(p[0] == "检索系统设计" for p in paths)


def test_prefix_chunker_char_offsets_point_into_source(doc: Document) -> None:
    for c in chunk_doc(doc, "prefix", size=200, overlap=0):
        seg = doc.text[c.char_start : c.char_end]
        assert c.text.strip()[:10] in seg or c.text[:10] in seg


def test_prefix_chunker_heading_attribution_is_correct(doc: Document) -> None:
    """回归测试：曾出现"每段被贴上下一节标题"的 off-by-one 归属错误。

    BM25/k1 的内容在「2.1 稀疏检索」下，若标题归属错位，就会被标成「2.2 稠密检索」，
    进而导致检索到正确文本却显示错误出处、答案取到错误片段。
    """
    chunks = chunk_doc(doc, "prefix", size=200, overlap=0)
    k1_chunks = [c for c in chunks if "k1 参数控制词频饱和速度" in c.text]
    assert k1_chunks, "应存在包含 k1 描述的切片"
    for c in k1_chunks:
        assert "2.1 稀疏检索" in " ".join(c.heading_path), f"标题归属错误：{c.heading_path}"

    dense_chunks = [c for c in chunks if "语义相似但字面不重合" in c.text]
    assert dense_chunks
    for c in dense_chunks:
        assert "2.2 稠密检索" in " ".join(c.heading_path), f"标题归属错误：{c.heading_path}"


def test_prefix_chunker_has_no_heading_only_junk_chunk(doc: Document) -> None:
    """H1 那一行不应单独变成一个只含文档标题的垃圾切片。"""
    chunks = chunk_doc(doc, "prefix", size=200, overlap=0)
    for c in chunks:
        assert c.text.strip() != doc.title.strip()
        assert len(c.text.strip()) > 3


def test_recursive_split_has_no_punctuation_noise(doc: Document) -> None:
    """回归测试：按句号切分时，纯换行碎片不得被补上分隔符。

    踩过的坑：正文按 "。" 切开后剩下一个 "\\n" 碎片，被当成一个 piece
    补上 "。" 变成 "\\n。"，最终切片正文里出现 "...归一。\\n。" 这种噪声。
    """
    for p in chunk_doc(doc, "recursive", size=60, overlap=0):
        assert "\n。" not in p.text, f"切片含噪声：{p.text[-30:]!r}"
        assert not p.text.rstrip().endswith("。\n。"), f"切片含噪声：{p.text[-30:]!r}"


def test_fixed_chunker_covers_text(doc: Document) -> None:
    chunks = chunk_doc(doc, "fixed", size=100, overlap=20)
    joined = "".join(c.text for c in chunks)
    assert "BM25" in joined
    assert len(chunks) > 1


def test_recursive_chunker_respects_size(doc: Document) -> None:
    for c in chunk_doc(doc, "recursive", size=80, overlap=0):
        # 允许少量超出（句子边界补齐），但不应翻倍
        assert len(c.text) < 80 * 2.5


def test_unknown_chunker_raises(doc: Document) -> None:
    with pytest.raises(ValueError):
        chunk_doc(doc, "nope")


# ------------------------------------------------------------------ 分词
def test_tokenize_mixes_cjk_and_ascii() -> None:
    toks = tokenize("BM25 is 检索算法")
    assert "bm25" in toks and "检" in toks
    assert "is" not in toks  # 停用词过滤


def test_index_tokens_adds_bigrams() -> None:
    toks = index_tokens("检索算法")
    assert "检索" in toks


def test_estimate_tokens_positive() -> None:
    assert estimate_tokens("你好 world") > 0


# ---------------------------------------------------------------- 检索
def _retriever(doc: Document) -> HybridRetriever:
    chunks = chunk_doc(doc, "prefix", size=200, overlap=0)
    for c in chunks:
        c.metadata["source"] = doc.source
    from kbrag.config import Settings

    cfg = Settings()
    cfg.top_k_final = 3
    embedder = HashEmbedder(dim=1024)
    vindex = VectorIndex(embedder).build(chunks)
    return HybridRetriever(vindex, BM25().fit(chunks), cfg)


def test_bm25_finds_exact_term(doc: Document) -> None:
    chunks = chunk_doc(doc, "prefix", size=200, overlap=0)
    top = BM25().fit(chunks).search("BM25 k1", top_k=3)
    assert top, "BM25 应有结果"
    assert "BM25" in top[0].chunk.text


def test_hybrid_retriever_returns_ranked_hits(doc: Document) -> None:
    hits = _retriever(doc).retrieve("BM25 的 k1 参数", top_k=3)
    assert hits and len(hits) <= 3
    assert hits[0].score >= hits[-1].score
    assert "BM25" in hits[0].chunk.text


def test_rrf_prefers_items_in_both_lists(doc: Document) -> None:
    chunks = chunk_doc(doc, "prefix", size=200, overlap=0)
    a = [Hit(chunk=chunks[0], score=0.9, source="dense"), Hit(chunk=chunks[1], score=0.8, source="dense")]
    b = [Hit(chunk=chunks[1], score=3.0, source="bm25"), Hit(chunk=chunks[2], score=2.0, source="bm25")]
    fused = rrf_fuse([a, b], k=60)
    assert fused[0].chunk.chunk_id == chunks[1].chunk_id


def test_weighted_fuse_normalises_scale() -> None:
    d = Document.from_text("aaa bbb ccc ddd eee", source="x.md")
    chunks = chunk_doc(d, "fixed", size=5, overlap=0)
    assert len(chunks) >= 2
    # 两路量纲相差 5 个数量级；dense 单独只有一条命中（min-max 会把它压成 0 的经典陷阱）
    dense = [Hit(chunk=chunks[0], score=0.01, source="dense")]
    bm25 = [Hit(chunk=chunks[1], score=999.0, source="bm25"), Hit(chunk=chunks[0], score=500.0, source="bm25")]
    out = weighted_fuse([dense, bm25], [0.5, 0.5])
    scores = [h.chunk.chunk_id for h in out]
    # chunks[0] 被两路同时命中（dense 单条命中仍贡献 0.5 基线），必须排在只被 BM25 命中的 chunks[1] 之前
    assert scores.index(chunks[0].chunk_id) < scores.index(chunks[1].chunk_id)


# ---------------------------------------------------------------- 评测
def _hit_for(doc: Document, snippet: str) -> Hit:
    c = next(c for c in chunk_doc(doc, "prefix", size=200, overlap=0) if snippet[:20] in c.text)
    c.metadata["source"] = doc.source
    return Hit(chunk=c, score=1.0)


def test_gold_chunk_matches_doc_and_snippet(doc: Document) -> None:
    item = EvalItem(qid="q1", question="?", doc="检索系统设计", gold_snippets=["k1 参数控制词频饱和速度"])
    good = _hit_for(doc, "k1 参数控制词频饱和速度")
    other_doc = Document.from_text("完全不相关的另一段内容", source="other.md")
    other_chunk = chunk_doc(other_doc, "fixed", size=50)[0]
    other_chunk.metadata["source"] = other_doc.source
    other = Hit(chunk=other_chunk, score=1.0)
    assert is_gold_chunk(item, good)
    assert not is_gold_chunk(item, other)


def test_recall_and_refusal_metrics(doc: Document) -> None:
    item = EvalItem(qid="q1", question="k1 是干什么的", doc="检索系统设计",
                    gold_snippets=["k1 参数控制词频饱和速度"])
    good = _hit_for(doc, "k1 参数控制词频饱和速度")
    assert recall_at_k(item, [good], 1) == 1.0
    assert recall_at_k(item, [], 1) == 0.0

    ans = Answerer(llm=StubLLM()).generate(item.question, [good])
    assert not ans.refused
    assert refusal_ok(item, ans) == 1.0
    assert citation_accuracy(item, ans) == 1.0


def test_stub_question_extraction_excludes_instruction() -> None:
    """回归测试：抽取问题不能把后面那句指令也吞进去。

    早期用 r"问题[:：]\\s*(.+)$" + re.S，`$` 会一路匹配到文本末尾，
    把"请依据参考资料作答，并标注引用编号。"也算进问题。
    结果问题里混进"编号/引用"等词，打分时把含"编号/型号"的错误句子顶了上来。
    """
    from kbrag.generation.prompts import build_messages

    msgs = build_messages("BM25 的 k1 参数作用是什么", "[1] 假上下文")
    user = next(m["content"] for m in msgs if m["role"] == "user")
    q = StubLLM._extract_question(user)
    assert q == "BM25 的 k1 参数作用是什么", q
    assert "请依据" not in q and "引用编号" not in q


def test_stub_does_not_answer_with_heading(doc: Document) -> None:
    """回归测试：标题行不能作为答案候选。

    标题（如「3.2 加权融合」）与问题措辞高度重合，若参与打分，
    经常被直接当成答案输出——表现为答案只有一句标题、没有正文。
    """
    from kbrag.generation.prompts import build_messages, build_context

    question = "加权融合的缺点是什么"
    hits = _retriever(doc).retrieve(question, top_k=3)
    ctx, _ = build_context(hits)
    resp = StubLLM().chat(build_messages(question, ctx))
    assert " > " not in resp.text, f"答案疑似标题行：{resp.text!r}"
    assert len(resp.text) > 12, f"答案过短：{resp.text!r}"


def test_refusal_when_no_hits() -> None:
    item = EvalItem(qid="q2", question="?", doc="", expects_refusal=True)
    ans = Answerer(llm=StubLLM()).generate("?", [])
    assert ans.refused
    assert refusal_ok(item, ans) == 1.0


def test_answer_quoting_refusal_phrase_is_not_marked_refused(doc: Document) -> None:
    """回归测试：正确答案里含"无法回答"字样时，不得被判成拒答。

    有用问题可能是"系统查不到资料时该怎么回答"，标准答案本身就引用了这句话。
    早期实现用 `"无法回答" in text` 判断拒答，会把这类正确答案误判。
    """
    hits = _retriever(doc).retrieve("检索结果为空时应该怎么回答", top_k=3)
    ans = Answerer(llm=StubLLM()).generate(
        "检索结果为空时应该怎么回答", hits, max_scores=(0.5, 50.0)
    )
    assert ans.citations, "应给出引用"
    assert not ans.refused, f"被误判为拒答：{ans.text[:60]}"


def test_relevance_gate_refuses_out_of_corpus(doc: Document) -> None:
    """回归测试：语料外问题必须拒答，不能硬答。

    注意判据用的是**原始分数**而非融合分数——RRF 只看名次，
    语料内和语料外的 RRF top1 分数几乎一样（都约 0.032），无法区分。
    """
    hits = _retriever(doc).retrieve("BM25 的 k1 参数")
    answerer = Answerer(llm=StubLLM())

    # 模拟语料外：两路原始分都极低
    out = answerer.generate("今天上海天气怎么样", hits, max_scores=(0.05, 2.0))
    assert out.refused and "无法回答" in out.text

    # 语料内：至少一路分数够高，应放行
    ok = answerer.generate("BM25 的 k1 参数", hits, max_scores=(0.30, 25.0))
    assert not ok.refused


def test_retriever_exposes_raw_max_scores(doc: Document) -> None:
    """拒答门限依赖原始分数，检索器必须把它们暴露出来。"""
    retriever = _retriever(doc)
    retriever.retrieve("BM25 的 k1 参数")
    d1, b1 = retriever.last_max_scores
    assert d1 > 0 and b1 > 0
    assert set(retriever.last_retrieval_debug) >= {"max_dense", "max_bm25"}


# ---------------------------------------------------------------- Agent
def test_agent_uses_search_tool_and_finishes(doc: Document) -> None:
    retriever = _retriever(doc)
    agent = ReActAgent(llm=StubLLM(), tools=build_default_tools(retriever), max_steps=3)
    result = agent.run("BM25 的 k1 参数作用是什么")
    assert result.steps and result.steps[0].action == "search_knowledge"
    assert result.answer


def test_agent_degrades_on_tool_failure() -> None:
    reg = ToolRegistry()
    reg.register(Tool("boom", "always fails", lambda **k: 1 / 0))
    agent = ReActAgent(llm=StubLLM(), tools=reg, max_steps=1)
    # stub 只会调 search_knowledge，这里应走"未知工具"降级而不是抛异常
    result = agent.run("问题")
    assert "失败" in result.steps[0].observation or "未知工具" in result.steps[0].observation
