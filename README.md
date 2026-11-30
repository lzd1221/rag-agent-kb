# kb-rag-agent · 企业知识库问答 Agent

> 面向内部文档的多源知识库问答 Agent：混合检索（BM25 + dense）→ RRF 融合 → 交叉编码器重排 → 带引用溯源的生成 → Agent 工具调用，全链路自带可复现的评测闭环。

**默认零依赖**：只用 Python 标准库即可跑通构建索引、问答、评测。需要真实效果时再装可选依赖（bge embedding / reranker / 真 LLM / FastAPI）。

---

## 为什么这样设计

RAG 项目最容易被问倒的地方不是"能不能跑"，而是三件事：

1. **你的指标怎么算的？** —— 所以评测指标是自实现的，不藏在框架里
2. **模型答错了，是检索错了还是生成错了？** —— 所以检索层与生成层分开评测，且有 bad case 清单
3. **这个提升是真的吗？** —— 所以每个改动都落到 `data/eval/runs/` 的一张表里

---

## 架构

```
                    ┌──────────── data/raw/*.md|pdf|txt ────────────┐
                    │                                                │
              [ingest] 解析 / 清洗 / 标题提取                          │
                    │                                                │
              [chunking] prefix | recursive | fixed  ← 可切换做对比实验
                    │                                                │
        ┌───────────┴───────────┐
   [dense 索引]             [BM25 索引]
   hash / bge              k1+b 调参
        └───────────┬───────────┘
              [fusion] RRF | weighted
                    │
              [rerank] bge-reranker（可选）
                    │
              [generation] 上下文预算 + 强制引用 + 拒答策略
                    │
        ┌───────────┴───────────┐
   [Pipeline] 单轮问答      [Agent] ReAct + 工具注册
        └───────────┬───────────┘
              [FastAPI] /ask /agent /metrics
                    │
              [eval] Recall@K / MRR / P@K / 引用准确率 / 拒答准确率
```

| 模块 | 文件 | 关键设计 |
|---|---|---|
| 解析 | `src/kbrag/ingest.py` | 编码探测、PDF 页边界保留、表格/列表不破坏 |
| 切分 | `src/kbrag/chunking/strategies.py` | prefix 策略保留标题路径，缓解切分断层 |
| 稀疏检索 | `src/kbrag/retrieval/bm25.py` | 自实现，BM25+ 风格 idf 避免长文档劣势 |
| 稠密检索 | `src/kbrag/retrieval/embedders.py` | hash（离线）/ bge（生产）同协议可替换 |
| 融合 | `src/kbrag/retrieval/fusion.py` | RRF 与 weighted 双实现，weighted 规避单条命中归零陷阱 |
| 重排 | 同上 | 交叉编码器只作用在少量候选上 |
| 生成 | `src/kbrag/generation/` | 上下文 token 预算裁剪 + 引用编号校验 |
| Agent | `src/kbrag/agent/react.py` | 手写控制流 + 工具失败降级 + 最大步数保护 |
| 评测 | `src/kbrag/eval/harness.py` | 指标自实现，支持按类别分桶 |

---

## 文档

- [RAG 原理全景](docs/RAG原理全景.md) — 从解析到评测的全链路原理、设计取舍与失效场景，全部用本项目实测数据佐证
- [实验记录](docs/实验记录.md) — 每个改动的假设、指标与结论（含负收益尝试）
- [面试问答](docs/面试问答.md) — 基于本仓库代码的深挖题

## 在 VSCode 里运行（推荐）

仓库已内置 `.vscode/` 配置，clone 后三步即可。

### 1. 建虚拟环境并装依赖

在 VSCode 集成终端（项目根目录）执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

> 只想跑核心链路的话可以跳过装依赖——骨架是零依赖的。

### 2. 选解释器

`Ctrl+Shift+P` → **Python: Select Interpreter** → 选 `.venv\Scripts\python.exe`。
`settings.json` 已把默认解释器指向它，通常打开项目就自动选中。

### 3. 按 F5 选配置

| 配置 | 作用 |
|---|---|
| ① 构建索引 | 解析语料 → 切分 → 建索引 |
| ② 问答（会打印召回详情） | 改 `launch.json` 里的 `args` 换问题 |
| ③ 评测（消融对比） | 六组切分/融合配置横向对比 |
| ④ 评测（含生成层） | 额外算引用准确率、拒答准确率 |
| ⑤ API 服务（热重载） | 起在 `http://127.0.0.1:8000` |
| ⑥ 单元测试 | 17 个测试 |

也可以 `Ctrl+Shift+B` 或用 **Terminal → Run Task** 跑 `tasks.json` 里的任务，
其中「⑤ 一键跑通全链路」会按顺序执行 建索引 → 测试 → 评测。

### 调 API 时的一个坑

PowerShell 5.1 的 `Invoke-WebRequest` 不按 UTF-8 解码 JSON，中文会显示成乱码。
**服务端返回是正确的**，换用 `Invoke-RestMethod` 或浏览器 / curl 即可：

```powershell
$r = Invoke-RestMethod "http://127.0.0.1:8000/ask" -Method POST `
     -ContentType "application/json; charset=utf-8" `
     -Body ([Text.Encoding]::UTF8.GetBytes('{"question":"RRF 为什么不用做归一化"}'))
$r.answer
```

API 文档在 `http://127.0.0.1:8000/docs`（FastAPI 自动生成，可直接试调）。

---

## 快速开始（命令行）

```bash
# 1. 构建索引（零依赖）
python scripts/build_index.py

# 2. 命令行问答
python scripts/ask.py "BM25 的 k1 参数作用是什么" --debug

# 3. 单元测试
python -m pytest -q

# 4. 消融对比（切分策略 × 融合方式）
python scripts/run_eval.py --ablation

# 5. 生成层评测
python scripts/run_eval.py --full

# 6. API 服务
pip install fastapi uvicorn
python -m uvicorn kbrag.api:app --app-dir src --port 8000

# 7. 拒答边界演示（语料内 / 口语化 / 语料外 五类问题对比）
python scripts/demo_bounds.py
```

### 接入真实模型

```bash
pip install openai sentence-transformers
export KB_LLM=openai
export KB_LLM_MODEL=deepseek-chat
export KB_LLM_BASE_URL=https://api.deepseek.com/v1
export KB_API_KEY=sk-...
export KB_EMBEDDER=bge
export KB_RERANK=1
python scripts/build_index.py && python scripts/run_eval.py --full
```

---

## 当前基线（示例语料 + 示例评测集，15 题）

离线配置：`hash` embedding + `stub` LLM（抽取式基线），仅用于验证链路与指标计算。

| 实验 | Recall@5 | MRR@5 | P@5 |
|---|---|---|---|
| fixed-200 | 1.000 | 0.962 | 0.231 |
| recursive-200 | 1.000 | 0.962 | 0.215 |
| prefix-120 | 1.000 | 0.962 | 0.215 |
| prefix-200-rrf | 1.000 | 0.962 | 0.200 |
| prefix-200-weighted | 1.000 | 0.962 | 0.200 |
| prefix-400-rrf | 1.000 | 0.962 | 0.200 |

生成层（stub）：`refusal_ok=0.867`、`citation_acc=0.800`、`keyword_cov=0.673`。

**已知失败案例**（2/15，且是难在"检索相关但答案不在语料里"）：

| 题 | 问题 | 为什么难 |
|---|---|---|
| q10 | "BM25 的 b 参数取 1 代表什么" | 语料只写了 `b 取 0` 的含义，没写 `b 取 1`。检索到的是高度相关片段，但答案确实不存在 |
| q11 | "向量数据库的 HNSW 索引参数怎么调" | 字面命中"索引/参数"，分数过了门限，但语料里没有 HNSW |

这类失败**相关性门限救不了**，需要在生成后做事实验证（claim 级校验），是本项目下一阶段的重点。

**如何读这张表**（这个结论比数字本身更重要）：

- Recall@5 全部饱和到 1.0 → **当前评测集区分度不足**，6 组配置不可比
- 原因：语料只有 23 个切片，且题目措辞与原文高度重合，检索"太容易了"
- 正确做法：加难而非加参——口语化改写、跨小节多跳、否定题、近义干扰（问"退货"答"换货"）
- 判别标准：先看 MRR 与 P@3，再看 Recall@5

这条"发现指标失效 → 诊断原因 → 补难评测题"的过程，本身就是简历里最有说服力的部分。

---

## 评测集规范

`data/eval/eval_set.json` 每题字段：

| 字段 | 说明 |
|---|---|
| `doc` | 金标准所在文件名（不含扩展名），用于防止跨文档误判 |
| `gold_snippets` | 原文中的句子，召回片段包含它即算命中 |
| `expects_refusal` | `true` 表示知识库中确实没有答案，检验是否会编造 |
| `category` | 用于分桶统计（单跳事实 / 多跳 / 否定 / 无答案） |
| `keywords` | 生成层的关键词覆盖打分（无需 LLM 的廉价正确性代理） |

**硬性要求**：无答案题不计入检索召回的分母，否则"拒答"会被召回指标污染。

---

## 路线图

- [x] Week 1：解析 → 切分 → 混合检索 → 评测集
- [ ] Week 2：查询改写 / HyDE 对比实验（负收益也要记录）、引用溯源、拒答阈值标定
- [ ] Week 3：工具调用与 LangGraph 重构、QLoRA 微调领域模型并对比
- [ ] Week 4：Docker Compose、P95 延迟与单次成本、压测、演示视频

---

## License

MIT
