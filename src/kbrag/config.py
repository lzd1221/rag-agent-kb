"""集中配置。

所有可调参数都从这里读环境变量，方便做 A/B 实验时只改一行。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    return float(raw) if raw else default


ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Settings:
    # ---- 数据路径 ----
    raw_dir: Path = ROOT / "data" / "raw"
    index_dir: Path = ROOT / "data" / "index"
    eval_dir: Path = ROOT / "data" / "eval"

    # ---- 切分策略 ----
    # prefix: 按"章节前缀"切（本项目的默认策略，见 chunking/structural.py）
    # fixed:  定长滑动窗口（基线）
    # recursive: 递归分隔符切分
    chunker: str = field(default_factory=lambda: _env("KB_CHUNKER", "prefix"))
    chunk_size: int = field(default_factory=lambda: _env_int("KB_CHUNK_SIZE", 200))
    chunk_overlap: int = field(default_factory=lambda: _env_int("KB_CHUNK_OVERLAP", 40))

    # ---- 检索 ----
    embedder: str = field(default_factory=lambda: _env("KB_EMBEDDER", "hash"))  # hash | bge
    embedder_model: str = field(
        default_factory=lambda: _env("KB_EMBEDDER_MODEL", "BAAI/bge-small-zh-v1.5")
    )
    embed_dim: int = field(default_factory=lambda: _env_int("KB_EMBED_DIM", 4096))
    top_k_dense: int = field(default_factory=lambda: _env_int("KB_TOP_K_DENSE", 20))
    top_k_bm25: int = field(default_factory=lambda: _env_int("KB_TOP_K_BM25", 20))
    top_k_final: int = field(default_factory=lambda: _env_int("KB_TOP_K_FINAL", 5))
    # 融合方式：rrf | weighted
    fusion: str = field(default_factory=lambda: _env("KB_FUSION", "rrf"))
    rrf_k: int = field(default_factory=lambda: _env_int("KB_RRF_K", 60))
    # dense 权重（weighted 融合时使用）
    dense_weight: float = field(default_factory=lambda: _env_float("KB_DENSE_WEIGHT", 0.6))
    rerank: bool = field(default_factory=lambda: _env("KB_RERANK", "0") == "1")
    reranker_model: str = field(
        default_factory=lambda: _env("KB_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    )

    # ---- 拒答门限 ----
    # 注意：判据必须用**原始分数**，不能用融合后的 RRF 分数。
    # 因为 RRF 只看名次，语料内和语料外问题的 RRF top1 都是 ~0.032，完全不可分。
    # 两路都低于阈值才拒答：只要有一路给出强证据就放行，避免单路失效导致误拒。
    min_dense_score: float = field(default_factory=lambda: _env_float("KB_MIN_DENSE", 0.13))
    min_bm25_score: float = field(default_factory=lambda: _env_float("KB_MIN_BM25", 13.0))

    # ---- 生成 ----
    llm: str = field(default_factory=lambda: _env("KB_LLM", "stub"))  # stub | openai
    llm_model: str = field(default_factory=lambda: _env("KB_LLM_MODEL", "deepseek-chat"))
    llm_base_url: str = field(default_factory=lambda: _env("KB_LLM_BASE_URL", ""))
    llm_max_tokens: int = field(default_factory=lambda: _env_int("KB_LLM_MAX_TOKENS", 800))
    llm_temperature: float = field(default_factory=lambda: _env_float("KB_LLM_TEMPERATURE", 0.0))
    # 注意：不把 api_key 放进 dataclass 的 repr/序列化，避免日志泄露
    api_key: str = field(default_factory=lambda: _env("KB_API_KEY"), repr=False)

    # ---- 缓存 ----
    cache_dir: Path = ROOT / "data" / "cache"

    @property
    def index_path(self) -> Path:
        """索引文件路径带上 embedder 与切分参数，便于多组实验并存。"""
        tag = f"{self.chunker}-{self.chunk_size}-{self.chunk_overlap}-{self.embedder}"
        return self.index_dir / f"index__{tag}.json"


settings = Settings()
