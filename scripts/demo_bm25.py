"""BM25 逐项拆解：用可手算的小语料演示 k1 / b / IDF 各自在做什么。"""

from __future__ import annotations

import math
from collections import Counter

# ---------- 手写一个小语料，token 用英文便于看清 ----------
# D1: 短文档，两个目标词各出现 1 次
# D2: 长文档，refund 出现 3 次，但整体很长
# D3: 完全不相关
DOCS = {
    "D1": "refund deadline seven days".split(),
    "D2": (
        "refund refund refund policy description our store supports many kinds "
        "of after sales services including exchange repair and consultation "
        "please contact customer service for the deadline"
    ).split(),
    "D3": "invoice process steps".split(),
}
QUERY = ["refund", "deadline"]

N = len(DOCS)
avgdl = sum(len(t) for t in DOCS.values()) / N

print("=" * 72)
print("语料")
print("=" * 72)
for name, toks in DOCS.items():
    print(f"  {name}  len={len(toks):>2}  {toks}")
print(f"\n  N={N}   avgdl={avgdl:.2f}")

# ---------- IDF ----------
print("\n" + "=" * 72)
print("第一步：算 IDF（一个词有多稀有）")
print("=" * 72)
for term in QUERY:
    df = sum(1 for toks in DOCS.values() if term in toks)
    # 项目里用的 BM25+ 风格：外层加 1，保证永不为负
    idf_bm25 = math.log((N - df + 0.5) / (df + 0.5))
    idf_plus = math.log(1 + (N - df + 0.5) / (df + 0.5))
    print(f"  {term:<9} df={df}  idf(标准)={idf_bm25:+.4f}   idf(BM25+)={idf_plus:.4f}")

print("\n  注意：df 越大 idf 越小 → 越常见的词越不重要")
print("        标准式在 df>N/2 时会变负数（含该词的文档反而被罚），所以项目里用 BM25+ 的写法")


def bm25_scores(k1: float, b: float) -> dict[str, float]:
    out = {}
    for name, toks in DOCS.items():
        dl = len(toks)
        tf = Counter(toks)
        s = 0.0
        for term in QUERY:
            f = tf.get(term, 0)
            if not f:
                continue
            df = sum(1 for t in DOCS.values() if term in t)
            idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
            K = k1 * (1 - b + b * dl / avgdl)
            s += idf * (f * (k1 + 1)) / (f + K)
        out[name] = s
    return out


print("\n" + "=" * 72)
print("第二步：默认参数下每个文档得分（k1=1.5, b=0.75）")
print("=" * 72)
scores = bm25_scores(1.5, 0.75)
ranked = sorted(scores.items(), key=lambda x: -x[1])
for rank, (name, sc) in enumerate(ranked, 1):
    toks = DOCS[name]
    tf_r = toks.count("refund")
    tf_d = toks.count("deadline")
    print(f"  第{rank}名 {name}  score={sc:.4f}   len={len(toks):>2}  refund×{tf_r}  deadline×{tf_d}")

print("\n  ★ D2 里 refund 出现 3 次，比 D1 的 1 次多，但 D2 仍然排第二。")
print("    原因是它整体长得多，被长度归一化惩罚了——这正是 b 的职责。")

# ---------- b 的作用 ----------
print("\n" + "=" * 72)
print("第三步：b 在做什么（长度归一化强度）")
print("=" * 72)
print(f"  {'b':>4} | {'D1(短)':>8} | {'D2(长)':>8} | 谁第一")
print("  " + "-" * 44)
for b in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
    s = bm25_scores(1.5, b)
    first = max(s, key=lambda k: s[k])
    print(f"  {b:>4.2f} | {s['D1']:>8.4f} | {s['D2']:>8.4f} | {first}")
print("\n  b=0 → 完全不管长度，长文档靠词多胜出（D2 反超）")
print("  b=1 → 完全归一，长文档被压到很低")
print("  b=0.75 是经验值，折中")

# ---------- k1 的作用 ----------
print("\n" + "=" * 72)
print("第四步：k1 在做什么（词频饱和速度）")
print("=" * 72)
k1 = 1.5
b = 0.75
dl = 4          # 固定用 D1 的长度，隔离长度的影响
K = k1 * (1 - b + b * dl / avgdl)
print(f"  固定 D1 的长度 dl={dl}，即 K={K:.4f}")
print(f"\n  {'词频 f':>6} | {'TF 得分':>9} | {'相对 f=1 倍数':>13}")
print("  " + "-" * 38)
base = None
for f in (1, 2, 3, 5, 10, 50):
    tf_score = f * (k1 + 1) / (f + K)
    if base is None:
        base = tf_score
    print(f"  {f:>6} | {tf_score:>9.4f} | {tf_score / base:>13.2f}x")
print(f"\n  上界是 k1+1 = {k1 + 1:.2f}：词频再高，得分也不会超过它。")
print("  f 从 1 到 10 涨了 10 倍，得分只涨约 1.6 倍 → 这就是『饱和』")

print("\n" + "=" * 72)
print("第五步：k1 对排序的影响（固定 b=0.75）")
print("=" * 72)
print(f"  {'k1':>4} | {'D1':>8} | {'D2':>8} | 谁第一")
print("  " + "-" * 36)
for k1v in (0.3, 0.8, 1.5, 3.0, 10.0):
    s = bm25_scores(k1v, 0.75)
    first = max(s, key=lambda k: s[k])
    print(f"  {k1v:>4.1f} | {s['D1']:>8.4f} | {s['D2']:>8.4f} | {first}")
print("\n  k1 越小 → 词频收益越快饱和，出现一次就够，重复无用")
print("  k1 越大 → 越奖励高词频，长文档里的反复出现开始起作用")
