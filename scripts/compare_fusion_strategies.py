"""对比 fusion_strategy: consensus vs weighted_score"""
import sys, os
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import polars as pl
import numpy as np
from datetime import timedelta
from hm_recommender.config import get_cache_dirs
from hm_recommender.recall.fusion import MultiRecallFusion, CachedChannel
from hm_recommender.evaluation import ground_truth_from_transactions, recall_at_k
from hm_recommender.data.loader import load_data
from hm_recommender.data import TransactionCleaner

# 实验脚本：以下通道列表/budgets/weights 是实验配置参数，有意不同于 Registry 默认值
CHANNEL_NAMES = ["rule", "price_range", "profile", "repurchase", "cooccurrence", "item2vec"]
N_USERS = 15000
SEED = 610

print("加载数据...")
_, _, trans = load_data()
md = trans["t_dat"].max()
v = trans.filter(pl.col("t_dat") >= md - timedelta(days=7))
tc = TransactionCleaner()
tc.fit(trans.filter(pl.col("t_dat") < md - timedelta(days=7)))
gt = ground_truth_from_transactions(tc.transform(v, filter_price=False))

cache_dir = get_cache_dirs(full=False)["channel_cache_dir"]

rng = np.random.default_rng(SEED)
all_users = sorted(set(gt.keys()) & set().union(*[
    set(pl.read_parquet(os.path.join(cache_dir, f"{ch}.parquet"))["user_id"].unique().to_list())
    for ch in CHANNEL_NAMES]))
sample_users = sorted(rng.choice(all_users, min(N_USERS * 2, len(all_users)), replace=False))
eval_users = sample_users[:N_USERS]
gt_eval = {u: gt[u] for u in eval_users if u in gt}
print(f"评估用户: {len(eval_users):,}")

budgets_best = {"rule": 52, "price_range": 14, "profile": 46, "repurchase": 101, "cooccurrence": 32, "item2vec": 55}
budgets_rule150 = {"rule": 150, "price_range": 10, "profile": 40, "repurchase": 50, "cooccurrence": 25, "item2vec": 25}
weights = {"rule": 4, "price_range": 6, "profile": 9, "repurchase": 9, "cooccurrence": 3, "item2vec": 4}

# ── Step 1: 单通道全量 300 候选（新鲜实例，避免缓存污染） ──
print("\n--- 单通道基线 (k=300) ---")
per_ch_full = {}
for ch in CHANNEL_NAMES:
    cc = CachedChannel(ch, os.path.join(cache_dir, f"{ch}.parquet"))
    per_ch_full[ch] = cc.recall_many(eval_users, k=300)
    r100 = recall_at_k(gt_eval, per_ch_full[ch], k=100)
    r300 = recall_at_k(gt_eval, per_ch_full[ch], k=300)
    avg_n = sum(len(v) for v in per_ch_full[ch].values()) / max(len(per_ch_full[ch]), 1)
    print(f"  [{ch:>16}] R@100={r100:.4f}  R@300={r300:.4f}  avg={avg_n:.0f}/user")

# ── Step 2: 分析 GT 商品的通道来源分布 ──
print("\n--- GT 商品共识分布 ---")
gt_items_by_consensus = {i: 0 for i in range(1, 7)}
gt_items_sole_source = {ch: 0 for ch in CHANNEL_NAMES}
for uid in eval_users:
    gt_set = gt.get(uid, set())
    if not gt_set:
        continue
    ch_hits = {}
    for ch in CHANNEL_NAMES:
        ch_hits[ch] = gt_set & set(per_ch_full[ch].get(uid, []))
    for item in gt_set:
        sources = [ch for ch in CHANNEL_NAMES if item in ch_hits[ch]]
        c = len(sources)
        if 1 <= c <= 6:
            gt_items_by_consensus[c] += 1
        if c == 1:
            gt_items_sole_source[sources[0]] += 1

total_gt = sum(gt_items_by_consensus.values())
for c in range(1, 7):
    n = gt_items_by_consensus[c]
    print(f"  count={c}: {n:,} GT items ({n/max(total_gt,1):.2%})")
print(f"  总 GT items: {total_gt:,}")
for ch in CHANNEL_NAMES:
    print(f"  仅 {ch} 发现: {gt_items_sole_source[ch]:,}")

# ── Step 3: 策略 + budget 组合对比 ──
print("\n=== 融合策略 × Budget 对比 ===")
tests = [
    ("consensus", budgets_best, "consensus+best_budget"),
    ("weighted_score", budgets_best, "weighted_score+best_budget"),
    ("weighted_rrf", budgets_best, "weighted_rrf+best_budget"),
    ("consensus", budgets_rule150, "consensus+rule150"),
    ("weighted_score", budgets_rule150, "weighted_score+rule150"),
    ("weighted_rrf", budgets_rule150, "weighted_rrf+rule150"),
]
rule_unique_total = gt_items_sole_source.get("rule", 0)

for strategy, budgets, label in tests:
    fresh_chs = {ch: CachedChannel(ch, os.path.join(cache_dir, f"{ch}.parquet")) for ch in CHANNEL_NAMES}
    fusion = MultiRecallFusion(channels=fresh_chs, budgets=budgets, weights=weights,
                               track_meta=False, fusion_strategy=strategy)
    cands = fusion.recall_many(eval_users, limit=300)
    r100 = recall_at_k(gt_eval, cands, k=100)
    r300 = recall_at_k(gt_eval, cands, k=300)
    avg_n = sum(len(v) for v in cands.values()) / max(len(cands), 1)

    recovery_100 = recovery_300 = 0
    for uid in eval_users:
        gt_set = gt.get(uid, set())
        if not gt_set:
            continue
        fusion_cands = set(cands.get(uid, []))
        fusion_cands_100 = set(list(cands.get(uid, []))[:100])
        rule_cands = set(per_ch_full["rule"].get(uid, []))
        for item in gt_set:
            if item in rule_cands:
                other_hit = any(item in set(per_ch_full[ch].get(uid, [])) for ch in CHANNEL_NAMES if ch != "rule")
                if not other_hit:
                    if item in fusion_cands_100:
                        recovery_100 += 1
                    if item in fusion_cands:
                        recovery_300 += 1

    recovery_100_rate = recovery_100 / max(rule_unique_total, 1)
    recovery_300_rate = recovery_300 / max(rule_unique_total, 1)
    print(f"  [{label:>30}] R@100={r100:.4f}  R@300={r300:.4f}  avg={avg_n:.0f}")
    print(f"    rule-unique: @100={recovery_100_rate:.2%} ({recovery_100}/{rule_unique_total})  "
          f"@300={recovery_300_rate:.2%} ({recovery_300}/{rule_unique_total})")
