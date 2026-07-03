"""公平对比: 统一权重 vs 分 tier 权重 (同用户集, 每 tier 抽样)"""
import sys, os, time
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import numpy as np
import polars as pl
from hm_recommender.config import OUTPUT_DIR, TIER_WEIGHTS
from hm_recommender.data import DataContext
from hm_recommender.recall.fusion import MultiRecallFusion, CachedChannel
from hm_recommender.experiment import ChannelRegistry

CHANNEL_NAMES = ChannelRegistry().enabled_names()
CH_DIR = os.path.join(OUTPUT_DIR, "cache_cv", "cutoff_0d", "recall_channels")


def compute_r_at_k(cands_dict, gt, ks=(100, 300, 500)):
    total_gt = 0
    hits = {k: 0 for k in ks}
    for uid, true_items in gt.items():
        if uid not in cands_dict:
            continue
        total_gt += len(true_items)
        cands = cands_dict[uid]
        for k in ks:
            hits[k] += len(set(cands[:k]) & true_items)
    denom = max(1, total_gt)
    return {k: round(hits[k] / denom, 6) for k in ks}


def eval_with_weights(weights, users, gt, limit=500):
    cached = {ch: CachedChannel(ch, os.path.join(CH_DIR, f"{ch}.parquet")) for ch in CHANNEL_NAMES}
    fusion = MultiRecallFusion(
        channels=cached, budgets={ch: 300 for ch in CHANNEL_NAMES},
        weights=weights, track_meta=False, fusion_strategy="weighted_rrf",
    )
    cands = fusion.recall_many([int(u) for u in users], limit=limit)
    return compute_r_at_k(cands, gt)


print("加载数据 ...", flush=True)
t0 = time.time()
ctx = DataContext()
gt = ctx.gt
user_tier = ctx.user_freq_tier

rng = np.random.RandomState(610)

# 每 tier 抽样 GT 用户
tier_uid_set = {}
for tier in ["low", "mid", "high"]:
    tier_uid_set[tier] = set(
        int(u) for u in user_tier.filter(pl.col("freq_tier") == tier)["user_id"].to_list())

sample_users = {}
for tier in ["low", "mid", "high"]:
    pool = sorted(u for u in tier_uid_set[tier] if u in gt)
    n = min(3000, len(pool))
    sample_users[tier] = sorted(rng.choice(pool, size=n, replace=False).tolist())

# 统计
gt_items_by_tier = {}
total_gt = 0
for tier in ["low", "mid", "high"]:
    sub_gt = {u: gt[u] for u in sample_users[tier]}
    n_gt = sum(len(v) for v in sub_gt.values())
    gt_items_by_tier[tier] = n_gt
    total_gt += n_gt
    print(f"  tier={tier}: {len(sample_users[tier])} users, {n_gt} gt_items")

unified_w = ChannelRegistry().get_weights()

# 统一权重
print(f"\n{'='*70}")
print(f"统一权重: {unified_w}")
print(f"{'='*70}")
unified_results = {}
for tier in ["low", "mid", "high"]:
    users = sample_users[tier]
    sub_gt = {u: gt[u] for u in users}
    r = eval_with_weights(unified_w, users, sub_gt)
    unified_results[tier] = r
    print(f"  [{tier}] R@100={r[100]:.4f} R@300={r[300]:.4f} R@500={r[500]:.4f}")

# 分层权重
print(f"\n{'='*70}")
print(f"分层权重:")
for tier in ["low", "mid", "high"]:
    print(f"  {tier}: {TIER_WEIGHTS[tier]}")
print(f"{'='*70}")
tier_results = {}
for tier in ["low", "mid", "high"]:
    users = sample_users[tier]
    sub_gt = {u: gt[u] for u in users}
    r = eval_with_weights(TIER_WEIGHTS[tier], users, sub_gt)
    tier_results[tier] = r
    print(f"  [{tier}] R@100={r[100]:.4f} R@300={r[300]:.4f} R@500={r[500]:.4f}")

# GT 加权对比
print(f"\n{'='*70}")
print(f"GT 加权对比")
print(f"{'='*70}")
for k in [100, 300, 500]:
    uni = sum(unified_results[t][k] * gt_items_by_tier[t] for t in ["low", "mid", "high"]) / total_gt
    tier_mix = sum(tier_results[t][k] * gt_items_by_tier[t] for t in ["low", "mid", "high"]) / total_gt
    delta = (tier_mix - uni) / (uni + 1e-10) * 100
    bar_uni = "█" * int(uni * 200)
    bar_tier = "█" * int(tier_mix * 200)
    print(f"  R@{k:>3}: 统一={uni:.4f} {bar_uni}")
    print(f"        分层={tier_mix:.4f} {bar_tier}")
    print(f"        Δ={delta:+.1f}%")

print(f"\n总耗时: {time.time()-t0:.0f}s")
