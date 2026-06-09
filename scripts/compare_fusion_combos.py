"""快速融合对比: 6ch vs +trending vs 8ch (equal budget, weighted_score)"""
import sys, os, gc
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import polars as pl
import numpy as np
from datetime import timedelta
from hm_recommender.config import get_cache_dirs, RECALL_CACHE_K, RECALL_CANDIDATE_LIMIT
from hm_recommender.recall.fusion import MultiRecallFusion, CachedChannel
from hm_recommender.evaluation import ground_truth_from_transactions, recall_at_k
from hm_recommender.data.loader import load_data
from hm_recommender.data import TransactionCleaner

# ── GT ──
print("Loading GT...")
_, _, transactions = load_data()
max_date = transactions["t_dat"].max()
valid_start = max_date - timedelta(days=7)
valid = transactions.filter(pl.col("t_dat") >= valid_start)
tc = TransactionCleaner()
tc.fit(transactions.filter(pl.col("t_dat") < valid_start))
gt = ground_truth_from_transactions(tc.transform(valid, filter_price=False))
gt_users = list(gt.keys())
print(f"  GT users: {len(gt_users):,}")
del transactions, valid; gc.collect()

# ── 加载所有通道缓存 ──
cache_dir = get_cache_dirs(full=False)["channel_cache_dir"]
all_channels = {}
for f in sorted(os.listdir(cache_dir)):
    if not f.endswith(".parquet"):
        continue
    ch = f.replace(".parquet", "")
    path = os.path.join(cache_dir, f)
    all_channels[ch] = CachedChannel(ch, path)
    print(f"  loaded: {ch}")

# Exclude noise + duplicates
skip = {"global_hot", "svd", "cooccurrence_eval", "item_attribute"}
active = {k: v for k, v in all_channels.items() if k not in skip}
print(f"\n  active channels: {list(active.keys())}")

# ── 测试组合 ──
# 实验脚本：以下通道组合是有意定义的实验配置参数
combos = [
    ("6ch (baseline)", ["rule", "price_range", "profile", "repurchase", "cooccurrence", "item2vec"]),
    ("6ch + trending", ["rule", "price_range", "profile", "repurchase", "cooccurrence", "item2vec", "trending"]),
    ("6ch + complement", ["rule", "price_range", "profile", "repurchase", "cooccurrence", "item2vec", "complement"]),
    ("8ch (all)", ["rule", "price_range", "profile", "repurchase", "cooccurrence", "item2vec", "trending", "complement"]),
]

results = []
for name, ch_names in combos:
    channels = {n: active[n] for n in ch_names}
    n_ch = len(channels)
    eq_budget = RECALL_CACHE_K
    budgets = {n: eq_budget for n in ch_names}
    weights = {n: 1 for n in ch_names}

    fusion = MultiRecallFusion(channels=channels, budgets=budgets, weights=weights,
                               track_meta=False, fusion_strategy="weighted_score")
    cands = fusion.recall_many(gt_users, limit=300)
    r100 = recall_at_k(gt, cands, k=100)
    r300 = recall_at_k(gt, cands, k=300)
    avg = sum(len(v) for v in cands.values()) / max(len(cands), 1)
    results.append((name, r100, r300, avg))
    print(f"  {name:20s}: R@100={r100:.4f}  R@300={r300:.4f}  avg={avg:.0f}/user  n_users={len(cands):,}")
    del fusion, cands; gc.collect()

# ── 汇总 ──
print(f"\n{'='*65}")
print(f"{'Combo':20s}  {'R@100':>8s}  {'R@300':>8s}  {'Δ R@100':>9s}  {'Δ R@300':>9s}")
print(f"{'-'*65}")
base_r100 = results[0][1]
base_r300 = results[0][2]
for name, r100, r300, _ in results:
    d100 = r100 - base_r100
    d300 = r300 - base_r300
    print(f"{name:20s}  {r100:8.4f}  {r300:8.4f}  {d100:+9.4f}  {d300:+9.4f}")
print("\nDone.")
