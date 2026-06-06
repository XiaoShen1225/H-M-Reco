"""全量 75K 验证 Optuna v6 最优参数"""
import sys, os, json, gc
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import polars as pl
from datetime import timedelta
from hm_recommender.config import get_cache_dirs
from hm_recommender.recall.fusion import MultiRecallFusion, CachedChannel
from hm_recommender.evaluation import ground_truth_from_transactions, recall_at_k
from hm_recommender.data.loader import load_data
from hm_recommender.data import TransactionCleaner

# ── 加载最优参数 ──
best_path = os.path.join(BASE, "output", "tune_recall_best.json")
with open(best_path) as f:
    best = json.load(f)
budgets = best["budgets"]
weights = best["weights"]
print(f"Budgets: {budgets}")
print(f"Weights: {weights}")

# ── GT ──
print("\nLoading GT...")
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

# ── 加载通道缓存 ──
cache_dir = get_cache_dirs(full=False)["channel_cache_dir"]
channels = {}
skip = {"global_hot", "svd", "cooccurrence_eval", "item_attribute"}
for f in sorted(os.listdir(cache_dir)):
    if not f.endswith(".parquet"):
        continue
    ch = f.replace(".parquet", "")
    if ch in skip:
        continue
    channels[ch] = CachedChannel(ch, os.path.join(cache_dir, f))

# 只保留 v6 最优参数中的通道
active_channels = {ch: channels[ch] for ch in budgets if ch in channels}
print(f"  Active: {list(active_channels.keys())}")

# ── 融合 ──
print("\nRunning fusion...")
fusion = MultiRecallFusion(channels=active_channels, budgets=budgets, weights=weights,
                           track_meta=False, fusion_strategy="weighted_score")
cands = fusion.recall_many(gt_users, limit=300)
r100 = recall_at_k(gt, cands, k=100)
r300 = recall_at_k(gt, cands, k=300)
avg = sum(len(v) for v in cands.values()) / max(len(cands), 1)
print(f"\n  Full 75K: R@100={r100:.4f}  R@300={r300:.4f}  avg={avg:.0f}/user  n_users={len(cands):,}")

# ── 对比 ──
print(f"\n{'='*60}")
print(f"  v5 (6ch, weighted_score): R@100=0.1190  R@300=0.1897")
print(f"  v6 (8ch, weighted_score): R@100={r100:.4f}  R@300={r300:.4f}")
print(f"  Δ: R@100={r100-0.1190:+.4f}  R@300={r300-0.1897:+.4f}")
print(f"\nDone.")
