"""快速测试: RRF + 等 budget 在全量 75K 上的效果"""
import sys, os, gc
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import polars as pl
from datetime import timedelta
from hm_recommender.config import get_cache_dirs
from hm_recommender.recall.fusion import MultiRecallFusion, CachedChannel
from hm_recommender.evaluation import ground_truth_from_transactions, recall_at_k
from hm_recommender.data.loader import load_data
from hm_recommender.data import TransactionCleaner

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

cache_dir = get_cache_dirs(full=False)["channel_cache_dir"]
skip = {"global_hot", "svd", "cooccurrence_eval", "item_attribute"}
channels = {}
for f in sorted(os.listdir(cache_dir)):
    if not f.endswith(".parquet"):
        continue
    ch = f.replace(".parquet", "")
    if ch in skip:
        continue
    channels[ch] = CachedChannel(ch, os.path.join(cache_dir, f))

# 实验脚本：以下通道列表和权重是有意定义的实验配置参数
ch_names = ["rule", "price_range", "profile", "repurchase", "cooccurrence", "item2vec", "trending", "complement"]
active = {n: channels[n] for n in ch_names}
budgets = {n: 300 for n in ch_names}

for weights_label, weights in [
    ("equal w=1", {n: 1 for n in ch_names}),
    ("good↑ bad↓", {"rule": 2, "price_range": 2, "profile": 2, "repurchase": 1, "cooccurrence": 1, "item2vec": 1, "trending": 3, "complement": 1}),
]:
    fusion = MultiRecallFusion(channels=active, budgets=budgets, weights=weights,
                               track_meta=False, fusion_strategy="weighted_rrf")
    cands = fusion.recall_many(gt_users, limit=300)
    r100 = recall_at_k(gt, cands, k=100)
    r300 = recall_at_k(gt, cands, k=300)
    print(f"  RRF {weights_label:12s}: R@100={r100:.4f}  R@300={r300:.4f}")
    del fusion, cands; gc.collect()

print("\nDone.")
