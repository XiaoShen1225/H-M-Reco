"""通道消融实验 — 逐个移除通道，测量融合 Recall@100/300 变化

用法: python scripts/ablate_channels.py [-n 15000]
"""
import sys, os, gc, argparse
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import numpy as np
import polars as pl
from datetime import timedelta
from hm_recommender.config import get_cache_dirs, RECALL_CANDIDATE_LIMIT
from hm_recommender.recall.fusion import MultiRecallFusion, CachedChannel
from hm_recommender.evaluation import ground_truth_from_transactions, recall_at_k
from hm_recommender.data.loader import load_data
from hm_recommender.data import TransactionCleaner
from hm_recommender.experiment import ChannelRegistry

parser = argparse.ArgumentParser()
parser.add_argument("-n", type=int, default=15000, help="评估用户数")
args = parser.parse_args()

registry = ChannelRegistry()
ALL_CHANNELS = registry.enabled_names()
best_weights = registry.get_weights()
best_budgets = registry.get_budgets()

# ── GT ──
print("加载 GT...")
_, _, trans = load_data()
md = trans["t_dat"].max()
v = trans.filter(pl.col("t_dat") >= md - timedelta(days=7))
tc = TransactionCleaner()
tc.fit(trans.filter(pl.col("t_dat") < md - timedelta(days=7)))
gt = ground_truth_from_transactions(tc.transform(v, filter_price=False))
del trans, v; gc.collect()

# ── 采样用户 ──
cache_dir = get_cache_dirs(full=False)["channel_cache_dir"]
all_users = sorted(set(gt.keys()))
rng = np.random.default_rng(42)
eval_users = sorted(rng.choice(all_users, min(args.n, len(all_users)), replace=False))
gt_eval = {u: gt[u] for u in eval_users}
print(f"  评估用户: {len(eval_users):,} / {len(gt):,}")

# ── 加载全部 8 通道 parquet ──
cached_channels = {}
for ch in ALL_CHANNELS:
    path = os.path.join(cache_dir, f"{ch}.parquet")
    if os.path.exists(path):
        cached_channels[ch] = CachedChannel(ch, path)
print(f"  加载通道: {list(cached_channels.keys())}")

def eval_fusion(channels, weights, budgets):
    fusion = MultiRecallFusion(channels=channels, budgets=budgets, weights=weights,
                               track_meta=False, fusion_strategy="weighted_rrf")
    cands = fusion.recall_many(eval_users, limit=RECALL_CANDIDATE_LIMIT)
    r100 = recall_at_k(gt_eval, cands, k=100)
    r300 = recall_at_k(gt_eval, cands, k=300)
    del fusion, cands; gc.collect()
    return r100, r300

# ── 基线: 全部 8 通道 ──
print(f"\n{'='*55}")
print(f"{'配置':<30} {'R@100':>8} {'R@300':>8} {'ΔR@100':>8} {'ΔR@300':>8}")
print(f"{'-'*55}")
base_r100, base_r300 = eval_fusion(cached_channels, best_weights, best_budgets)
print(f"{'全部 8 通道':<30} {base_r100:>8.4f} {base_r300:>8.4f} {'—':>8} {'—':>8}")

# ── 消融: 逐个移除 ──
results = []
for drop_ch in ALL_CHANNELS:
    sub_channels = {ch: cc for ch, cc in cached_channels.items() if ch != drop_ch}
    sub_weights = {ch: w for ch, w in best_weights.items() if ch != drop_ch}
    sub_budgets = {ch: b for ch, b in best_budgets.items() if ch != drop_ch}
    r100, r300 = eval_fusion(sub_channels, sub_weights, sub_budgets)
    d100 = r100 - base_r100
    d300 = r300 - base_r300
    print(f"{'去掉 ' + drop_ch:<30} {r100:>8.4f} {r300:>8.4f} {d100:>+8.4f} {d300:>+8.4f}")
    results.append((drop_ch, r100, r300, d100, d300))

# ── 排序: 贡献最大（移除后下降最多） ──
print(f"\n{'='*55}")
print("通道贡献排序（按 R@300 下降幅度）")
print(f"{'排名':<6} {'通道':<20} {'ΔR@300':>10}")
results.sort(key=lambda x: x[3])  # ΔR@100 asc (most negative = most important)
for i, (ch, r100, r300, d100, d300) in enumerate(results):
    print(f"{i+1:<6} {ch:<20} {d300:>+10.4f}")

print()
