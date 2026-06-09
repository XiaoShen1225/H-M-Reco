"""逐通道 Recall@100/300 评估 — 读 eval 模式 parquet 缓存"""
import sys, os, gc
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.config import get_cache_dirs
from hm_recommender.recall.fusion import CachedChannel
from hm_recommender.evaluation import ground_truth_from_transactions, recall_at_k
from hm_recommender.data.loader import load_data
from hm_recommender.data import TransactionCleaner
from datetime import timedelta
import polars as pl

# ── eval 模式缓存目录 ──
cache_dir = get_cache_dirs(full=False)["channel_cache_dir"]

# ── GT（eval 模式） ──
print("加载 GT...")
_, _, trans = load_data()
md = trans["t_dat"].max()
v = trans.filter(pl.col("t_dat") >= md - timedelta(days=7))
tc = TransactionCleaner()
tc.fit(trans.filter(pl.col("t_dat") < md - timedelta(days=7)))
gt = ground_truth_from_transactions(tc.transform(v, filter_price=False))
gt_users = list(gt.keys())
del trans, v; gc.collect()
print(f"  GT users: {len(gt_users):,}")

from hm_recommender.experiment import ChannelRegistry
from hm_recommender.recall.fusion import MultiRecallFusion
enabled = set(ChannelRegistry().enabled_names())

for f in sorted(os.listdir(cache_dir)):
    if not f.endswith(".parquet"):
        continue
    ch = f.replace(".parquet", "")
    if ch not in enabled:
        continue
    print(f"\n[{ch}] ...")
    cc = CachedChannel(ch, os.path.join(cache_dir, f))
    cands = cc.recall_many(gt_users, k=300)
    del cc; gc.collect()
    r100 = recall_at_k(gt, cands, k=100)
    r300 = recall_at_k(gt, cands, k=300)
    avg = sum(len(v) for v in cands.values()) / max(len(cands), 1)
    print(f"  R@100={r100:.4f}  R@300={r300:.4f}  avg={avg:.0f}/user  n_users={len(cands):,}")
    del cands; gc.collect()

# ── 融合召回评估 ──
print(f"\n{'='*50}")
print("融合召回评估 (MultiRecallFusion)")
registry = ChannelRegistry()
budgets = registry.get_budgets()
weights = registry.get_weights()

fusion = MultiRecallFusion.from_channel_caches(
    cache_dir, budgets=budgets, weights=weights, track_meta=True)

print("  运行融合召回 ...")
fused = fusion.recall_many(gt_users, parallel=True)
r100 = recall_at_k(gt, fused, k=100)
r300 = recall_at_k(gt, fused, k=300)
avg = sum(len(v) for v in fused.values()) / max(len(fused), 1)
print(f"  R@100={r100:.4f}  R@300={r300:.4f}  avg={avg:.0f}/user  n_users={len(fused):,}")
del fusion, fused; gc.collect()
