"""Diagnose: sample ALL users (not just validation buyers), predict, evaluate."""
import sys, os, time, numpy as np, polars as pl
from datetime import timedelta

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.config import get_cache_dirs, MODEL_PATH, RANDOM_SEED
from hm_recommender.data import load_data, CustomerCleaner, ArticleCleaner, TransactionCleaner
from hm_recommender.recall import MultiRecallFusion
from hm_recommender.features import FeatureBuilder
from hm_recommender.models import LGBMRanker
from hm_recommender.evaluation import ground_truth_from_transactions, mapk, recall_at_k
from hm_recommender.pipeline import _predict_loop
from hm_recommender.experiment import ChannelRegistry

cache_dirs = get_cache_dirs(full=False)

print("Loading data...", flush=True)
articles, customers, transactions = load_data()
max_date = transactions["t_dat"].max()
valid_start = max_date - timedelta(days=7)
history = transactions.filter(pl.col("t_dat") < valid_start)
valid = transactions.filter(pl.col("t_dat") >= valid_start)

cc = CustomerCleaner().fit(customers)
ac = ArticleCleaner().fit(articles)
tc = TransactionCleaner().fit(history)
c_clean = cc.transform(customers)
a_clean = ac.transform(articles)
h_clean = tc.transform(history, filter_price=False)
v_clean = tc.transform(valid, filter_price=False)

gt = ground_truth_from_transactions(v_clean)
print(f"Validation buyers: {len(gt):,} / {len(customers):,} total customers "
      f"({100*len(gt)/len(customers):.2f}%)")

# Sample from ALL customers
rng = np.random.RandomState(RANDOM_SEED)
all_cids = c_clean["customer_id"].unique().to_list()
n_eval = 10000
eval_ids = sorted(rng.choice(all_cids, size=n_eval, replace=False).tolist())

# How many of the sampled users actually bought in validation?
bought = sum(1 for u in eval_ids if str(u) in gt)
print(f"Sampled {n_eval:,} users from all {len(all_cids):,} customers")
print(f"  {bought}/{n_eval} ({100*bought/n_eval:.1f}%) bought in validation week")

# Load model
feat_builder = FeatureBuilder.from_cache(cache_dirs["feat_store_dir"], a_clean, c_clean, h_clean)
registry = ChannelRegistry()
fusion = MultiRecallFusion.from_channel_caches(
    cache_dirs["channel_cache_dir"], budgets=registry.get_budgets(),
    weights=registry.get_weights(), track_meta=True)
ranker = LGBMRanker().load(MODEL_PATH)

# Predict
t0 = time.time()
submissions, total_pairs = _predict_loop(fusion, feat_builder, ranker, eval_ids, top_k=12)
preds = {}
for s in submissions:
    preds[s["customer_id"]] = [int(a) for a in s["prediction"].split()]

# MAP@12: all sampled users
eval_gt = {str(u): gt[str(u)] for u in eval_ids if str(u) in gt}
eval_preds = {u: p for u, p in preds.items() if u in eval_gt}
map12 = round(mapk(eval_gt, eval_preds, k=12), 6)
print(f"\nMAP@12 (all {n_eval} sampled users, {len(eval_gt)} with GT): {map12}")

# MAP@12: only covered users
cands_all = fusion.recall_many([str(u) for u in eval_ids if str(u) in gt], limit=300)
covered_users = []
for uid_str, gt_set in eval_gt.items():
    if uid_str in cands_all:
        if any(a in gt_set for a in cands_all[uid_str]):
            covered_users.append(uid_str)
covered_gt = {u: eval_gt[u] for u in covered_users}
covered_preds = {u: eval_preds[u] for u in covered_users if u in eval_preds}
map12_cov = round(mapk(covered_gt, covered_preds, k=12), 6)
print(f"MAP@12 (only recall-covered users, {len(covered_users)}/{len(eval_gt)}): {map12_cov}")

# Per-user AP distribution
print(f"\nPer-user AP distribution (all {len(eval_gt)} GT users):")
from hm_recommender.evaluation.metrics import apk
aps = []
for uid in eval_gt:
    if uid in preds:
        aps.append(apk(eval_gt[uid], preds[uid], k=12))
    else:
        aps.append(0.0)
aps = np.array(aps)
for th in [0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0]:
    pct = np.mean(aps > th) * 100
    print(f"  AP > {th:.2f}: {pct:.1f}%")

print(f"\n  Mean AP: {aps.mean():.6f}")
print(f"  Median AP: {np.median(aps):.6f}")
print(f"  Max AP: {aps.max():.6f}")
print(f"  Users with AP > 0: {(aps > 0).sum()}/{len(aps)}")
# Determinism check: predict same users twice
print("\n--- Determinism check ---")
check_ids = eval_ids[:500]
sub2, _ = _predict_loop(fusion, feat_builder, ranker, check_ids, top_k=12)
p1 = {s["customer_id"]: s["prediction"] for s in submissions if s["customer_id"] in set(str(u) for u in check_ids)}
p2 = {s["customer_id"]: s["prediction"] for s in sub2}
diffs = sum(1 for u in p1 if p1[u] != p2.get(u, ""))
print(f"  Predictions differ: {diffs}/{len(p1)} (0 = deterministic)")

# Fusion baseline (no model)
print("\n--- Fusion consensus baseline ---")
cands_fusion = fusion.recall_many(
    [str(u) for u in eval_ids if str(u) in gt], limit=300)
fusion_preds = {u: cands_fusion[u][:12] for u in cands_fusion if u in eval_gt}
fusion_map = round(mapk(eval_gt, fusion_preds, k=12), 6)
print(f"  Fusion consensus MAP@12: {fusion_map}")

# Global popularity baseline
print("\n--- Popularity baseline ---")
pop_map = round(baseline_popular_mapk(history, eval_gt, k=12), 6)
print(f"  Global hot MAP@12:       {pop_map}")

print(f"\nTotal time: {time.time()-t0:.0f}s")
print(f"\n=== Summary ===")
print(f"  Model MAP:       {map12}")
print(f"  Fusion MAP:      {fusion_map}")
print(f"  Popularity MAP:  {pop_map}")
print(f"  Deterministic:   {diffs == 0}")
