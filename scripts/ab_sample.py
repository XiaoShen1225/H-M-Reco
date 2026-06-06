"""A/B: validation-buyer sampling vs all-user sampling, same model, same run."""
import sys, os, time, numpy as np, polars as pl
from datetime import timedelta

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.config import get_cache_dirs, MODEL_PATH, RANDOM_SEED
from hm_recommender.data import load_data, CustomerCleaner, ArticleCleaner, TransactionCleaner
from hm_recommender.recall import MultiRecallFusion
from hm_recommender.features import FeatureBuilder
from hm_recommender.models import LGBMRanker
from hm_recommender.evaluation import ground_truth_from_transactions, mapk, apk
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
gt_users = sorted(gt.keys())
all_cids = c_clean["customer_id"].unique().to_list()

print(f"Validation buyers: {len(gt_users):,}")
print(f"All customers:     {len(all_cids):,}")

feat_builder = FeatureBuilder.from_cache(cache_dirs["feat_store_dir"], a_clean, c_clean, h_clean)
registry = ChannelRegistry()
fusion = MultiRecallFusion.from_channel_caches(
    cache_dirs["channel_cache_dir"], budgets=registry.get_budgets(),
    weights=registry.get_weights(), track_meta=True)
ranker = LGBMRanker().load(MODEL_PATH)

SEEDS = [610, 42, 123, 777, 2024]
n_sample = 5000

print("\n=== A: Sample from VALIDATION BUYERS only ===")
for seed in SEEDS:
    rng = np.random.RandomState(seed)
    ids = sorted(rng.choice(gt_users, size=min(n_sample, len(gt_users)), replace=False).tolist())
    subs, _ = _predict_loop(fusion, feat_builder, ranker, ids, top_k=12)
    preds = {s["customer_id"]: [int(a) for a in s["prediction"].split()] for s in subs}
    eval_gt = {u: gt[u] for u in ids if u in gt}
    eval_preds = {u: p for u, p in preds.items() if u in eval_gt}
    m = mapk(eval_gt, eval_preds, k=12)
    # avg GT items per user
    avg_gt = np.mean([len(eval_gt[u]) for u in eval_gt])
    print(f"  seed={seed:>4}: MAP@12={m:.6f}, n_gt={len(eval_gt)}, avg_gt_items={avg_gt:.1f}")

print("\n=== B: Sample from ALL CUSTOMERS ===")
for seed in SEEDS:
    rng = np.random.RandomState(seed)
    ids = sorted(rng.choice(all_cids, size=n_sample, replace=False).tolist())
    subs, _ = _predict_loop(fusion, feat_builder, ranker, ids, top_k=12)
    preds = {s["customer_id"]: [int(a) for a in s["prediction"].split()] for s in subs}
    eval_gt = {str(u): gt[str(u)] for u in ids if str(u) in gt}
    eval_preds = {u: p for u, p in preds.items() if u in eval_gt}
    m = mapk(eval_gt, eval_preds, k=12)
    avg_gt = np.mean([len(eval_gt[u]) for u in eval_gt]) if eval_gt else 0
    print(f"  seed={seed:>4}: MAP@12={m:.6f}, n_gt={len(eval_gt)}/{n_sample}, avg_gt_items={avg_gt:.1f}")
