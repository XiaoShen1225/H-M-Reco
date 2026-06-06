"""Check: fusion baseline MAP@12 vs model MAP@12, and recall at various k."""
import sys, os, numpy as np, polars as pl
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
feat_store_dir = cache_dirs["feat_store_dir"]
ch_cache_dir = cache_dirs["channel_cache_dir"]
rec_cache_dir = cache_dirs["recall_cache_dir"]

print("Loading data...")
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

# Pick eval users
rng = np.random.RandomState(RANDOM_SEED)
n_eval = 2000
eval_ids = sorted(rng.choice(gt_users, size=min(n_eval, len(gt_users)), replace=False).tolist())
eval_gt = {u: gt[u] for u in eval_ids}
print(f"Eval users: {len(eval_ids)}")

# Load fusion and feat
feat_builder = FeatureBuilder.from_cache(feat_store_dir, a_clean, c_clean, h_clean)
registry = ChannelRegistry()
budgets = registry.get_budgets()
weights = registry.get_weights()
fusion = MultiRecallFusion.from_channel_caches(
    ch_cache_dir, budgets=budgets, weights=weights, track_meta=True)

# --- Baseline: fusion consensus order (no model) ---
print("\n--- Fusion baseline (consensus order, no model) ---")
fusion_preds = {}
for uid in eval_ids[:500]:  # 500 users for speed
    cands = fusion.recall_one(uid, limit=100)
    fusion_preds[uid] = cands[:12]

fusion_map12 = round(mapk({u: eval_gt[u] for u in fusion_preds if u in eval_gt}, fusion_preds, k=12), 6)
print(f"Fusion consensus MAP@12: {fusion_map12}")

# --- Model re-ranked ---
if 1:
    print("\n--- Model re-ranked ---")
    ranker = LGBMRanker().load(MODEL_PATH)
    submissions, _ = _predict_loop(fusion, feat_builder, ranker, eval_ids[:500], top_k=12)
    preds = {}
    for s in submissions:
        preds[s["customer_id"]] = [int(a) for a in s["prediction"].split()]
    eval_gt_500 = {u: eval_gt[u] for u in preds if u in eval_gt}
    model_map12 = round(mapk(eval_gt_500, preds, k=12), 6)
    print(f"Model MAP@12: {model_map12}")

# --- Recall at various k ---
print("\n--- Recall at k ---")
cands_500 = fusion.recall_many(eval_ids[:500], limit=300)
for k in [12, 30, 50, 100, 300]:
    r = recall_at_k(eval_gt, cands_500, k=k)
    print(f"  Recall@{k:>3}: {r:.4f}")
