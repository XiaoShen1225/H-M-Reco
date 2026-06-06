"""Quick determinism check — isolate recall vs feature vs scoring."""
import sys, os, numpy as np, polars as pl
from datetime import timedelta

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.config import get_cache_dirs, MODEL_PATH, RANDOM_SEED
from hm_recommender.data import load_data, CustomerCleaner, ArticleCleaner, TransactionCleaner
from hm_recommender.recall import MultiRecallFusion
from hm_recommender.features import FeatureBuilder
from hm_recommender.models import LGBMRanker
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

feat_builder = FeatureBuilder.from_cache(cache_dirs["feat_store_dir"], a_clean, c_clean, h_clean)
registry = ChannelRegistry()
fusion = MultiRecallFusion.from_channel_caches(
    cache_dirs["channel_cache_dir"], budgets=registry.get_budgets(),
    weights=registry.get_weights(), track_meta=True)
ranker = LGBMRanker().load(MODEL_PATH)

rng = np.random.RandomState(42)
all_cids = c_clean["customer_id"].unique().to_list()
test_ids = sorted(rng.choice(all_cids, size=200, replace=False).tolist())

# ---- Check 1: Recall determinism ----
print("\n1. Recall determinism")
c1 = fusion.recall_many(test_ids)
c2 = fusion.recall_many(test_ids)
recall_same = 0
recall_diff = 0
for uid in set(list(c1.keys()) + list(c2.keys())):
    a1 = c1.get(uid, [])
    a2 = c2.get(uid, [])
    if a1 == a2:
        recall_same += 1
    else:
        recall_diff += 1
print(f"   Same: {recall_same}, Different: {recall_diff}")

# ---- Check 2: Prediction determinism (same chunk) ----
print("\n2. Prediction determinism")
sub1, _ = _predict_loop(fusion, feat_builder, ranker, test_ids, top_k=12)
sub2, _ = _predict_loop(fusion, feat_builder, ranker, test_ids, top_k=12)
p1 = {s["customer_id"]: s["prediction"] for s in sub1}
p2 = {s["customer_id"]: s["prediction"] for s in sub2}
diffs = sum(1 for u in p1 if p1[u] != p2.get(u, ""))
print(f"   Predictions differ: {diffs}/{len(p1)}")

# ---- Check 3: If different, check feature scores ----
if diffs > 0:
    print("\n3. Score-level check (first user with diff)")
    for uid in p1:
        if p1[uid] != p2.get(uid, ""):
            print(f"   User {uid}")
            print(f"     Run1 top-12: {p1[uid][:100]}...")
            print(f"     Run2 top-12: {p2[uid][:100]}...")

            # Check recall for this user
            rc1 = fusion.recall_many([uid])
            rc2 = fusion.recall_many([uid])
            rc_same = rc1.get(uid, []) == rc2.get(uid, [])
            print(f"     Recall same: {rc_same}")
            if not rc_same:
                a1 = rc1.get(uid, [])
                a2 = rc2.get(uid, [])
                print(f"     Recall len: {len(a1)} vs {len(a2)}")
                print(f"     Recall share: {len(set(a1) & set(a2))}/{len(set(a1) | set(a2))}")
            break
