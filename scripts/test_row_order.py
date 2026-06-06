"""Verify build_pair_features preserves input row order."""
import sys, os, numpy as np, polars as pl

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
from hm_recommender.config import get_cache_dirs
from hm_recommender.data import load_data, CustomerCleaner, ArticleCleaner, TransactionCleaner
from hm_recommender.features import FeatureBuilder

cache_dirs = get_cache_dirs(full=False)
feat_store_dir = cache_dirs["feat_store_dir"]

articles, customers, transactions = load_data(sample_frac=0.01)
from datetime import timedelta
max_date = transactions["t_dat"].max()
valid_start = max_date - timedelta(days=7)
history = transactions.filter(pl.col("t_dat") < valid_start)
cc, ac = CustomerCleaner().fit(customers), ArticleCleaner().fit(articles)
h_clean = TransactionCleaner().fit(history).transform(history, filter_price=False)
c_clean, a_clean = cc.transform(customers), ac.transform(articles)
feat = FeatureBuilder.from_cache(feat_store_dir, a_clean, c_clean, h_clean)

uid = h_clean["customer_id"].unique().head(1).to_list()[0]
aids = h_clean.filter(pl.col("customer_id") == uid)["article_id"].unique().head(10).to_list()
while len(aids) < 10:
    aids.append(a_clean["article_id"].unique().head(50).to_list()[len(aids)])

# Create pairs with explicit row index
pairs = pl.DataFrame({
    "customer_id": [uid]*10,
    "article_id": aids[:10],
})
# Add tracking ID
pairs_tracked = pairs.with_row_index("_track_id")

# Call build_pair_features 3 times
for trial in range(3):
    result = feat.build_pair_features(pairs_tracked.drop("_track_id"), recall_meta=None)
    # Re-add _track_id to result by row position
    result = result.hstack(pairs_tracked.select("_track_id"))
    sorted_result = result.sort("_track_id")
    original_order = result.sort("_track_id").drop("_track_id")

    nc = [c for c in result.columns if c not in ("_track_id",) and result[c].dtype in (pl.Int32, pl.Float32, pl.Int8)]

    # Compare re-sorted result (by _track_id) vs unsorted result
    a_sorted = original_order.select(nc).to_numpy(order="c")
    a_raw = result.drop("_track_id").select(nc).to_numpy(order="c")
    row_order_diff = np.max(np.abs(a_sorted - a_raw))

    print(f"Trial {trial}: row order diff = {row_order_diff:.10f} (0 means order preserved)")

    if row_order_diff > 1e-10:
        print(f"  ROW ORDER NOT PRESERVED! Checking which rows moved...")
        for r in range(len(a_sorted)):
            rd = np.max(np.abs(a_sorted[r] - a_raw[r]))
            if rd > 1e-6:
                print(f"  Row {r} differs: max={rd:.6f}")
