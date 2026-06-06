"""快速评估 trending + complement 通道召回率（eval 模式，不走缓存）"""
import sys, os, time, gc
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.data.loader import load_data
from hm_recommender.data import TransactionCleaner
from hm_recommender.recall.user_index import UserIndex
from hm_recommender.recall.trending import TrendingRecall
from hm_recommender.recall.complement import ComplementRecall
from hm_recommender.evaluation import ground_truth_from_transactions, recall_at_k
from hm_recommender.config import RANDOM_SEED
from datetime import timedelta
import polars as pl

random_seed = RANDOM_SEED

# ── 加载数据 ──
print("Loading data...")
articles, customers, transactions = load_data()

# ── 时间切分 (eval mode) ──
max_date = transactions["t_dat"].max()
valid_start = max_date - timedelta(days=7)
history = transactions.filter(pl.col("t_dat") < valid_start)
valid_txn = transactions.filter((pl.col("t_dat") >= valid_start) & (pl.col("t_dat") <= max_date))

print(f"  history: {len(history):,} transactions ({history['t_dat'].min()} ~ {history['t_dat'].max()})")
print(f"  valid:   {len(valid_txn):,} transactions ({valid_start} ~ {max_date})")

# ── 清洗 ──
tc = TransactionCleaner().fit(history)
history_clean = tc.transform(history, filter_price=False)
valid_clean = tc.transform(valid_txn, filter_price=False)

# ── UserIndex ──
user_idx = UserIndex(history_clean)
print(f"  UserIndex: {len(user_idx.uid_map):,} users")

# ── GT ──
gt = ground_truth_from_transactions(valid_clean)
gt_users = list(gt.keys())
print(f"  GT users: {len(gt_users):,}")
del valid_txn, valid_clean; gc.collect()

# ── 评估 ──
for channel_name, ChannelClass in [
    ("trending", TrendingRecall),
    ("complement", ComplementRecall),
]:
    print(f"\n{'='*60}")
    print(f"[{channel_name}] building...")
    t0 = time.time()
    ch = ChannelClass(articles, history_clean, user_index=user_idx)
    build_time = time.time() - t0
    print(f"  build: {build_time:.1f}s")

    t0 = time.time()
    cands = ch.recall_many(gt_users, k=300)
    recall_time = time.time() - t0

    r100 = recall_at_k(gt, cands, k=100)
    r300 = recall_at_k(gt, cands, k=300)
    n_users = len(cands)
    avg = sum(len(v) for v in cands.values()) / max(n_users, 1)
    print(f"  R@100={r100:.4f}  R@300={r300:.4f}  avg={avg:.0f}/user  n_users={n_users:,}  recall_time={recall_time:.1f}s")

    del ch, cands; gc.collect()

print("\nDone.")
