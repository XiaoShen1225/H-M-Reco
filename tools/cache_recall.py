"""
逐通道召回结果缓存 + Optuna budget 调参

用法:
    python tools/cache_recall.py                          # 缓存 2000 用户
    python tools/cache_recall.py -n 5000                  # 缓存 5000 用户
    python tools/tune_budgets.py -t 100                   # Optuna 100 次 trial
"""
import sys, os, time, gc, json, random
from datetime import timedelta

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import polars as pl
import numpy as np

from hm_recommender.data.loader import load_data
from hm_recommender.experiment import ChannelRegistry
from hm_recommender.recall.user_index import UserIndex
from hm_recommender.config import RECALL_CANDIDATE_LIMIT, CACHE_DIR

RECALL_CACHE_DIR = os.path.join(CACHE_DIR, "recall_cands")


def cache_all(n_users=2000):
    os.makedirs(RECALL_CACHE_DIR, exist_ok=True)
    t0 = time.time()

    articles, customers, transactions = load_data()
    max_date = transactions["t_dat"].max()
    valid_start = max_date - timedelta(days=7)
    history = transactions.filter(pl.col("t_dat") < valid_start)

    # ── 构建所有通道 ──
    registry = ChannelRegistry()
    user_idx = UserIndex(history)
    channels = registry.build_all(articles=articles, history=history,
                                  user_index=user_idx, customers=customers)

    # ── 测试用户 ──
    valid_tx = transactions.filter(pl.col("t_dat") >= valid_start)
    gt_all = [str(u) for u in valid_tx["customer_id"].unique().to_list()]
    random.seed(610)
    test_users = random.sample(gt_all, min(n_users, len(gt_all)))
    test_users.sort()

    # ── 逐通道缓存 ──
    for ch_name, gen in channels.items():
        gc.collect()
        t1 = time.time()
        cands_dict = gen.recall_many(test_users, k=RECALL_CANDIDATE_LIMIT)

        rows = []
        for uid in test_users:
            cands = cands_dict.get(uid, [])
            for rank, aid in enumerate(cands):
                rows.append({"user_id": uid, "article_id": aid, "rank": rank})

        df = pl.DataFrame(rows) if rows else pl.DataFrame(
            {"user_id": [], "article_id": [], "rank": []})
        path = os.path.join(RECALL_CACHE_DIR, f"{ch_name}.parquet")
        df.write_parquet(path)
        elapsed = time.time() - t1
        print(f"  {ch_name:>14}: {len(rows):>8} rows, {elapsed:6.1f}s  →  {path}")

    # ── 测试用户列表 ──
    pl.DataFrame({"user_id": test_users}).write_parquet(
        os.path.join(RECALL_CACHE_DIR, "test_users.parquet"))

    total = time.time() - t0
    print(f"\nDone: {len(channels)} channels × {len(test_users)} users in {total:.0f}s")
    print(f"Cache dir: {RECALL_CACHE_DIR}")


def load_cached():
    """加载缓存，返回 {channel_name: {user_id: [(rank, article_id), ...]}}"""
    channels = {}
    for f in os.listdir(RECALL_CACHE_DIR):
        if not f.endswith(".parquet") or f == "test_users.parquet":
            continue
        ch_name = f.replace(".parquet", "")
        df = pl.read_parquet(os.path.join(RECALL_CACHE_DIR, f))
        lookup = {}
        for row in df.iter_rows(named=True):
            uid = row["user_id"]
            if uid not in lookup:
                lookup[uid] = []
            lookup[uid].append((row["rank"], row["article_id"]))
        channels[ch_name] = lookup
    return channels


def evaluate_union(channels, budgets, test_users, gt_set):
    """给定 budget 分配，计算 Union Recall@300"""
    total_gt = 0
    total_hit = 0
    zero = 0

    for uid in test_users:
        g = gt_set.get(uid, set())
        if not g:
            continue
        total_gt += len(g)

        used = set()
        for ch_name, budget in budgets.items():
            lookup = channels.get(ch_name, {})
            for rank, aid in lookup.get(uid, []):
                if rank >= budget:
                    break
                used.add(aid)

        hits = g & used
        total_hit += len(hits)
        if not hits:
            zero += 1

    recall = total_hit / total_gt if total_gt > 0 else 0
    zero_pct = zero / len(test_users) * 100
    return recall, zero_pct, total_hit, total_gt


def load_ground_truth(transactions, valid_start):
    """加载验证集 ground truth"""
    valid_tx = transactions.filter(pl.col("t_dat") >= valid_start)
    gt = (valid_tx.group_by("customer_id")
          .agg(pl.col("article_id").unique().alias("gt_items")))
    return {str(u): set(int(a) for a in items)
            for u, items in zip(gt["customer_id"].to_list(),
                                gt["gt_items"].to_list())}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("-n", "--users", type=int, default=2000)
    args = p.parse_args()
    cache_all(n_users=args.users)
