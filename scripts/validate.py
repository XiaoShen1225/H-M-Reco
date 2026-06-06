"""反复全用户小样本验证 MAP@12

用多个 seed 从 validation buyers 中采样，评估模型的 MAP@12 显著性。
兼支持 --full 模式：在所有 75481 验证买家中全量评估。

用法:
    python scripts/validate.py           # 30 seed × 5000 用户采样
    python scripts/validate.py --full    # 全量验证买家评估
    python scripts/validate.py -n 2000 -r 50  # 50 seed × 2000 用户
"""
import sys, os, time, argparse
import numpy as np
import polars as pl
from datetime import timedelta

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.config import get_cache_dirs, MODEL_PATH, RANDOM_SEED
from hm_recommender.data import load_data, CustomerCleaner, ArticleCleaner, TransactionCleaner
from hm_recommender.recall import MultiRecallFusion
from hm_recommender.features import FeatureBuilder
from hm_recommender.models import LGBMRanker
from hm_recommender.evaluation import ground_truth_from_transactions, mapk
from hm_recommender.pipeline import _predict_loop
from hm_recommender.experiment import ChannelRegistry


def load():
    cache_dirs = get_cache_dirs(full=False)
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

    feat_builder = FeatureBuilder.from_cache(cache_dirs["feat_store_dir"], a_clean, c_clean, h_clean)
    registry = ChannelRegistry()
    fusion = MultiRecallFusion.from_channel_caches(
        cache_dirs["channel_cache_dir"], budgets=registry.get_budgets(),
        weights=registry.get_weights(), track_meta=True)
    ranker = LGBMRanker().load(MODEL_PATH)

    return gt, gt_users, feat_builder, fusion, ranker


def sample_validation(args):
    """多次采样验证"""
    gt, gt_users, feat_builder, fusion, ranker = load()
    print(f"Validation buyers: {len(gt_users):,}")
    print(f"Seeds: {args.rounds}, Sample size: {args.n_users:,}/seed\n")

    base_seed = args.seed if args.seed is not None else RANDOM_SEED
    rng = np.random.RandomState(base_seed)
    seeds = rng.randint(0, 99999, size=args.rounds)
    print(f"  Base seed: {base_seed}, first 5 seeds: {seeds[:5].tolist()}")
    results = []
    t0 = time.time()

    for i, seed in enumerate(seeds):
        chunk_rng = np.random.RandomState(seed)
        ids = sorted(chunk_rng.choice(
            gt_users, size=min(args.n_users, len(gt_users)), replace=False
        ).tolist())

        subs, _ = _predict_loop(fusion, feat_builder, ranker, ids, top_k=12)
        preds = {s["customer_id"]: [int(a) for a in s["prediction"].split()]
                 for s in subs}
        eval_gt = {u: gt[u] for u in ids if u in gt}
        eval_preds = {u: p for u, p in preds.items() if u in eval_gt}
        if not eval_preds:
            results.append(0.0)
        else:
            m = mapk(eval_gt, eval_preds, k=12)
            results.append(m)

        if (i + 1) % 10 == 0 or i == 0:
            elapsed = time.time() - t0
            eta = (elapsed / (i + 1)) * (args.rounds - i - 1)
            mean_sofar = np.mean(results)
            std_sofar = np.std(results, ddof=1) if len(results) > 1 else 0
            print(f"  [{i+1:>3}/{args.rounds}] "
                  f"mean={mean_sofar:.6f} std={std_sofar:.6f} "
                  f"elapsed={elapsed:.0f}s eta={eta:.0f}s")

    results = np.array(results)
    print(f"\n=== Results ({args.rounds} rounds × {args.n_users:,} users) ===")
    print(f"  Mean MAP@12:  {results.mean():.6f}")
    print(f"  Std:          {results.std(ddof=1):.6f}")
    print(f"  Min:          {results.min():.6f}")
    print(f"  Max:          {results.max():.6f}")
    print(f"  95% CI:       [{results.mean() - 1.96 * results.std(ddof=1) / np.sqrt(len(results)):.6f}, "
          f"{results.mean() + 1.96 * results.std(ddof=1) / np.sqrt(len(results)):.6f}]")
    print(f"  Total time:   {time.time() - t0:.0f}s")
    return results


def full_validation(args):
    """在所有验证买家上全量评估"""
    gt, gt_users, feat_builder, fusion, ranker = load()
    print(f"Validation buyers: {len(gt_users):,}")
    print("Running full evaluation...")
    t0 = time.time()

    # _predict_loop 自动分块
    subs, _ = _predict_loop(fusion, feat_builder, ranker, gt_users, top_k=12)
    preds = {s["customer_id"]: [int(a) for a in s["prediction"].split()]
             for s in subs}
    eval_gt = {u: gt[u] for u in gt_users if u in gt}
    eval_preds = {u: p for u, p in preds.items() if u in eval_gt}

    m = mapk(eval_gt, eval_preds, k=12)
    coverage = len(eval_preds) / max(len(eval_gt), 1)
    avg_gt = np.mean([len(v) for v in eval_gt.values()])
    n_covered = sum(1 for u in eval_gt if any(
        aid in eval_gt.get(u, set()) for aid in eval_preds.get(u, [])
    ))

    print(f"\n=== Full Validation ===")
    print(f"  Users evaluated: {len(eval_preds):,}/{len(eval_gt):,} ({coverage:.1%})")
    print(f"  Users with >=1 hit: {n_covered:,}")
    print(f"  Avg GT items/user: {avg_gt:.2f}")
    print(f"  MAP@12:           {m:.6f}")
    print(f"  Total time:        {time.time() - t0:.0f}s")
    return m


def main():
    p = argparse.ArgumentParser(description="MAP@12 反复采样验证")
    p.add_argument("--full", action="store_true", help="全量验证买家评估")
    p.add_argument("-n", "--n-users", type=int, default=5000, help="每次采样用户数")
    p.add_argument("-r", "--rounds", type=int, default=30, help="采样轮数")
    p.add_argument("--seed", type=int, default=None, help="Base seed，默认使用 config.RANDOM_SEED")
    args = p.parse_args()

    if args.full:
        full_validation(args)
    else:
        sample_validation(args)


if __name__ == "__main__":
    main()
