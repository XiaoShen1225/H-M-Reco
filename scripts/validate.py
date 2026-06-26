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

from hm_recommender.config import get_cache_dirs, MODEL_PATH, RANDOM_SEED, VISUAL_BACKBONE
from hm_recommender.data import load_data, CustomerCleaner, ArticleCleaner, TransactionCleaner
from hm_recommender.data.loader import convert_customer_ids
from hm_recommender.recall import MultiRecallFusion, UserIndex
from hm_recommender.features import FeatureBuilder
from hm_recommender.models import LGBMRanker
from hm_recommender.evaluation import ground_truth_from_transactions, mapk
from hm_recommender.evaluation.cv_utils import load_user_id_map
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

    # ID 转换 (channel parquet/Feature Store 用 Int32, 原始数据为 Utf8 hex)
    chr_dir = get_cache_dirs(full=False)["channel_cache_dir"]
    fs_dir = get_cache_dirs(full=False)["feat_store_dir"]
    s2i = load_user_id_map(chr_dir, fs_dir)
    c_clean = convert_customer_ids(c_clean, s2i)
    h_clean = convert_customer_ids(h_clean, s2i)
    v_clean = convert_customer_ids(v_clean, s2i)

    gt = ground_truth_from_transactions(v_clean)
    gt_users = sorted(gt.keys())

    feat_builder = FeatureBuilder.from_cache(cache_dirs["feat_store_dir"], a_clean, c_clean, h_clean)
    # 注入视觉相似度服务（与训练时保持一致）
    from hm_recommender.recall.visual_sim import get_visual_service
    visual_svc = get_visual_service(
        cache_dirs["cache_dir"], backbone=VISUAL_BACKBONE)
    user_idx = UserIndex(h_clean)
    feat_builder._visual_sim = visual_svc
    feat_builder._user_index = user_idx
    feat_builder._visual_feature_names = ["vis_sim_max", "vis_sim_top3_mean", "vis_sim_latest"]
    feat_builder.feature_names_ = feat_builder._build_feature_names()
    registry = ChannelRegistry()
    fusion = MultiRecallFusion.from_channel_caches(
        cache_dirs["channel_cache_dir"], budgets=registry.get_budgets(),
        weights=registry.get_weights(), track_meta=True)
    ranker = LGBMRanker().load(MODEL_PATH)

    return gt, gt_users, feat_builder, fusion, ranker


def sample_validation(args):
    """从全量用户多次采样，在验证期买家子集上算 MAP@12"""
    gt, gt_users, feat_builder, fusion, ranker = load()
    all_cids = feat_builder.customers["customer_id"].unique().to_list()
    n_cold = len(all_cids) - len(gt_users)
    print(f"Validation buyers: {len(gt_users):,} / All customers: {len(all_cids):,} "
          f"(cold-start: {n_cold:,})")
    print(f"Rounds: {args.rounds}, Sample: {args.n_users:,}/round from ALL customers\n")

    base_seed = args.seed if args.seed is not None else RANDOM_SEED
    rng = np.random.RandomState(base_seed)
    seeds = rng.randint(0, 99999, size=args.rounds)
    print(f"  Base seed: {base_seed}, first 5 seeds: {seeds[:5].tolist()}")
    results = []
    gt_rates = []
    t0 = time.time()

    for i, seed in enumerate(seeds):
        chunk_rng = np.random.RandomState(seed)
        ids = sorted(chunk_rng.choice(
            all_cids, size=min(args.n_users, len(all_cids)), replace=False
        ).tolist())

        subs, _ = _predict_loop(fusion, feat_builder, ranker, ids, top_k=12)
        preds = {s["customer_id"]: [int(a) for a in s["prediction"].split()]
                 for s in subs}
        eval_gt = {u: gt[u] for u in ids if u in gt}
        eval_preds = {u: p for u, p in preds.items() if u in eval_gt}
        gt_rate = len(eval_gt) / max(len(ids), 1)
        gt_rates.append(gt_rate)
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
                  f"gt_rate={gt_rate:.2%} "
                  f"elapsed={elapsed:.0f}s eta={eta:.0f}s")

    results = np.array(results)
    gt_rates = np.array(gt_rates)
    print(f"\n=== Results ({args.rounds} rounds × {args.n_users:,} users from ALL customers) ===")
    print(f"  Avg GT rate/sample: {gt_rates.mean():.1%} (~{gt_rates.mean() * args.n_users:.0f} validation buyers/round)")
    print(f"  Mean MAP@12:  {results.mean():.6f}")
    print(f"  Std:          {results.std(ddof=1):.6f}")
    print(f"  Min:          {results.min():.6f}")
    print(f"  Max:          {results.max():.6f}")
    print(f"  95% CI:       [{results.mean() - 1.96 * results.std(ddof=1) / np.sqrt(len(results)):.6f}, "
          f"{results.mean() + 1.96 * results.std(ddof=1) / np.sqrt(len(results)):.6f}]")
    print(f"  Total time:   {time.time() - t0:.0f}s")
    return results


def full_validation(args):
    """在全量用户上预测，在验证期买家中算 MAP@12（模拟 Kaggle 评估）"""
    gt, gt_users, feat_builder, fusion, ranker = load()
    print(f"Validation buyers: {len(gt_users):,}")

    # 获取全部客户 ID（不在 gt 中的 = 沉默用户/冷启动）
    all_cids = feat_builder.customers["customer_id"].unique().to_list()
    n_cold = len(all_cids) - len(gt_users)
    print(f"All customers: {len(all_cids):,} (cold-start: {n_cold:,})")
    print("Running prediction on ALL customers...")
    t0 = time.time()

    # _predict_loop 对所有用户预测
    subs, _ = _predict_loop(fusion, feat_builder, ranker, all_cids, top_k=12)
    preds = {s["customer_id"]: [int(a) for a in s["prediction"].split()]
             for s in subs}
    # 只在验证期买家中算 MAP（Kaggle 评估逻辑）
    eval_gt = {u: gt[u] for u in gt_users if u in gt}
    eval_preds = {u: p for u, p in preds.items() if u in eval_gt}

    m = mapk(eval_gt, eval_preds, k=12)
    coverage = len(eval_preds) / max(len(eval_gt), 1)
    avg_gt = np.mean([len(v) for v in eval_gt.values()])
    n_covered = sum(1 for u in eval_gt if any(
        aid in eval_gt.get(u, set()) for aid in eval_preds.get(u, [])
    ))
    n_predicted = len(preds)
    n_cold_predicted = sum(1 for u in preds if u not in gt)

    print(f"\n=== Full Validation (all customers → GT subset) ===")
    print(f"  Total predicted:   {n_predicted:,} (cold-start in predictions: {n_cold_predicted:,})")
    print(f"  Users evaluated:   {len(eval_preds):,}/{len(eval_gt):,} ({coverage:.1%})")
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
