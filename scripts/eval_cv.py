"""
CV 窗口评估：加载已有 CV 缓存 + 已有模型，用正确的窗口偏移计算 MAP@12。

与 predict.py 的关键区别：GT 窗口随 cutoff 前移，与 CV 缓存一致。
之前 predict.py + HM_CV_CUTOFF_DAYS=7 的错误：GT 窗口未前移，评估了不同周的商品。

用法:
    python scripts/eval_cv.py                     # cutoff=7, 全量 GT 用户
    python scripts/eval_cv.py -w 14               # cutoff=14
    python scripts/eval_cv.py -w 7 -n 5000        # 5000 用户采样
"""
import sys, os, time, argparse, pathlib, gc

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import numpy as np
import polars as pl
from datetime import timedelta

from hm_recommender.config import (
    get_cache_dirs, OUTPUT_DIR, RANDOM_SEED, TOP_K,
    RECALL_CANDIDATE_LIMIT,
)
from hm_recommender.data import load_data, CustomerCleaner, ArticleCleaner, TransactionCleaner
from hm_recommender.data.loader import convert_customer_ids
from hm_recommender.models import LGBMRanker
from hm_recommender.evaluation import ground_truth_from_transactions, mapk
from hm_recommender.evaluation.cv_utils import (
    PerWindowFusion, load_feature_builder, load_user_id_map,
)
from hm_recommender.pipeline import _predict_loop, _cold_start_fill




def main():
    p = argparse.ArgumentParser(description="CV 窗口评估 (加载已有模型)")
    p.add_argument("--window", "-w", type=int, default=7, help="cutoff 天数 (default: 7)")
    p.add_argument("--users", "-n", type=int, default=None, help="评估用户数 (default: 全量)")
    p.add_argument("--rounds", "-r", type=int, default=1, help="评估轮数")
    args = p.parse_args()

    cutoff = args.window

    os.environ["HM_CV_CUTOFF_DAYS"] = str(cutoff)
    cache_dirs = get_cache_dirs(full=False)
    feat_store_dir = cache_dirs["feat_store_dir"]
    rec_cache_dir = cache_dirs["recall_cache_dir"]
    ch_cache_dir = cache_dirs["channel_cache_dir"]

    cv_model_dir = pathlib.Path(OUTPUT_DIR) / f"cache_cv/cutoff_{cutoff}d" / "model"
    model_path = str(cv_model_dir / "lgb_model.txt")

    assert pathlib.Path(model_path).exists(), f"CV 模型不存在: {model_path}"
    assert pathlib.Path(feat_store_dir, "misc.json").exists(), \
        f"Feature Store 不存在: {feat_store_dir}"
    assert pathlib.Path(rec_cache_dir, "recall_cands.parquet").exists(), \
        f"融合缓存不存在: {rec_cache_dir}"

    t0 = time.time()
    print(f"\n{'='*60}")
    print(f"CV 窗口评估: cutoff={cutoff}d")
    print(f"  模型: {model_path}")
    print(f"  Feature Store: {feat_store_dir}")
    print(f"  召回缓存: {rec_cache_dir}")
    print(f"{'='*60}")

    # ── 加载数据 ──
    articles, customers, transactions = load_data()

    str_to_int = load_user_id_map(ch_cache_dir, feat_store_dir)
    customers = convert_customer_ids(customers, str_to_int)
    transactions = convert_customer_ids(transactions, str_to_int)

    # ── ★ 关键：GT 窗口前移 cutoff 天 ──
    max_date = transactions["t_dat"].max()
    if cutoff > 0:
        max_date = max_date - timedelta(days=cutoff)
    valid_start = max_date - timedelta(days=7)
    valid_end = max_date

    history = transactions.filter(pl.col("t_dat") < valid_start)
    valid = transactions.filter(
        (pl.col("t_dat") >= valid_start) & (pl.col("t_dat") <= valid_end))
    del transactions

    print(f"  实际数据 max_date: {valid_end}")
    print(f"  验证期: {valid_start} ~ {valid_end}")
    print(f"  数据: history={history.height:,}, valid={valid.height:,}")

    # ── 清洗 ──
    cc = CustomerCleaner().fit(customers)
    ac = ArticleCleaner().fit(articles)
    tc = TransactionCleaner().fit(history)
    c_clean = cc.transform(customers)
    a_clean = ac.transform(articles)
    h_clean = tc.transform(history, filter_price=False)
    v_clean = tc.transform(valid, filter_price=False)
    del history

    gt = ground_truth_from_transactions(v_clean)
    gt_users = sorted(gt.keys())
    print(f"  验证期买家: {len(gt_users):,}")

    # ── 热门兜底 ──
    global_trending = (
        h_clean["article_id"].value_counts().head(max(RECALL_CANDIDATE_LIMIT, 12))["article_id"].to_list()
    )

    # ── Feature Builder ──
    feat_builder = load_feature_builder(feat_store_dir, a_clean, c_clean, h_clean)
    del a_clean, c_clean, h_clean

    # ── 加载已有 CV 模型 ──
    print(f"\n  加载模型: {model_path}")
    ranker = LGBMRanker()
    ranker.load(model_path)

    # ── 评估 ──
    eval_ids = sorted(gt_users)
    if args.users and args.users < len(eval_ids):
        rng = np.random.RandomState(RANDOM_SEED)
        eval_ids = sorted(rng.choice(eval_ids, size=args.users, replace=False).tolist())

    fusion = PerWindowFusion(rec_cache_dir, item_pop=global_trending)

    map_scores = []
    for rd in range(args.rounds):
        if args.rounds > 1:
            seed = RANDOM_SEED + rd
            rng = np.random.RandomState(seed)
            eval_ids = sorted(rng.choice(gt_users, size=min(args.users or len(gt_users), len(gt_users)),
                                         replace=False).tolist())

        submissions_list, total_pairs = _predict_loop(
            fusion, feat_builder, ranker, eval_ids, top_k=TOP_K)
        submissions_list = _cold_start_fill(
            submissions_list, customers, global_trending, fusion,
            top_k=TOP_K, target_users=set(eval_ids))

        preds = {}
        for s in submissions_list:
            preds[s["customer_id"]] = [int(a) for a in s["prediction"].split()]
        eval_gt = {u: gt[u] for u in eval_ids if u in gt}
        eval_preds = {u: p for u, p in preds.items() if u in eval_gt}
        map12 = round(mapk(eval_gt, eval_preds, k=12), 6)
        map_scores.append(map12)

        pop_preds = {u: global_trending[:12] for u in eval_gt}
        pop_map12 = round(mapk(eval_gt, pop_preds, k=12), 6)
        print(f"  MAP@12: {map12:.6f} (热门: {pop_map12:.6f})")

    if args.rounds > 1:
        mean_m = np.mean(map_scores)
        std_m = np.std(map_scores)
        print(f"\n  MAP@12: {mean_m:.6f} ± {std_m:.6f} ({args.rounds} rounds)")

    elapsed = time.time() - t0
    print(f"  总耗时: {elapsed:.0f}s")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
