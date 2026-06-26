"""跨窗口泛化评估：用 cutoff=70d 训练的模型预测其他窗口

用法:
    python scripts/cross_window_eval.py -n 5000
"""
import sys, os, time, argparse, pathlib, gc
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import numpy as np
import polars as pl

from hm_recommender.config import OUTPUT_DIR, RANDOM_SEED, TOP_K, ensure_output_dir
from hm_recommender.data import load_data, CustomerCleaner, ArticleCleaner, TransactionCleaner
from hm_recommender.data.loader import convert_customer_ids
from hm_recommender.models import LGBMRanker
from hm_recommender.pipeline import _predict_loop, _cold_start_fill
from hm_recommender.evaluation import ground_truth_from_transactions, mapk
from hm_recommender.evaluation.cv_utils import PerWindowFusion, load_feature_builder, load_user_id_map

MODEL_CUTOFF = 70
EVAL_CUTOFFS = [14, 7]


def eval_one_window(cutoff, ranker, articles, customers):
    """用外部模型评估单个窗口的 MAP@12"""
    max_date = transactions_raw["t_dat"].max()
    w_max_date = max_date - pl.duration(days=cutoff) if cutoff > 0 else max_date
    valid_start = w_max_date - pl.duration(days=7)

    history = transactions_raw.filter(pl.col("t_dat") < valid_start)
    valid_tx = transactions_raw.filter(
        (pl.col("t_dat") >= valid_start) & (pl.col("t_dat") <= w_max_date))

    tc = TransactionCleaner().fit(history)
    h_clean = tc.transform(history, filter_price=False)
    valid_clean = tc.transform(valid_tx, filter_price=False)

    gt = ground_truth_from_transactions(valid_clean)
    gt_users = sorted(gt.keys())
    print(f"  验证期: {valid_start} ~ {w_max_date}, 买家: {len(gt_users):,}")

    # 加载特征
    feat_store_dir = os.path.join(
        BASE, "output", "cache_cv", f"cutoff_{cutoff}d", "features")
    feat_builder = load_feature_builder(feat_store_dir, articles, customers, h_clean)

    # 召回
    rec_cache_dir = os.path.join(
        BASE, "output", "cache_cv", f"cutoff_{cutoff}d", "recall")
    trending_path = os.path.join(rec_cache_dir, "trending.parquet")
    global_trending = (pl.read_parquet(trending_path)["article_id"]
                       .head(TOP_K).cast(pl.Int32).to_list()
                       if os.path.exists(trending_path) else [])

    fusion = PerWindowFusion(rec_cache_dir, item_pop=global_trending)

    # 评估用户
    rng = np.random.RandomState(RANDOM_SEED)
    eval_ids = sorted(
        rng.choice(gt_users, size=min(N_EVAL, len(gt_users)), replace=False).tolist())

    submissions_list, _ = _predict_loop(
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

    pop_preds = {u: global_trending[:12] for u in eval_gt}
    pop_map12 = round(mapk(eval_gt, pop_preds, k=12), 6)

    del feat_builder, fusion, gt, h_clean, valid_clean, history, valid_tx
    gc.collect()
    return map12, pop_map12


def main():
    global transactions_raw, N_EVAL
    p = argparse.ArgumentParser()
    p.add_argument("--eval-users", "-n", type=int, default=5000)
    args = p.parse_args()
    N_EVAL = args.eval_users

    ensure_output_dir()

    # 加载数据
    print("加载数据...")
    articles_raw, customers_raw, transactions_raw = load_data()

    # ID 映射
    eval_ch_dir = os.path.join(BASE, "output", "cache", "recall_channels")
    eval_fs_dir = os.path.join(BASE, "output", "cache", "features")
    str_to_int = load_user_id_map(eval_ch_dir, eval_fs_dir)

    customers = convert_customer_ids(customers_raw, str_to_int)
    transactions_raw = convert_customer_ids(transactions_raw, str_to_int)
    del customers_raw

    cc = CustomerCleaner().fit(customers)
    ac = ArticleCleaner().fit(articles_raw)
    c_clean = cc.transform(customers)
    a_clean = ac.transform(articles_raw)

    # 加载 70d 模型
    model_path = os.path.join(
        BASE, "output", "cache_cv", f"cutoff_{MODEL_CUTOFF}d", "model", "lgb_model.txt")
    print(f"\n加载模型: {model_path}")
    ranker = LGBMRanker().load(model_path)

    # 逐窗口评估
    print(f"\n{'='*50}")
    print(f"模型: cutoff={MODEL_CUTOFF}d → 评估窗口: {EVAL_CUTOFFS}")
    print(f"每窗口 {N_EVAL:,} 用户, 等跨度 21 天")
    print(f"{'='*50}")

    results = []
    for cutoff in EVAL_CUTOFFS:
        t0 = time.time()
        print(f"\n--- cutoff={cutoff}d ---")
        map12, pop12 = eval_one_window(cutoff, ranker, a_clean, c_clean)
        elapsed = time.time() - t0
        print(f"  MAP@12: {map12:.6f} (热门: {pop12:.6f}) | {elapsed:.0f}s")
        results.append({"cutoff": cutoff, "map12": map12, "pop_map12": pop12})

    # 汇总
    print(f"\n{'='*50}")
    print(f"跨窗口泛化评估汇总 (模型训练窗口: cutoff={MODEL_CUTOFF}d)")
    print(f"{'='*50}")
    map_vals = []
    for r in results:
        delta = MODEL_CUTOFF - r["cutoff"]
        map_vals.append(r["map12"])
        print(f"  +{delta:>2}d  → cutoff={r['cutoff']:>3}d: "
              f"MAP@12={r['map12']:.6f}  (热门 baseline={r['pop_map12']:.6f})")

    if len(map_vals) > 1:
        decay = map_vals[0] - map_vals[-1]
        rel_decay = decay / map_vals[0] * 100 if map_vals[0] > 0 else 0
        print(f"\n泛化衰减: {map_vals[0]:.6f} → {map_vals[-1]:.6f} "
              f"(-{decay:.6f}, -{rel_decay:.1f}%)")


if __name__ == "__main__":
    main()
