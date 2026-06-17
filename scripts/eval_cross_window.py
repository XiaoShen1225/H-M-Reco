"""
跨窗口泛化评估：CV 模型在不同时间窗口数据上的 MAP@12。

与 eval_cv.py 的区别：
- eval_cv.py：模型和数据用同一个 cutoff 窗口（同窗口评估）
- eval_cross_window.py：模型和数据用不同 cutoff（跨窗口泛化测试）

典型用例:
    python scripts/eval_cross_window.py                # CV模型(cutoff=7) + eval数据(cutoff=0)
    python scripts/eval_cross_window.py -m 7 -e 0      # 同上，显式指定
    python scripts/eval_cross_window.py -m 14 -e 0     # 两周前模型跨周泛化
    python scripts/eval_cross_window.py -m 7 -e 7      # 等效 eval_cv.py -w 7
    python scripts/eval_cross_window.py -m 7 -e 0 -n 5000 -r 3  # 5K用户×3轮

参数:
    -m, --model-cutoff: 模型训练窗口 (days before last week, default: 7)
    -e, --eval-cutoff:  评估数据窗口 (days before last week, default: 0)
    -n, --users:        评估用户数 (default: 5000)
    -r, --rounds:       评估轮数 (default: 3)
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


def _get_cache_for_cutoff(cutoff):
    """根据 cutoff 返回对应缓存路径。cutoff=0 使用标准 eval 缓存。"""
    if cutoff > 0:
        os.environ["HM_CV_CUTOFF_DAYS"] = str(cutoff)
    elif "HM_CV_CUTOFF_DAYS" in os.environ:
        del os.environ["HM_CV_CUTOFF_DAYS"]
    return get_cache_dirs(full=False)


def main():
    p = argparse.ArgumentParser(description="跨窗口泛化评估")
    p.add_argument("--model-cutoff", "-m", type=int, default=7,
                   help="模型训练窗口 cutoff 天数 (default: 7)")
    p.add_argument("--eval-cutoff", "-e", type=int, default=0,
                   help="评估数据窗口 cutoff 天数 (default: 0=实际最后7天)")
    p.add_argument("--users", "-n", type=int, default=5000, help="评估用户数 (default: 5000)")
    p.add_argument("--rounds", "-r", type=int, default=3, help="评估轮数 (default: 3)")
    args = p.parse_args()

    model_cutoff = args.model_cutoff
    eval_cutoff = args.eval_cutoff

    # ── 模型路径 ──
    model_path = str(pathlib.Path(OUTPUT_DIR) / f"cache_cv/cutoff_{model_cutoff}d"
                     / "model" / "lgb_model.txt")
    assert pathlib.Path(model_path).exists(), f"CV 模型不存在: {model_path}"

    # ── 评估数据缓存路径 ──
    eval_cache_dirs = _get_cache_for_cutoff(eval_cutoff)
    feat_store_dir = eval_cache_dirs["feat_store_dir"]
    rec_cache_dir = eval_cache_dirs["recall_cache_dir"]
    ch_cache_dir = eval_cache_dirs["channel_cache_dir"]

    assert pathlib.Path(feat_store_dir, "misc.json").exists(), \
        f"Feature Store 不存在: {feat_store_dir}"
    assert pathlib.Path(rec_cache_dir, "recall_cands.parquet").exists(), \
        f"融合缓存不存在: {rec_cache_dir}"

    t0 = time.time()
    is_cross = model_cutoff != eval_cutoff
    tag = "跨窗口" if is_cross else "同窗口"
    print(f"\n{'='*60}")
    print(f"{tag}评估: 模型 cutoff={model_cutoff}d → 数据 cutoff={eval_cutoff}d")
    print(f"  模型: {model_path}")
    print(f"  Feature Store: {feat_store_dir}")
    print(f"  召回缓存: {rec_cache_dir}")
    print(f"  用户采样: {args.users:,} × {args.rounds} 轮")
    print(f"{'='*60}")

    # ── 加载数据 ──
    articles, customers, transactions = load_data()
    str_to_int = load_user_id_map(ch_cache_dir, feat_store_dir)
    customers = convert_customer_ids(customers, str_to_int)
    transactions = convert_customer_ids(transactions, str_to_int)

    # ── GT 窗口偏移 eval_cutoff 天 ──
    max_date = transactions["t_dat"].max()
    if eval_cutoff > 0:
        max_date = max_date - timedelta(days=eval_cutoff)
    valid_start = max_date - timedelta(days=7)
    valid_end = max_date

    history = transactions.filter(pl.col("t_dat") < valid_start)
    valid = transactions.filter(
        (pl.col("t_dat") >= valid_start) & (pl.col("t_dat") <= valid_end))
    del transactions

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
        h_clean["article_id"].value_counts()
        .head(max(RECALL_CANDIDATE_LIMIT, 12))["article_id"].to_list()
    )

    # ── Feature Builder ──
    feat_builder = load_feature_builder(feat_store_dir, a_clean, c_clean, h_clean)
    del a_clean, c_clean, h_clean

    # ── 加载模型 ──
    print(f"\n  加载模型: {model_path}")
    ranker = LGBMRanker()
    ranker.load(model_path)

    # ── 融合 ──
    fusion = PerWindowFusion(rec_cache_dir, item_pop=global_trending)

    # ── 采样评估 ──
    n_users = min(args.users, len(gt_users))
    map_scores = []
    for rd in range(args.rounds):
        seed = RANDOM_SEED + rd
        rng = np.random.RandomState(seed)
        eval_ids = sorted(rng.choice(gt_users, size=n_users, replace=False).tolist())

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
        map_scores.append(map12)

        pop_preds = {u: global_trending[:12] for u in eval_gt}
        pop_map12 = round(mapk(eval_gt, pop_preds, k=12), 6)
        print(f"  Round {rd+1}: MAP@12 = {map12:.6f} (热门: {pop_map12:.6f})")

    mean_m = np.mean(map_scores)
    std_m = np.std(map_scores)
    gap_tag = ""
    if is_cross and model_cutoff == 7 and eval_cutoff == 0:
        # 标准跨窗口 gap: 对比同窗口 eval_cv.py -w 7 的结果
        gap_tag = " (跨窗口泛化 gap: 对比 eval_cv.py -w 7)"

    print(f"\n  跨窗口 MAP@12: {mean_m:.6f} ± {std_m:.6f} ({args.rounds} rounds){gap_tag}")

    elapsed = time.time() - t0
    print(f"  总耗时: {elapsed:.0f}s")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
