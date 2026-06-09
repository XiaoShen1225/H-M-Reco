"""预测入口: 从缓存加载召回+特征+模型 → 生成预测

前置条件:
    1. python scripts/run_recall.py          (召回缓存)
    2. python scripts/prepare_features.py     (特征缓存)
    3. python scripts/train.py                (模型训练)

用法:
    python scripts/predict.py                    # 全量 Submission
    python scripts/predict.py -n 5000            # 评估 5000 用户
    python scripts/predict.py --full             # 全量 137 万用户
"""
import sys, os, time, argparse, pathlib, pickle

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import numpy as np
import polars as pl
from hm_recommender.config import (
    get_cache_dirs, MODEL_PATH, OUTPUT_DIR, RANDOM_SEED, TOP_K, ensure_output_dir,
    VISUAL_BACKBONE,
)
from hm_recommender.data import load_data, CustomerCleaner, ArticleCleaner, TransactionCleaner
from hm_recommender.recall import MultiRecallFusion, UserIndex
from hm_recommender.features import FeatureBuilder
from hm_recommender.models import LGBMRanker
from hm_recommender.pipeline import _predict_loop, _cold_start_fill
from hm_recommender.evaluation import ground_truth_from_transactions, mapk


def main():
    p = argparse.ArgumentParser(description="预测")
    p.add_argument("--eval-users", "-n", type=int, default=None, help="评估用户数")
    p.add_argument("--full", action="store_true", help="全量提交模式")
    args = p.parse_args()

    ensure_output_dir()
    cache_dirs = get_cache_dirs(full=args.full)
    feat_store_dir = cache_dirs["feat_store_dir"]
    rec_cache_dir = cache_dirs["recall_cache_dir"]

    # 验证缓存存在
    assert pathlib.Path(rec_cache_dir, "recall_cands.parquet").exists(), \
        "召回缓存不存在，请先运行: python scripts/run_recall.py"
    assert pathlib.Path(feat_store_dir, "misc.json").exists(), \
        "Feature Store 不存在，请先运行: python scripts/prepare_features.py"
    assert pathlib.Path(MODEL_PATH).exists(), \
        "模型不存在，请先运行: python scripts/train.py"

    t0 = time.time()
    articles, customers, transactions = load_data()

    from datetime import timedelta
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

    print("加载 Feature Store ...")
    feat_builder = FeatureBuilder.from_cache(feat_store_dir, a_clean, c_clean, h_clean)
    # 注入视觉相似度服务（与训练时保持一致）
    from hm_recommender.recall.visual_sim import get_visual_service
    visual_svc = get_visual_service(
        cache_dirs["cache_dir"], backbone=VISUAL_BACKBONE)
    user_idx = UserIndex(h_clean)
    feat_builder._visual_sim = visual_svc
    feat_builder._user_index = user_idx
    feat_builder._visual_feature_names = ["vis_sim_max", "vis_sim_top3_mean", "vis_sim_latest"]
    feat_builder.feature_names_ = feat_builder._build_feature_names()

    print("加载召回缓存 + 构建 Fusion (lazy) ...")
    from hm_recommender.experiment import ChannelRegistry
    ch_cache_dir = cache_dirs["channel_cache_dir"]
    budgets = ChannelRegistry().get_budgets()
    weights = ChannelRegistry().get_weights()
    fusion = MultiRecallFusion.from_channel_caches(
        ch_cache_dir, budgets=budgets, weights=weights, track_meta=True)

    print("加载模型 ...")
    ranker = LGBMRanker()
    ranker.load(MODEL_PATH)

    # ONNX 加速
    onnx_path = str(pathlib.Path(OUTPUT_DIR) / "lgb_model.onnx")
    try:
        ranker.export_onnx(onnx_path)
        ranker.load_onnx(onnx_path)
        print("  ONNX 推理加速已启用")
    except (ImportError, ModuleNotFoundError):
        pass

    # 加载逐通道重排器（已有模型）
    channel_rerankers = {}
    reranker_dir = os.path.join(cache_dirs["channel_state_dir"], "reranker")
    for ch in ChannelRegistry().enabled_names():
        path = os.path.join(reranker_dir, f"{ch}_reranker_v2.pkl")
        if os.path.exists(path):
            with open(path, "rb") as f:
                channel_rerankers[ch] = pickle.load(f)
    if channel_rerankers:
        print(f"  已加载 {len(channel_rerankers)} 个重排器")
    else:
        print(f"  未找到重排器模型，跳过重排阶段 (reranker_dir={reranker_dir})")

    if args.eval_users or not args.full:
        eval_n = args.eval_users or 10000
        v_clean = tc.transform(valid, filter_price=False)
        gt = ground_truth_from_transactions(v_clean)
        all_gt_users = sorted(gt.keys())
        rng = np.random.RandomState(RANDOM_SEED)
        n_eval = min(eval_n, len(all_gt_users))
        eval_ids = sorted(rng.choice(all_gt_users, size=n_eval, replace=False).tolist())
        print(f"评估用户: {n_eval:,} / {len(all_gt_users):,}")

        submissions_list, total_pairs = _predict_loop(
            fusion, feat_builder, ranker, eval_ids, top_k=TOP_K,
            channel_rerankers=channel_rerankers)
        submissions_list = _cold_start_fill(submissions_list, customers, history, fusion,
                                            top_k=TOP_K, target_users=set(eval_ids))

        preds = {}
        for s in submissions_list:
            preds[s["customer_id"]] = [int(a) for a in s["prediction"].split()]
        eval_gt = {u: gt[u] for u in eval_ids if u in gt}
        eval_preds = {u: p for u, p in preds.items() if u in eval_gt}
        map12 = round(mapk(eval_gt, eval_preds, k=12), 6)

        popular_fallback = fusion._item_pop[:12] if fusion._item_pop else []
        if popular_fallback:
            pop_preds = {u: popular_fallback for u in eval_gt}
            pop_map12 = round(mapk(eval_gt, pop_preds, k=12), 6)
            print(f"MAP@12: {map12:.6f} (热门 baseline: {pop_map12:.6f})")
        else:
            print(f"MAP@12: {map12:.6f}")

        test_path = f"{OUTPUT_DIR}/test.csv"
        pl.DataFrame(submissions_list).write_csv(test_path)
        print(f"test.csv: {test_path}")
        print(f"总耗时: {time.time()-t0:.0f}s")
    else:
        all_users = transactions["customer_id"].unique().to_list()
        submissions_list, total_pairs = _predict_loop(
            fusion, feat_builder, ranker, all_users, top_k=TOP_K,
            channel_rerankers=channel_rerankers)
        submissions_list = _cold_start_fill(submissions_list, customers, history, fusion, top_k=TOP_K)
        sub_df = pl.DataFrame(submissions_list)
        path = f"{OUTPUT_DIR}/Submission.csv"
        sub_df.write_csv(path)
        print(f"Submission: {path} ({len(sub_df):,} 用户)")
        print(f"总耗时: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
