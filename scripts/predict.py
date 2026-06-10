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
import sys, os, time, argparse, pathlib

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
    p.add_argument("--resume-from", type=str, default=None,
                   help="从已有 parquet 恢复，跳过已完成用户")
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

    # 加载 int32→string 映射 (由 _base.py prepare_data 或 prepare_features.py 产出)
    import json
    MAP_PATH = os.path.join(cache_dirs["channel_cache_dir"], "user_id_map.json")
    if not os.path.exists(MAP_PATH):
        print("错误: 未找到 user_id_map.json，请先运行 run_recall.py")
        sys.exit(1)
    with open(MAP_PATH) as f:
        int_to_str = json.load(f)
    str_to_int = {v: int(k) for k, v in int_to_str.items()}
    print(f"  user_id 映射: {len(int_to_str):,} 条目")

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

    if args.eval_users or not args.full:
        eval_n = args.eval_users or 10000
        v_clean = tc.transform(valid, filter_price=False)
        gt = ground_truth_from_transactions(v_clean)
        all_gt_users = sorted(gt.keys())
        rng = np.random.RandomState(RANDOM_SEED)
        n_eval = min(eval_n, len(all_gt_users))
        # eval_ids 是 string，转为 int32 传给 _predict_loop
        eval_ids_str = sorted(rng.choice(all_gt_users, size=n_eval, replace=False).tolist())
        eval_ids = [str_to_int[u] for u in eval_ids_str if u in str_to_int]
        print(f"评估用户: {len(eval_ids):,} / {len(all_gt_users):,} (mapped to int32)")

        submissions_list, total_pairs = _predict_loop(
            fusion, feat_builder, ranker, eval_ids, top_k=TOP_K)
        submissions_list = _cold_start_fill(submissions_list, customers, history, fusion,
                                            top_k=TOP_K, target_users=set(eval_ids))

        # int32 → string 回映射，用于 GT 匹配
        preds = {}
        for s in submissions_list:
            uid_str = int_to_str.get(str(s["customer_id"]), str(s["customer_id"]))
            preds[uid_str] = [int(a) for a in s["prediction"].split()]
        eval_gt = {u: gt[u] for u in eval_ids_str if u in gt}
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
        # test.csv 也用 string customer_id
        test_sub = [{**s, "customer_id": int_to_str.get(str(s["customer_id"]), str(s["customer_id"]))}
                    for s in submissions_list]
        pl.DataFrame(test_sub).write_csv(test_path)
        print(f"test.csv: {test_path}")
        print(f"总耗时: {time.time()-t0:.0f}s")
    else:
        # 全量提交: string → int32 → _predict_loop → int32 → string
        all_users_str = transactions["customer_id"].unique().to_list()
        all_users = [str_to_int[u] for u in all_users_str if u in str_to_int]
        print(f"全量用户: {len(all_users):,} (mapped to int32)")

        # ── 恢复模式: 跳过已完成用户 ──
        prev_submissions = []
        if args.resume_from:
            if not pathlib.Path(args.resume_from).exists():
                print(f"错误: 恢复文件不存在: {args.resume_from}")
                sys.exit(1)
            prev_df = pl.read_parquet(args.resume_from).with_columns(
                pl.col("customer_id").cast(pl.Int32))
            completed = set(prev_df["customer_id"].to_list())
            all_users = [u for u in all_users if u not in completed]
            prev_submissions = prev_df.to_dicts()
            print(f"恢复模式: 跳过 {len(completed):,} 已完成用户, 剩余 {len(all_users):,}")

        submissions_list, total_pairs = _predict_loop(
            fusion, feat_builder, ranker, all_users, top_k=TOP_K)
        # 冷启动填充 target_users 用 int32 (仅对剩余用户)
        submissions_list = _cold_start_fill(submissions_list, customers, history, fusion,
                                            top_k=TOP_K, target_users=set(all_users))
        # 合并恢复的旧结果
        submissions_list = prev_submissions + submissions_list
        # int32 → string 回映射
        sub_list_str = [
            {**s, "customer_id": int_to_str.get(str(s["customer_id"]), str(s["customer_id"]))}
            for s in submissions_list
        ]
        sub_df = pl.DataFrame(sub_list_str)
        path = f"{OUTPUT_DIR}/Submission.csv"
        sub_df.write_csv(path)
        print(f"Submission: {path} ({len(sub_df):,} 用户)")
        print(f"总耗时: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
