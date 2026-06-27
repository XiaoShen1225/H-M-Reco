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
from hm_recommender.data.loader import convert_customer_ids
from hm_recommender.recall.user_index import UserIndex
from hm_recommender.features import FeatureBuilder
from hm_recommender.models import LGBMRanker
from hm_recommender.pipeline import _predict_loop, _cold_start_fill
from hm_recommender.evaluation import ground_truth_from_transactions, mapk
from hm_recommender.evaluation.cv_utils import PerWindowFusion, load_feature_builder, load_user_id_map


def main():
    p = argparse.ArgumentParser(description="预测")
    p.add_argument("--eval-users", "-n", type=int, default=None, help="评估用户数（默认: 全量验证期买家 ~75K）")
    p.add_argument("--rounds", "-r", type=int, default=1, help="评估轮数（不同 seed，报告 mean±std）")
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

    # 加载用户 ID 映射
    str_to_int = load_user_id_map(cache_dirs["channel_cache_dir"], feat_store_dir)
    int_to_str = {v: k for k, v in str_to_int.items()}

    # ── customer_id Utf8→Int32 ──
    customers = convert_customer_ids(customers, str_to_int)
    transactions = convert_customer_ids(transactions, str_to_int)
    from datetime import timedelta
    max_date = transactions["t_dat"].max()
    valid_start = max_date - timedelta(days=7)
    history = transactions.filter(pl.col("t_dat") < valid_start)
    valid = transactions.filter(pl.col("t_dat") >= valid_start) if not args.full else None
    del transactions  # 释放原始 31M 行表 (~2.5 GB)

    cc = CustomerCleaner().fit(customers)
    ac = ArticleCleaner().fit(articles)
    tc = TransactionCleaner().fit(history)
    c_clean = cc.transform(customers)
    a_clean = ac.transform(articles)
    h_clean = tc.transform(history, filter_price=False)
    del history  # 释放未清洗的历史表

    print("加载 Feature Store ...")
    feat_builder = load_feature_builder(feat_store_dir, a_clean, c_clean, h_clean)

    # 冷启动兜底 trending
    global_trending = (
        h_clean["article_id"].value_counts().head(12)["article_id"].to_list()
    )
    del h_clean, a_clean, c_clean

    print("加载预计算融合缓存 ...", flush=True)
    fusion = PerWindowFusion(rec_cache_dir, item_pop=global_trending)

    print("加载模型 ...", flush=True)
    ranker = LGBMRanker()
    ranker.load(MODEL_PATH)

    # ONNX 加速 — 用 hummingbird (onnxmltools 在 Windows 上 ml_dtypes 兼容性差)
    onnx_path = str(pathlib.Path(OUTPUT_DIR) / "lgb_model.onnx")
    if not pathlib.Path(onnx_path).exists():
        try:
            ranker.export_onnx(onnx_path, use_onnxmltools=False)
        except Exception:
            try:
                ranker.export_onnx(onnx_path, use_onnxmltools=True)
            except Exception:
                pass
    try:
        ranker.load_onnx(onnx_path)
        print("  ONNX 推理加速已启用", flush=True)
    except Exception:
        print("  ONNX 不可用，回退原生 LightGBM", flush=True)

    if args.eval_users or not args.full:
        n_rounds = args.rounds
        v_clean = tc.transform(valid, filter_price=False)
        gt = ground_truth_from_transactions(v_clean)
        all_gt_users = sorted(gt.keys())
        if args.eval_users:
            n_eval = min(args.eval_users, len(all_gt_users))
        else:
            n_eval = len(all_gt_users)  # 默认全量验证期买家

        map_scores = []
        for rd in range(n_rounds):
            seed = RANDOM_SEED + rd
            rng = np.random.RandomState(seed)
            eval_ids = sorted(rng.choice(all_gt_users, size=n_eval, replace=False).tolist())
            if n_rounds > 1:
                print(f"\n--- Round {rd+1}/{n_rounds} (seed={seed}, {len(eval_ids):,} 用户) ---")

            submissions_list, total_pairs = _predict_loop(
                fusion, feat_builder, ranker, eval_ids, top_k=TOP_K)
            submissions_list = _cold_start_fill(submissions_list, customers, global_trending, fusion,
                                                top_k=TOP_K, target_users=set(eval_ids))

            preds = {}
            for s in submissions_list:
                preds[s["customer_id"]] = [int(a) for a in s["prediction"].split()]
            eval_gt = {u: gt[u] for u in eval_ids if u in gt}
            eval_preds = {u: p for u, p in preds.items() if u in eval_gt}
            map12 = round(mapk(eval_gt, eval_preds, k=12), 6)
            map_scores.append(map12)

            if n_rounds == 1:
                popular_fallback = fusion._item_pop[:12] if fusion._item_pop else []
                if popular_fallback:
                    pop_preds = {u: popular_fallback for u in eval_gt}
                    pop_map12 = round(mapk(eval_gt, pop_preds, k=12), 6)
                    print(f"MAP@12: {map12:.6f} (热门 baseline: {pop_map12:.6f})")
                else:
                    print(f"MAP@12: {map12:.6f}")

        if n_rounds > 1:
            mean_m = np.mean(map_scores)
            std_m = np.std(map_scores)
            print(f"\nMAP@12: {mean_m:.6f} ± {std_m:.6f} ({n_rounds} rounds)")
            print(f"  scores: {[f'{s:.6f}' for s in map_scores]}")

        # 最后一轮的结果写 test.csv
        test_path = f"{OUTPUT_DIR}/test.csv"
        test_sub = [{**s, "customer_id": int_to_str.get(str(s["customer_id"]), str(s["customer_id"]))}
                    for s in submissions_list]
        pl.DataFrame(test_sub).write_csv(test_path)
        print(f"test.csv: {test_path}")
        print(f"总耗时: {time.time()-t0:.0f}s")
    else:
        # 全量提交: 使用 customers 表确保覆盖所有用户（含无购买记录的冷启动用户）
        print("  获取全量用户列表...", flush=True)
        # numpy 数组避免 1.37M Python int 对象的内存碎片
        # 保持 customer_id 升序，确保范围过滤 predicate pushdown 有效 (R116)
        all_users = sorted(int(u) for u in customers["customer_id"].unique().to_list())
        print(f"  → {len(all_users):,} 用户", flush=True)
        print(f"全量用户: {len(all_users):,}", flush=True)

        # ── 恢复模式: 跳过已完成用户 ──
        prev_submissions = []
        if args.resume_from:
            if not pathlib.Path(args.resume_from).exists():
                print(f"错误: 恢复文件不存在: {args.resume_from}")
                sys.exit(1)
            prev_df = pl.read_parquet(args.resume_from)
            # resume 文件可能是 string customer_id，用 str_to_int 转 Int32
            prev_df = prev_df.with_columns(
                pl.col("customer_id").replace_strict(str_to_int).cast(pl.Int32))
            completed = set(prev_df["customer_id"].to_list())
            all_users = [u for u in all_users if u not in completed]
            prev_submissions = prev_df.to_dicts()
            print(f"恢复模式: 跳过 {len(completed):,} 已完成用户, 剩余 {len(all_users):,}")

        # 强制回收 Polars mimalloc 内存池 + Windows 工作集
        import gc as _gc, ctypes as _ct
        _gc.collect()
        try:
            _ct.windll.psapi.EmptyWorkingSet(_ct.windll.kernel32.GetCurrentProcess())
        except Exception:
            pass
        print("  进入 predict loop...", flush=True)
        submissions_list, total_pairs = _predict_loop(
            fusion, feat_builder, ranker, all_users, top_k=TOP_K)
        print(f"  predict loop 完成, {len(submissions_list):,} 用户", flush=True)
        # 冷启动填充 target_users 用 int32 (仅对剩余用户)
        submissions_list = _cold_start_fill(submissions_list, customers, global_trending, fusion,
                                            top_k=TOP_K, target_users=set(all_users))
        # 合并恢复的旧结果
        submissions_list = prev_submissions + submissions_list
        # int32 → string 回映射
        sub_list_str = [
            {**s, "customer_id": int_to_str.get(str(s["customer_id"]), str(s["customer_id"]))}
            for s in submissions_list
        ]
        sub_df = pl.DataFrame(sub_list_str)
        # checkpoint: 先写 parquet（容错），再写 CSV（Kaggle 格式）
        ckpt_path = f"{OUTPUT_DIR}/Submission.parquet"
        sub_df.write_parquet(ckpt_path)
        path = f"{OUTPUT_DIR}/Submission.csv"
        sub_df.write_csv(path)
        print(f"Submission: {path} ({len(sub_df):,} 用户)")
        print(f"总耗时: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
