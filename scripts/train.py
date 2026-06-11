"""模型训练入口: 仅从缓存读取 → 训练 LightGBM

前置条件:
    1. python scripts/run_recall.py      (召回缓存)
    2. python scripts/fusion.py           (融合缓存)
    3. python scripts/prepare_features.py (特征缓存)

用法:
    python scripts/train.py                    # 全量训练
    python scripts/train.py -s 0.05           # 5% 采样快速验证
    python scripts/train.py --cv              # 五折交叉验证
    python scripts/train.py --full            # 生产模式: 从 cache_full/ 读取
"""
import sys, os, time, argparse, pathlib

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import polars as pl
from hm_recommender.config import (
    get_cache_dirs, MODEL_PATH, OUTPUT_DIR, ensure_output_dir, VISUAL_BACKBONE,
    TRAIN_CHUNK_USERS, VALID_SPLIT_RATIO, RANDOM_SEED,
)
from hm_recommender.data import load_data, CustomerCleaner, ArticleCleaner, TransactionCleaner
from hm_recommender.data.loader import build_user_id_mapping, convert_customer_ids
from hm_recommender.features import FeatureBuilder
from hm_recommender.models import TrainingSampleBuilder, LGBMRanker
from hm_recommender.recall import UserIndex


def train_submission(sample_frac=None, full=False):
    """Submission 模式: 简单 80/20 切分 → 训练 → 保存模型"""
    ensure_output_dir()
    cache_dirs = get_cache_dirs(full=full)
    feat_store_dir = cache_dirs["feat_store_dir"]
    rec_cache_dir = cache_dirs["recall_cache_dir"]

    # 验证缓存存在
    assert pathlib.Path(feat_store_dir, "misc.json").exists(), \
        "Feature Store 不存在，请先运行: python scripts/prepare_features.py"
    cands_path = os.path.join(rec_cache_dir, "recall_cands.parquet")
    meta_path = os.path.join(rec_cache_dir, "recall_meta.parquet")
    assert pathlib.Path(cands_path).exists(), \
        f"召回融合缓存不存在: {cands_path}\n请先运行: python scripts/fusion.py"

    t0 = time.time()
    articles, customers, transactions = load_data(sample_frac=sample_frac)

    # ── customer_id Utf8→Int32 (与 predict.py 保持一致) ──
    import json
    map_path = os.path.join(cache_dirs["channel_cache_dir"], "user_id_map.json")
    if not os.path.exists(map_path):
        map_path = os.path.join(feat_store_dir, "user_id_map.json")
    with open(map_path) as f:
        int_to_str = json.load(f)
    str_to_int = {v: int(k) for k, v in int_to_str.items()}
    customers = convert_customer_ids(customers, str_to_int)
    transactions = convert_customer_ids(transactions, str_to_int)

    from datetime import timedelta
    max_date = transactions["t_dat"].max()
    valid_start = max_date - timedelta(days=7)
    history = transactions.filter(pl.col("t_dat") < valid_start)
    valid = transactions.filter(pl.col("t_dat") >= valid_start)
    del transactions

    cc = CustomerCleaner().fit(customers)
    ac = ArticleCleaner().fit(articles)
    tc = TransactionCleaner().fit(history)
    c_clean = cc.transform(customers)
    a_clean = ac.transform(articles)
    h_clean = tc.transform(history, filter_price=False)
    v_clean = tc.transform(valid, filter_price=False)

    print("加载 Feature Store ...")
    from hm_recommender.recall.visual_sim import get_visual_service
    visual_svc = get_visual_service(
        cache_dirs["cache_dir"], backbone=VISUAL_BACKBONE)
    user_idx = UserIndex(h_clean)
    feat_builder = FeatureBuilder.from_cache(
        feat_store_dir, a_clean, c_clean, h_clean,
        visual_sim_service=visual_svc, user_index=user_idx)

    # ── 预加载 Feature Store 表到内存 (与 predict.py 一致) ──
    for _name in ["user_feat", "user_price", "fav", "cust_profile", "user_season", "user_season_div"]:
        feat_builder._fs_paths.pop(_name, None)
    _uidt_path = os.path.join(feat_store_dir, "user_item_dates.parquet")
    if os.path.exists(_uidt_path) and feat_builder._user_item_dates_df is None:
        feat_builder._user_item_dates_df = pl.read_parquet(_uidt_path)
        feat_builder._fs_paths.pop("user_item_dates", None)
    if feat_builder._user_cat_flat_dir is not None:
        _cat_dfs = []
        for _cat in feat_builder._cat_cols:
            _cat_path = os.path.join(feat_builder._user_cat_flat_dir, f"{_cat}.parquet")
            if os.path.exists(_cat_path):
                _cat_dfs.append(pl.read_parquet(_cat_path).with_columns(pl.lit(_cat).alias("cat_col")))
        if _cat_dfs:
            feat_builder._user_cat_flat_all = pl.concat(_cat_dfs)
        feat_builder._user_cat_flat_dir = None
    else:
        feat_builder._user_cat_flat_all = None
    feat_builder._visual_sim = visual_svc
    feat_builder._user_index = user_idx
    feat_builder._visual_feature_names = ["vis_sim_max", "vis_sim_top3_mean", "vis_sim_latest"]
    feat_builder.feature_names_ = feat_builder._build_feature_names()

    print("加载预计算融合缓存 ...")
    cands_lazy = pl.scan_parquet(cands_path)
    meta_lazy = pl.scan_parquet(meta_path) if pathlib.Path(meta_path).exists() else None

    print("构造训练样本 ...")
    sample_builder = TrainingSampleBuilder(None, feat_builder, v_clean)
    samples = sample_builder.build(
        chunk_users=TRAIN_CHUNK_USERS,
        cands_lazy=cands_lazy,
        meta_lazy=meta_lazy,
    )

    # 用户级 train/valid split
    import numpy as np
    all_uids = samples["customer_id"].unique().to_list()
    rng = np.random.RandomState(RANDOM_SEED)
    rng.shuffle(all_uids)
    n_valid = int(len(all_uids) * VALID_SPLIT_RATIO)
    valid_users = set(all_uids[:n_valid])
    train_users = set(all_uids[n_valid:])

    train_df = samples.filter(pl.col("customer_id").is_in(train_users))
    valid_df = samples.filter(pl.col("customer_id").is_in(valid_users))
    print(f"训练 {len(train_users):,} 用户 ({train_df.height:,} 样本), "
          f"验证 {len(valid_users):,} 用户 ({valid_df.height:,} 样本)")

    ranker = LGBMRanker()
    eval_info = ranker.fit(train_df, valid_df)
    for k in sorted(eval_info.keys()):
        print(f"  {k}: {eval_info[k]:.6f}" if isinstance(eval_info[k], float) else f"  {k}: {eval_info[k]}")

    ranker.save(MODEL_PATH)
    print(f"模型已保存: {MODEL_PATH}")
    print(f"总耗时: {time.time()-t0:.0f}s")
    return ranker, eval_info


def main():
    p = argparse.ArgumentParser(description="模型训练")
    p.add_argument("--sample", "-s", type=float, default=None, help="采样比例")
    p.add_argument("--cv", action="store_true", help="五折交叉验证")
    p.add_argument("--full", action="store_true", help="生产模式: 从 cache_full/ 读取")
    args = p.parse_args()

    if args.cv:
        from hm_recommender.pipeline import run_cross_validation
        result = run_cross_validation(sample_frac=args.sample)
        print(f"\nCV: NDCG={result['mean_ndcg']:.4f} MAP@12={result['mean_map12']:.4f}")
    else:
        train_submission(sample_frac=args.sample, full=args.full)


if __name__ == "__main__":
    main()
