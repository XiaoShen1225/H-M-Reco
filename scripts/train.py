"""模型训练入口：时序隔离训练 + 验证

用法:
    python scripts/train.py                    # 时序切分训练
    python scripts/train.py -s 0.05           # 5% 采样快速验证
    python scripts/train.py --cv              # 五折交叉验证
"""
import sys, os, time, argparse, pathlib

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import numpy as np
import polars as pl
from hm_recommender.config import (
    get_cache_dirs, MODEL_PATH, OUTPUT_DIR, ensure_output_dir,
    TRAIN_CHUNK_USERS, RANDOM_SEED, LGB_ENSEMBLE_MODELS,
)
from hm_recommender.data import load_data, CustomerCleaner, ArticleCleaner, TransactionCleaner
from hm_recommender.data.loader import convert_customer_ids
from hm_recommender.models import TrainingSampleBuilder, LGBMRanker
from hm_recommender.evaluation.cv_utils import load_feature_builder, load_user_id_map


def _temporal_label_split(valid, train_frac=0.75):
    """按时序切分标签：验证周前 train_frac 天数 → 训练标签，剩余 → 验证标签。

    返回 (valid_train, valid_val, split_date)。
    valid_val 只保留在后期有购买的用户（模拟"预测未来"场景）。
    """
    valid_dates = sorted(valid["t_dat"].unique().to_list())
    n_dates = len(valid_dates)
    if n_dates < 2:
        return valid, None, None
    split_idx = max(1, int(n_dates * train_frac))
    split_date = valid_dates[split_idx - 1]

    valid_train = valid.filter(pl.col("t_dat") <= split_date)
    valid_late = valid.filter(pl.col("t_dat") > split_date)
    # 验证集只保留"后期有购买"的用户，模拟未来用户场景
    late_users = set(int(u) for u in valid_late["customer_id"].unique().to_list())
    valid_val = valid_late  # 只包含后期交易

    print(f"  时序标签切分: train={split_date}, "
          f"train_tx={len(valid_train):,}, val_tx={len(valid_val):,}, "
          f"val_users={len(late_users):,}")
    return valid_train, valid_val, split_date


def train(sample_frac=None):
    """时序隔离训练：验证周前 5 天 → 训练，后 2 天 → 验证"""
    ensure_output_dir()
    cache_dirs = get_cache_dirs(full=False)
    feat_store_dir = cache_dirs["feat_store_dir"]
    rec_cache_dir = cache_dirs["recall_cache_dir"]

    assert pathlib.Path(feat_store_dir, "misc.json").exists(), \
        "Feature Store 不存在，请先运行: python scripts/prepare_features.py"
    cands_path = os.path.join(rec_cache_dir, "recall_cands.parquet")
    meta_path = os.path.join(rec_cache_dir, "recall_meta.parquet")
    assert pathlib.Path(cands_path).exists(), \
        f"召回融合缓存不存在: {cands_path}\n请先运行: python scripts/fusion.py"

    t0 = time.time()
    articles, customers, transactions = load_data(sample_frac=sample_frac)

    # ── customer_id Utf8→Int32 ──
    str_to_int = load_user_id_map(cache_dirs["channel_cache_dir"], feat_store_dir)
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

    # ── 时序标签切分: 验证周前 75% 天数 → 训练标签，后 25% → 验证标签 ──
    valid_train, valid_val, split_date = _temporal_label_split(
        tc.transform(valid, filter_price=False), train_frac=0.75)

    print("加载 Feature Store ...")
    feat_builder = load_feature_builder(feat_store_dir, a_clean, c_clean, h_clean)

    print("加载预计算融合缓存 ...")
    cands_lazy = pl.scan_parquet(cands_path)
    meta_lazy = pl.scan_parquet(meta_path) if pathlib.Path(meta_path).exists() else None

    # ── 训练样本（时序隔离）──
    print("构造训练样本 (早期标签)...")
    train_builder = TrainingSampleBuilder(None, feat_builder, valid_train)
    train_samples = train_builder.build(
        chunk_users=TRAIN_CHUNK_USERS,
        cands_lazy=cands_lazy,
        meta_lazy=meta_lazy,
    )
    print(f"  训练样本: {train_samples.height:,} 行, "
          f"正={train_samples['label'].sum()}, "
          f"用户={train_samples['customer_id'].n_unique():,}")

    if valid_val is not None:
        print("构造验证样本 (后期标签)...")
        val_builder = TrainingSampleBuilder(None, feat_builder, valid_val)
        val_samples = val_builder.build(
            chunk_users=TRAIN_CHUNK_USERS,
            cands_lazy=cands_lazy,
            meta_lazy=meta_lazy,
        )
        print(f"  验证样本: {val_samples.height:,} 行, "
              f"正={val_samples['label'].sum()}, "
              f"用户={val_samples['customer_id'].n_unique():,}")
    else:
        val_samples = None

    ranker = LGBMRanker()
    eval_info = ranker.fit(train_samples, val_samples, n_models=LGB_ENSEMBLE_MODELS)
    for k in sorted(eval_info.keys()):
        v = eval_info[k]
        print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")

    ranker.save(MODEL_PATH)
    print(f"模型已保存: {MODEL_PATH}")
    print(f"总耗时: {time.time()-t0:.0f}s")
    return ranker, eval_info


def main():
    p = argparse.ArgumentParser(description="模型训练")
    p.add_argument("--sample", "-s", type=float, default=None, help="采样比例")
    p.add_argument("--cv", action="store_true", help="五折交叉验证")
    args = p.parse_args()

    if args.cv:
        from hm_recommender.pipeline import run_cross_validation
        result = run_cross_validation(sample_frac=args.sample)
        print(f"\nCV: NDCG={result['mean_ndcg']:.4f} MAP@12={result['mean_map12']:.4f}")
    else:
        train(sample_frac=args.sample)


if __name__ == "__main__":
    main()
