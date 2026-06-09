"""模型训练入口: 仅从缓存读取 → 训练 LightGBM

前置条件:
    1. python scripts/run_recall.py      (召回缓存)
    2. python scripts/prepare_features.py (特征缓存)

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
    TRAIN_CHUNK_USERS,
)
from hm_recommender.data import load_data, CustomerCleaner, ArticleCleaner, TransactionCleaner
from hm_recommender.features import FeatureBuilder
from hm_recommender.models import TrainingSampleBuilder, LGBMRanker
from hm_recommender.pipeline import _simple_holdout_split
from hm_recommender.recall import MultiRecallFusion, UserIndex
from hm_recommender.experiment import ChannelRegistry


def train_submission(sample_frac=None, full=False):
    """Submission 模式: 简单 80/20 切分 → 训练 → 保存模型"""
    ensure_output_dir()
    cache_dirs = get_cache_dirs(full=full)
    feat_store_dir = cache_dirs["feat_store_dir"]

    # 验证缓存存在
    assert pathlib.Path(feat_store_dir, "misc.json").exists(), \
        "Feature Store 不存在，请先运行: python scripts/prepare_features.py"

    t0 = time.time()
    articles, customers, transactions = load_data(sample_frac=sample_frac)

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
    v_clean = tc.transform(valid, filter_price=False)

    print("加载 Feature Store ...")
    from hm_recommender.recall.visual_sim import get_visual_service
    visual_svc = get_visual_service(
        cache_dirs["cache_dir"], backbone=VISUAL_BACKBONE)
    user_idx = UserIndex(h_clean)
    feat_builder = FeatureBuilder.from_cache(
        feat_store_dir, a_clean, c_clean, h_clean,
        visual_sim_service=visual_svc, user_index=user_idx)

    print("加载召回融合 (共识排序) ...")
    ch_cache_dir = cache_dirs["channel_cache_dir"]
    assert pathlib.Path(ch_cache_dir).is_dir(), \
        f"通道缓存不存在: {ch_cache_dir}\n请先运行: python scripts/run_recall.py"
    registry = ChannelRegistry()
    fusion = MultiRecallFusion.from_channel_caches(
        ch_cache_dir, budgets=registry.get_budgets(), weights=registry.get_weights(),
        track_meta=True)

    print("构造训练样本 ...")
    sample_builder = TrainingSampleBuilder(fusion, feat_builder, v_clean)
    samples = sample_builder.build(chunk_users=TRAIN_CHUNK_USERS)
    train_df, valid_df = _simple_holdout_split(samples, valid)
    del samples

    print("训练 LightGBM ...")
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
