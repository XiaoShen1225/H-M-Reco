"""特征预计算入口: 构建 FeatureBuilder → 写入 Feature Store

用法:
    python scripts/prepare_features.py              # 全量数据
    python scripts/prepare_features.py -s 0.05      # 5% 采样
    python scripts/prepare_features.py --force      # 强制重建
    python scripts/prepare_features.py --full       # 生产模式: 写入 cache_full/
"""
import sys, os, time, argparse, pathlib
import polars as pl

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.config import get_cache_dirs, ensure_output_dir
from hm_recommender.data import load_data, CustomerCleaner, ArticleCleaner, TransactionCleaner
from hm_recommender.data.loader import build_user_id_mapping, convert_customer_ids
from hm_recommender.features import FeatureBuilder


def main():
    p = argparse.ArgumentParser(description="特征预计算")
    p.add_argument("--sample", "-s", type=float, default=None, help="采样比例")
    p.add_argument("--force", "-f", action="store_true", help="强制重建 Feature Store")
    p.add_argument("--full", action="store_true", help="生产模式: 全量数据")
    args = p.parse_args()

    ensure_output_dir()
    cache_dirs = get_cache_dirs(full=args.full)
    feat_store_dir = cache_dirs["feat_store_dir"]
    feat_misc = pathlib.Path(feat_store_dir) / "misc.json"

    if feat_misc.exists() and not args.force:
        print(f"Feature Store 已存在: {feat_store_dir} (--force 强制重建)")
        return

    t0 = time.time()
    print("加载数据...")
    articles, customers, transactions = load_data(sample_frac=args.sample)

    # ── customer_id Utf8→Int32: 一次性转换，下游全链路 Int32 ──
    pathlib.Path(feat_store_dir).mkdir(parents=True, exist_ok=True)
    int_to_str, str_to_int = build_user_id_mapping(customers, save_dir=feat_store_dir)
    customers = convert_customer_ids(customers, str_to_int)
    transactions = convert_customer_ids(transactions, str_to_int)

    print("清洗数据...")
    cc = CustomerCleaner().fit(customers)
    ac = ArticleCleaner().fit(articles)
    c_clean = cc.transform(customers)
    a_clean = ac.transform(articles)

    max_date = transactions["t_dat"].max()
    from datetime import timedelta
    # HM_CV_CUTOFF_DAYS: CV 滑动窗口 max_date 前移
    _cv_cutoff = os.environ.get("HM_CV_CUTOFF_DAYS")
    if _cv_cutoff is not None:
        max_date = max_date - timedelta(days=int(_cv_cutoff))
    valid_start = max_date - timedelta(days=7)
    history = transactions.filter(pl.col("t_dat") < valid_start)

    tc = TransactionCleaner().fit(history)
    h_clean = tc.transform(history, filter_price=False)

    print("构建 FeatureBuilder (预计算所有特征)...")
    feat_builder = FeatureBuilder(a_clean, c_clean, h_clean, store_dir=feat_store_dir)
    feat_builder.save_precomputed(feat_store_dir)

    print(f"\nFeature Store 已保存: {feat_store_dir}")
    print(f"特征列: {len(feat_builder.feature_names_)} 个")
    print(f"总耗时: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
