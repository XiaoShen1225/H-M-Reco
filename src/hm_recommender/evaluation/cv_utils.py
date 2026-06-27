"""
CV 评估共享工具：PerWindowFusion + Feature Store 预加载。
eval_cv.py 和 eval_cross_window.py 共用。
"""
import os, pathlib, json
import polars as pl
import numpy as np

from hm_recommender.config import OUTPUT_DIR, VISUAL_BACKBONE
from hm_recommender.features import FeatureBuilder
from hm_recommender.recall.user_index import UserIndex
from hm_recommender.recall.visual_sim import get_visual_service


class PerWindowFusion:
    """从 per-window parquet 惰性读取融合缓存。"""

    def __init__(self, rec_cache_dir, item_pop=None):
        self._cands_lazy = pl.scan_parquet(os.path.join(rec_cache_dir, "recall_cands.parquet"))
        meta_path = os.path.join(rec_cache_dir, "recall_meta.parquet")
        self._meta_lazy = pl.scan_parquet(meta_path) if pathlib.Path(meta_path).exists() else None
        self._item_pop = item_pop or []

    def recall_channels_separately(self, user_ids, parallel=False):
        return {}

    def fuse_channel_results(self, channel_results, user_ids):
        """返回 Polars DataFrame (customer_id, article_id)，消灭 iter_rows 陷阱"""
        uid_min, uid_max = int(min(user_ids)), int(max(user_ids))
        filtered = self._cands_lazy.filter(
            (pl.col("customer_id") >= uid_min) & (pl.col("customer_id") <= uid_max)
        ).collect()
        # 范围过滤已含目标用户，explode 一次性展开 list 列（Polars 原生，无 Python 转换）
        return (
            filtered
            .explode("article_ids")
            .select(pl.col("customer_id"), pl.col("article_ids").alias("article_id").cast(pl.Int32))
        )

    def get_all_recall_meta(self, user_ids):
        if self._meta_lazy is None:
            return None
        uid_min, uid_max = int(min(user_ids)), int(max(user_ids))
        return (
            self._meta_lazy
            .filter((pl.col("customer_id") >= uid_min) & (pl.col("customer_id") <= uid_max))
            .select(pl.col("customer_id"), pl.col("article_id"),
                    pl.col("channel").alias("_ch"),
                    pl.col("channel_rank").fill_null(pl.col("rank")).alias("_cr"))
            .collect()
        )


def load_feature_builder(feat_store_dir, a_clean, c_clean, h_clean):
    """从缓存加载 FeatureBuilder，预加载所有表到内存。"""
    eval_cache_dir = str(pathlib.Path(OUTPUT_DIR) / "cache")
    visual_svc = get_visual_service(eval_cache_dir, backbone=VISUAL_BACKBONE)
    user_idx = UserIndex(h_clean)
    feat_builder = FeatureBuilder.from_cache(
        feat_store_dir, a_clean, c_clean, h_clean,
        visual_sim_service=visual_svc, user_index=user_idx)

    # 预加载 Feature Store 表到内存
    for name in ["user_feat", "user_price", "fav", "cust_profile", "user_season", "user_season_div"]:
        feat_builder._fs_paths.pop(name, None)
    uidt_path = os.path.join(feat_store_dir, "user_item_dates.parquet")
    if os.path.exists(uidt_path) and feat_builder._user_item_dates_df is None:
        feat_builder._user_item_dates_df = pl.read_parquet(uidt_path)
        feat_builder._fs_paths.pop("user_item_dates", None)
    if feat_builder._user_cat_flat_dir is not None:
        cat_dfs = []
        for cat in feat_builder._cat_cols:
            cat_path = os.path.join(feat_builder._user_cat_flat_dir, f"{cat}.parquet")
            if os.path.exists(cat_path):
                cat_dfs.append(pl.read_parquet(cat_path).with_columns(pl.lit(cat).alias("cat_col")))
        if cat_dfs:
            feat_builder._user_cat_flat_all = pl.concat(cat_dfs)
        feat_builder._user_cat_flat_dir = None
    else:
        feat_builder._user_cat_flat_all = None

    feat_builder._visual_sim = visual_svc
    feat_builder._user_index = user_idx
    feat_builder._visual_feature_names = ["vis_sim_max", "vis_sim_top3_mean", "vis_sim_latest"]
    feat_builder.feature_names_ = feat_builder._build_feature_names()
    return feat_builder


def load_user_id_map(ch_cache_dir, feat_store_dir):
    """加载 user_id 映射表。"""
    map_path = os.path.join(ch_cache_dir, "user_id_map.json")
    if not os.path.exists(map_path):
        map_path = os.path.join(feat_store_dir, "user_id_map.json")
    with open(map_path) as f:
        int_to_str = json.load(f)
    return {v: int(k) for k, v in int_to_str.items()}
