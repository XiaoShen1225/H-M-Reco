"""
特征构建器（Stage 2: 排序）— Polars 后端 + Feature Store (Parquet 磁盘缓存)
来源: hm_recommender_analysis.ipynb cell-9, midterm_overview.md 51维特征体系

Feature Store 架构：
  - 商品级表（~10 万行）→ 常驻内存（~30 MB）
  - 用户级表（~137 万行）→ 写入排序 Parquet，build_pair_features 时按 batch 谓词下推读取
"""
import warnings
import json
import pickle
import os
import pathlib
from datetime import timedelta
import numpy as np
import polars as pl
from sklearn.base import BaseEstimator, TransformerMixin
from .utils import get_logger
from .config import DROPPED_FEATURES, RECALL_CANDIDATE_LIMIT, OUTPUT_DIR

logger = get_logger(__name__)


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """为 (user, item) 对构建特征矩阵"""

    def __init__(self, articles=None, customers=None, history=None, store_dir=None,
                 visual_sim_service=None, user_index=None):
        self.articles = articles
        self.customers = customers
        self.history = history
        self._store_dir = store_dir  # Feature Store Parquet 缓存目录

        self._item_stats = None
        self._user_stats = None
        self._fav_map = None
        self._type_code_map = None
        self._cust_code_map = None
        self._global_stats = None
        self._article_price_map = None
        self._user_avg_price_map = None
        self._article_attr_map = None
        self.feature_names_ = None
        # join-ready DataFrames (替代 map_elements)
        self._article_price_df = None
        self._user_price_df = None
        self._fav_df = None
        self._article_attr_df = None
        self._article_code_df = None
        self._cust_profile_df = None
        # 用户-品类交互
        self._user_cat_df = None
        self._user_cat_flat_df = None  # 展平后 (customer_id, cat_col, cat_value, cnt)
        self._cat_cols = []
        # 廉价特征重排 lookup 缓存
        self._cheap_item_lookup = None
        self._cheap_user_lookup = None
        # 季节特征
        self._item_season_df = None
        self._user_season_df = None
        self._user_season_div_df = None
        self._current_season = None
        self._season_features = {"enabled": False}
        # 复购特征
        self._user_item_last_date = None  # {user_id: {article_id: last_date}}
        self._user_item_dates_df = None   # join-ready DF
        # 用户特征宽表（合并 5 个用户侧表，一次 join 替代 5 次）
        self._user_feat_df = None
        # 商品特征宽表（合并 4 个商品侧表，一次 join 替代 4 次）
        self._article_feat_df = None
        # 召回通道来源特征
        from .experiment import ChannelRegistry
        _ch_names = ChannelRegistry().enabled_names()
        self._recall_feature_names = [
            f"recall_channel_{ch}" for ch in _ch_names
        ] + ["recall_channel_rank_norm"]
        # 视觉相似度特征
        self._visual_sim = visual_sim_service
        self._user_index = user_index  # UserIndex instance (get_items(str_uid) → np.array)
        self._visual_feature_names = ["vis_sim_max", "vis_sim_top3_mean", "vis_sim_latest"] \
            if visual_sim_service is not None and user_index is not None else []
        # Feature Store: Parquet 文件路径（大型用户级表）
        self._fs_paths = {}
        # 展平品类表（默认 None，from_cache 或 _precompute 后设置）
        self._user_cat_flat_dir = None
        self._user_cat_flat_df = None
        self._user_cat_flat_all = None
        # 元数据相似度
        self._user_meta_flat_df = None
        self._art_meta_df = None
        self._meta_cols = []

        if articles is not None and history is not None:
            self._precompute()

    @classmethod
    def from_cache(cls, store_dir, articles=None, customers=None, history=None,
                   visual_sim_service=None, user_index=None):
        """从 Feature Store 加载预计算统计量，跳过 _precompute()（~122s → 0s）

        用法:
            feat = FeatureBuilder.from_cache(FEAT_STORE_DIR, a_clean, c_clean, h_clean)
        """
        import time as _time
        t0 = _time.time()

        obj = cls.__new__(cls)
        # 初始化所有属性为 None（同 __init__）
        obj.articles = articles
        obj.customers = customers
        obj.history = history
        obj._store_dir = store_dir
        obj._item_stats = None
        obj._user_stats = None
        obj._fav_map = None
        obj._type_code_map = None
        obj._cust_code_map = None
        obj._global_stats = None
        obj._article_price_map = None
        obj._user_avg_price_map = None
        obj._article_attr_map = None
        obj.feature_names_ = None
        obj._article_price_df = None
        obj._user_price_df = None
        obj._fav_df = None
        obj._article_attr_df = None
        obj._article_code_df = None
        obj._cust_profile_df = None
        obj._user_cat_df = None
        obj._user_cat_flat_df = None
        obj._user_meta_flat_df = None
        obj._art_meta_df = None
        obj._meta_cols = []
        obj._cat_cols = []
        obj._cheap_item_lookup = None
        obj._cheap_user_lookup = None
        obj._item_season_df = None
        obj._user_season_df = None
        obj._user_season_div_df = None
        obj._current_season = None
        obj._season_features = {"enabled": False}
        obj._user_item_last_date = None
        obj._user_item_dates_df = None
        obj._user_feat_df = None
        from .experiment import ChannelRegistry
        _ch_names = ChannelRegistry().enabled_names()
        obj._recall_feature_names = [
            f"recall_channel_{ch}" for ch in _ch_names
        ] + ["recall_channel_rank_norm"]
        obj._visual_sim = visual_sim_service
        obj._user_index = user_index
        obj._visual_feature_names = ["vis_sim_max", "vis_sim_top3_mean", "vis_sim_latest"] \
            if visual_sim_service is not None and user_index is not None else []
        obj._fs_paths = {}
        obj._user_stats_cache = None
        obj._cust_age_median = 30
        obj._ref_date = None
        obj._article_type_lookups = {}
        obj._cust_profile_lookups = {}
        obj._type_lookup_cols = []
        obj._cust_code_cols = []

        # 重建 _fs_paths：检查 Feature Store 中存在哪些 Parquet 文件
        _table_names = ["user_stats", "user_feat", "user_price", "fav", "cust_profile",
                        "user_item_dates", "user_season", "user_season_div", "user_cat",
                        "user_meta_flat"]
        if store_dir and os.path.isdir(store_dir):
            for name in _table_names:
                path = os.path.join(store_dir, f"{name}.parquet")
                if os.path.exists(path):
                    obj._fs_paths[name] = path

        # 加载预计算统计量（需要 _store_dir 和 _fs_paths 已设置）
        obj.load_precomputed(store_dir)
        logger.info(f"  FeatureBuilder 从缓存加载 ({_time.time()-t0:.1f}s)")
        return obj

    # ── 预计算 ────────────────────────────────────────────

    def _precompute(self) -> None:
        """预计算所有统计量（Polars lazy + streaming 分批处理，降低内存峰值）"""
        import time as _time
        h = self.history
        max_date = h["t_dat"].max()
        self._ref_date = max_date
        logger.info(f"  FeatureBuilder: 开始预计算 (history={len(h):,} 行)...")

        # ── 商品热度特征 ──
        t0 = _time.time()
        item_stats = (
            h.lazy().group_by("article_id")
            .agg(pl.len().alias("item_sales_count"))
            .collect(streaming=True)
        )

        for d in [7, 14, 30, 60, 90]:
            cutoff = max_date - timedelta(days=d)
            window = (
                h.lazy()
                .filter(pl.col("t_dat") >= cutoff)
                .group_by("article_id")
                .agg(pl.len().alias(f"item_sales_{d}d"))
                .collect(streaming=True)
            )
            item_stats = item_stats.join(window, on="article_id", how="left")

        uc = (
            h.lazy().group_by("article_id")
            .agg(pl.col("customer_id").n_unique().alias("item_unique_customers"))
            .collect(streaming=True)
        )
        item_stats = item_stats.join(uc, on="article_id", how="left")

        span = (
            h.lazy().group_by("article_id")
            .agg(
                (pl.col("t_dat").max() - pl.col("t_dat").min())
                .dt.total_days().cast(pl.Int32).alias("item_active_span")
            )
            .collect(streaming=True)
        )
        item_stats = item_stats.join(span, on="article_id", how="left")

        days_since = (
            h.lazy().group_by("article_id")
            .agg(
                ((max_date - pl.col("t_dat").max()).dt.total_days())
                .cast(pl.Int32).alias("item_days_since_last")
            )
            .collect(streaming=True)
        )
        item_stats = item_stats.join(days_since, on="article_id", how="left")

        item_stats = item_stats.fill_null(0)

        for d in [7, 14, 30]:
            col = f"item_sales_{d}d"
            if col in item_stats.columns:
                item_stats = item_stats.with_columns(
                    pl.col(col).rank(descending=True).alias(f"item_rank_{d}d")
                )

        # 压缩数值 dtype: Int64→Int32（~100K 行，每列省 4 字节），常驻内存节省 ~30 MB
        item_stats = item_stats.with_columns(
            pl.col(c).cast(pl.Int32) for c in item_stats.columns
            if c != "article_id" and item_stats[c].dtype == pl.Int64
        )
        self._item_stats = item_stats
        logger.info(f"    item_stats: {len(item_stats):,} 行 ({_time.time()-t0:.1f}s)")

        # ── 新品特征 ──
        t_new = _time.time()
        item_days_since_first = (
            h.lazy().group_by("article_id")
            .agg(
                ((max_date - pl.col("t_dat").min()).dt.total_days())
                .cast(pl.Int32).alias("item_days_since_first_sale")
            )
            .collect(streaming=True)
        )
        self._item_stats = self._item_stats.join(item_days_since_first, on="article_id", how="left")
        self._item_stats = self._item_stats.with_columns(
            pl.col("item_days_since_first_sale").fill_null(999).cast(pl.Int32),
        )
        self._item_stats = self._item_stats.with_columns(
            (pl.col("item_days_since_first_sale") <= 90).cast(pl.Int8).alias("item_is_new_arrival"),
        )

        # ── 时间稳定化特征 (R208: 降低跨窗口分布偏移) ──
        # Log 变换压缩长尾，趋势比值替代绝对计数，归一化新近度
        for d in [7, 30]:
            col = f"item_sales_{d}d"
            if col in self._item_stats.columns:
                self._item_stats = self._item_stats.with_columns(
                    pl.col(col).cast(pl.Float32).log1p().cast(pl.Float32).alias(f"log_{col}")
                )
        if "item_sales_30d" in self._item_stats.columns and "item_sales_90d" in self._item_stats.columns:
            self._item_stats = self._item_stats.with_columns(
                pl.when(pl.col("item_sales_90d") > 0)
                  .then(pl.col("item_sales_30d").cast(pl.Float32) / (pl.col("item_sales_90d").cast(pl.Float32) + 1))
                  .otherwise(0.0).cast(pl.Float32)
                  .alias("item_sales_trend_30d_90d")
            )
        if "item_days_since_last" in self._item_stats.columns:
            self._item_stats = self._item_stats.with_columns(
                (1.0 / (pl.col("item_days_since_last").cast(pl.Float32) + 1)).cast(pl.Float32)
                .alias("item_recency_score")
            )

        # ── 量化分箱特征 (10分位 Int8，跨窗口稳定化) ──
        # 全局锚定分箱：首次构建时保存分位断点，后续复用，保证两窗口语义一致
        _qbin_breaks_path = pathlib.Path(OUTPUT_DIR) / "cache" / "features" / "qbin_breaks.json"
        _qbin_breaks = {}
        if _qbin_breaks_path.exists():
            with open(_qbin_breaks_path) as f:
                _qbin_breaks = json.load(f)
                logger.info(f"    加载全局分箱断点: {len(_qbin_breaks)} features")
        _qbin_updated = False

        qbin_feats = ["item_sales_7d", "item_sales_30d", "item_rank_7d",
                      "item_rank_30d", "item_days_since_last"]
        for qf in qbin_feats:
            if qf in self._item_stats.columns:
                vals = self._item_stats[qf].to_numpy().astype(np.float64)
                mask = np.isfinite(vals) & (vals >= 0)
                clean = vals[mask]
                if len(clean) > 100 and clean.max() > clean.min():
                    if qf in _qbin_breaks:
                        breaks = np.array(_qbin_breaks[qf], dtype=np.float64)
                    else:
                        breaks = np.percentile(clean, np.linspace(0, 100, 11))[1:-1]
                        _qbin_breaks[qf] = breaks.tolist()
                        _qbin_updated = True
                    bins = np.searchsorted(breaks, vals).astype(np.int8)
                    bins[~mask] = 0
                else:
                    bins = np.zeros(len(vals), dtype=np.int8)
                self._item_stats = self._item_stats.with_columns(
                    pl.Series(f"{qf}_qbin", bins)
                )

        # ── 类目内价格归一化 ──
        if "price" in self.articles.columns and "product_type_name" in self.articles.columns:
            price_type_stats = (
                self.articles.lazy()
                .group_by("product_type_name")
                .agg([
                    pl.col("price").mean().alias("_type_price_mean"),
                    pl.col("price").std().alias("_type_price_std"),
                ])
                .collect()
            )
            ap_with_type = (
                self.articles.lazy()
                .select([
                    pl.col("article_id").cast(pl.Int32),
                    pl.col("product_type_name").cast(pl.Utf8),
                    pl.col("price").cast(pl.Float32),
                ])
                .join(price_type_stats.lazy(), on="product_type_name", how="left")
                .with_columns([
                    ((pl.col("price") - pl.col("_type_price_mean"))
                     / pl.col("_type_price_std").fill_null(1.0))
                    .fill_null(0.0).alias("price_zscore_in_type"),
                    ((pl.col("price").rank("ordinal") + 1).cast(pl.Float32)
                     / pl.col("price").count().cast(pl.Float32))
                    .over("product_type_name").alias("price_percentile_in_type"),
                ])
                .select(["article_id", "price_zscore_in_type", "price_percentile_in_type"])
                .collect()
            )
            self._item_stats = self._item_stats.join(ap_with_type, on="article_id", how="left")
            self._item_stats = self._item_stats.with_columns([
                pl.col("price_zscore_in_type").fill_null(0.0),
                pl.col("price_percentile_in_type").fill_null(0.5),
            ])
        logger.info(f"    新品+价格类目特征 ({_time.time()-t_new:.1f}s)")

        # ── 全局统计 ──
        self._global_stats = {
            "total_sales": len(h),
            "total_users": h["customer_id"].n_unique(),
            "total_items": h["article_id"].n_unique(),
            "avg_item_price": h["price"].mean() if "price" in h.columns else 0,
        }

        # ── 季节特征 ──
        self._season_features = {}
        if "season" in h.columns:
            current_month = max_date.month
            season_map = {1:"Winter",2:"Winter",3:"Spring",4:"Spring",5:"Spring",
                         6:"Summer",7:"Summer",8:"Summer",9:"Autumn",10:"Autumn",
                         11:"Autumn",12:"Winter"}
            self._current_season = season_map.get(current_month, "Unknown")

            # 商品季节热度: 每个商品在哪个季节卖得最好
            item_top_season = (
                h.lazy().group_by(["article_id", "season"])
                .len()
                .sort(["article_id", "len"], descending=[False, True])
                .unique(subset=["article_id"], keep="first")
                .select(["article_id", pl.col("season").alias("item_top_season")])
                .collect(streaming=True)
            )
            self._item_season_df = item_top_season.with_columns(
                pl.col("article_id").cast(pl.Int32)
            )

            # 用户季节偏好: 每个用户在哪个季节买得最多
            user_top_season = (
                h.lazy().group_by(["customer_id", "season"])
                .len()
                .sort(["customer_id", "len"], descending=[False, True])
                .unique(subset=["customer_id"], keep="first")
                .select(["customer_id", pl.col("season").alias("user_fav_season")])
                .collect(streaming=True)
            )
            self._user_season_df = user_top_season.with_columns(
                pl.col("customer_id").cast(pl.Int32)
            )

            # 用户季节多样性: 用户跨越几个季节购买
            user_season_diversity = (
                h.lazy().group_by("customer_id")
                .agg(pl.col("season").n_unique().alias("user_season_diversity"))
                .collect(streaming=True)
            )
            self._user_season_div_df = user_season_diversity.with_columns(
                pl.col("customer_id").cast(pl.Int32)
            )

            self._season_features["enabled"] = True
        else:
            self._item_season_df = None
            self._user_season_df = None
            self._user_season_div_df = None
            self._current_season = None
            self._season_features["enabled"] = False

        # ── 用户活跃特征 ──
        t1 = _time.time()
        user_stats = (
            h.lazy().group_by("customer_id")
            .agg(pl.len().alias("user_item_count"))
            .collect(streaming=True)
        )

        u_span = (
            h.lazy().group_by("customer_id")
            .agg(
                (pl.col("t_dat").max() - pl.col("t_dat").min())
                .dt.total_days().cast(pl.Int32).alias("user_days_active")
            )
            .collect(streaming=True)
        )
        user_stats = user_stats.join(u_span, on="customer_id", how="left")

        u_days_since = (
            h.lazy().group_by("customer_id")
            .agg(
                ((max_date - pl.col("t_dat").max()).dt.total_days())
                .cast(pl.Int32).alias("user_days_since_last")
            )
            .collect(streaming=True)
        )
        user_stats = user_stats.join(u_days_since, on="customer_id", how="left")

        for d in [7, 14, 30, 60, 90]:
            cutoff = max_date - timedelta(days=d)
            window = (
                h.lazy()
                .filter(pl.col("t_dat") >= cutoff)
                .group_by("customer_id")
                .agg(pl.len().alias(f"user_sales_{d}d"))
                .collect(streaming=True)
            )
            user_stats = user_stats.join(window, on="customer_id", how="left")

        user_stats = user_stats.fill_null(0)
        user_stats = user_stats.with_columns(
            pl.when(pl.col("user_item_count") > 1)
              .then(pl.col("user_days_active") / (pl.col("user_item_count") - 1))
              .otherwise(0.0)
              .alias("user_avg_interval")
        )

        self._user_stats = user_stats
        # 压缩 dtype: Int64→Int32, Float64→Float32（节省 ~50 MB）
        self._user_stats = self._user_stats.with_columns(
            pl.col(c).cast(pl.Int32) for c in self._user_stats.columns
            if c != "customer_id" and self._user_stats[c].dtype == pl.Int64
        )
        self._user_stats = self._user_stats.with_columns(
            pl.col(c).cast(pl.Float32) for c in self._user_stats.columns
            if c != "customer_id" and self._user_stats[c].dtype == pl.Float64
        )
        logger.info(f"    user_stats: {len(user_stats):,} 行 ({_time.time()-t1:.1f}s)")

        # ── 用户侧新特征 ──
        t_new = _time.time()
        u_days_first = (
            h.lazy().group_by("customer_id")
            .agg(
                ((max_date - pl.col("t_dat").min()).dt.total_days())
                .cast(pl.Int32).alias("user_days_since_first")
            )
            .collect(streaming=True)
        )
        self._user_stats = self._user_stats.join(u_days_first, on="customer_id", how="left")

        # basket size: avg items per transaction day
        u_basket = (
            h.lazy().group_by(["customer_id", "t_dat"])
            .len()
            .group_by("customer_id")
            .agg(pl.col("len").mean().alias("user_basket_size_avg"))
            .collect(streaming=True)
        )
        self._user_stats = self._user_stats.join(u_basket, on="customer_id", how="left")

        # purchase frequency trend: recent 30d vs previous 30d
        cutoff_30 = max_date - timedelta(days=30)
        cutoff_60 = max_date - timedelta(days=60)
        recent_30 = (
            h.lazy().filter(pl.col("t_dat") >= cutoff_30)
            .group_by("customer_id")
            .agg(pl.len().alias("_recent_30d"))
            .collect(streaming=True)
        )
        older_30 = (
            h.lazy().filter((pl.col("t_dat") >= cutoff_60) & (pl.col("t_dat") < cutoff_30))
            .group_by("customer_id")
            .agg(pl.len().alias("_older_30_60d"))
            .collect(streaming=True)
        )
        freq_trend = (
            recent_30.join(older_30, on="customer_id", how="outer").fill_null(0)
            .with_columns(
                (pl.col("_recent_30d").cast(pl.Float32)
                 / pl.col("_older_30_60d").cast(pl.Float32).replace({0.0: 1.0}))
                .fill_null(1.0).alias("user_purchase_freq_trend")
            )
            .select(["customer_id", "user_purchase_freq_trend"])
        )
        self._user_stats = self._user_stats.join(freq_trend, on="customer_id", how="left")

        self._user_stats = self._user_stats.with_columns([
            pl.col("user_days_since_first").fill_null(999).cast(pl.Int32),
            pl.col("user_basket_size_avg").fill_null(0.0).cast(pl.Float32),
            pl.col("user_purchase_freq_trend").fill_null(1.0).cast(pl.Float32),
        ])
        # ── 时间稳定化用户特征 (R208) ──
        for d in [7, 30, 90]:
            col = f"user_sales_{d}d"
            if col in self._user_stats.columns:
                self._user_stats = self._user_stats.with_columns(
                    pl.col(col).cast(pl.Float32).log1p().cast(pl.Float32).alias(f"log_{col}")
                )
        if "user_sales_30d" in self._user_stats.columns and "user_sales_90d" in self._user_stats.columns:
            self._user_stats = self._user_stats.with_columns(
                pl.when(pl.col("user_sales_90d") > 0)
                  .then(pl.col("user_sales_30d").cast(pl.Float32) / (pl.col("user_sales_90d").cast(pl.Float32) + 1))
                  .otherwise(0.0).cast(pl.Float32)
                  .alias("user_sales_trend_30d_90d")
            )
        # ── 用户量化分箱特征 (10分位 Int8，复用全局锚定断点) ──
        qbin_user_feats = ["user_sales_7d", "user_sales_30d", "user_days_since_last"]
        for qf in qbin_user_feats:
            if qf in self._user_stats.columns:
                vals = self._user_stats[qf].to_numpy().astype(np.float64)
                mask = np.isfinite(vals) & (vals >= 0)
                clean = vals[mask]
                if len(clean) > 100 and clean.max() > clean.min():
                    if qf in _qbin_breaks:
                        breaks = np.array(_qbin_breaks[qf], dtype=np.float64)
                    else:
                        breaks = np.percentile(clean, np.linspace(0, 100, 11))[1:-1]
                        _qbin_breaks[qf] = breaks.tolist()
                        _qbin_updated = True
                    bins = np.searchsorted(breaks, vals).astype(np.int8)
                    bins[~mask] = 0
                else:
                    bins = np.zeros(len(vals), dtype=np.int8)
                self._user_stats = self._user_stats.with_columns(
                    pl.Series(f"{qf}_qbin", bins)
                )

        if _qbin_updated:
            _qbin_breaks_path.parent.mkdir(parents=True, exist_ok=True)
            with open(_qbin_breaks_path, "w") as f:
                json.dump(_qbin_breaks, f)
            logger.info(f"    保存全局分箱断点: {list(_qbin_breaks.keys())}")

        # ── 用户折扣倾向: 历史购买中低于商品均价的占比 ──
        t_disc = _time.time()
        if "price" in h.columns and self._article_price_df is not None:
            discount_df = (
                h.lazy().select(["customer_id", "article_id", "price"])
                .join(self._article_price_df.lazy(), on="article_id")
                .with_columns(
                    (pl.col("price") < pl.col("_item_price")).cast(pl.Int32).alias("_on_sale")
                )
                .group_by("customer_id")
                .agg([
                    pl.col("_on_sale").sum().alias("_discount_buys"),
                    pl.len().alias("_total_buys"),
                ])
                .with_columns(
                    (pl.col("_discount_buys").cast(pl.Float32)
                     / pl.col("_total_buys").cast(pl.Float32).replace({0.0: 1.0}))
                    .cast(pl.Float32).alias("user_discount_propensity")
                )
                .select(["customer_id", "user_discount_propensity"])
                .collect(streaming=True)
            )
            self._user_stats = self._user_stats.join(discount_df, on="customer_id", how="left")
        self._user_stats = self._user_stats.with_columns(
            pl.col("user_discount_propensity").fill_null(0.0).cast(pl.Float32)
            if "user_discount_propensity" in self._user_stats.columns
            else pl.lit(0.0).cast(pl.Float32).alias("user_discount_propensity")
        )
        logger.info(f"    user_discount_propensity ({_time.time()-t_disc:.1f}s)")

        # ── 复购因子: user (总购买次数/独立商品数) & item (总购买次数/独立客户数) ──
        t_rf = _time.time()
        user_unique_items = (
            h.lazy().group_by("customer_id")
            .agg(pl.col("article_id").n_unique().alias("user_unique_items"))
            .collect(streaming=True)
        )
        self._user_stats = self._user_stats.join(user_unique_items, on="customer_id", how="left")
        self._user_stats = self._user_stats.with_columns(
            pl.when(pl.col("user_unique_items").fill_null(0) > 0)
              .then(pl.col("user_item_count").cast(pl.Float32)
                    / pl.col("user_unique_items").cast(pl.Float32))
              .otherwise(1.0).cast(pl.Float32)
              .alias("repurchase_factor_user")
        )
        if "item_sales_count" in self._item_stats.columns and "item_unique_customers" in self._item_stats.columns:
            self._item_stats = self._item_stats.with_columns(
                pl.when(pl.col("item_unique_customers").fill_null(0) > 0)
                  .then(pl.col("item_sales_count").cast(pl.Float32)
                        / pl.col("item_unique_customers").cast(pl.Float32))
                  .otherwise(1.0).cast(pl.Float32)
                  .alias("repurchase_factor_item")
            )
        logger.info(f"    repurchase_factor ({_time.time()-t_rf:.1f}s)")

        # ── 销售渠道分布: 用户线上线下偏好 + 商品线上线下分布 ──
        t_ch = _time.time()
        if "sales_channel_id" in h.columns:
            # 用户渠道偏好
            user_ch_dist = (
                h.lazy().group_by("customer_id")
                .agg([
                    pl.col("sales_channel_id").eq(1).sum().alias("_ch_offline"),
                    pl.col("sales_channel_id").eq(2).sum().alias("_ch_online"),
                    pl.len().alias("_ch_total"),
                ])
                .with_columns([
                    (pl.col("_ch_offline").cast(pl.Float32)
                     / pl.col("_ch_total").cast(pl.Float32)).cast(pl.Float32).alias("user_pct_offline"),
                    (pl.col("_ch_online").cast(pl.Float32)
                     / pl.col("_ch_total").cast(pl.Float32)).cast(pl.Float32).alias("user_pct_online"),
                ])
                .select(["customer_id", "user_pct_offline", "user_pct_online"])
                .collect(streaming=True)
            )
            self._user_stats = self._user_stats.join(user_ch_dist, on="customer_id", how="left")
            # 商品渠道分布
            item_ch_dist = (
                h.lazy().group_by("article_id")
                .agg([
                    pl.col("sales_channel_id").eq(1).sum().alias("_ch_offline"),
                    pl.col("sales_channel_id").eq(2).sum().alias("_ch_online"),
                    pl.len().alias("_ch_total"),
                ])
                .with_columns([
                    (pl.col("_ch_offline").cast(pl.Float32)
                     / pl.col("_ch_total").cast(pl.Float32)).cast(pl.Float32).alias("item_pct_offline"),
                    (pl.col("_ch_online").cast(pl.Float32)
                     / pl.col("_ch_total").cast(pl.Float32)).cast(pl.Float32).alias("item_pct_online"),
                ])
                .select(["article_id", "item_pct_offline", "item_pct_online"])
                .collect(streaming=True)
            )
            self._item_stats = self._item_stats.join(item_ch_dist, on="article_id", how="left")
        # 填充默认值
        for col in ["user_pct_offline", "user_pct_online"]:
            if col in self._user_stats.columns:
                self._user_stats = self._user_stats.with_columns(pl.col(col).fill_null(0.5).cast(pl.Float32))
            else:
                self._user_stats = self._user_stats.with_columns(pl.lit(0.5).cast(pl.Float32).alias(col))
        for col in ["item_pct_offline", "item_pct_online"]:
            if col in self._item_stats.columns:
                self._item_stats = self._item_stats.with_columns(pl.col(col).fill_null(0.5).cast(pl.Float32))
            else:
                self._item_stats = self._item_stats.with_columns(pl.lit(0.5).cast(pl.Float32).alias(col))
        logger.info(f"    sales_channel_dist ({_time.time()-t_ch:.1f}s)")

        # ── 用户品类偏好分布 (index_group_name: Ladieswear/Menswear/Baby/Children 等) ──
        t_gender = _time.time()
        if "index_group_name" in self.articles.columns:
            art_index = self.articles.select([
                pl.col("article_id").cast(pl.Int32),
                pl.col("index_group_name").cast(pl.Utf8),
            ])
            user_index_dist = (
                h.lazy().select(["customer_id", "article_id"])
                .join(art_index.lazy(), on="article_id")
                .with_columns(pl.lit(1).alias("_one"))
                .group_by(["customer_id", "index_group_name"])
                .len()
                .collect(streaming=True)
            )
            # pivot to wide: per-user proportion per index_group
            user_index_pivot = (
                user_index_dist.lazy()
                .with_columns(pl.col("len").cast(pl.Float32))
                .sort(["customer_id", "index_group_name"])
                .collect()
                .pivot(
                    values="len", index="customer_id",
                    on="index_group_name", aggregate_function="first"
                ).fill_null(0.0)
                .with_columns(pl.col("customer_id").cast(pl.Int32))
            )
            # normalize to proportions
            ig_cols = [c for c in user_index_pivot.columns if c != "customer_id"]
            user_index_pivot = user_index_pivot.with_columns(
                pl.sum_horizontal(ig_cols).alias("_total")
            )
            for c in ig_cols:
                user_index_pivot = user_index_pivot.with_columns(
                    (pl.col(c) / pl.col("_total").replace({0.0: 1.0})).cast(pl.Float32).alias(f"user_idx_{c}")
                ).drop(c)
            user_index_pivot = user_index_pivot.drop("_total")
            self._user_index_dist_df = user_index_pivot.select(
                ["customer_id"] + [pl.col(f"user_idx_{c}").cast(pl.Float32) for c in ig_cols]
            )
            self._index_group_values = ig_cols
        else:
            self._user_index_dist_df = None
            self._index_group_values = []
        logger.info(f"    user_index_dist ({_time.time()-t_gender:.1f}s)")

        # ── 每商品购买者中位年龄 ──
        t_age = _time.time()
        _has_age = False
        if self.customers is not None and "age" in self.customers.columns:
            cid_dtype = self.customers["customer_id"].dtype
            if cid_dtype in (pl.Int32, pl.Int64):
                try:
                    cust_age = self.customers.select([
                        pl.col("customer_id").cast(pl.Int32),
                        pl.col("age").cast(pl.Float32),
                    ])
                    median_buyer_age = (
                        h.lazy().select(["customer_id", "article_id"])
                        .join(cust_age.lazy(), on="customer_id")
                        .group_by("article_id")
                        .agg(pl.col("age").median().alias("item_median_buyer_age"))
                        .collect(streaming=True)
                    )
                    self._item_stats = self._item_stats.join(median_buyer_age, on="article_id", how="left")
                    self._item_stats = self._item_stats.with_columns(
                        pl.col("item_median_buyer_age").fill_null(32.0).cast(pl.Float32)
                    )
                    _has_age = True
                except Exception:
                    pass
        if not _has_age:
            self._item_stats = self._item_stats.with_columns(
                pl.lit(32.0).cast(pl.Float32).alias("item_median_buyer_age")
            )
        logger.info(f"    item_median_buyer_age ({_time.time()-t_age:.1f}s)")

        # ── 价格折扣比率: 商品近 1/2/4 周价格 vs 历史均价 ──
        t_price_disc = _time.time()
        if "price" in h.columns:
            ref_dt = max_date
            price_windows = [
                ("item_price_last_1w_vs_mean", 7, 0),
                ("item_price_last_2w_vs_mean", 14, 7),
                ("item_price_last_4w_vs_mean", 30, 7),
            ]
            for feat_name, start_d, end_d in price_windows:
                hist_cutoff = ref_dt - timedelta(days=start_d)
                window_start = ref_dt - timedelta(days=start_d)
                window_end = ref_dt - timedelta(days=end_d) if end_d > 0 else ref_dt
                # 历史均价：window_start 之前的均价
                hist_mean = (
                    h.lazy().filter(pl.col("t_dat") < window_start)
                    .group_by("article_id")
                    .agg(pl.col("price").mean().alias("_hist_mean"))
                )
                # 窗口内均价
                window_mean = (
                    h.lazy()
                    .filter((pl.col("t_dat") >= window_start) & (pl.col("t_dat") < window_end))
                    .group_by("article_id")
                    .agg(pl.col("price").mean().alias("_window_mean"))
                )
                ratio_df = (
                    hist_mean.join(window_mean, on="article_id", how="inner")
                    .with_columns(
                        pl.when(pl.col("_hist_mean").fill_null(0) > 0)
                          .then(pl.col("_window_mean") / pl.col("_hist_mean"))
                          .otherwise(1.0).cast(pl.Float32).alias(feat_name)
                    )
                    .select(["article_id", feat_name])
                    .collect(streaming=True)
                )
                self._item_stats = self._item_stats.join(ratio_df, on="article_id", how="left")
                self._item_stats = self._item_stats.with_columns(
                    pl.col(feat_name).fill_null(1.0).cast(pl.Float32)
                )
        else:
            for feat_name in ["item_price_last_1w_vs_mean", "item_price_last_2w_vs_mean", "item_price_last_4w_vs_mean"]:
                self._item_stats = self._item_stats.with_columns(
                    pl.lit(1.0).cast(pl.Float32).alias(feat_name)
                )
        logger.info(f"    price_discount_ratios ({_time.time()-t_price_disc:.1f}s)")

        # ── 元数据相似度: 5 维属性 × 用户-商品匹配 ──
        t_meta = _time.time()
        self._meta_cols = ["product_group_name", "graphical_appearance_name",
                           "perceived_colour_master_name", "index_group_name", "garment_group_no"]
        self._meta_cols = [c for c in self._meta_cols if c in self.articles.columns]

        if self._meta_cols and len(h) > 0:
            art_meta = self.articles.select(
                ["article_id"] + [pl.col(c).cast(pl.Utf8) for c in self._meta_cols]
            )
            flat_parts = []
            for cat in self._meta_cols:
                dist = (
                    h.lazy().select(["customer_id", "article_id"])
                    .join(art_meta.lazy().select(["article_id", cat]), on="article_id")
                    .group_by(["customer_id", cat])
                    .len()
                    .collect(streaming=True)
                )
                totals = dist.group_by("customer_id").agg(pl.col("len").sum().alias("_tot"))
                dist = dist.join(totals, on="customer_id")
                dist = dist.with_columns([
                    pl.lit(cat).alias("cat"),
                    pl.col(cat).alias("val"),
                    (pl.col("len").cast(pl.Float32)
                     / pl.col("_tot").cast(pl.Float32).replace({0.0: 1.0}))
                    .cast(pl.Float32).alias("prop"),
                ]).select(["customer_id", "cat", "val", "prop"])
                flat_parts.append(dist)
            self._user_meta_flat_df = pl.concat(flat_parts).with_columns(
                pl.col("customer_id").cast(pl.Int32)
            )
            # 立即写入磁盘并释放内存，避免 save_precomputed 阶段 OOM
            if self._store_dir:
                self._ensure_store_dir()
                self._write_sorted_parquet(
                    self._user_meta_flat_df, "user_meta_flat", "customer_id")
                self._user_meta_flat_df = None
            self._art_meta_df = art_meta.select(
                ["article_id"] + [pl.col(c).alias(f"_art_{c}") for c in self._meta_cols]
            ).with_columns(pl.col("article_id").cast(pl.Int32))
        else:
            self._user_meta_flat_df = None
            self._art_meta_df = None
        logger.info(f"    metadata_similarity ({_time.time()-t_meta:.1f}s)")

        logger.info(f"    用户侧新特征 ({_time.time()-t_new:.1f}s)")

        # ── 复购数据: 直接构建 DataFrame，跳过中间 dict（节省 5-8 GB）──
        repurchase_agg = (
            h.lazy().group_by(["customer_id", "article_id"])
            .agg(pl.col("t_dat").max().alias("_rp_last_date"))
            .collect(streaming=True)
        )
        self._user_item_dates_df = repurchase_agg.select([
            pl.col("customer_id").cast(pl.Int32),
            pl.col("article_id").cast(pl.Int32),
            pl.col("_rp_last_date"),
        ])
        self._user_item_last_date = None  # 不再使用，保持兼容

        # ── 预计算价格 DataFrame（跳过 dict 中间态，直接构建 join-ready DF）──
        if "price" in h.columns:
            if "price" in self.articles.columns:
                self._article_price_df = self.articles.select([
                    pl.col("article_id").cast(pl.Int32),
                    pl.col("price").cast(pl.Float32).alias("_item_price"),
                ])
            if self._article_price_df is None or self._article_price_df["_item_price"].null_count() > 0:
                price_agg = h.lazy().group_by("article_id").agg(
                    pl.col("price").mean().alias("_item_price")
                ).collect(streaming=True)
                self._article_price_df = price_agg.select([
                    pl.col("article_id").cast(pl.Int32),
                    pl.col("_item_price").cast(pl.Float32),
                ])
            user_price_agg = h.lazy().group_by("customer_id").agg([
                pl.col("price").mean().alias("_user_avg_price"),
                pl.col("price").std().alias("_user_price_std"),
            ]).collect(streaming=True)
            self._user_price_df = user_price_agg.select([
                pl.col("customer_id").cast(pl.Int32),
                pl.col("_user_avg_price").cast(pl.Float32),
                pl.col("_user_price_std").fill_null(0.0).cast(pl.Float32),
            ])
            self._article_price_map = {}  # 保持向后兼容
            self._user_avg_price_map = {}
        else:
            self._article_price_df = None
            self._user_price_df = None
            self._article_price_map = {}
            self._user_avg_price_map = {}

        # ── 用户偏好编码 ──
        self._fav_df = self._build_fav_map(h.select(["customer_id", "article_id"]))

        # ── 商品属性编码 ──
        article_attr_cols = [
            "product_type_name", "index_group_name", "colour_group_name",
            "section_no", "department_no", "garment_group_no",
            "product_group_name", "graphical_appearance_name",
            "perceived_colour_master_name",
        ]
        self._type_code_map = {}
        for col in article_attr_cols:
            if col in self.articles.columns:
                self._type_code_map[col] = {
                    v: i for i, v in enumerate(self.articles[col].cast(pl.Utf8).unique().to_list())
                }

        # ── 用户画像编码 ──
        self._cust_code_map = {}
        if self.customers is not None:
            cust_attr_cols = ["club_member_status", "fashion_news_frequency",
                            "age_group", "postal_region_clean"]
            for col in cust_attr_cols:
                if col in self.customers.columns:
                    vals = self.customers[col].cast(pl.Utf8).unique().to_list()
                    self._cust_code_map[col] = {v: i for i, v in enumerate(vals)}

        # ── 预建商品属性查找表 ──
        fav_attr_cols = ["product_type_name", "index_group_name",
                         "colour_group_name", "section_no"]
        self._article_attr_map = {}
        for col in fav_attr_cols:
            if col in self.articles.columns:
                self._article_attr_map[col] = dict(
                    zip(self.articles["article_id"], self.articles[col].cast(pl.Utf8))
                )

        for text_col in ["keyword_density", "keyword_match_count", "desc_length"]:
            if text_col in self.articles.columns:
                self._article_attr_map[text_col] = dict(
                    zip(self.articles["article_id"], self.articles[text_col])
                )

        # ── 预建商品属性编码 lookup ──
        self._article_type_lookups = {}
        for col in self._type_code_map:
            self._article_type_lookups[col] = dict(
                zip(self.articles["article_id"], self.articles[col].cast(pl.Utf8))
            )

        # ── 预建用户画像 lookup ──
        self._cust_profile_lookups = {}
        if self.customers is not None:
            cust_id_str = self.customers["customer_id"].cast(pl.Int32)
            for col in ["age", "FN", "Active"]:
                if col in self.customers.columns:
                    vals = self.customers[col].fill_null(0) if col != "age" else self.customers[col]
                    self._cust_profile_lookups[col] = dict(zip(cust_id_str, vals))
            self._cust_age_median = (
                self.customers["age"].median() if "age" in self.customers.columns else 30
            )
            for col in self._cust_code_map:
                self._cust_profile_lookups[col] = dict(
                    zip(cust_id_str, self.customers[col].cast(pl.Utf8))
                )
        else:
            self._cust_age_median = 30

        # ── 用户-品类交互历史 ──
        self._user_cat_df = None
        self._user_cat_flat_df = None
        self._cat_cols = []
        if self.articles is not None and "product_type_name" in self.articles.columns:
            for c in ["product_type_name", "department_no", "index_group_name",
                       "colour_group_name", "garment_group_no", "section_no",
                       "graphical_appearance_name", "product_group_name"]:
                if c in self.articles.columns:
                    self._cat_cols.append(c)

            if self._cat_cols:
                art_cats = self.articles.select(
                    ["article_id"] + [pl.col(c).cast(pl.Utf8).alias(c) for c in self._cat_cols]
                )
                # lazy join 推入查询引擎，避免 31M 行中间物化
                agg_exprs = [pl.col(c).unique().alias(f"_user_cats_{c}") for c in self._cat_cols]
                for c in self._cat_cols:
                    agg_exprs.append(pl.col(c).value_counts().alias(f"_user_catcnt_{c}"))
                self._user_cat_df = (
                    h.lazy().select(["customer_id", "article_id"])
                    .join(art_cats.lazy(), on="article_id", how="inner")
                    .group_by("customer_id")
                    .agg(agg_exprs)
                    .collect(streaming=True)
                    .with_columns(pl.col("customer_id").cast(pl.Int32))
                )

                # 将 _cat_cols 中缺失的列补充到 _article_attr_map
                for c in self._cat_cols:
                    if c not in self._article_attr_map and c in self.articles.columns:
                        self._article_attr_map[c] = dict(
                            zip(self.articles["article_id"], self.articles[c].cast(pl.Utf8))
                        )

                # user_category_entropy: 品类购买多样性
                t_ent = _time.time()
                if "product_type_name" in self._cat_cols:
                    art_type = self.articles.select([
                        pl.col("article_id").cast(pl.Int32),
                        pl.col("product_type_name").cast(pl.Utf8),
                    ])
                    cat_counts_df = (
                        h.lazy().select(["customer_id", "article_id"])
                        .join(art_type.lazy(), on="article_id", how="inner")
                        .group_by(["customer_id", "product_type_name"])
                        .len()
                        .collect(streaming=True)
                    )
                    user_total = (
                        cat_counts_df.lazy()
                        .group_by("customer_id")
                        .agg(pl.col("len").sum().alias("_total"))
                    )
                    cat_entropy = (
                        cat_counts_df.lazy()
                        .join(user_total, on="customer_id")
                        .with_columns((pl.col("len").cast(pl.Float32)
                                       / pl.col("_total").cast(pl.Float32)).alias("_p"))
                        .with_columns((-pl.col("_p") * pl.col("_p").log()).alias("_ent_term"))
                        .group_by("customer_id")
                        .agg(pl.col("_ent_term").sum().alias("user_category_entropy"))
                        .collect(streaming=True)
                    )
                    self._user_stats = self._user_stats.join(
                        cat_entropy.select([
                            pl.col("customer_id").cast(pl.Int32),
                            pl.col("user_category_entropy").cast(pl.Float32),
                        ]),
                        on="customer_id", how="left",
                    )
                    self._user_stats = self._user_stats.with_columns(
                        pl.col("user_category_entropy").fill_null(0.0).cast(pl.Float32),
                    )
                logger.info(f"    user_category_entropy ({_time.time()-t_ent:.1f}s)")

        # ── 预建 join-ready DataFrames（替代 map_elements）──
        t1 = _time.time()
        self._build_join_dfs()
        logger.info(f"    _build_join_dfs: {_time.time()-t1:.1f}s")

        # ── 立即释放大型 Python dict（DataFrame 版本已构建完毕，无需保留双份）──
        self._user_item_last_date = None
        self._article_price_map = None
        self._user_avg_price_map = None
        self._article_attr_map = None
        self._article_type_lookups = None
        self._cust_profile_lookups = None
        # _type_code_map, _cust_code_map 保留（save_precomputed 仍需）

        # ── 释放原始数据 ──
        self.history = None
        self.articles = None
        self.customers = None

        # ── 特征名列表（必须在释放大表前构建）──
        self.feature_names_ = self._build_feature_names()
        logger.info(f"    特征列: {len(self.feature_names_)} 个")

        # ── 预合并用户特征宽表（build_pair_features 一次 join 替代 5 次）──
        t1 = _time.time()
        self._build_user_feat_df()

        # ── 预合并商品特征宽表（build_pair_features 一次 join 替代 4 次）──
        self._build_article_feat_df()

        # ── Feature Store: 写入大表到磁盘，释放内存 ──
        self._write_large_tables()
        logger.info(f"    Feature Store 写入: {_time.time()-t1:.1f}s")
        logger.info(f"  FeatureBuilder 预计算完成 ({_time.time()-t0:.1f}s)")

    def _build_join_dfs(self):
        """将 Python dict 转为 Polars DataFrame，供 build_pair_features 批量 join

        若 DataFrame 已由 load_precomputed 直接加载则跳过 dict→DF 转换。
        """
        # 商品价格 — 已由 _precompute/load_precomputed 直接构建为 DataFrame
        if self._article_price_df is None:
            self._article_price_df = None  # no-op,保持 None

        # 用户均价 — 已由 _precompute/load_precomputed 直接构建为 DataFrame
        if self._user_price_df is None:
            self._user_price_df = None  # no-op,保持 None

        # 用户偏好 — 已由 _build_fav_map() 直接返回 DataFrame，无需二次转换

        # 商品属性 (字符串 + 数值混合)
        # 若已由 load_precomputed 直接加载为 DataFrame，跳过 dict→DF 转换
        _FLOAT_ATTRS = {"keyword_density", "keyword_match_count", "desc_length"}
        if self._article_attr_df is None and self._article_attr_map:
            first_col = list(self._article_attr_map.keys())[0]
            aids = sorted(self._article_attr_map[first_col].keys())
            col_data = {"article_id": pl.Series("article_id", aids, dtype=pl.Int32)}
            for col, val_map in self._article_attr_map.items():
                if col in _FLOAT_ATTRS:
                    col_data[col] = pl.Series(col, [float(val_map.get(aid, 0.0)) for aid in aids], dtype=pl.Float32)
                else:
                    col_data[col] = pl.Series(col, [str(val_map.get(aid, "")) for aid in aids], dtype=pl.Utf8)
            self._article_attr_df = pl.DataFrame(col_data)
        elif self._article_attr_df is None and not self._article_attr_map:
            self._article_attr_df = None

        # 商品属性编码
        if self._article_type_lookups and self._type_code_map:
            first_col = list(self._article_type_lookups.keys())[0]
            aids = sorted(self._article_type_lookups[first_col].keys())
            code_data = {"article_id": pl.Series("article_id", aids, dtype=pl.Int32)}
            for col, code_map in self._type_code_map.items():
                val_lookup = self._article_type_lookups.get(col, {})
                code_data[f"{col}_code"] = pl.Series(
                    f"{col}_code",
                    [code_map.get(str(val_lookup.get(aid, "")), -1) for aid in aids],
                    dtype=pl.Int16,
                )
            self._article_code_df = pl.DataFrame(code_data)
        else:
            self._article_code_df = None

        # 用户画像 (from_cache 已直接构建 _cust_profile_df，跳过 dict 转换)
        if self._cust_profile_df is None and self._cust_profile_lookups:
            first_col = list(self._cust_profile_lookups.keys())[0]
            cids = sorted(self._cust_profile_lookups[first_col].keys())
            cp_data = {"customer_id": pl.Series("customer_id", [int(c) for c in cids], dtype=pl.Int32)}
            for col in ["age", "FN", "Active"]:
                if col in self._cust_profile_lookups:
                    val_map = self._cust_profile_lookups[col]
                    dtype = pl.Float32 if col == "age" else pl.Int8
                    default = self._cust_age_median if col == "age" else 0
                    raw_vals = [val_map.get(int(cid), default) for cid in cids]
                    # 缓存加载时值可能为字符串，需显式转换
                    if col == "age":
                        raw_vals = [float(v) for v in raw_vals]
                    else:
                        raw_vals = [int(v) for v in raw_vals]
                    cp_data[f"user_{col}"] = pl.Series(
                        f"user_{col}", raw_vals, dtype=dtype,
                    )
            for col, code_map in self._cust_code_map.items():
                val_lookup = self._cust_profile_lookups.get(col, {})
                cp_data[f"{col}_code"] = pl.Series(
                    f"{col}_code",
                    [code_map.get(str(val_lookup.get(int(cid), "")), -1) for cid in cids],
                    dtype=pl.Int16,
                )
            self._cust_profile_df = pl.DataFrame(cp_data)
        elif self._cust_profile_df is None:
            self._cust_profile_df = None

        # ── 复购数据 DF 已在 _precompute 中直接构建（跳过 dict 步骤）──

    def _build_fav_map(self, history_minimal):
        """用户最常购买的属性编码（单次 group_by mode 聚合，替代 4 次独立查询 + 3 次 join）"""
        # 仅需 category 列用于 mode 聚合
        src_names = ["product_type_name", "index_group_name", "colour_group_name", "section_no"]
        art_subset = self.articles.select(["article_id"] + src_names)

        h = history_minimal.join(art_subset, on="article_id", how="inner")

        fav_df = (
            h.lazy().group_by("customer_id")
            .agg([
                pl.col("product_type_name").mode().first().alias("product_type_name_fav"),
                pl.col("index_group_name").mode().first().alias("index_group_name_fav"),
                pl.col("colour_group_name").mode().first().alias("colour_group_fav"),
                pl.col("section_no").mode().first().alias("section_no_fav"),
            ])
            .collect(streaming=True)
        )

        fav_df = fav_df.fill_null("")
        fav_df = fav_df.with_columns(
            pl.col("section_no_fav").cast(pl.Int32).fill_null(0)
        )

        return fav_df.with_columns(pl.col("customer_id").cast(pl.Int32))

    def _build_user_feat_df(self) -> None:
        """预合并所有纯用户侧特征表为一张宽表。

        合并: _user_stats + _user_price_df + _cust_profile_df
              + _user_season_df + _user_season_div_df
        预计算: user_recency_score, user_activity_density

        build_pair_features 中将一次 join 替代 5 次独立 join。
        """
        import time as _time
        t0 = _time.time()

        # 基础: user_stats
        df = self._user_stats.with_columns(
            pl.col("customer_id").cast(pl.Int32)
        )

        # join user_price
        if self._user_price_df is not None:
            df = df.join(self._user_price_df, on="customer_id", how="left")

        # join cust_profile
        if self._cust_profile_df is not None:
            df = df.join(self._cust_profile_df, on="customer_id", how="left")

        # join user_season
        if self._user_season_df is not None:
            df = df.join(self._user_season_df, on="customer_id", how="left")

        # join user_season_div
        if self._user_season_div_df is not None:
            df = df.join(self._user_season_div_df, on="customer_id", how="left")

        # 预计算用户侧派生特征（不依赖 item）
        df = df.with_columns(
            (1.0 / (pl.col("user_days_since_last").fill_null(365) + 1))
              .alias("user_recency_score"),
        )
        if "user_sales_30d" in df.columns:
            df = df.with_columns(
                pl.when(pl.col("user_days_active").fill_null(0) > 0)
                  .then(pl.col("user_sales_30d").fill_null(0)
                        / (pl.col("user_days_active").fill_null(1) + 1))
                  .otherwise(0.0)
                  .alias("user_activity_density"),
            )

        # 填充 null
        df = df.fill_null(0)

        # 压缩 dtype
        cast_exprs = []
        for c in df.columns:
            if c == "customer_id":
                continue
            if df[c].dtype == pl.Int64:
                cast_exprs.append(pl.col(c).cast(pl.Int32))
            elif df[c].dtype == pl.Float64:
                cast_exprs.append(pl.col(c).cast(pl.Float32))
        if cast_exprs:
            df = df.with_columns(cast_exprs)

        self._user_feat_df = df
        logger.info(f"    _user_feat_df: {len(df):,} 行 × {df.shape[1]} 列 ({_time.time()-t0:.1f}s)")

    def _build_article_feat_df(self) -> None:
        """预合并所有商品侧特征表为一张宽表。

        合并: _item_stats + _article_price_df + _article_attr_df + _article_code_df

        build_pair_features 中将一次 join 替代 4 次独立 article-side join。
        """
        import time as _time
        t0 = _time.time()

        df = self._item_stats

        if self._article_price_df is not None:
            df = df.join(self._article_price_df, on="article_id", how="left")

        if self._article_attr_df is not None:
            df = df.join(self._article_attr_df, on="article_id", how="left")

        if self._article_code_df is not None:
            df = df.join(self._article_code_df, on="article_id", how="left")

        df = df.fill_null(0)

        if "keyword_density" in df.columns:
            df = df.rename({"keyword_density": "item_keyword_density"})

        cast_exprs = []
        for c in df.columns:
            if c == "article_id":
                continue
            if df[c].dtype == pl.Int64:
                cast_exprs.append(pl.col(c).cast(pl.Int32))
            elif df[c].dtype == pl.Float64:
                cast_exprs.append(pl.col(c).cast(pl.Float32))
        if cast_exprs:
            df = df.with_columns(cast_exprs)

        self._article_feat_df = df
        logger.info(f"    _article_feat_df: {len(df):,} 行 × {df.shape[1]} 列 ({_time.time()-t0:.1f}s)")

    def _build_feature_names(self):
        """构建确定性特征名列表（排序保证跨运行一致）"""
        names = sorted([c for c in self._item_stats.columns if c != "article_id"])
        names += sorted([c for c in self._user_stats.columns if c != "customer_id"])
        names += sorted([
            "product_type_name_fav_code", "index_group_name_fav_code",
            "colour_group_fav_code", "section_no_fav_code",
        ])
        names += sorted(["price_ratio_user_item", "price_diff_user_item"])
        if self._type_code_map:
            names += sorted([f"{c}_code" for c in self._type_code_map])

        if self._article_attr_df is not None:
            for c in ["keyword_density", "keyword_match_count", "desc_length"]:
                if c in self._article_attr_df.columns:
                    alias = "item_keyword_density" if c == "keyword_density" else c
                    names += [alias]

        if self._cust_profile_df is not None or "cust_profile" in self._fs_paths:
            cust_cols = sorted(["user_age", "user_FN", "user_Active"])
            if self._cust_code_map:
                cust_cols += sorted([f"{col}_code" for col in self._cust_code_map])
            names += cust_cols

        names += sorted([
            "item_popularity_ratio",
            "user_item_affinity",
            "user_recency_score",
            "item_sales_trend",
            "user_momentum",
            "user_activity_density",
            "price_tier_match",
            "item_lifetime_ratio",
            "user_item_share",
        ])
        names += sorted(["item_sales_temporal_decay", "price_log_deviation"])
        names += sorted([
            "price_deviation_std", "sales_channel_similarity",
            "age_deviation_from_median", "gender_propensity",
        ])
        # 元数据相似度 (5 维度 + overall)
        for cat in self._meta_cols:
            names.append(f"meta_sim_{cat}")
        names.append("overall_metadata_similarity")
        names += sorted(self._recall_feature_names)
        # 视觉特征始终包含 — 模型训练时有，无视觉服务时填零
        names += sorted(["vis_sim_max", "vis_sim_top3_mean", "vis_sim_latest"])
        names += sorted(["is_repurchase", "days_since_last_purchase_norm"])
        if self._cat_cols:
            names += sorted([f"user_bought_{c}" for c in self._cat_cols])
            names += sorted([f"user_{c}_count" for c in self._cat_cols])
            names += sorted([f"user_{c}_share" for c in self._cat_cols])
        if self._season_features.get("enabled"):
            names += sorted([
                "item_season_match", "user_season_match",
                "user_season_diversity",
            ])
        # 过滤 SHAP 标记的无区分度特征
        names = [n for n in names if n not in DROPPED_FEATURES]
        return names

    # ── Feature Store: 磁盘缓存 ─────────────────────────────

    def _ensure_store_dir(self):
        """确保 Feature Store 目录存在"""
        if self._store_dir:
            pathlib.Path(self._store_dir).mkdir(parents=True, exist_ok=True)

    def _write_sorted_parquet(self, df, name, key_col):
        """将 DataFrame 按 key 排序后写入 Parquet，返回路径"""
        if df is None or self._store_dir is None:
            return None
        path = os.path.join(self._store_dir, f"{name}.parquet")
        df_sorted = df.sort(key_col)
        df_sorted.write_parquet(path)
        self._fs_paths[name] = path
        return path

    def _load_for_batch(self, name, key_col, ids):
        """从 Parquet 加载指定 ID 的行（谓词下推）

        只读取匹配的 row group，不加载全表。
        """
        path = self._fs_paths.get(name)
        if path is None or not ids:
            return None
        ids_list = list(ids) if not isinstance(ids, list) else ids
        return (
            pl.scan_parquet(path)
            .filter(pl.col(key_col).is_in(ids_list))
            .collect()
        )

    def _write_large_tables(self):
        """将用户级大表写入 Parquet 并释放内存"""
        self._ensure_store_dir()
        if self._store_dir is None:
            return

        # 确定统一的 key 类型
        # customer_id 在各表中是 Utf8，需保持一致

        tables = [
            ("user_stats", self._user_stats, "customer_id"),
            ("user_feat", self._user_feat_df, "customer_id"),
            ("user_price", self._user_price_df, "customer_id"),
            ("fav", self._fav_df, "customer_id"),
            ("cust_profile", self._cust_profile_df, "customer_id"),
            ("user_item_dates", self._user_item_dates_df, "customer_id"),
            ("user_season", self._user_season_df, "customer_id"),
            ("user_season_div", self._user_season_div_df, "customer_id"),
            ("user_cat", self._user_cat_df, "customer_id"),
            ("user_index_dist", self._user_index_dist_df, "customer_id"),
            ("user_meta_flat", self._user_meta_flat_df, "customer_id"),
        ]

        for name, df, key_col in tables:
            if df is not None and len(df) > 0 \
                    and name not in self._fs_paths:  # 已在 _precompute 写入
                self._write_sorted_parquet(df, name, key_col)

        # 释放内存中的大表
        self._user_stats = None
        self._user_feat_df = None
        self._user_price_df = None
        self._fav_df = None
        self._cust_profile_df = None
        self._user_item_dates_df = None
        self._user_season_df = None
        self._user_season_div_df = None
        self._user_cat_df = None
        self._user_cat_flat_df = None
        self._user_index_dist_df = None
        self._user_meta_flat_df = None

    # ── sklearn 接口 ──────────────────────────────────────

    def fit(self, X=None, y=None):
        return self

    def transform(self, X):
        return self.build_pair_features(X)

    # ── 特征构建 ──────────────────────────────────────────

    def _get_user_table(self, name, batch_user_ids):
        """获取用户级表：优先从 Parquet 按需加载，否则用内存版本（均按 batch 过滤）"""
        path = self._fs_paths.get(name)
        if path is not None and batch_user_ids:
            return self._load_for_batch(name, "customer_id", batch_user_ids)
        # fallback: 内存版本 — 必须按 batch 过滤，否则每次 join 全量 137 万用户
        attr_map = {
            "user_stats": "_user_stats",
            "user_feat": "_user_feat_df",
            "user_price": "_user_price_df",
            "fav": "_fav_df",
            "cust_profile": "_cust_profile_df",
            "user_item_dates": "_user_item_dates_df",
            "user_season": "_user_season_df",
            "user_season_div": "_user_season_div_df",
            "user_cat": "_user_cat_df",
            "user_index_dist": "_user_index_dist_df",
            "user_meta": "_user_meta_flat_df",
        }
        df = getattr(self, attr_map.get(name, ""), None)
        if df is not None and batch_user_ids:
            df = df.filter(pl.col("customer_id").is_in(batch_user_ids))
        return df

    def _build_cheap_lookups(self):
        """一次性构建 item_lookup 和 user_lookup，供 build_cheap_features 使用。
        数据来源均来自 FeatureStore 已加载的表，无需重建。
        """
        import time as _time
        t0 = _time.time()

        # ── item_lookup: article_id + 热度 + 价格 + 属性 + 类目内排名 ──
        item_cols = {
            "article_id": "article_id",
            "item_sales_count": "global_pop",
            "item_sales_30d": "recent_pop",
            "item_days_since_first_sale": "item_days_since_first_sale",
            "item_days_since_last": "item_days_since_last",
        }
        item_lookup = self._item_stats.select([
            pl.col(k).alias(v) for k, v in item_cols.items()
            if k in self._item_stats.columns
        ]).with_columns(pl.col("article_id").cast(pl.Int32))

        # median_price: 优先从 article_feat_df，否则从 article_price_df
        if self._article_feat_df is not None and "_item_price" in self._article_feat_df.columns:
            item_lookup = item_lookup.join(
                self._article_feat_df.select([
                    pl.col("article_id").cast(pl.Int32),
                    pl.col("_item_price").alias("median_price"),
                ]), on="article_id", how="left")
        elif self._article_price_df is not None:
            item_lookup = item_lookup.join(
                self._article_price_df.select([
                    pl.col("article_id").cast(pl.Int32),
                    pl.col("_item_price").alias("median_price"),
                ]), on="article_id", how="left")
        else:
            item_lookup = item_lookup.with_columns(pl.lit(0.0).cast(pl.Float32).alias("median_price"))

        # 商品属性 (product_type_name, index_group_name, colour_group_name)
        attr_cols = ["product_type_name", "index_group_name", "colour_group_name"]
        if self._article_attr_df is not None:
            avail = [c for c in attr_cols if c in self._article_attr_df.columns]
            if avail:
                item_lookup = item_lookup.join(
                    self._article_attr_df.select(
                        [pl.col("article_id").cast(pl.Int32)] + [pl.col(c) for c in avail]
                    ), on="article_id", how="left")
        for c in attr_cols:
            if c not in item_lookup.columns:
                item_lookup = item_lookup.with_columns(pl.lit("").cast(pl.Utf8).alias(c))

        # 类目内排名: rank within product_type_name by global_pop desc
        item_lookup = item_lookup.with_columns(
            pl.col("global_pop").rank(descending=True, method="ordinal")
            .over("product_type_name")
            .cast(pl.Int32)
            .alias("item_type_rank")
        )

        # 填默认值
        item_lookup = item_lookup.with_columns([
            pl.col("global_pop").fill_null(1).cast(pl.Int32),
            pl.col("recent_pop").fill_null(0).cast(pl.Int32),
            pl.col("median_price").fill_null(0.0).cast(pl.Float32),
            pl.col("item_days_since_first_sale").fill_null(999).cast(pl.Int32),
            pl.col("item_days_since_last").fill_null(999).cast(pl.Int32),
            pl.col("product_type_name").fill_null(""),
            pl.col("index_group_name").fill_null(""),
            pl.col("colour_group_name").fill_null(""),
            pl.col("item_type_rank").fill_null(999).cast(pl.Int32),
        ])
        self._cheap_item_lookup = item_lookup

        # ── user_lookup: customer_id + 购买统计 + top_types ──
        user_cols = {
            "customer_id": "customer_id",
            "user_item_count": "buy_count",
            "user_days_active": "active_days",
        }
        user_lookup = self._user_stats.select([
            pl.col(k).cast(pl.Int32).alias(v) if k == "customer_id" else pl.col(k).alias(v)
            for k, v in user_cols.items() if k in self._user_stats.columns
        ])

        # avg_price
        if self._user_feat_df is not None and "_user_avg_price" in self._user_feat_df.columns:
            user_lookup = user_lookup.join(
                self._user_feat_df.select([
                    pl.col("customer_id").cast(pl.Int32),
                    pl.col("_user_avg_price").alias("avg_price"),
                ]), on="customer_id", how="left")
        elif self._user_price_df is not None:
            user_lookup = user_lookup.join(
                self._user_price_df.select([
                    pl.col("customer_id").cast(pl.Int32),
                    pl.col("_user_avg_price").alias("avg_price"),
                ]), on="customer_id", how="left")
        else:
            user_lookup = user_lookup.with_columns(pl.lit(0.0).cast(pl.Float32).alias("avg_price"))

        # unique_items: 从 user_item_dates parquet 用 lazy scan 计算
        uidt_path = None
        if hasattr(self, '_fs_paths') and "user_item_dates" in self._fs_paths:
            uidt_path = self._fs_paths["user_item_dates"]
        if uidt_path:
            unique_items = (
                pl.scan_parquet(uidt_path)
                .group_by("customer_id")
                .agg(pl.col("article_id").n_unique().alias("unique_items"))
                .collect()
            )
            user_lookup = user_lookup.join(unique_items, on="customer_id", how="left")
        elif self._user_item_dates_df is not None:
            unique_items = (
                self._user_item_dates_df
                .group_by("customer_id")
                .agg(pl.col("article_id").n_unique().alias("unique_items"))
            )
            user_lookup = user_lookup.join(unique_items, on="customer_id", how="left")
        if "unique_items" not in user_lookup.columns:
            user_lookup = user_lookup.with_columns(pl.lit(1).cast(pl.Int32).alias("unique_items"))

        # top_types / top_affinities: 从 user_cat_flat_df 取 product_type_name
        if self._user_cat_flat_df is not None or self._user_cat_flat_dir is not None:
            if self._user_cat_flat_dir is not None:
                cat_path = os.path.join(self._user_cat_flat_dir, "product_type_name.parquet")
                type_hist = pl.read_parquet(cat_path).with_columns(
                    pl.col("customer_id").cast(pl.Int32))
            else:
                type_hist = self._user_cat_flat_df.filter(
                    pl.col("cat_col") == "product_type_name").collect(
                    ).with_columns(pl.col("customer_id").cast(pl.Int32))
            if len(type_hist) > 0:
                user_total = type_hist.group_by("customer_id").agg(
                    pl.col("cnt").sum().alias("_total"))
                type_pref = (
                    type_hist.join(user_total, on="customer_id")
                    .with_columns((pl.col("cnt").cast(pl.Float32)
                                   / pl.col("_total").cast(pl.Float32)).alias("affinity"))
                    .sort(["customer_id", "cnt"], descending=[False, True])
                    .group_by("customer_id")
                    .agg([
                        pl.col("cat_value").head(5).alias("top_types"),
                        pl.col("affinity").head(5).alias("top_affinities"),
                    ])
                )
                user_lookup = user_lookup.join(type_pref, on="customer_id", how="left")

        if "top_types" not in user_lookup.columns:
            user_lookup = user_lookup.with_columns([
                pl.lit([]).alias("top_types"),
                pl.lit([]).alias("top_affinities"),
            ])

        # 填默认值
        user_lookup = user_lookup.with_columns([
            pl.col("buy_count").fill_null(1).cast(pl.Int32),
            pl.col("active_days").fill_null(0).cast(pl.Int32),
            pl.col("avg_price").fill_null(0.0).cast(pl.Float32),
            pl.col("unique_items").fill_null(1).cast(pl.Int32),
        ])
        self._cheap_user_lookup = user_lookup

        logger.info(f"  Cheap lookups: item={item_lookup.height:,} user={user_lookup.height:,}"
                    f" ({_time.time()-t0:.1f}s)")

    @staticmethod
    def _compute_cheap_features(n, rank_arr, gpop, rpop, median_p, item_age_days,
                                 item_rec_days, ptype, idxgrp, colour, buy_cnt,
                                 active_d, avg_p, unique_i, top_types, top_aff,
                                 type_rank_col):
        """核心 19 特征计算（纯 numpy，与 apply_reranker.py 对齐）"""
        feats = np.empty((n, 19), dtype=np.float32)

        feats[:, 0] = rank_arr / float(RECALL_CANDIDATE_LIMIT)
        feats[:, 1] = 1.0 / (rank_arr + 1.0)
        feats[:, 2] = np.log1p(gpop)
        feats[:, 3] = np.log1p(rpop)
        trend_ratio = np.divide(rpop, np.maximum(gpop, 1.0))
        feats[:, 4] = trend_ratio

        feats[:, 5] = np.minimum(item_age_days, 365.0)
        feats[:, 6] = np.minimum(item_rec_days, 365.0)

        feats[:, 7] = np.log1p(buy_cnt)
        feats[:, 8] = np.log1p(unique_i)
        feats[:, 9] = np.minimum(active_d, 365.0)
        feats[:, 16] = np.log1p(np.maximum(avg_p, 1.0))

        u_price = np.maximum(avg_p, 1.0)
        price_ratio = np.divide(median_p, np.maximum(u_price, 1e-6))
        feats[:, 15] = 1.0 / (1.0 + np.abs(np.log(np.maximum(price_ratio, 1e-6))))

        main_groups = {"Ladieswear", "Menswear", "Baby/Children", "Divided"}
        basic_colours = {"Black", "White", "Grey", "Navy", "Blue"}
        feats[:, 13] = np.array([g in main_groups for g in idxgrp], dtype=np.float32)
        feats[:, 14] = np.array([c in basic_colours for c in colour], dtype=np.float32)
        feats[:, 17] = 1.0 / np.maximum(type_rank_col, 1.0)

        for i in range(n):
            p = ptype[i] if ptype[i] is not None else ""
            tt = list(top_types[i]) if top_types[i] is not None else []
            if p in tt:
                feats[i, 10] = 1.0
                pos = tt.index(p)
                feats[i, 11] = float(pos + 1)
                aff_list = list(top_aff[i]) if top_aff[i] is not None else []
                feats[i, 12] = float(aff_list[pos]) if pos < len(aff_list) else 0.0
            else:
                feats[i, 10] = 0.0
                feats[i, 11] = 6.0
                feats[i, 12] = 0.0
            feats[i, 18] = trend_ratio[i] * feats[i, 10]

        return feats

    def _extract_cheap_arrays(self, pairs):
        """从 joined pairs DataFrame 提取 numpy 数组"""
        return (
            pairs["global_pop"].to_numpy().astype(np.float32),
            pairs["recent_pop"].to_numpy().astype(np.float32),
            pairs["median_price"].to_numpy().astype(np.float32),
            pairs["item_days_since_first_sale"].to_numpy().astype(np.float32),
            pairs["item_days_since_last"].to_numpy().astype(np.float32),
            pairs["product_type_name"].to_numpy(),
            pairs["index_group_name"].to_numpy(),
            pairs["colour_group_name"].to_numpy(),
            pairs["buy_count"].to_numpy().astype(np.float32),
            pairs["active_days"].to_numpy().astype(np.float32),
            pairs["avg_price"].to_numpy().astype(np.float32),
            pairs["unique_items"].to_numpy().astype(np.float32),
            pairs["top_types"].to_numpy(),
            pairs["top_affinities"].to_numpy(),
            pairs["item_type_rank"].to_numpy().astype(np.float32),
        )

    def build_cheap_features(self, pairs_df, recall_meta=None):
        """计算 19 廉价特征，供逐通道重排器打分。

        特征语义与 apply_reranker.py 完全对齐，数据源改用 FeatureStore 预计算表。
        返回 (n_pairs, 19) float32 numpy 数组 + channels 列表。
        """
        if self._cheap_item_lookup is None:
            self._build_cheap_lookups()

        pairs = pairs_df.select([
            pl.col("customer_id").cast(pl.Int32),
            pl.col("article_id").cast(pl.Int32),
        ])
        n = len(pairs)

        pairs = pairs.join(self._cheap_item_lookup, on="article_id", how="left")
        pairs = pairs.join(self._cheap_user_lookup, on="customer_id", how="left")

        # 提取 recall_meta 中的 channel 和 channel_rank（Polars join 替代逐行循环）
        if recall_meta is not None:
            if isinstance(recall_meta, pl.DataFrame):
                meta_df = recall_meta.select(
                    pl.col("customer_id"), pl.col("article_id"),
                    pl.col("_ch").fill_null(""),
                    pl.col("_cr").fill_null(0),
                )
            else:
                meta_rows = []
                for uid, items in recall_meta.items():
                    uid_int = int(uid)
                    for aid, info in items.items():
                        meta_rows.append({
                            "customer_id": uid_int,
                            "article_id": int(aid),
                            "_ch": info.get("channel", ""),
                            "_cr": info.get("channel_rank", info.get("rank", 0)),
                        })
                meta_df = pl.DataFrame(meta_rows, schema={
                    "customer_id": pl.Int32, "article_id": pl.Int32,
                    "_ch": pl.Utf8, "_cr": pl.Int32,
                }, orient="row")
            pairs = pairs.join(meta_df, on=["customer_id", "article_id"], how="left")
            channels = pairs["_ch"].fill_null("").to_list()
            channel_ranks = pairs["_cr"].fill_null(0).to_numpy().astype(np.float32)
            pairs = pairs.drop(["_ch", "_cr"])
        else:
            channels = [""] * n
            channel_ranks = np.zeros(n, dtype=np.float32)

        arrs = self._extract_cheap_arrays(pairs)
        feats = self._compute_cheap_features(n, channel_ranks, *arrs)

        return feats, channels

    def build_cheap_features_batched(self, pairs_df):
        """批量廉价特征计算（跨通道共享 join）。

        pairs_df: 含 customer_id, article_id, channel, rank 列（多通道合并后的大表）。
        rank 已是 per-channel 位置，所有通道共用同一公式。
        返回: (feats_array(n,19), channel_arr(n,), joined_df)
        """
        if self._cheap_item_lookup is None:
            self._build_cheap_lookups()

        pairs = pairs_df.select([
            pl.col("customer_id").cast(pl.Int32),
            pl.col("article_id").cast(pl.Int32),
            pl.col("channel"),
            pl.col("rank").cast(pl.Int32),
        ])
        n = len(pairs)

        pairs = pairs.join(self._cheap_item_lookup, on="article_id", how="left")
        pairs = pairs.join(self._cheap_user_lookup, on="customer_id", how="left")

        channel_arr = pairs["channel"].to_numpy()
        rank_arr = pairs["rank"].to_numpy().astype(np.float32)
        arrs = self._extract_cheap_arrays(pairs)
        feats = self._compute_cheap_features(n, rank_arr, *arrs)

        return feats, channel_arr, pairs

    def build_cheap_features_for_channel(self, pairs_df, ranks):
        """计算 19 廉价特征（逐通道重排专用，无需 recall_meta）。

        ranks: 长度 n 的数组，商品在通道内的原始排名（0-indexed）。
        返回 (n, 19) float32 numpy 数组。
        """
        if self._cheap_item_lookup is None:
            self._build_cheap_lookups()

        pairs = pairs_df.select([
            pl.col("customer_id").cast(pl.Int32),
            pl.col("article_id").cast(pl.Int32),
        ])
        n = len(pairs)

        pairs = pairs.join(self._cheap_item_lookup, on="article_id", how="left")
        pairs = pairs.join(self._cheap_user_lookup, on="customer_id", how="left")

        rank_arr = np.asarray(ranks, dtype=np.float32)
        arrs = self._extract_cheap_arrays(pairs)
        return self._compute_cheap_features(n, rank_arr, *arrs)

    def build_pair_features(self, pairs_df: pl.DataFrame, recall_meta: dict | None = None) -> pl.DataFrame:
        """从 (customer_id, article_id) 对构建特征矩阵（纯 join，零 map_elements）

        Parameters
        ----------
        pairs_df : DataFrame with customer_id, article_id columns
        recall_meta : dict, optional
            {user_id: {article_id: {"channel": str, "rank": int}}}
        """
        if isinstance(pairs_df, pl.DataFrame):
            pairs = pairs_df.select([
                pl.col("customer_id").cast(pl.Int32),
                pl.col("article_id").cast(pl.Int32),
            ])
        else:
            import pandas as pd
            if isinstance(pairs_df, pd.DataFrame):
                pairs = pl.DataFrame({
                    "customer_id": pairs_df["customer_id"].astype(str),
                    "article_id": pairs_df["article_id"].astype("int64"),
                })
            else:
                pairs = pl.DataFrame(pairs_df)

        # ── 商品特征宽表 (一次 join 替代 item_stats + price + attr + code 共 4 次 join) ──
        _has_article_feat = self._article_feat_df is not None
        if _has_article_feat:
            pairs = pairs.join(self._article_feat_df, on="article_id", how="left").fill_null(0)
        else:
            pairs = pairs.join(self._item_stats, on="article_id", how="left").fill_null(0)

        # ── 用户特征宽表 (一次 join 替代 user_stats + price + profile + season 共 5 次 join) ──
        batch_user_ids = pairs["customer_id"].unique().to_list()
        user_feat_batch = self._get_user_table("user_feat", batch_user_ids)
        _has_user_feat = user_feat_batch is not None
        if _has_user_feat:
            pairs = pairs.join(user_feat_batch, on="customer_id", how="left").fill_null(0)
            # 去重列：user_feat join 可能引入与已有列重名的列（如 _user_avg_price）
            dup_cols = [c for c in pairs.columns if c.endswith("_right")]
            if dup_cols:
                pairs = pairs.drop(dup_cols)
        else:
            # fallback: 单独 join user_stats
            user_stats_batch = self._get_user_table("user_stats", batch_user_ids)
            pairs = pairs.join(user_stats_batch, on="customer_id", how="left").fill_null(0)
            del user_stats_batch

        # ── 偏好匹配 (join fav_df + 用 pairs 已有的属性列做匹配，不依赖 _article_attr_df 缓存) ──
        fav_df_batch = self._get_user_table("fav", batch_user_ids)
        if fav_df_batch is not None:
            pairs = pairs.join(fav_df_batch, on="customer_id", how="left")
            fav_attr_map = {
                "product_type_name_fav_code": ("product_type_name_fav", "product_type_name"),
                "index_group_name_fav_code": ("index_group_name_fav", "index_group_name"),
                "colour_group_fav_code": ("colour_group_fav", "colour_group_name"),
                "section_no_fav_code": ("section_no_fav", "section_no"),
            }
            for feat_name, (fav_col, attr_col) in fav_attr_map.items():
                if fav_col in pairs.columns and attr_col in pairs.columns:
                    pairs = pairs.with_columns(
                        ((pl.col(fav_col).cast(pl.Utf8) == pl.col(attr_col).cast(pl.Utf8))
                         & (pl.col(fav_col).cast(pl.Utf8) != "")).cast(pl.Int32).alias(feat_name)
                    )
                else:
                    pairs = pairs.with_columns(pl.lit(0).cast(pl.Int32).alias(feat_name))
            # Drop fav columns if not needed as features
            fav_cols_to_drop = [c for c in fav_df_batch.columns if c != "customer_id"]
            pairs = pairs.drop([c for c in fav_cols_to_drop if c in pairs.columns])
        else:
            # fallback: fav data 不可用时补零列
            pairs = pairs.with_columns([
                pl.lit(0).cast(pl.Int32).alias("product_type_name_fav_code"),
                pl.lit(0).cast(pl.Int32).alias("index_group_name_fav_code"),
                pl.lit(0).cast(pl.Int32).alias("colour_group_fav_code"),
                pl.lit(0).cast(pl.Int32).alias("section_no_fav_code"),
            ])
        del fav_df_batch

        # ═══════════════════════════════════════════════════════════
        # Lazy streaming pipeline: 将价格/cross/temporal/季节等简单 join+计算
        # 合并为一个 lazy 查询图，Polars 自动优化执行计划，减少中间物化
        # ═══════════════════════════════════════════════════════════
        pairs_lazy = pairs.lazy()

        # ── article_price join (skip if already in article_feat_df) ──
        if not _has_article_feat:
            if self._article_price_df is not None:
                pairs_lazy = pairs_lazy.join(
                    self._article_price_df.lazy(), on="article_id", how="left")
            else:
                pairs_lazy = pairs_lazy.with_columns(pl.lit(0.0).alias("_item_price"))

        # ── user_price fallback join ──
        if not _has_user_feat:
            user_price_batch = self._get_user_table("user_price", batch_user_ids)
            if user_price_batch is not None:
                pairs_lazy = pairs_lazy.join(
                    user_price_batch.lazy(), on="customer_id", how="left")
            else:
                pairs_lazy = pairs_lazy.with_columns(pl.lit(0.0).alias("_user_avg_price"))

        # ── price ratio / diff ──
        pairs_lazy = pairs_lazy.with_columns([
            (pl.col("_item_price").fill_null(0) - pl.col("_user_avg_price").fill_null(0))
              .alias("price_diff_user_item"),
            pl.when(pl.col("_user_avg_price").fill_null(0) > 0)
              .then(pl.col("_item_price").fill_null(0) / pl.col("_user_avg_price").fill_null(0))
              .otherwise(0.0)
              .alias("price_ratio_user_item"),
        ]).drop(["_item_price", "_user_avg_price"])

        # ── TF-IDF 文本特征 (skip if already in article_feat_df) ──
        if not _has_article_feat:
            _TEXT_FEATURES = ["keyword_density", "keyword_match_count", "desc_length"]
            if self._article_attr_df is not None:
                text_cols = [c for c in _TEXT_FEATURES if c in self._article_attr_df.columns]
                if text_cols:
                    pairs_lazy = pairs_lazy.join(
                        self._article_attr_df.lazy().select(["article_id"] + text_cols),
                        on="article_id", how="left"
                    )
                    for c in text_cols:
                        alias = f"item_{c}" if c == "keyword_density" else c
                        pairs_lazy = pairs_lazy.with_columns(
                            pl.col(c).fill_null(0.0).alias(alias))
                        if alias != c:
                            pairs_lazy = pairs_lazy.drop(c)

        # ── 商品属性编码 (skip if already in article_feat_df) ──
        if not _has_article_feat and self._article_code_df is not None:
            pairs_lazy = pairs_lazy.join(
                self._article_code_df.lazy(), on="article_id", how="left")

        # ── 用户画像 fallback ──
        if not _has_user_feat:
            cust_profile_batch = self._get_user_table("cust_profile", batch_user_ids)
            if cust_profile_batch is not None:
                pairs_lazy = pairs_lazy.join(
                    cust_profile_batch.lazy(), on="customer_id", how="left")
            del cust_profile_batch

        # ── 交叉特征 (batch with_columns → fused by optimizer) ──
        total_sales = max(self._global_stats.get("total_sales", 1), 1)
        global_avg_price = max(self._global_stats.get("avg_item_price", 1), 1)

        cross_exprs = [
            (pl.col("item_sales_count") / total_sales).alias("item_popularity_ratio"),
        ]

        if "user_sales_7d" in pairs.columns and "item_sales_7d" in pairs.columns:
            cross_exprs.append(
                pl.when(pl.col("item_unique_customers") > 0)
                  .then(pl.col("user_sales_7d") / (pl.col("item_sales_7d") + 1))
                  .otherwise(0.0)
                  .alias("user_item_affinity"))
        else:
            cross_exprs.append(pl.lit(0.0).alias("user_item_affinity"))

        if not _has_user_feat:
            cross_exprs.append(
                (1.0 / (pl.col("user_days_since_last").fill_null(365) + 1))
                  .alias("user_recency_score"))

        if "item_sales_7d" in pairs.columns and "item_sales_30d" in pairs.columns:
            cross_exprs.append(
                pl.when(pl.col("item_sales_30d") > 0)
                  .then(pl.col("item_sales_7d") / (pl.col("item_sales_30d") + 1))
                  .otherwise(0.0)
                  .alias("item_sales_trend"))

        # 用户购买动量: 近期 vs 中期购买趋势 (R208, 比值比绝对计数更稳定)
        if "user_sales_7d" in pairs.columns and "user_sales_30d" in pairs.columns:
            cross_exprs.append(
                pl.when(pl.col("user_sales_30d") > 0)
                  .then(pl.col("user_sales_7d") / (pl.col("user_sales_30d") + 1))
                  .otherwise(0.0)
                  .alias("user_momentum"))

        if not _has_user_feat:
            cross_exprs.append(
                pl.when(pl.col("user_days_active").fill_null(0) > 0)
                  .then(
                      (pl.col("user_sales_30d") if "user_sales_30d" in pairs.columns else pl.lit(0))
                      / (pl.col("user_days_active").fill_null(1) + 1))
                  .otherwise(0.0)
                  .alias("user_activity_density"))

        cross_exprs += [
            (-(pl.col("price_ratio_user_item") - 1.0).abs() / global_avg_price)
              .alias("price_tier_match"),
            pl.when(pl.col("item_active_span") > 0)
              .then(pl.col("item_days_since_last") / (pl.col("item_active_span") + 1))
              .otherwise(1.0)
              .alias("item_lifetime_ratio"),
            pl.when(pl.col("item_unique_customers") > 0)
              .then(pl.col("user_item_count") / (pl.col("item_unique_customers") + 1))
              .otherwise(0.0)
              .alias("user_item_share"),
        ]

        # ── 时序衰减热度 ──
        decay_parts = []
        for d, w in [(7, 1.0), (14, 0.7), (30, 0.4), (60, 0.2), (90, 0.1)]:
            col = f"item_sales_{d}d"
            if col in pairs.columns:
                decay_parts.append(pl.col(col).fill_null(0) * w)
        if decay_parts:
            cross_exprs.append(
                (sum(decay_parts) / max(1, len(decay_parts)))
                  .alias("item_sales_temporal_decay"))

        # ── 价格敏感度 ──
        if self._article_price_df is not None:
            cross_exprs.append(
                pl.when(pl.col("price_ratio_user_item").fill_null(0) > 0)
                  .then(pl.col("price_ratio_user_item").fill_null(0).log10().abs())
                  .otherwise(0.0)
                  .alias("price_log_deviation"))

        # ── 价格标准化偏差: (item_price - user_mean) / user_std ──
        # 注: _user_price_std 来自 _user_price_df，_user_feat_df join 后加入 pairs eager
        if "_user_avg_price" in pairs.columns or "_user_price_std" in pairs.columns:
            cross_exprs.append(
                pl.when(pl.col("_user_price_std").fill_null(0) > 0)
                  .then((pl.col("price_diff_user_item").fill_null(0)
                         / pl.col("_user_price_std").fill_null(1.0)))
                  .otherwise(0.0).cast(pl.Float32)
                  .alias("price_deviation_std")
            )
        else:
            cross_exprs.append(pl.lit(0.0).cast(pl.Float32).alias("price_deviation_std"))

        # ── 销售渠道相似度: user渠道偏好 × item渠道分布 ──
        if "user_pct_offline" in pairs.columns and "item_pct_offline" in pairs.columns:
            cross_exprs.append(
                (pl.col("user_pct_offline").fill_null(0.5) * pl.col("item_pct_offline").fill_null(0.5)
                 + pl.col("user_pct_online").fill_null(0.5) * pl.col("item_pct_online").fill_null(0.5))
                  .cast(pl.Float32).alias("sales_channel_similarity")
            )
        else:
            cross_exprs.append(pl.lit(0.5).cast(pl.Float32).alias("sales_channel_similarity"))

        # ── 年龄偏差: user_age - item 购买者中位年龄 ──
        if "user_age" in pairs.columns and "item_median_buyer_age" in pairs.columns:
            cross_exprs.append(
                (pl.col("user_age").fill_null(32.0)
                 - pl.col("item_median_buyer_age").fill_null(32.0))
                  .cast(pl.Float32).alias("age_deviation_from_median")
            )
        else:
            cross_exprs.append(pl.lit(0.0).cast(pl.Float32).alias("age_deviation_from_median"))

        pairs_lazy = pairs_lazy.with_columns(cross_exprs)

        # ── 品类偏好匹配 (gender_propensity): user历史index_group分布 × article当前组 ──
        _has_gender = False
        if self._user_index_dist_df is not None and self._index_group_values:
            ig_vals = self._index_group_values
            # 确保 index_group_name 在 lazy plan 中可用
            if not _has_article_feat and self._article_attr_df is not None and "index_group_name" in self._article_attr_df.columns:
                pairs_lazy = pairs_lazy.join(
                    self._article_attr_df.lazy().select(["article_id", "index_group_name"]),
                    on="article_id", how="left"
                )
            user_ig_batch = self._get_user_table("user_index_dist", batch_user_ids)
            if user_ig_batch is not None:
                pairs_lazy = pairs_lazy.join(user_ig_batch.lazy(), on="customer_id", how="left")
                ig_match_parts = []
                for ig in ig_vals:
                    ig_col = f"user_idx_{ig}"
                    if ig_col in user_ig_batch.columns:
                        ig_match_parts.append(
                            pl.when(pl.col("index_group_name").cast(pl.Utf8).eq(pl.lit(ig)))
                              .then(pl.col(ig_col).fill_null(0.0))
                              .otherwise(0.0)
                        )
                if ig_match_parts:
                    pairs_lazy = pairs_lazy.with_columns(
                        sum(ig_match_parts).cast(pl.Float32).alias("gender_propensity")
                    )
                    _has_gender = True
                    # 删除冗余的 user_idx_* 列（从 join 后的 lazy frame 中）
                    drop_ig_cols = [f"user_idx_{ig}" for ig in ig_vals
                                    if f"user_idx_{ig}" in user_ig_batch.columns]
                    if drop_ig_cols:
                        pairs_lazy = pairs_lazy.drop(drop_ig_cols)
            del user_ig_batch
        if not _has_gender:
            pairs_lazy = pairs_lazy.with_columns(
                pl.lit(0.0).cast(pl.Float32).alias("gender_propensity")
            )

        # ── 元数据相似度: 5 维度 × 用户偏好·商品属性匹配 ──
        # 用用户历史中该属性值的购买比例 prop 作为相似度
        _meta_computed_cats = set()
        if self._user_meta_flat_df is not None and self._meta_cols \
                and self._art_meta_df is not None:
            user_meta_batch = self._get_user_table("user_meta", batch_user_ids)
            if user_meta_batch is not None:
                art_cols = [f"_art_{c}" for c in self._meta_cols
                           if f"_art_{c}" in self._art_meta_df.columns]
                if art_cols:
                    pairs_lazy = pairs_lazy.join(
                        self._art_meta_df.lazy().select(["article_id"] + art_cols),
                        on="article_id", how="left")
                for cat in self._meta_cols:
                    art_col = f"_art_{cat}"
                    if art_col not in art_cols:
                        continue
                    umeta_cat = user_meta_batch.filter(pl.col("cat") == cat)
                    if len(umeta_cat) == 0:
                        continue
                    pairs_lazy = pairs_lazy.join(
                        umeta_cat.lazy().select([
                            pl.col("customer_id"),
                            pl.col("val"),
                            pl.col("prop").alias(f"meta_sim_{cat}"),
                        ]),
                        left_on=["customer_id", art_col],
                        right_on=["customer_id", "val"],
                        how="left",
                    ).drop("val")
                    _meta_computed_cats.add(cat)
                if art_cols:
                    pairs_lazy = pairs_lazy.drop(art_cols)
                if _meta_computed_cats:
                    sim_cols = [f"meta_sim_{cat}" for cat in _meta_computed_cats]
                    pairs_lazy = pairs_lazy.with_columns(
                        pl.sum_horizontal([pl.col(c).fill_null(0.0) for c in sim_cols])
                        .cast(pl.Float32).alias("overall_metadata_similarity"))
            del user_meta_batch
        # 填充缺失的 meta_sim 列为零
        for cat in self._meta_cols:
            if cat not in _meta_computed_cats:
                pairs_lazy = pairs_lazy.with_columns(
                    pl.lit(0.0).cast(pl.Float32).alias(f"meta_sim_{cat}"))
        if not _meta_computed_cats:
            pairs_lazy = pairs_lazy.with_columns(
                pl.lit(0.0).cast(pl.Float32).alias("overall_metadata_similarity"))

        # ── 季节特征 ──
        if self._season_features.get("enabled"):
            pairs_lazy = pairs_lazy.join(
                self._item_season_df.lazy(), on="article_id", how="left")
            if not _has_user_feat:
                user_season_batch = self._get_user_table("user_season", batch_user_ids)
                user_season_div_batch = self._get_user_table("user_season_div", batch_user_ids)
                if user_season_batch is not None:
                    pairs_lazy = pairs_lazy.join(
                        user_season_batch.lazy(), on="customer_id", how="left")
                if user_season_div_batch is not None:
                    pairs_lazy = pairs_lazy.join(
                        user_season_div_batch.lazy(), on="customer_id", how="left")
                del user_season_batch, user_season_div_batch
            pairs_lazy = pairs_lazy.with_columns([
                (pl.col("item_top_season") == pl.lit(self._current_season))
                  .cast(pl.Int32).alias("item_season_match"),
                (pl.col("user_fav_season") == pl.lit(self._current_season))
                  .cast(pl.Int32).alias("user_season_match"),
                pl.col("user_season_diversity").fill_null(1).alias("user_season_diversity"),
            ]).drop(["item_top_season", "user_fav_season"])

        # ── 物化: 单次 collect 替代 ~15 次中间操作（禁止 streaming: Polars 1.41 哈希 join 非确定性）──
        pairs = pairs_lazy.collect()

        # ── 用户-品类交互特征 (hash join 加速: 展平表替代 list.contains + explode) ──
        _has_cat_flat = (self._user_cat_flat_df is not None or
                         self._user_cat_flat_dir is not None or
                         getattr(self, '_user_cat_flat_all', None) is not None)
        if _has_cat_flat and self._cat_cols:
            # 快速路径: 用展平的 (customer_id, cat_col, cat_value, cnt) 做 hash join
            if self._article_attr_df is not None:
                art_cat_subset = self._article_attr_df.select(
                    ["article_id"] + [c for c in self._cat_cols if c in self._article_attr_df.columns]
                )
                pairs = pairs.join(art_cat_subset, on="article_id", how="left")

            # 一次性加载所有品类数据，优先用预加载的内存 DF (零 I/O)
            _cat_flat_all = getattr(self, '_user_cat_flat_all', None)
            if _cat_flat_all is not None:
                all_cat = _cat_flat_all.filter(
                    pl.col("customer_id").is_in(batch_user_ids))
            elif self._user_cat_flat_dir is not None:
                cat_parts = [
                    pl.scan_parquet(os.path.join(self._user_cat_flat_dir, f"{cat}.parquet"))
                    .filter(pl.col("customer_id").is_in(batch_user_ids))
                    for cat in self._cat_cols
                ]
                all_cat = pl.concat(cat_parts).collect()
            else:
                all_cat = self._user_cat_flat_df.collect()

            # 单次 lazy 链: 8 品类 join+with_columns+drop 全入 lazy plan，只 collect 一次
            pairs_lazy = pairs.lazy()
            for cat in self._cat_cols:
                if cat not in pairs.columns:
                    pairs_lazy = pairs_lazy.with_columns([
                        pl.lit(0).cast(pl.Int32).alias(f"user_bought_{cat}"),
                        pl.lit(0).cast(pl.Int32).alias(f"user_{cat}_count"),
                        pl.lit(0.0).cast(pl.Float32).alias(f"user_{cat}_share"),
                    ])
                    continue

                cat_subset = all_cat.filter(pl.col("cat_col") == cat).select([
                    "customer_id",
                    pl.col("cat_value").alias("__cv"),
                    "cnt",
                ])
                pairs_lazy = (
                    pairs_lazy
                    .with_columns(pl.col(cat).cast(pl.Utf8).alias("__cv"))
                    .join(cat_subset.lazy(), on=["customer_id", "__cv"], how="left")
                    .with_columns([
                        pl.col("cnt").is_not_null().cast(pl.Int32).alias(f"user_bought_{cat}"),
                        pl.col("cnt").fill_null(0).cast(pl.Int32).alias(f"user_{cat}_count"),
                        (pl.col("cnt").fill_null(0).cast(pl.Float32)
                         / pl.col("user_item_count").fill_null(1)).alias(f"user_{cat}_share"),
                    ])
                    .drop(["__cv", "cnt"])
                )

            # 单次物化：所有 8 品类 join+特征一次性完成（消除逐品类 intermediate DF 拷贝）
            pairs = pairs_lazy.collect()

            # 清理文章品类列（特征已提取完毕）
            drop_cols = [c for c in self._cat_cols if c in pairs.columns]
            if drop_cols:
                pairs = pairs.drop(drop_cols)
        else:
            # 慢速回退: list.contains + explode (兼容无 user_cat_flat 的旧 FeatureStore)
            user_cat_batch = self._get_user_table("user_cat", batch_user_ids)
            if user_cat_batch is not None and self._cat_cols:
                pairs = pairs.join(user_cat_batch, on="customer_id", how="left")
                if self._article_attr_df is not None:
                    art_cat_subset = self._article_attr_df.select(
                        ["article_id"] + [c for c in self._cat_cols if c in self._article_attr_df.columns]
                    )
                    pairs = pairs.join(art_cat_subset, on="article_id", how="left")
                    for cat in self._cat_cols:
                        list_col = f"_user_cats_{cat}"
                        cnt_col = f"_user_catcnt_{cat}"
                        if list_col in pairs.columns and cat in pairs.columns:
                            pairs = pairs.with_columns(
                                pl.col(list_col).list.contains(pl.col(cat))
                                  .cast(pl.Int32).fill_null(0)
                                  .alias(f"user_bought_{cat}")
                            )
                        if cnt_col in pairs.columns and cat in pairs.columns:
                            exploded = (
                                pairs.select(["customer_id", cnt_col])
                                .explode(cnt_col)
                                .with_columns([
                                    pl.col(cnt_col).struct.field(cat).cast(pl.Utf8).alias("__cv"),
                                    pl.col(cnt_col).struct.field("count").alias("__cnt"),
                                ])
                                .drop(cnt_col)
                                .unique(subset=["customer_id", "__cv"])
                            )
                            pairs = pairs.with_columns(
                                pl.col(cat).cast(pl.Utf8).alias("__cv")
                            ).join(exploded, on=["customer_id", "__cv"], how="left")
                            pairs = pairs.with_columns([
                                pl.col("__cnt").fill_null(0).cast(pl.Int32)
                                  .alias(f"user_{cat}_count"),
                                (pl.col("__cnt").fill_null(0).cast(pl.Float32)
                                 / pl.col("user_item_count").fill_null(1).cast(pl.Float32))
                                  .alias(f"user_{cat}_share"),
                            ])
                            drop_now = ["__cv", "__cnt"]
                            for c in pairs.columns:
                                if c.endswith("_right"):
                                    drop_now.append(c)
                            pairs = pairs.drop([c for c in drop_now if c in pairs.columns])
                            del exploded
                    drop_cols = [c for c in self._cat_cols if c in pairs.columns]
                    drop_cols += [f"_user_cats_{c}" for c in self._cat_cols
                                  if f"_user_cats_{c}" in pairs.columns]
                    drop_cols += [f"_user_catcnt_{c}" for c in self._cat_cols
                                  if f"_user_catcnt_{c}" in pairs.columns]
                    pairs = pairs.drop([c for c in drop_cols if c in pairs.columns])
            del user_cat_batch

        # ── 召回通道来源特征 ──
        from .experiment import ChannelRegistry
        CHANNELS = ChannelRegistry().enabled_names()
        if recall_meta is not None and len(recall_meta) > 0:
            if isinstance(recall_meta, pl.DataFrame):
                # PerWindowFusion: DataFrame 直出，零 iter_rows 开销
                meta_df = recall_meta.select(
                    pl.col("customer_id"), pl.col("article_id"),
                    pl.col("_ch").fill_null(""),
                    pl.col("_cr").fill_null(1).alias("_rk"),
                )
            else:
                # 兼容旧 dict 格式
                batch_uids = set(pairs["customer_id"].to_list())
                meta_rows = []
                for uid, items in recall_meta.items():
                    uid_int = int(uid)
                    if uid_int not in batch_uids:
                        continue
                    for aid, info in items.items():
                        meta_rows.append((uid_int, int(aid), info.get("channel", ""), info.get("rank", 1)))
                meta_df = pl.DataFrame(meta_rows, schema={
                    "customer_id": pl.Int32, "article_id": pl.Int32,
                    "_ch": pl.Utf8, "_rk": pl.Int32,
                }, orient="row")

            pairs = pairs.join(meta_df, on=["customer_id", "article_id"], how="left")
            max_rank = max(meta_df["_rk"].max(), 1)
            pairs = pairs.with_columns([
                pl.col("_ch").fill_null("").eq(pl.lit(ch)).cast(pl.Int8).alias(f"recall_channel_{ch}")
                for ch in CHANNELS
            ] + [
                (pl.col("_rk").fill_null(0).cast(pl.Float32) / max_rank).alias("recall_channel_rank_norm")
            ])
            pairs = pairs.drop(["_ch", "_rk"])
        else:
            pairs = pairs.with_columns(
                [pl.lit(0).cast(pl.Int8).alias(f"recall_channel_{ch}") for ch in CHANNELS]
                + [pl.lit(0.0).cast(pl.Float32).alias("recall_channel_rank_norm")]
            )

        # ── 视觉相似度特征 (Polars group_by 替代 to_list+defaultdict) ──
        if self._visual_sim is not None and self._user_index is not None:
            n_rows = pairs.height
            vis_max = np.zeros(n_rows, dtype="float32")
            vis_top3 = np.zeros(n_rows, dtype="float32")
            vis_latest = np.zeros(n_rows, dtype="float32")

            try:
                ug = pairs.with_row_index("_vr").group_by("customer_id").agg([
                    pl.col("_vr"), pl.col("article_id"),
                ])
                for row in ug.iter_rows(named=True):
                    uid = row["customer_id"]
                    row_indices = row["_vr"]       # list[int]
                    cand_aids = row["article_id"]  # list[int]
                    purchased = self._user_index.get_items(uid)
                    if len(purchased) == 0:
                        continue
                    max_sim, top3_mean, latest_sim = self._visual_sim.user_sim_scores(
                        purchased, cand_aids)
                    for j, idx in enumerate(row_indices):
                        vis_max[idx] = max_sim[j]
                        vis_top3[idx] = top3_mean[j]
                        vis_latest[idx] = latest_sim[j]
                del ug
            except MemoryError:
                import sys
                print("  [WARN] 视觉特征内存不足，回退为零特征", file=sys.stderr, flush=True)
                vis_max.fill(0)
                vis_top3.fill(0)
                vis_latest.fill(0)

            pairs = pairs.with_columns([
                pl.Series("vis_sim_max", vis_max),
                pl.Series("vis_sim_top3_mean", vis_top3),
                pl.Series("vis_sim_latest", vis_latest),
            ])
        else:
            # 视觉服务不可用时填零，兼容使用视觉特征训练的模型
            pairs = pairs.with_columns([
                pl.lit(0.0).cast(pl.Float32).alias("vis_sim_max"),
                pl.lit(0.0).cast(pl.Float32).alias("vis_sim_top3_mean"),
                pl.lit(0.0).cast(pl.Float32).alias("vis_sim_latest"),
            ])

        # ── 复购特征 (Feature Store 按需加载) ──
        ref_date = self._ref_date
        user_item_dates_batch = self._get_user_table("user_item_dates", batch_user_ids)
        if user_item_dates_batch is not None and ref_date is not None:
            pairs = pairs.join(
                user_item_dates_batch, on=["customer_id", "article_id"], how="left"
            )
            pairs = pairs.with_columns(
                pl.col("_rp_last_date").is_not_null().cast(pl.Int8).alias("is_repurchase"),
            )
            if isinstance(ref_date, str):
                from datetime import date as dt_date
                ref_dt = dt_date.fromisoformat(ref_date)
            else:
                ref_dt = ref_date
            pairs = pairs.with_columns(
                pl.when(pl.col("_rp_last_date").is_not_null())
                  .then(1.0 / ((ref_dt - pl.col("_rp_last_date")).dt.total_days() + 1))
                  .otherwise(0.0)
                  .alias("days_since_last_purchase_norm")
            )
            if "_rp_last_date" in pairs.columns:
                pairs = pairs.drop("_rp_last_date")
        else:
            pairs = pairs.with_columns([
                pl.lit(0).cast(pl.Int8).alias("is_repurchase"),
                pl.lit(0.0).alias("days_since_last_purchase_norm"),
            ])
        del user_item_dates_batch

        # ── 只返回特征列 ──
        feat_cols = self.feature_names_
        result = pairs.select(feat_cols)
        return result

    def save_precomputed(self, store_dir: str) -> None:
        """保存预计算统计量到磁盘"""
        import time as _time
        t0 = _time.time()
        pathlib.Path(store_dir).mkdir(parents=True, exist_ok=True)
        n_written = 0
        total_bytes = 0

        def _write(df, name, rename_map=None):
            nonlocal n_written, total_bytes
            if df is None:
                return
            if rename_map:
                df = df.rename(rename_map)
            path = os.path.join(store_dir, name)
            df.write_parquet(path)
            n_written += 1
            sz = os.path.getsize(path)
            total_bytes += sz
            logger.info(f"    [{n_written}] {name}: {len(df):,} 行 | {sz/1024/1024:.1f} MB")

        _write(self._item_stats, "item_stats.parquet")
        _write(self._user_stats, "user_stats.parquet")
        _write(self._user_feat_df, "user_feat.parquet")
        _write(self._article_feat_df, "article_feat.parquet")
        _write(self._fav_df, "fav_map.parquet")
        _write(self._article_price_df, "article_price.parquet")
        _write(self._user_price_df, "user_price.parquet")

        if self._article_attr_df is not None and len(self._article_attr_df):
            _write(self._article_attr_df, "article_attrs.parquet")

        # 保存大型 lookup dicts 为 parquet（避免 pickle 膨胀）
        at_lookups = getattr(self, "_article_type_lookups", {})
        if at_lookups:
            first_col = list(at_lookups.keys())[0]
            aids = sorted(at_lookups[first_col].keys())
            at_df = pl.DataFrame({"article_id": aids})
            for col, val_map in at_lookups.items():
                at_df = at_df.with_columns(
                    pl.Series(col, [str(val_map.get(aid, "")) for aid in aids])
                )
            _write(at_df, "article_type_lookups.parquet")

        cp_lookups = getattr(self, "_cust_profile_lookups", {})
        if cp_lookups:
            first_col = list(cp_lookups.keys())[0]
            cids = sorted(cp_lookups[first_col].keys())
            cp_df = pl.DataFrame({"customer_id": cids})
            for col, val_map in cp_lookups.items():
                cp_df = cp_df.with_columns(
                    pl.Series(col, [str(val_map.get(cid, "")) for cid in cids])
                )
            _write(cp_df, "cust_profile_lookups.parquet")

        # 季节 DataFrames
        _write(self._item_season_df, "item_season.parquet")
        _write(self._user_season_df, "user_season.parquet")
        _write(self._user_season_div_df, "user_season_div.parquet")
        _write(self._user_cat_df, "user_cat.parquet")
        _write(self._user_index_dist_df, "user_index_dist.parquet")
        _write(self._art_meta_df, "art_meta.parquet")

        # 展平 user_cat → (customer_id, cat_col, cat_value, cnt) 供 hash join 加速
        if self._user_cat_df is not None and self._cat_cols:
            flat_parts = []
            for cat in self._cat_cols:
                cnt_col = f"_user_catcnt_{cat}"
                if cnt_col in self._user_cat_df.columns:
                    flat = (self._user_cat_df
                        .select(["customer_id", cnt_col])
                        .explode(cnt_col)
                        .with_columns([
                            pl.col(cnt_col).struct.field(cat).cast(pl.Utf8).alias("cv"),
                            pl.col(cnt_col).struct.field("count").cast(pl.Int32).alias("cnt"),
                        ])
                        .drop(cnt_col)
                        .with_columns(pl.lit(cat).alias("cat_col"))
                        .select(["customer_id", "cat_col", pl.col("cv").alias("cat_value"), "cnt"])
                    )
                    flat_parts.append(flat)
            self._user_cat_flat_df = pl.concat(flat_parts)
            _write(self._user_cat_flat_df, "user_cat_flat.parquet")

        misc = {
            "type_code_map": self._type_code_map,
            "cust_code_map": self._cust_code_map,
            "global_stats": self._global_stats,
            "feature_names": self.feature_names_,
            "ref_date": str(self._ref_date) if self._ref_date else None,
            "cust_age_median": getattr(self, "_cust_age_median", 30),
            "season_features": self._season_features,
            "current_season": self._current_season,
            "cat_cols": self._cat_cols,
            "index_group_values": getattr(self, "_index_group_values", []),
            "meta_cols": getattr(self, "_meta_cols", []),
        }
        misc_path = os.path.join(store_dir, "misc.json")
        with open(misc_path, "w", encoding="utf-8") as f:
            json.dump(misc, f, ensure_ascii=False, indent=2)

        # 同时清理旧版 pickle 文件（迁移完成后可删除旧文件）
        old_pkl = os.path.join(store_dir, "misc.pkl")
        if os.path.exists(old_pkl):
            os.remove(old_pkl)

        logger.info(f"  特征存储已保存到 {store_dir} ({n_written} 文件, {total_bytes/1024/1024:.1f} MB, {_time.time()-t0:.1f}s)")

    def load_precomputed(self, store_dir: str) -> None:
        """从磁盘加载预计算统计量"""
        import time as _time
        t0 = _time.time()
        logger.info(f"  FeatureBuilder: 从 {store_dir} 加载预计算...")
        item_path = os.path.join(store_dir, "item_stats.parquet")
        user_path = os.path.join(store_dir, "user_stats.parquet")
        fav_path = os.path.join(store_dir, "fav_map.parquet")
        aprice_path = os.path.join(store_dir, "article_price.parquet")
        uprice_path = os.path.join(store_dir, "user_price.parquet")
        attr_path = os.path.join(store_dir, "article_attrs.parquet")
        misc_json = os.path.join(store_dir, "misc.json")
        misc_pkl = os.path.join(store_dir, "misc.pkl")

        if not os.path.exists(misc_json) and not os.path.exists(misc_pkl):
            raise FileNotFoundError(f"预计算文件缺失: {misc_json} or {misc_pkl}")

        if os.path.exists(misc_json):
            with open(misc_json, "r", encoding="utf-8") as f:
                misc = json.load(f)
        else:
            with open(misc_pkl, "rb") as f:
                misc = pickle.load(f)

        t1 = _time.time()
        self._item_stats = pl.read_parquet(item_path) if os.path.exists(item_path) else None
        self._user_stats = pl.read_parquet(user_path) if os.path.exists(user_path) else None
        # 去重防御: Polars 1.41.2 collect(streaming=True) 非确定性 bug 可能导致重复行
        if self._user_stats is not None:
            n_before = len(self._user_stats)
            self._user_stats = self._user_stats.unique(subset=["customer_id"])
            if len(self._user_stats) < n_before:
                logger.warning(f"    user_stats 去重: {n_before:,} → {len(self._user_stats):,} ({n_before - len(self._user_stats):,} dups removed)")
        logger.info(f"    item/user stats: {_time.time()-t1:.1f}s")

        if os.path.exists(fav_path):
            self._fav_df = pl.read_parquet(fav_path)
        else:
            self._fav_df = None

        if os.path.exists(aprice_path):
            ap = pl.read_parquet(aprice_path)
            price_col = "_item_price" if "_item_price" in ap.columns else "price"
            self._article_price_df = ap.select([
                pl.col("article_id").cast(pl.Int32),
                pl.col(price_col).alias("_item_price").cast(pl.Float32),
            ])
            self._article_price_map = {}
        else:
            self._article_price_df = None
            self._article_price_map = {}

        if os.path.exists(uprice_path):
            up = pl.read_parquet(uprice_path)
            price_col = "_user_avg_price" if "_user_avg_price" in up.columns else "avg_price"
            select_cols = [
                pl.col("customer_id").cast(pl.Int32),
                pl.col(price_col).alias("_user_avg_price").cast(pl.Float32),
            ]
            if "_user_price_std" in up.columns:
                select_cols.append(pl.col("_user_price_std").cast(pl.Float32))
            self._user_price_df = up.select(select_cols)
            self._user_avg_price_map = {}
        else:
            self._user_price_df = None
            self._user_avg_price_map = {}

        if os.path.exists(attr_path):
            self._article_attr_df = pl.read_parquet(attr_path).with_columns(
                pl.col("article_id").cast(pl.Int32)
            )
            self._article_attr_map = {}
        else:
            self._article_attr_df = None
            self._article_attr_map = {}

        self._type_code_map = misc.get("type_code_map", {})
        self._cust_code_map = misc.get("cust_code_map", {})
        self._global_stats = misc.get("global_stats", {})
        self.feature_names_ = self._build_feature_names()  # 始终重建，避免缓存中过期列名
        self._cust_age_median = misc.get("cust_age_median", 30)
        self._season_features = misc.get("season_features", {"enabled": False})
        self._current_season = misc.get("current_season", None)
        self._cat_cols = misc.get("cat_cols", [])

        # 加载用户特征宽表
        user_feat_path = os.path.join(store_dir, "user_feat.parquet")
        if os.path.exists(user_feat_path):
            self._user_feat_df = pl.read_parquet(user_feat_path)
            # 去重防御: Polars 1.41.2 streaming 非确定性 bug
            n_before = len(self._user_feat_df)
            self._user_feat_df = self._user_feat_df.unique(subset=["customer_id"])
            if len(self._user_feat_df) < n_before:
                logger.warning(f"    user_feat 去重: {n_before:,} → {len(self._user_feat_df):,} ({n_before - len(self._user_feat_df):,} dups removed)")
        else:
            self._user_feat_df = None

        # 加载商品特征宽表
        article_feat_path = os.path.join(store_dir, "article_feat.parquet")
        if os.path.exists(article_feat_path):
            self._article_feat_df = pl.read_parquet(article_feat_path)
        else:
            self._article_feat_df = None

        # 加载季节 + 交互 DataFrames
        # user_cat: 仅在无快速路径时加载 (含嵌套 list 列，1.24 GB)
        user_cat_path = os.path.join(store_dir, "user_cat.parquet")
        has_fast_path = os.path.isdir(os.path.join(store_dir, "user_cat_flat_parts")) or \
                        os.path.exists(os.path.join(store_dir, "user_cat_flat.parquet"))
        self._user_cat_df = (
            None if has_fast_path else
            (pl.read_parquet(user_cat_path) if os.path.exists(user_cat_path) else None)
        )
        # 展平后的品类表 (hash join 加速), 不存在时回退到旧 list.contains 路径
        # 按类别分区的展平品类表（按需加载，避免 63.5M 行全量占用 2.78 GB）
        user_cat_flat_parts = os.path.join(store_dir, "user_cat_flat_parts")
        if os.path.isdir(user_cat_flat_parts):
            self._user_cat_flat_dir = user_cat_flat_parts
            self._user_cat_flat_df = None  # 由 _get_cat_flat 按需加载
        else:
            self._user_cat_flat_dir = None
            user_cat_flat_path = os.path.join(store_dir, "user_cat_flat.parquet")
            self._user_cat_flat_df = (
                pl.scan_parquet(user_cat_flat_path) if os.path.exists(user_cat_flat_path) else None
            )
        iseason_path = os.path.join(store_dir, "item_season.parquet")
        useason_path = os.path.join(store_dir, "user_season.parquet")
        useason_div_path = os.path.join(store_dir, "user_season_div.parquet")
        self._item_season_df = pl.read_parquet(iseason_path) if os.path.exists(iseason_path) else None
        self._user_season_df = pl.read_parquet(useason_path) if os.path.exists(useason_path) else None
        self._user_season_div_df = pl.read_parquet(useason_div_path) if os.path.exists(useason_div_path) else None

        # 用户 index_group 偏好分布
        uig_path = os.path.join(store_dir, "user_index_dist.parquet")
        self._user_index_dist_df = pl.read_parquet(uig_path) if os.path.exists(uig_path) else None
        self._index_group_values = misc.get("index_group_values", [])

        # 元数据相似度
        art_meta_path = os.path.join(store_dir, "art_meta.parquet")
        self._art_meta_df = pl.read_parquet(art_meta_path) if os.path.exists(art_meta_path) else None
        self._meta_cols = misc.get("meta_cols", [])
        # _user_meta_flat_df 通过 _get_user_table("user_meta") 按 batch 谓词下推加载，
        # 不从内存全量加载

        # 从 parquet 加载大型 lookup dicts
        at_lookups_path = os.path.join(store_dir, "article_type_lookups.parquet")
        self._article_type_lookups = {}
        if os.path.exists(at_lookups_path):
            at_df = pl.read_parquet(at_lookups_path)
            for col in at_df.columns:
                if col != "article_id":
                    self._article_type_lookups[col] = dict(
                        zip(at_df["article_id"].to_list(), at_df[col].to_list())
                    )

        # 优先加载新格式 (cust_profile.parquet, 由 _write_large_tables 产出),
        # 不存在时回退到旧格式 (cust_profile_lookups.parquet)
        cp_path = os.path.join(store_dir, "cust_profile.parquet")
        cp_lookups_path = os.path.join(store_dir, "cust_profile_lookups.parquet")
        self._cust_profile_lookups = {}
        if os.path.exists(cp_path):
            self._cust_profile_df = pl.read_parquet(cp_path)
        elif os.path.exists(cp_lookups_path):
            # 直接构建 _cust_profile_df，跳过 137 万条目 dict (R102/R105)
            cp_raw = pl.read_parquet(cp_lookups_path)
            cp_data = {"customer_id": cp_raw["customer_id"].cast(pl.Int32)}
            for col in ["age", "FN", "Active"]:
                if col in cp_raw.columns:
                    s = cp_raw[col].cast(pl.Utf8)
                    if col == "age":
                        cp_data[f"user_{col}"] = (
                            s.replace("", str(self._cust_age_median))
                            .cast(pl.Float64).cast(pl.Float32)
                        )
                    else:
                        cp_data[f"user_{col}"] = (
                            s.replace("", "0").cast(pl.Int64).cast(pl.Int8)
                        )
            for col, code_map in self._cust_code_map.items():
                if col in cp_raw.columns:
                    vals = list(code_map.keys())
                    cp_data[f"{col}_code"] = (
                        cp_raw[col].cast(pl.Utf8)
                        .replace(vals, [code_map[k] for k in vals])
                        .fill_null(-1).cast(pl.Int16)
                    )
            self._cust_profile_df = pl.DataFrame(cp_data)
        ref = misc.get("ref_date")
        self._ref_date = ref  # Keep as string for reference

        self.history = None
        t1 = _time.time()
        self._build_join_dfs()  # 重建 join-ready DataFrames
        logger.info(f"    _build_join_dfs: {_time.time()-t1:.1f}s")
        logger.info(f"  特征存储加载完成 ({_time.time()-t0:.1f}s)")
        return self

    def get_feature_names(self):
        return self.feature_names_
