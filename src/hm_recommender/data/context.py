"""
DataContext: 统一数据上下文 — 一次性加载、清洗、ID映射、时间切分。

替代 14+ 处重复的 load_data() + build_user_id_mapping() + convert_customer_ids()
       + CustomerCleaner + ArticleCleaner + TransactionCleaner + split_train_valid()。

所有脚本的 40-60 行 setup 代码 → 1 行 ctx = DataContext()。
"""
import sys
import os
import gc
from datetime import timedelta
from typing import Optional
import numpy as np
import polars as pl

from .loader import load_data, build_user_id_mapping, convert_customer_ids
from .cleaner import CustomerCleaner, ArticleCleaner, TransactionCleaner
from ..recall.user_index import UserIndex
from ..utils import get_logger

logger = get_logger(__name__)


class DataContext:
    """一站式数据准备上下文。

    一次性完成: 加载 → ID映射 → 清洗 → 时间切分 → UserIndex → GT构建。

    Parameters
    ----------
    sample_frac : float | None
        用户级采样比例（调试用，None=全量）。
    cache_layout : CacheLayout | None
        缓存路径布局。None 时从环境变量自动推断。
    submission : bool
        True=全量提交模式（无验证集），覆盖 cache_layout 的 cutoff_days。
        保留此参数便于脚本层快速切换；内部实际看 cache_layout.is_submission。

    Attributes
    ----------
    articles_clean, customers_clean, history_clean : pl.DataFrame
        已清洗的 DataFrame（Int32 customer_id）。
    valid_clean : pl.DataFrame | None
        验证集交易（submission 模式为 None）。
    user_index : UserIndex
    str_to_int, int_to_str : dict
        customer_id 双向映射（Utf8↔Int32）。
    gt : dict[int, set[int]] | None
        Ground truth (per-user item sets)。submission 模式为 None。
    gt_users : list[int] | None
        有 GT 的用户 ID 列表。submission 模式为 None。
    all_customer_ids : list[int]
        全体用户 ID 排序列表。
    transactions_raw : pl.DataFrame | None
        ID 映射后的原始交易表（CV 等需要自定义时间切分时使用）。
    """

    def __init__(self, sample_frac=None, cache_layout=None, submission=False):
        if cache_layout is None:
            from ..cache import CacheLayout
            cache_layout = CacheLayout.submission() if submission else CacheLayout.from_env()
        self.cache_layout = cache_layout

        # ── 1. 原始数据加载 ──
        self._articles_raw, customers_raw, tx_raw = load_data(
            sample_frac=sample_frac)

        # ── 2. ID 映射 (Utf8→Int32) ──
        self.int_to_str, self.str_to_int = build_user_id_mapping(
            customers_raw, save_dir=cache_layout.channel_cache_dir)
        customers_raw = convert_customer_ids(customers_raw, self.str_to_int)
        tx_raw = convert_customer_ids(tx_raw, self.str_to_int)

        # ── 3. 静态清洗 (customers/articles 不随窗口变化) ──
        self._cc = CustomerCleaner().fit(customers_raw)
        self._ac = ArticleCleaner().fit(self._articles_raw)
        self.customers_clean = self._cc.transform(customers_raw)
        self.articles_clean = self._ac.transform(self._articles_raw)
        del customers_raw
        gc.collect()

        # ── 4. 时间窗口切分 ──
        self.transactions_raw = tx_raw  # 保留原始交易供 CV 等自定义切分
        self._do_temporal_split(tx_raw)
        del tx_raw
        gc.collect()

        # ── 5. 交易清洗 ──
        if not cache_layout.is_submission:
            self._tc = TransactionCleaner().fit(self._history_raw)
        else:
            self._tc = TransactionCleaner().fit(self._history_raw)
        self.history_clean = self._tc.transform(self._history_raw, filter_price=False)
        self.valid_clean = (
            self._tc.transform(self._valid_raw, filter_price=False)
            if self._valid_raw is not None else None
        )
        del self._history_raw
        if self._valid_raw is not None:
            del self._valid_raw
        gc.collect()

        # ── 6. UserIndex ──
        self.user_index = UserIndex(self.history_clean)

        # ── 7. GT (仅 eval/CV 模式) ──
        self.gt = None
        self.gt_users = None
        if self.valid_clean is not None:
            from ..evaluation.metrics import ground_truth_from_transactions
            self.gt = ground_truth_from_transactions(self.valid_clean)
            self.gt_users = sorted(self.gt.keys())

        # ── 8. 缓存全体用户 ID ──
        self._all_customer_ids = None
        self._user_freq_tier = None

    def _do_temporal_split(self, tx_raw):
        max_date = tx_raw["t_dat"].max()
        if self.cache_layout.is_submission:
            self._history_raw = tx_raw
            self._valid_raw = None
            return
        # CV 窗口: max_date 前移 cutoff 天
        cutoff = self.cache_layout.cutoff_days or 0
        if cutoff > 0:
            max_date = max_date - timedelta(days=cutoff)
        valid_start = max_date - timedelta(days=7)
        self._history_raw = tx_raw.filter(pl.col("t_dat") < valid_start)
        self._valid_raw = tx_raw.filter(
            (pl.col("t_dat") >= valid_start) & (pl.col("t_dat") <= max_date))

    @property
    def all_customer_ids(self):
        if self._all_customer_ids is None:
            self._all_customer_ids = sorted(
                int(u) for u in self.customers_clean["customer_id"].unique().to_list())
        return self._all_customer_ids

    @property
    def is_submission(self):
        return self.cache_layout.is_submission

    @property
    def user_freq_tier(self):
        """用户频次分层: user_id (Int32) + freq_tier (low/mid/high)"""
        if self._user_freq_tier is None:
            counts = self.history_clean.group_by("customer_id").len()
            self._user_freq_tier = counts.with_columns(
                pl.when(pl.col("len") <= 3).then(pl.lit("low"))
                  .when(pl.col("len") <= 15).then(pl.lit("mid"))
                  .otherwise(pl.lit("high"))
                  .alias("freq_tier")
            ).drop("len").rename({"customer_id": "user_id"})
        return self._user_freq_tier
