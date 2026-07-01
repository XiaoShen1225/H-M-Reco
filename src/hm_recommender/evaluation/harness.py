"""
统一评估框架 — 数据加载、GT 构建、通道/融合召回评估

参数化 valid_days/ k_values，消除各评估脚本中的重复数据加载和 GT 构建。
"""
import os, gc
from datetime import timedelta
import polars as pl

from ..config import get_cache_dirs
from ..cache import CacheLayout
from ..data.loader import load_data, build_user_id_mapping, convert_customer_ids
from ..data import TransactionCleaner
from ..recall.fusion import CachedChannel, MultiRecallFusion
from ..experiment import ChannelRegistry
from ..utils import get_logger
from .metrics import ground_truth_from_transactions, recall_at_k

logger = get_logger(__name__)


class EvalHarness:
    """统一评估框架。

    Parameters
    ----------
    full : bool — [弃用] 请用 cache_layout 或 ctx
    cache_layout : CacheLayout — 缓存布局
    ctx : DataContext — 已加载的数据上下文（避免重复加载）
    valid_days : int — 验证期天数（GT 窗口）
    """

    def __init__(self, full=False, valid_days=7, cache_layout=None, ctx=None):
        if cache_layout is None:
            if ctx is not None:
                cache_layout = ctx.cache_layout
            else:
                cache_layout = CacheLayout.submission() if full else CacheLayout.from_env()
        self.cache_layout = cache_layout
        self.valid_days = valid_days
        self.channel_cache_dir = cache_layout.channel_cache_dir
        self.recall_cache_dir = cache_layout.recall_cache_dir
        self.feat_store_dir = cache_layout.feat_store_dir

        if ctx is not None:
            # 复用已有 DataContext，不重复加载数据
            self.articles = ctx.articles_clean
            self.customers = ctx.customers_clean
            self.md = ctx.history_clean["t_dat"].max()
            self.gt = ctx.gt
            self.gt_users = ctx.gt_users or []
        else:
            # 独立数据加载路径（向后兼容）
            self.articles, self.customers, self.trans = load_data()
            _, self.str_to_int = build_user_id_mapping(self.customers)
            self.trans = convert_customer_ids(self.trans, self.str_to_int)

            # GT 构建
            self.md = self.trans["t_dat"].max()
            if not cache_layout.is_submission:
                cutoff = cache_layout.cutoff_days or 0
                if cutoff > 0:
                    self.md = self.md - timedelta(days=cutoff)
            self.v_start = self.md - timedelta(days=valid_days)
            self.history = self.trans.filter(pl.col("t_dat") < self.v_start)
            self.valid = self.trans.filter(
                (pl.col("t_dat") >= self.v_start) & (pl.col("t_dat") <= self.md))
            self.gt = ground_truth_from_transactions(self.valid)
            self.gt_users = list(self.gt.keys())
            logger.info(f"  GT: {len(self.gt_users):,} 用户 (valid_days={valid_days})")

        self._feat_builder = None
        self._registry = None

    # ── 通道评估 ──

    def evaluate_channel(self, ch_name, k_values=(100, 300)):
        """评估单个通道的 Recall@k。自动优先读 _reranked.parquet。"""
        max_k = max(k_values)
        # 优先用 _reranked.parquet
        reranked_path = os.path.join(self.channel_cache_dir, f"{ch_name}_reranked.parquet")
        if os.path.exists(reranked_path):
            path = reranked_path
        else:
            path = os.path.join(self.channel_cache_dir, f"{ch_name}.parquet")

        if not os.path.exists(path):
            raise FileNotFoundError(f"通道缓存不存在: {path}")

        cc = CachedChannel(ch_name, path)
        cands = cc.recall_many(self.gt_users, k=max_k)
        del cc

        results = {}
        for k in k_values:
            results[f"R@{k}"] = round(recall_at_k(self.gt, cands, k=k), 6)
        results["avg_cands"] = round(sum(len(v) for v in cands.values()) / max(len(cands), 1), 1)
        results["n_users"] = len(cands)
        del cands; gc.collect()
        return results

    def evaluate_channels(self, channels=None, k_values=(100, 300)):
        """评估所有指定通道（默认所有已启用通道）。"""
        if channels is None:
            channels = self.registry.enabled_names()
        results = {}
        for ch in channels:
            results[ch] = self.evaluate_channel(ch, k_values)
        return results

    def evaluate_fusion(self, budgets=None, weights=None, channels=None, k_values=(100, 300)):
        """评估融合召回。优先读 recall_cands.parquet 缓存，无缓存时实时融合。"""
        cands_cache = os.path.join(self.recall_cache_dir, "recall_cands.parquet")
        # 消融/自定义权重时跳过预计算缓存，实时融合
        if os.path.exists(cands_cache) and budgets is None and weights is None:
            df = pl.read_parquet(cands_cache).filter(
                pl.col("customer_id").is_in(self.gt_users))
            fused = {}
            for row in df.iter_rows(named=True):
                fused[row["customer_id"]] = list(row["article_ids"])
            del df
        else:
            if budgets is None:
                budgets = self.registry.get_budgets()
            if weights is None:
                weights = self.registry.get_weights()

            fusion = MultiRecallFusion.from_channel_caches(
                self.channel_cache_dir, budgets=budgets, weights=weights, track_meta=True)
            fused = fusion.recall_many(self.gt_users, parallel=True)
            del fusion

        results = {}
        for k in k_values:
            results[f"R@{k}"] = round(recall_at_k(self.gt, fused, k=k), 6)
        results["avg_cands"] = round(sum(len(v) for v in fused.values()) / max(len(fused), 1), 1)
        results["n_users"] = len(fused)
        del fused; gc.collect()
        return results

    # ── FeatureBuilder（给 rerank_eval 等需要特征的脚本用）──

    def build_feature_builder(self, articles_clean=None, history_clean=None):
        """构建 FeatureBuilder 实例（从 FeatureStore 缓存加载）。

        若传了 articles_clean/history_clean 则复用，否则用 self.articles / self.history。
        """
        if self._feat_builder is not None:
            return self._feat_builder

        from ..features import FeatureBuilder

        art = articles_clean if articles_clean is not None else self.articles
        hist = history_clean if history_clean is not None else (
            getattr(self, 'history', None) or getattr(self, 'history_clean', None))
        self._feat_builder = FeatureBuilder.from_cache(
            self.feat_store_dir, art, self.customers, hist)
        return self._feat_builder

    # ── 便捷属性 ──

    @property
    def registry(self):
        if self._registry is None:
            self._registry = ChannelRegistry()
        return self._registry
