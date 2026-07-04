"""
多路召回融合 (Stage 1) — Union + dedup + 通道来源元数据

所有启用的召回通道分别召回 → 合并去重 → cap at RECALL_CANDIDATE_LIMIT。
通道由 ChannelRegistry 统一管理，MultiRecallFusion 动态适配所有通道。
"""
import os
import random as _random
from typing import Optional
import polars as pl

from ..config import RECALL_CANDIDATE_LIMIT
from ..utils.lru_cache import LRUCache
from ..utils import get_logger

logger = get_logger(__name__)

# 通道属性名映射：channel_name → backward-compat 属性名
_CHANNEL_ATTR_MAP = {
    "rule": "rule_gen",
    "price_range": "price_range_gen",
    "profile": "profile_gen",
    "repurchase": "repurchase_gen",
}


class MultiRecallFusion:
    """多路召回融合 — Union + dedup

    所有通道分别召回 → 合并去重 → cap at RECALL_CANDIDATE_LIMIT。
    通道由 ChannelRegistry.build_fusion() 注入，支持动态启用/禁用。
    """

    _DEFAULT_BUDGETS = {
        "rule": 40, "price_range": 55,
        "profile": 35, "repurchase": 5, "cooccurrence": 55,
    }

    def __init__(self, channels=None, history=None, articles=None,
                 weights=None, budgets=None, track_meta=True,
                 fusion_strategy="consensus", **kwargs):
        self.channels = dict(channels) if channels else {}
        for ch_name, attr in _CHANNEL_ATTR_MAP.items():
            if attr in kwargs and kwargs[attr] is not None:
                self.channels[ch_name] = kwargs[attr]
            setattr(self, attr, self.channels.get(ch_name))

        self._budgets = dict(budgets) if budgets is not None else dict(self._DEFAULT_BUDGETS)
        self._weights = dict(weights) if weights is not None else {}
        self._track_meta = track_meta
        self._fusion_strategy = fusion_strategy

        self._cold_items = []
        if history is not None:
            pop_df = history["article_id"].value_counts()
            self._item_pop = pop_df["article_id"].to_list()
            if articles is not None:
                hot_set = set(self._item_pop)
                all_ids = articles["article_id"].unique().to_list()
                self._cold_items = [int(a) for a in all_ids if int(a) not in hot_set]
        else:
            self._item_pop = []

        self._last_recall_meta: LRUCache[int, dict] | None = (
            LRUCache(capacity=50_000) if track_meta else None)

    def _get_channels(self, uid, budgets):
        """拉取所有通道的召回结果（单用户版本）"""
        channels = {}
        for name, ch in self.channels.items():
            budget = budgets.get(name, 100)
            result = ch.recall_one(uid, k=budget)
            if result:
                channels[name] = result
        return channels

    def _union_merge(self, channels, limit):
        """融合排序（策略分发）"""
        if self._fusion_strategy == "weighted_score":
            return self._union_merge_weighted_score(channels, limit)
        if self._fusion_strategy == "weighted_rrf":
            return self._union_merge_weighted_rrf(channels, limit)
        return self._union_merge_consensus(channels, limit)

    def _union_merge_consensus(self, channels, limit):
        """共识排序：商品按「出现在几个通道」+「最优排名」排序（兼容旧行为）"""
        consensus = {}
        for name, lst in channels.items():
            weight = self._weights.get(name, 1)
            for rank, item in enumerate(lst):
                c_int = int(item) if not isinstance(item, int) else item
                if c_int not in consensus:
                    consensus[c_int] = {"count": 0, "best_rank": rank, "best_ch": name, "weight_sum": 0}
                entry = consensus[c_int]
                entry["count"] += 1
                entry["weight_sum"] += weight
                if rank < entry["best_rank"]:
                    entry["best_rank"] = rank
                    entry["best_ch"] = name

        items = sorted(consensus.items(),
                       key=lambda x: (-x[1]["count"], -x[1]["weight_sum"], x[1]["best_rank"]))

        result = [item_id for item_id, _ in items[:limit]]

        recall_meta = None
        if self._track_meta:
            recall_meta = {}
            for global_rank, (item_id, info) in enumerate(items[:limit]):
                recall_meta[item_id] = {
                    "channel": info["best_ch"], "rank": global_rank,
                    "channel_rank": info["best_rank"]}

        return result, recall_meta

    def _union_merge_weighted_score(self, channels, limit):
        """加权分数融合：score = Σ weight × (1 - rank / actual_count)"""
        scores = {}
        for name, lst in channels.items():
            weight = self._weights.get(name, 1)
            n = max(1, len(lst))
            for rank, item in enumerate(lst):
                c_int = int(item) if not isinstance(item, int) else item
                item_score = weight * (1.0 - rank / n)
                if c_int not in scores:
                    scores[c_int] = {"score": 0.0, "best_rank": rank, "best_ch": name,
                                     "count": 0, "weight_sum": 0}
                entry = scores[c_int]
                entry["score"] += item_score
                entry["count"] += 1
                entry["weight_sum"] += weight
                if rank < entry["best_rank"]:
                    entry["best_rank"] = rank
                    entry["best_ch"] = name

        items = sorted(scores.items(), key=lambda x: -x[1]["score"])
        result = [item_id for item_id, _ in items[:limit]]

        recall_meta = None
        if self._track_meta:
            recall_meta = {}
            for global_rank, (item_id, info) in enumerate(items[:limit]):
                recall_meta[item_id] = {
                    "channel": info["best_ch"], "rank": global_rank,
                    "channel_rank": info["best_rank"]}

        return result, recall_meta

    def _union_merge_weighted_rrf(self, channels, limit):
        """加权 RRF 融合：score = Σ weight / (k + 1 + rank), k=60"""
        k = 60
        scores = {}
        for name, lst in channels.items():
            weight = self._weights.get(name, 1)
            for rank, item in enumerate(lst):
                c_int = int(item) if not isinstance(item, int) else item
                item_score = weight / (k + 1 + rank)
                if c_int not in scores:
                    scores[c_int] = {"score": 0.0, "best_rank": rank, "best_ch": name,
                                     "count": 0, "weight_sum": 0}
                entry = scores[c_int]
                entry["score"] += item_score
                entry["count"] += 1
                entry["weight_sum"] += weight
                if rank < entry["best_rank"]:
                    entry["best_rank"] = rank
                    entry["best_ch"] = name

        items = sorted(scores.items(), key=lambda x: -x[1]["score"])
        result = [item_id for item_id, _ in items[:limit]]

        recall_meta = None
        if self._track_meta:
            recall_meta = {}
            for global_rank, (item_id, info) in enumerate(items[:limit]):
                recall_meta[item_id] = {
                    "channel": info["best_ch"], "rank": global_rank,
                    "channel_rank": info["best_rank"]}

        return result, recall_meta

    @staticmethod
    def fuse_dataframes_weighted_rrf(channel_dfs, weights, limit=None, k=60):
        """向量化加权 RRF 融合。

        score = w_ch / (k + 1 + rank_ch), 同一 (user,article) 跨通道 score 求和后取 top-N.
        """
        if limit is None:
            limit = RECALL_CANDIDATE_LIMIT

        frames = []
        for ch_name, df in channel_dfs.items():
            if df.height == 0:
                continue
            w = weights.get(ch_name, 1)
            frames.append(
                df.with_columns([
                    (pl.lit(w, dtype=pl.Float32) / (k + 1.0 + pl.col("rank").cast(pl.Float32))).alias("score"),
                    pl.lit(ch_name).alias("channel"),
                ]).select(["user_id", "article_id", "score", "rank", "channel"])
            )

        if not frames:
            return {}, {}

        combined = pl.concat(frames)
        agg = combined.group_by(["user_id", "article_id"]).agg([
            pl.col("score").sum(),
            pl.col("channel").sort_by("rank").first().alias("best_ch"),
            pl.col("rank").min().alias("best_ch_rank"),
        ])
        topk = (
            agg.sort(["user_id", "score"], descending=[False, True])
            .group_by("user_id")
            .agg([
                pl.col("article_id").head(limit),
                pl.col("best_ch").head(limit),
                pl.col("best_ch_rank").head(limit),
            ])
        )

        cands = {}
        meta = {}
        for row in topk.iter_rows(named=True):
            uid = int(row["user_id"])
            aids = [int(a) for a in row["article_id"]]
            chs = row["best_ch"]
            ch_ranks = row["best_ch_rank"]
            cands[uid] = aids
            meta[uid] = {}
            for i, (aid, ch, cr) in enumerate(zip(aids, chs, ch_ranks)):
                meta[uid][aid] = {"channel": ch, "rank": i, "channel_rank": int(cr)}

        return cands, meta

    @staticmethod
    def fuse_lazy_weighted_rrf(lazy_frames, limit=None, k=60):
        """向量化加权 RRF 融合（Lazy 版本）—— 单次 collect。

        接受已添加 score/channel 列的 LazyFrame 列表，
        内部 pl.concat → group_by.agg → group_by.head → 单次 .collect()。
        消除中间 6+1 次 DataFrame 物化。
        """
        if limit is None:
            limit = RECALL_CANDIDATE_LIMIT

        if not lazy_frames:
            return {}, {}

        combined = pl.concat(lazy_frames)
        agg = combined.group_by(["user_id", "article_id"]).agg([
            pl.col("score").sum(),
            pl.col("channel").sort_by("rank").first().alias("best_ch"),
            pl.col("rank").min().alias("best_ch_rank"),
        ])
        topk = (
            agg.sort(["user_id", "score"], descending=[False, True])
            .group_by("user_id")
            .agg([
                pl.col("article_id").head(limit),
                pl.col("best_ch").head(limit),
                pl.col("best_ch_rank").head(limit),
            ])
            .collect()  # 单次物化点（禁止 streaming=True，R109）
        )

        cands = {}
        meta = {}
        for row in topk.iter_rows(named=True):
            uid = int(row["user_id"])
            aids = [int(a) for a in row["article_id"]]
            chs = row["best_ch"]
            ch_ranks = row["best_ch_rank"]
            cands[uid] = aids
            meta[uid] = {}
            for i, (aid, ch, cr) in enumerate(zip(aids, chs, ch_ranks)):
                meta[uid][aid] = {"channel": ch, "rank": i, "channel_rank": int(cr)}

        return cands, meta

    @staticmethod
    def fuse_lazy_weighted_rrf_df(lazy_frames, limit=None, k=60):
        """Lazy RRF 融合 → DataFrame（跳过 Python dict 中间层）。

        返回 DataFrame: [user_id, article_ids(list), best_chs(list), best_ch_ranks(list)]
        调用方直接 select/explode 写出 parquet，消除 iter_rows() 往返。
        """
        if limit is None:
            limit = RECALL_CANDIDATE_LIMIT

        if not lazy_frames:
            return pl.DataFrame(
                schema={"user_id": pl.Int32, "article_id": pl.List(pl.Int32),
                        "best_ch": pl.List(pl.Utf8), "best_ch_rank": pl.List(pl.Int32)}
            )

        return (
            pl.concat(lazy_frames)
            .group_by(["user_id", "article_id"]).agg([
                pl.col("score").sum(),
                pl.col("channel").sort_by("rank").first().alias("best_ch"),
                pl.col("rank").min().alias("best_ch_rank"),
            ])
            .sort(["user_id", "score"], descending=[False, True])
            .group_by("user_id")
            .agg([
                pl.col("article_id").head(limit),
                pl.col("best_ch").head(limit),
                pl.col("best_ch_rank").head(limit),
            ])
            .collect()
        )

    def recall_one(self, user_id, limit: int | None = None) -> list[int]:
        """Union + dedup 召回（单用户）"""
        if limit is None:
            limit = RECALL_CANDIDATE_LIMIT
        uid = int(user_id)
        budgets = self._budgets
        channels = self._get_channels(uid, budgets)

        result, recall_meta = self._union_merge(channels, limit)
        if self._track_meta:
            self._last_recall_meta.put(uid, recall_meta)

        if len(result) < limit and self._cold_items:
            used = set(result)
            cold_pool = [c for c in self._cold_items if c not in used]
            n_fill = min(limit - len(result), len(cold_pool))
            if n_fill > 0:
                result.extend(_random.sample(cold_pool, n_fill))

        return result

    def recall_one_with_meta(self, user_id, limit: int | None = None) -> tuple[list[int], dict]:
        cands = self.recall_one(user_id, limit=limit)
        return cands, self.get_recall_meta(user_id)

    def get_recall_meta(self, user_id) -> dict:
        if not self._track_meta:
            return {}
        return self._last_recall_meta.get(int(user_id)) or {}

    def get_all_recall_meta(self, user_ids: list[int] | None = None) -> dict[int, dict]:
        if not self._track_meta:
            return {}
        if user_ids is not None:
            user_set = set(user_ids)
            return {uid: self._last_recall_meta.get(uid) or {}
                    for uid in user_set if uid in self._last_recall_meta}
        return dict(self._last_recall_meta.items())

    def get_cache_stats(self) -> dict[str, int | float]:
        if not self._track_meta:
            return {"size": 0, "capacity": 0, "hit_rate": 0.0}
        return self._last_recall_meta.stats()

    def save_recall_cache(self, user_ids: list, cache_dir: str, limit: int = RECALL_CANDIDATE_LIMIT,
                          cands_dict=None, recall_meta=None):
        """跑全量召回并缓存到 parquet（cands + meta），供后续训练复用。

        若 cands_dict/recall_meta 已提供，直接写入缓存（跳过 recall_many）。
        """
        import os
        os.makedirs(cache_dir, exist_ok=True)

        if cands_dict is None:
            cands_dict = self.recall_many(user_ids, limit=limit)
        if recall_meta is None:
            recall_meta = self.get_all_recall_meta()

        # 候选列表：一行一用户，article_ids 为 list 列
        cands_rows = [{"customer_id": uid, "article_ids": aids}
                      for uid, aids in cands_dict.items()]
        cands_df = pl.DataFrame(cands_rows)
        cands_path = os.path.join(cache_dir, "recall_cands.parquet")
        cands_df.write_parquet(cands_path)

        # 元数据：展开为 (customer_id, article_id, channel, rank)
        if recall_meta:
            meta_rows = []
            for uid, meta in recall_meta.items():
                for aid, info in meta.items():
                    meta_rows.append({
                        "customer_id": uid,
                        "article_id": int(aid),
                        "channel": info.get("channel", ""),
                        "rank": info.get("rank", 0),
                        "channel_rank": info.get("channel_rank", info.get("rank", 0)),
                    })
            meta_df = pl.DataFrame(meta_rows)
        else:
            meta_df = pl.DataFrame(schema={"customer_id": pl.Int32, "article_id": pl.Int32, "channel": pl.Utf8, "rank": pl.Int32, "channel_rank": pl.Int32})
        meta_path = os.path.join(cache_dir, "recall_meta.parquet")
        meta_df.write_parquet(meta_path)

        logger.info(f"召回缓存已保存: {len(cands_rows):,} 用户 → {cache_dir}")
        return cands_dict, recall_meta

    @staticmethod
    def load_recall_cache(cache_dir: str) -> tuple[dict[int, list[int]], dict[int, dict]]:
        """从 parquet 加载召回缓存 → (cands_dict, recall_meta)"""
        import os
        cands_path = os.path.join(cache_dir, "recall_cands.parquet")
        meta_path = os.path.join(cache_dir, "recall_meta.parquet")

        cands_df = pl.read_parquet(cands_path)
        cands_dict = {int(row["customer_id"]): list(row["article_ids"])
                      for row in cands_df.iter_rows(named=True)}

        meta_df = pl.read_parquet(meta_path)
        recall_meta: dict[int, dict] = {}
        for row in meta_df.iter_rows(named=True):
            uid = int(row["customer_id"])
            if uid not in recall_meta:
                recall_meta[uid] = {}
            recall_meta[uid][row["article_id"]] = {
                "channel": row["channel"], "rank": row["rank"],
                "channel_rank": row.get("channel_rank", row["rank"])}

        logger.info(f"召回缓存已加载: {len(cands_dict):,} 用户 ← {cache_dir}")
        return cands_dict, recall_meta

    @staticmethod
    def recall_cache_exists(cache_dir: str) -> bool:
        cands_path = os.path.join(cache_dir, "recall_cands.parquet")
        meta_path = os.path.join(cache_dir, "recall_meta.parquet")
        return os.path.exists(cands_path) and os.path.exists(meta_path)

    @staticmethod
    def scan_recall_cache(cache_dir: str) -> tuple[pl.LazyFrame, pl.LazyFrame]:
        """扫描召回缓存返回 LazyFrame，避免一次性加载 4.3GB 全量 dict。

        用于训练样本构建的 lazy mode（TrainingSampleBuilder.build(cands_lazy=, meta_lazy=)）。
        """
        cands_path = os.path.join(cache_dir, "recall_cands.parquet")
        meta_path = os.path.join(cache_dir, "recall_meta.parquet")
        return pl.scan_parquet(cands_path), pl.scan_parquet(meta_path)

    def recall_channels_separately(self, user_ids: list, parallel: bool = True
                                   ) -> dict[str, dict[int, list[int]]]:
        """逐通道召回（不融合），返回 {ch_name: {uid: [item_ids]}}。

        parallel=True 时用 ThreadPoolExecutor 并行扫描各通道 parquet。
        """
        budgets = self._budgets
        channel_names = list(self.channels.keys())

        if parallel and len(channel_names) > 1:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            def _recall_one_channel(name, ch):
                budget = budgets.get(name, 100)
                if hasattr(ch, "recall_many"):
                    return name, ch.recall_many(user_ids, k=budget)
                batch = {}
                for uid in user_ids:
                    cands = ch.recall_one(uid, k=budget)
                    if cands:
                        batch[int(uid)] = cands
                return name, batch

            channel_results = {}
            with ThreadPoolExecutor(max_workers=min(len(channel_names), 8)) as ex:
                futures = {ex.submit(_recall_one_channel, name, ch): name
                          for name, ch in self.channels.items()}
                for f in as_completed(futures):
                    name, batch = f.result()
                    channel_results[name] = batch
            return channel_results

        # 串行路径
        channel_results = {}
        for name, ch in self.channels.items():
            budget = budgets.get(name, 100)
            if hasattr(ch, "recall_many"):
                channel_results[name] = ch.recall_many(user_ids, k=budget)
                continue
            batch = {}
            for uid in user_ids:
                cands = ch.recall_one(uid, k=budget)
                if cands:
                    batch[int(uid)] = cands
            channel_results[name] = batch
        return channel_results

    def fuse_channel_results(self, channel_results: dict, user_ids: list,
                             limit: int | None = None
                             ) -> dict[int, list[int]]:
        """融合已重排的逐通道结果 → {uid: [merged_item_ids]}。

        channel_results: {ch_name: {uid: [item_ids]}}，item 已按重排分数排序。
        uid 键均为 int32。
        """
        if limit is None:
            limit = RECALL_CANDIDATE_LIMIT
        result = {}
        n = len(user_ids)
        report_every = max(1, n // 10)

        for i, uid in enumerate(user_ids):
            uid_int = int(uid)
            channels = {}
            for name in self.channels:
                if name not in channel_results:
                    continue
                stored = channel_results[name]
                channels[name] = stored.get(uid_int, [])

            merged, meta = self._union_merge(channels, limit)

            if len(merged) < limit and self._cold_items:
                used = set(merged)
                cold_pool = [c for c in self._cold_items if c not in used]
                n_fill = min(limit - len(merged), len(cold_pool))
                if n_fill > 0:
                    merged.extend(_random.sample(cold_pool, n_fill))

            if merged:
                result[uid_int] = merged
                if self._track_meta:
                    self._last_recall_meta[uid_int] = meta

            if (i + 1) % report_every == 0:
                logger.info(f"  fuse: {i + 1:,}/{n:,} ({len(result)} with candidates)")

        return result

    def recall_many(self, user_ids: list, limit: int = RECALL_CANDIDATE_LIMIT,
                    parallel: bool = True) -> dict[int, list[int]]:
        """批量多路召回 — Union + dedup（动态适配所有已注入通道）。

        内部调用 recall_channels_separately + fuse_channel_results。
        parallel=True 时通道召回并行执行。
        """
        channel_results = self.recall_channels_separately(user_ids, parallel=parallel)
        return self.fuse_channel_results(channel_results, user_ids, limit=limit)

    def recall_many_with_meta(self, user_ids: list, limit: int = RECALL_CANDIDATE_LIMIT):
        """批量召回 + 元数据，返回 (cands_df, meta_df)。"""
        weight_map = self._weights or {}
        channel_dfs = {}
        for ch_name, channel in self.channels.items():
            if hasattr(channel, 'recall_range_df'):
                min_uid = min(user_ids)
                max_uid = max(user_ids)
                df = channel.recall_range_df(min_uid, max_uid)
                if df.height > 0:
                    channel_dfs[ch_name] = df
            else:
                ch_result = channel.recall_many(user_ids, limit)
                rows = []
                for uid, items in ch_result.items():
                    for rank, aid in enumerate(items):
                        rows.append((int(uid), int(aid), rank))
                if rows:
                    channel_dfs[ch_name] = pl.DataFrame(
                        rows, schema={"user_id": pl.Int32, "article_id": pl.Int32, "rank": pl.Int32},
                        orient="row")

        cands_dict, meta_dict = self.fuse_dataframes_weighted_rrf(
            channel_dfs, weight_map, limit=limit)

        cand_rows = []
        meta_rows = []
        for uid, aids in cands_dict.items():
            cand_rows.append({"user_id": uid, "article_ids": aids})
            if uid in meta_dict:
                for aid, info in meta_dict[uid].items():
                    meta_rows.append({
                        "user_id": uid, "article_id": int(aid),
                        "channel": info.get("channel", ""),
                        "rank": info.get("rank", 0),
                        "channel_rank": info.get("channel_rank", info.get("rank", 0)),
                    })
        cands_df = pl.DataFrame(cand_rows) if cand_rows else pl.DataFrame(schema={"user_id": pl.Int32, "article_ids": pl.List(pl.Int32)})
        meta_df = pl.DataFrame(meta_rows) if meta_rows else None
        return cands_df, meta_df

    @staticmethod
    def from_channel_caches(channel_cache_dir: str, history=None, articles=None,
                            budgets: dict | None = None, weights: dict | None = None,
                            track_meta=True, fusion_strategy="weighted_rrf"):
        """从逐通道 parquet 缓存构建 MultiRecallFusion（跳过 recall_many 调用）。

        优先加载 {channel}_reranked.parquet，不存在时回退到 {channel}.parquet。
        """
        import os as _os

        # 确定要加载的通道集合：budgets 或 weights 的 key 作为白名单
        allowed = None
        if budgets:
            allowed = set(budgets.keys())
        elif weights:
            allowed = set(weights.keys())

        # 扫描目录：区分 _reranked.parquet 和原始 .parquet
        all_files = [f for f in _os.listdir(channel_cache_dir) if f.endswith(".parquet")]
        reranked = set()
        originals = {}
        for f in all_files:
            if f.endswith("_reranked.parquet"):
                ch_name = f.replace("_reranked.parquet", "")
                if allowed is None or ch_name in allowed:
                    reranked.add(ch_name)
            else:
                ch_name = f.replace(".parquet", "")
                originals[ch_name] = f

        channels = {}
        for ch_name, f in sorted(originals.items()):
            if allowed is not None and ch_name not in allowed:
                continue
            # 优先用 _reranked.parquet
            if ch_name in reranked:
                f = f"{ch_name}_reranked.parquet"
            ch_path = _os.path.join(channel_cache_dir, f)
            channels[ch_name] = CachedChannel(ch_name, ch_path)
            tag = "(reranked)" if ch_name in reranked else ""
            logger.info(f"  加载通道缓存: {ch_name} ← {ch_path} {tag}")

        if not channels:
            raise FileNotFoundError(f"未找到通道缓存文件: {channel_cache_dir}")

        return MultiRecallFusion(
            channels=channels, history=history, articles=articles,
            budgets=budgets, weights=weights, track_meta=track_meta,
            fusion_strategy=fusion_strategy,
        )


class CachedChannel:
    """从 parquet 缓存加载的召回通道（只读），兼容 recall_many(uids, k) 接口

    使用 LazyFrame 扫表 + 按需 collect，避免预加载全量 parquet（单通道 ~23 GB → ~0 预加载）。
    user_id 已转为 int32，所有接口统一使用 int 键。
    """

    def __init__(self, name: str, cache_path: str):
        self.name = name
        self._path = cache_path
        self._lazy_df = pl.scan_parquet(cache_path)
        self._cache = LRUCache[int, list[int]](capacity=50000)

    def recall_many(self, user_ids: list, k: int = 300) -> dict[int, list[int]]:
        result = {}
        # 若已全量加载，直接走内存 dict
        if hasattr(self, "_all_dict") and self._all_dict is not None:
            for uid in user_ids:
                uid_int = int(uid)
                aids = self._all_dict.get(uid_int)
                result[uid_int] = aids[:k] if aids else []
            return result

        uncached = []
        for uid in user_ids:
            uid_int = int(uid)
            cached = self._cache.get(uid_int)
            if cached is not None:
                result[uid_int] = cached[:k]
            else:
                uncached.append(uid_int)

        if uncached:
            uncached_set = set(uncached)
            grouped = (
                self._lazy_df
                .filter(pl.col("user_id").is_in(uncached_set))
                .sort(["user_id", "rank"])
                .group_by("user_id")
                .agg(pl.col("article_id"))
                .collect()
            )
            found = set()
            for row in grouped.iter_rows(named=True):
                uid = int(row["user_id"])
                aids = [int(a) for a in row["article_id"]]
                result[uid] = aids[:k]
                self._cache.put(uid, aids)
                found.add(uid)
            for uid in uncached:
                if uid not in found:
                    result[uid] = []

        return result

    def recall_range_df(self, min_uid: int, max_uid: int) -> pl.DataFrame:
        """范围查询 → Polars DataFrame，不经 Python dict 中间层。

        返回 (user_id, article_id, rank) 三列，用于向量化 RRF 融合。
        """
        import time
        t0 = time.time()
        print(f"    {self.name}: 扫描 [{min_uid}, {max_uid}] ...", flush=True)
        result = (
            self._lazy_df
            .filter((pl.col("user_id") >= min_uid) & (pl.col("user_id") <= max_uid))
            .sort(["user_id", "rank"])
            .collect()
        )
        print(f"    {self.name}: {result.height:,} 行 ({time.time()-t0:.0f}s)", flush=True)
        return result

    def recall_range(self, min_uid: int, max_uid: int, k: int = 300) -> dict[int, list[int]]:
        """范围查询: 利用 parquet row group min/max 统计做 predicate pushdown。

        user_id 已排序时，只读取覆盖 [min_uid, max_uid] 的 row group。
        """
        grouped = (
            self._lazy_df
            .filter((pl.col("user_id") >= min_uid) & (pl.col("user_id") <= max_uid))
            .sort(["user_id", "rank"])
            .group_by("user_id")
            .agg(pl.col("article_id"))
            .collect()
        )
        result = {}
        for row in grouped.iter_rows(named=True):
            result[int(row["user_id"])] = [int(a) for a in row["article_id"]][:k]
        return result

    def load_all(self) -> dict[int, list[int]]:
        """全量加载: 单次 group_by 扫描，返回 {uid: [aid]} 常驻内存。

        用于 full 模式融合，消除 per-chunk is_in() 导致的数百次重复扫盘。
        单通道 ~1.6 GB dict，调用方需顺序加载以控制峰值内存。
        """
        if hasattr(self, "_all_dict") and self._all_dict is not None:
            return self._all_dict
        import time
        t0 = time.time()
        print(f"    {self.name}: 扫描+分组中 ...", flush=True)
        grouped = (
            self._lazy_df
            .sort(["user_id", "rank"])
            .group_by("user_id")
            .agg(pl.col("article_id"))
            .collect()
        )
        print(f"    {self.name}: 构建 dict ({len(grouped):,} 用户, {time.time()-t0:.0f}s) ...", flush=True)
        self._all_dict = {}
        for row in grouped.iter_rows(named=True):
            self._all_dict[int(row["user_id"])] = [int(a) for a in row["article_id"]]
        print(f"    {self.name}: {len(self._all_dict):,} 用户 ({time.time()-t0:.0f}s)", flush=True)
        return self._all_dict

    def recall_one(self, user_id, k: int = 300) -> list[int]:
        results = self.recall_many([user_id], k=k)
        return results.get(int(user_id), [])


def get_popular_items(history, top_n=100):
    """全站热门商品"""
    return list(history["article_id"].value_counts().head(top_n)["article_id"])
