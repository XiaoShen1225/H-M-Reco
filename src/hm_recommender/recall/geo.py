"""
Geo-Based Recall — 区域热度召回

按 postal_code 前 4 位划分区域，计算每个区域的商品热度。
用 Lift 分数 (区域热度 / 全局热度) 提取区域独特偏好，
与 trending(全局时衰) 信号正交。
"""
import numpy as np
import polars as pl
from collections import defaultdict

from .base import AbstractRecallChannel


class GeoBasedRecall(AbstractRecallChannel):
    """区域热度召回：每个区域的热门商品，用 Lift 过滤全局热门"""

    channel_name = "geo"

    def __init__(self, articles, history, customers=None,
                 min_region_count=5, top_k=300, user_index=None):
        self._top_k = top_k
        self._user_index = user_index

        # 全局热度
        global_pop = history["article_id"].value_counts()
        self._global_counts = dict(zip(
            global_pop["article_id"], global_pop["count"]
        ))
        self._global_pop = [int(a) for a in global_pop.head(300)["article_id"].to_list()]

        # ── 构建区域 → 用户映射 ──
        if customers is not None:
            region_map = self._build_region_map(customers)
        else:
            # fallback: 没有 customers 表时，所有人归入同一个区域
            region_map = defaultdict(lambda: "global")

        # ── 用户 → 区域 ──
        uid_to_region: dict[str, str] = {}
        for row in customers.select(["customer_id", "postal_code"]).iter_rows(named=True):
            uid_to_region[str(row["customer_id"])] = region_map.get(
                str(row["postal_code"]), "global"
            )

        # ── 区域热度 ──
        # history join region → count per (region, article)
        hist_with_region = history.with_columns(
            pl.col("customer_id").cast(pl.Utf8).replace_strict(uid_to_region, default="global")
            .alias("region")
        )
        region_counts = (
            hist_with_region
            .group_by(["region", "article_id"])
            .len()
            .rename({"len": "rcount"})
        )

        # ── 区域 Lift 分数 ──
        # lift = regional_count / global_count
        region_counts = region_counts.with_columns([
            pl.col("article_id").replace_strict(self._global_counts, default=1)
            .alias("global_count")
        ])
        region_counts = region_counts.with_columns(
            (pl.col("rcount") / pl.col("global_count")).alias("lift")
        )

        # 过滤: 区域至少 min_region_count 次购买, lift > 1.5
        region_counts = region_counts.filter(
            (pl.col("rcount") >= min_region_count) & (pl.col("lift") > 1.5)
        )

        # 每个区域按 rcount * lift 排序取 top
        region_counts = region_counts.with_columns(
            (pl.col("rcount").cast(pl.Float32) * pl.col("lift")).alias("score")
        )

        self._region_items: dict[str, list[int]] = {}
        for region in region_counts["region"].unique().to_list():
            items = (
                region_counts
                .filter(pl.col("region") == region)
                .sort("score", descending=True)
                .head(top_k * 2)  # 留余量给去重
                ["article_id"].to_list()
            )
            self._region_items[region] = [int(a) for a in items]

        self._uid_to_region = uid_to_region
        self._article_ids = np.array(articles["article_id"].to_list(), dtype=np.int32)

        # 品类映射 (用于过滤)
        aid_to_type = dict(zip(
            articles["article_id"].to_list(),
            articles["product_type_name"].cast(pl.Utf8).to_list(),
        ))
        self._aid_to_type = {int(k): v for k, v in aid_to_type.items()}

        # 用户品类历史
        self._user_ptypes: dict[str, set] = {}
        if user_index is not None:
            for uid_int, int_uid in user_index.uid_map.items():
                items = user_index.get_items(uid_int)
                ptypes = set()
                for aid in items:
                    t = self._aid_to_type.get(int(aid))
                    if t:
                        ptypes.add(t)
                self._user_ptypes[uid_int] = ptypes

    @staticmethod
    def _build_region_map(customers):
        """postal_code 前 4 位 → 合并罕见区域为 'Other'"""
        codes = customers["postal_code"].cast(pl.Utf8).str.slice(0, 4)
        freqs = codes.value_counts()
        total = freqs["count"].sum()
        freqs = freqs.with_columns((pl.col("count") / total).alias("freq"))
        rare = set(
            freqs.filter(pl.col("freq") < 0.001)["postal_code"].to_list()
        )
        region_map = {}
        for row in customers.select(["postal_code"]).iter_rows(named=True):
            pc = str(row["postal_code"])
            prefix = pc[:4] if len(pc) >= 4 else pc
            region_map[pc] = "Other" if prefix in rare else prefix
        return region_map

    # ── 召回 ──

    def recall_one(self, user_id: str, k: int | None = None) -> list[int]:
        if k is None:
            k = self._top_k
        result = self.recall_many([user_id], k=k)
        return result.get(str(user_id), self._global_pop[:k])

    def recall_many(self, user_ids: list, k: int | None = None) -> dict[str, list[int]]:
        if k is None:
            k = self._top_k

        result: dict[str, list[int]] = {}
        for uid in user_ids:
            uid_int = int(uid)
            region = self._uid_to_region.get(uid_int, "global")
            candidates = self._region_items.get(region, [])
            if not candidates:
                candidates = self._global_pop

            # 品类过滤：优先推荐用户买过的品类
            ptypes = self._user_ptypes.get(uid_int, set())
            top = []
            seen = set()
            # 先推同品类
            if ptypes:
                for aid in candidates:
                    if aid in seen:
                        continue
                    seen.add(aid)
                    if self._aid_to_type.get(aid) in ptypes:
                        top.append(aid)
                        if len(top) >= k:
                            break
            # 不足则补全区域其他热门
            if len(top) < k:
                for aid in candidates:
                    if aid in seen:
                        continue
                    seen.add(aid)
                    top.append(aid)
                    if len(top) >= k:
                        break

            # 屏蔽已购
            if self._user_index is not None:
                purchased = set()
                for aid in self._user_index.get_items(uid_int):
                    purchased.add(int(aid))
                top = [a for a in top if a not in purchased]

            result[uid_int] = top[:k] if top else self._global_pop[:k]

        return result

    # ── 缓存 ──

    def save(self, cache_dir: str):
        import pathlib, json, os
        pathlib.Path(cache_dir).mkdir(parents=True, exist_ok=True)
        mappings = {
            "uid_to_region": self._uid_to_region,
            "region_items": {r: items for r, items in self._region_items.items()},
            "global_pop": self._global_pop,
            "top_k": self._top_k,
        }
        with open(os.path.join(cache_dir, "geo_mappings.json"), "w") as f:
            json.dump(mappings, f)

    @classmethod
    def from_cache(cls, cache_dir: str, user_index=None):
        import json, os
        obj = cls.__new__(cls)
        obj._user_index = user_index
        obj._article_ids = None
        obj._aid_to_type = {}
        obj._user_ptypes = {}
        obj._global_counts = {}

        with open(os.path.join(cache_dir, "geo_mappings.json")) as f:
            m = json.load(f)
        obj._uid_to_region = m["uid_to_region"]
        obj._region_items = {r: items for r, items in m["region_items"].items()}
        obj._global_pop = m["global_pop"]
        obj._top_k = m.get("top_k", 300)
        return obj
