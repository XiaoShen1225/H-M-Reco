"""通道: 时间衰减流行度 — 同品类 trending 商品召回"""
import numpy as np
import polars as pl
from collections import defaultdict
from datetime import timedelta

from .base import AbstractRecallChannel


class TrendingRecall(AbstractRecallChannel):
    """时间衰减流行度：用户历史品类 × 指数衰减热门度"""

    channel_name = "trending"

    def __init__(self, articles, history, user_index=None,
                 half_life_days=7, cold_backfill=True):
        # ── 时间衰减分数 ──
        max_date = history["t_dat"].max()
        history_with_days = history.with_columns(
            ((max_date - pl.col("t_dat")).dt.total_days().cast(pl.Float32)).alias("days_ago")
        )
        lam = np.log(2) / half_life_days
        history_with_days = history_with_days.with_columns(
            (pl.col("days_ago") * (-lam)).exp().alias("time_weight")
        )
        item_scores = (
            history_with_days
            .group_by("article_id")
            .agg(pl.col("time_weight").sum().alias("trending_score"))
            .sort("trending_score", descending=True)
        )
        self._trending_items = item_scores["article_id"].to_list()
        self._trending_scores = dict(zip(
            item_scores["article_id"], item_scores["trending_score"]
        ))

        # ── 品类 → 按 trending 排序的商品 ──
        aids = articles["article_id"].to_list()
        ptypes = articles["product_type_name"].cast(pl.Utf8).to_list()
        igroups = articles["index_group_name"].cast(pl.Utf8).to_list()

        self._type_items = defaultdict(list)
        for aid, pt, ig in zip(aids, ptypes, igroups):
            self._type_items[str(pt)].append(aid)
            self._type_items[str(ig)].append(aid)

        for t in self._type_items:
            self._type_items[t].sort(key=lambda x: self._trending_scores.get(x, 0), reverse=True)

        # ── 用户品类历史 (复用 rule.py 的逻辑) ──
        if user_index is not None:
            self._uid_map = user_index.uid_map
            self._user_purchased = user_index.user_items
        else:
            self._uid_map = {}
            self._user_purchased = {}

        self._user_ptypes = {}
        self._user_igroups = {}
        self._build_user_categories(articles, history, user_index)

        self._cold_backfill = cold_backfill
        self._cold_list = self._trending_items[:300]

    def _build_user_categories(self, articles, history, user_index):
        art_attrs = articles.select([
            "article_id", "product_type_name", "index_group_name"
        ]).with_columns([
            pl.col("product_type_name").cast(pl.Utf8),
            pl.col("index_group_name").cast(pl.Utf8),
        ])

        have_shared = user_index is not None
        uid_map_get = self._uid_map.get if have_shared else None

        BATCH = 500000
        for batch in history.select(["customer_id", "article_id"]).iter_slices(BATCH):
            joined = batch.join(art_attrs, on="article_id", how="inner")
            for row in joined.iter_rows(named=True):
                cid = int(row["customer_id"])
                ptype = str(row.get("product_type_name", "") or "")
                igroup = str(row.get("index_group_name", "") or "")

                if have_shared:
                    int_uid = uid_map_get(cid)
                    if int_uid is None:
                        continue
                else:
                    int_uid = self._uid_map.get(cid)
                    if int_uid is None:
                        int_uid = len(self._uid_map)
                        self._uid_map[cid] = int_uid

                if ptype:
                    s = self._user_ptypes.get(int_uid)
                    if s is None:
                        self._user_ptypes[int_uid] = {ptype}
                    else:
                        s.add(ptype)
                if igroup:
                    s = self._user_igroups.get(int_uid)
                    if s is None:
                        self._user_igroups[int_uid] = {igroup}
                    else:
                        s.add(igroup)

        for uid in list(self._user_ptypes):
            self._user_ptypes[uid] = frozenset(self._user_ptypes[uid])
        for uid in list(self._user_igroups):
            self._user_igroups[uid] = frozenset(self._user_igroups[uid])

    def recall_one(self, user_id: str, k: int = 300) -> list[int]:
        int_uid = self._uid_map.get(int(user_id))
        if int_uid is None or self._cold_backfill:
            if int_uid is None:
                return self._cold_list[:k]
            # 有用户但无品类信息的回退
            u_ptypes = self._user_ptypes.get(int_uid, frozenset())
            u_igroups = self._user_igroups.get(int_uid, frozenset())
            if not u_ptypes and not u_igroups:
                return self._cold_list[:k]

        u_ptypes = self._user_ptypes.get(int_uid, frozenset())
        u_igroups = self._user_igroups.get(int_uid, frozenset())

        purchased_arr = self._user_purchased.get(int_uid)

        def _not_purchased(aid):
            if purchased_arr is None:
                return True
            idx = np.searchsorted(purchased_arr, aid)
            return idx >= len(purchased_arr) or purchased_arr[idx] != aid

        used = set()
        result = []

        all_types = list(u_ptypes) + [t for t in u_igroups if t not in u_ptypes]
        if not all_types:
            return self._cold_list[:k]

        # Round-robin across user's categories, picking trending items from each
        ptrs = {t: 0 for t in all_types}
        active = set(all_types)
        while len(result) < k and active:
            for t in all_types:
                if t not in active:
                    continue
                pool = self._type_items.get(t, [])
                p = ptrs[t]
                while p < len(pool) and (pool[p] in used or not _not_purchased(pool[p])):
                    p += 1
                if p >= len(pool):
                    active.discard(t)
                    continue
                result.append(int(pool[p]))
                used.add(pool[p])
                ptrs[t] = p + 1
                if len(result) >= k:
                    break

        return result

    def recall_many(self, user_ids: list, k: int = 300) -> dict[str, list[int]]:
        result = {}
        for uid in user_ids:
            cands = self.recall_one(uid, k=k)
            if cands:
                result[int(uid)] = cands
        return result
