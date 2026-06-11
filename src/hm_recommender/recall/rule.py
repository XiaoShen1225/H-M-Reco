"""
通道 1: 规则召回 (基于历史购买类型)

基于用户历史购买过的 product_type_name 和 index_group_name 召回同类热门商品。
"""
import numpy as np
import polars as pl
from collections import defaultdict
from datetime import timedelta

from ..utils import get_logger
from .base import AbstractRecallChannel

logger = get_logger(__name__)


class CandidateGenerator(AbstractRecallChannel):
    """基于用户历史购买类型的规则召回"""

    channel_name = "rule"

    def __init__(self, articles, history, user_index=None):
        self.articles = articles
        self.history = history

        # 构建 type_index（用 zip 替代 iter_rows，避免逐行转换开销）
        self._type_index = defaultdict(set)
        aids = articles["article_id"].to_list()
        ptypes = articles["product_type_name"].cast(pl.Utf8).to_list()
        igroups = articles["index_group_name"].cast(pl.Utf8).to_list()
        for aid, pt, ig in zip(aids, ptypes, igroups):
            self._type_index[str(pt)].add(aid)
            self._type_index[str(ig)].add(aid)

        max_date = self.history["t_dat"].max()
        history_7d = self.history.filter(pl.col("t_dat") >= max_date - timedelta(days=7))
        self._item_pop = history_7d["article_id"].value_counts()
        self._item_pop_cache = dict(
            zip(self._item_pop["article_id"], self._item_pop["count"])
        )
        self._type_pop = {}
        for t, items in self._type_index.items():
            self._type_pop[t] = sorted(
                items, key=lambda x: self._item_pop_cache.get(x, 0), reverse=True
            )

        # ── 使用共享 UserIndex（如果提供），避免重复构建 uid_map 和 user_purchased ──
        if user_index is not None:
            self._uid_map = user_index.uid_map
            self._user_purchased = user_index.user_items
        else:
            self._uid_map = {}
            self._user_purchased = {}
        self._user_ptypes = {}       # int_uid → frozenset[str]
        self._user_igroups = {}      # int_uid → frozenset[str]
        self._build_user_history(user_index)
        self.history = None  # 释放 31.5M 行 history 引用

    def _build_user_history(self, user_index=None):
        art_attrs = self.articles.select([
            "article_id", "product_type_name", "index_group_name"
        ]).with_columns([
            pl.col("product_type_name").cast(pl.Utf8),
            pl.col("index_group_name").cast(pl.Utf8),
        ])

        have_shared = user_index is not None
        uid_map_get = self._uid_map.get if have_shared else None

        # 分块处理 history → join → 增量构建 user_ptypes/user_igroups，避免 group_by + to_list OOM
        BATCH = 500000
        history_cols = self.history.select(["customer_id", "article_id"])
        for batch in history_cols.iter_slices(BATCH):
            joined = batch.join(art_attrs, on="article_id", how="inner")
            for row in joined.iter_rows(named=True):
                cid = int(row["customer_id"])
                ptype = str(row["product_type_name"]) if row["product_type_name"] else ""
                igroup = str(row["index_group_name"]) if row["index_group_name"] else ""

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

        # 转 frozenset 释放 set 内存
        for uid in list(self._user_ptypes):
            self._user_ptypes[uid] = frozenset(self._user_ptypes[uid])
        for uid in list(self._user_igroups):
            self._user_igroups[uid] = frozenset(self._user_igroups[uid])

    _cold_start_warned = False

    def recall_one(self, user_id: str, k: int = 500) -> list[int]:
        int_uid = self._uid_map.get(int(user_id))
        if int_uid is None:
            if not CandidateGenerator._cold_start_warned:
                logger.warning("部分用户无历史记录，使用冷启动兜底 (仅警告一次)")
                CandidateGenerator._cold_start_warned = True
            return list(self._item_pop.head(k)["article_id"].to_list())

        u_ptypes = self._user_ptypes.get(int_uid, frozenset())
        u_igroups = self._user_igroups.get(int_uid, frozenset())
        purchased_arr = self._user_purchased.get(int_uid)

        def _not_purchased(aid):
            if purchased_arr is None:
                return True
            idx = np.searchsorted(purchased_arr, aid)
            return idx >= len(purchased_arr) or purchased_arr[idx] != aid

        if not u_ptypes and not u_igroups:
            return list(self._item_pop.head(k)["article_id"].to_list())

        used = set()
        result = []

        # 辅助：从 type_pop 中取前 n 个未购买商品（早停，不扫描全量列表）
        def _take_unpurchased(type_name, n):
            pool = []
            for a in self._type_pop.get(type_name, []):
                if _not_purchased(a):
                    pool.append(a)
                    if len(pool) >= n:
                        break
            return pool

        # Phase 1: product_type_name first
        if u_ptypes:
            ptype_list = list(u_ptypes)
            k_ptype = max(10, int(k * 0.7) // len(ptype_list) + 1)
            ptype_pools = {}
            for t in ptype_list:
                pool = _take_unpurchased(t, k_ptype)
                if pool:
                    ptype_pools[t] = pool

            if ptype_pools:
                ptrs = {t: 0 for t in ptype_pools}
                active = set(ptype_pools.keys())
                ptype_limit = int(k * 0.7)
                while len(result) < ptype_limit and active:
                    for t in ptype_pools:
                        if t not in active:
                            continue
                        lst = ptype_pools[t]
                        p = ptrs[t]
                        while p < len(lst) and lst[p] in used:
                            p += 1
                        if p >= len(lst):
                            active.discard(t)
                            continue
                        result.append(int(lst[p]))
                        used.add(lst[p])
                        ptrs[t] = p + 1
                        if len(result) >= ptype_limit:
                            break

        # Phase 2: fill remaining with index_group_name
        remaining = k - len(result)
        if remaining > 0 and u_igroups:
            igroup_list = list(u_igroups - u_ptypes)
            if igroup_list:
                k_igroup = max(10, remaining // len(igroup_list) + 1)
                igroup_pools = {}
                for t in igroup_list:
                    pool = _take_unpurchased(t, k_igroup)
                    if pool:
                        igroup_pools[t] = pool

                if igroup_pools:
                    ptrs = {t: 0 for t in igroup_pools}
                    active = set(igroup_pools.keys())
                    while len(result) < k and active:
                        for t in igroup_pools:
                            if t not in active:
                                continue
                            lst = igroup_pools[t]
                            p = ptrs[t]
                            while p < len(lst) and lst[p] in used:
                                p += 1
                            if p >= len(lst):
                                active.discard(t)
                                continue
                            result.append(int(lst[p]))
                            used.add(lst[p])
                            ptrs[t] = p + 1
                            if len(result) >= k:
                                break

        return result

    def recall_many(self, user_ids: list, k: int = 500) -> dict[str, list[int]]:
        result = {}
        for uid in user_ids:
            cands = self.recall_one(uid, k=k)
            if cands:
                result[int(uid)] = cands
        return result
