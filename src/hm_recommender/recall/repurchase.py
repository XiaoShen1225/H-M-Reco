"""
通道 5: 复购召回

复购召回：推荐用户历史高频/近期购买过的商品，
精准捕获 4.14% 复购信号，按购买频次 × 时间衰减排序。
"""
import numpy as np
import polars as pl
from collections import Counter
from ..utils import get_logger

logger = get_logger(__name__)

from .base import AbstractRecallChannel


class RepurchaseRecall(AbstractRecallChannel):
    """复购召回：推荐用户历史高频/近期购买过的商品

    精准捕获 4.14% 复购信号，按购买频次 × 时间衰减排序。
    """

    channel_name = "repurchase"

    def __init__(self, history, user_index=None):
        self._user_items = {}   # uid → np.ndarray[int32] (按频次降序)
        self._max_date = history["t_dat"].max()
        if user_index is not None:
            self._uid_map = user_index.uid_map
        else:
            self._uid_map = {}
        # 冷启动 fallback: 全局热门
        pop_counts = history["article_id"].value_counts()
        self._global_pop = [int(a) for a in pop_counts.head(300)["article_id"].to_list()]
        self._build(history, user_index)

    def _build(self, history, user_index=None):
        # lazy + streaming group_by，避免 with_columns 先行物化 31.8M 行副本
        ug = (
            history.lazy()
            .with_columns(
                (self._max_date - pl.col("t_dat")).dt.total_days().alias("_days_ago")
            )
            .group_by("customer_id")
            .agg([pl.col("article_id"), pl.col("_days_ago")])
            .collect(streaming=True)
        )
        uid_idx = 0
        for row in ug.iter_rows(named=True):
            uid_int = str(row["customer_id"])
            items = row["article_id"]
            days = row["_days_ago"]
            cnt = Counter()
            best_day = {}
            for a, d in zip(items, days):
                a = int(a)
                cnt[a] += 1
                if a not in best_day or d < best_day[a]:
                    best_day[a] = d
            sorted_items = sorted(cnt.keys(),
                key=lambda a: (cnt[a], -best_day[a]), reverse=True)
            if sorted_items:
                if user_index is not None:
                    int_uid = user_index.uid_map.get(uid_int, uid_idx)
                    if int_uid == uid_idx:
                        uid_idx += 1
                else:
                    int_uid = uid_idx
                    uid_idx += 1
                    self._uid_map[uid_int] = int_uid
                self._user_items[int_uid] = np.array(sorted_items, dtype=np.int32)

        logger.info(f"  RepurchaseRecall: {len(self._user_items)} 用户")

    def recall_one(self, user_id: str, k: int = 30) -> list[int]:
        int_uid = self._uid_map.get(str(user_id))
        if int_uid is None:
            return self._global_pop[:k]
        arr = self._user_items[int_uid]
        return arr[:k].tolist()

    def recall_many(self, user_ids: list, k: int = 30) -> dict[str, list[int]]:
        result = {}
        for uid in user_ids:
            uid_int = int(uid)
            cands = self.recall_one(uid_int, k=k)
            if cands:
                result[uid_int] = cands
        return result
