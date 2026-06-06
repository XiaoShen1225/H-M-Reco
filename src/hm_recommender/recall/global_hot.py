"""
通道: 全局热门召回 — 全站热门 + 近 30 天趋势
"""
import polars as pl
from datetime import timedelta

from .base import AbstractRecallChannel


class GlobalHotRecall(AbstractRecallChannel):
    """全局热门召回：全站热门 + 近 30 天趋势，合并去重"""

    channel_name = "global_hot"

    def __init__(self, history, all_time_n=300, recent_n=300, user_index=None):
        max_date = history["t_dat"].max()

        # 全站热门
        self._all_time = [
            int(a) for a in
            history["article_id"].value_counts().head(all_time_n)["article_id"].to_list()
        ]

        # 近 30 天趋势
        recent = history.filter(pl.col("t_dat") >= max_date - timedelta(days=30))
        self._recent = [
            int(a) for a in
            recent["article_id"].value_counts().head(recent_n)["article_id"].to_list()
        ]

        # 合并：trending first, then all-time filler
        seen = set(self._recent)
        self._merged = list(self._recent)
        for a in self._all_time:
            if a not in seen:
                self._merged.append(a)
                seen.add(a)

    def recall_one(self, user_id: str, k: int = 100) -> list[int]:
        return self._merged[:k]

    def recall_many(self, user_ids: list, k: int = 100) -> dict[str, list[int]]:
        top = self._merged[:k]
        return {str(uid): top for uid in user_ids}
