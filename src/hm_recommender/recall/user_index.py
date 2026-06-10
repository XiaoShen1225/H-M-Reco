"""
共享用户索引 — 所有召回通道的 str→int 映射 + 购买历史只构建一次
"""
import numpy as np
import polars as pl


class UserIndex:
    """共享用户索引：构建一次，所有召回通道复用。

    消除 5 份独立的 _uid_map (每份 ~80 MB) 和 3 份用户购买历史副本 (~1.5 GB)。
    """

    def __init__(self, history):
        # 按时间排序 → 每个用户的商品列表保持时间顺序 (最近在后)
        sorted_hist = history.sort("t_dat")
        ug = sorted_hist.group_by("customer_id").agg(
            pl.col("article_id").alias("_items")
        )
        self.uid_map = {}        # int_uid → internal_idx
        self.user_items = {}     # internal_idx → ndarray[int32] (chronological)
        self.n_users = len(ug)

        for i, row in enumerate(ug.iter_rows(named=True)):
            uid_int = int(row["customer_id"])
            self.uid_map[uid_int] = i
            self.user_items[i] = np.array(row["_items"], dtype=np.int32)

    def get_int_uid(self, user_id):
        return self.uid_map.get(int(user_id))

    def get_items(self, user_id):
        int_uid = self.uid_map.get(int(user_id))
        if int_uid is None:
            return np.array([], dtype=np.int32)
        return self.user_items.get(int_uid, np.array([], dtype=np.int32))
