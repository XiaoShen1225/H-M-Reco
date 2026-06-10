"""通道: 同交易互补商品 — 同一次购物中的搭配关系 (Lift 度量)"""
import numpy as np
import polars as pl
from collections import defaultdict

from .base import AbstractRecallChannel


class ComplementRecall(AbstractRecallChannel):
    """同交易互补：在同一次购物中共同出现的商品 (Lift > 1 表示互补)"""

    channel_name = "complement"

    def __init__(self, articles, history, user_index=None,
                 min_co_count=3, min_lift=1.5, max_neighbors=100):
        # ── 按 (customer_id, t_dat) 分组构建篮子 ──
        baskets = (
            history
            .group_by(["customer_id", "t_dat"])
            .agg(pl.col("article_id").alias("items"))
        )
        # 过滤掉只有 1 个商品的篮子
        baskets = baskets.filter(pl.col("items").list.len() >= 2)
        print(f"  [complement] 篮子数: {len(baskets):,} (≥2 商品)")

        # ── 计算共现计数 ──
        pair_counts = defaultdict(int)
        item_freq = defaultdict(int)

        for row in baskets.iter_rows(named=True):
            items = row["items"]
            n = len(items)
            for i in range(n):
                a = int(items[i])
                item_freq[a] += 1
                for j in range(i + 1, n):
                    b = int(items[j])
                    pair_key = (a, b) if a < b else (b, a)
                    pair_counts[pair_key] += 1

        total_items = sum(item_freq.values())
        total_baskets = len(baskets)

        # ── 计算 Lift 并构建邻居表 ──
        self._neighbors = defaultdict(list)

        for (a, b), co_count in pair_counts.items():
            if co_count < min_co_count:
                continue
            # Lift(A,B) = P(A∧B) / (P(A)×P(B))
            #            = (co_count/N) / ((freq_a/N) * (freq_b/N))
            #            = co_count * N / (freq_a * freq_b)
            lift = co_count * total_baskets / (item_freq[a] * item_freq[b])
            if lift >= min_lift:
                self._neighbors[a].append((b, lift, co_count))
                self._neighbors[b].append((a, lift, co_count))

        for item in self._neighbors:
            self._neighbors[item].sort(key=lambda x: -x[1])  # sort by lift DESC
            self._neighbors[item] = self._neighbors[item][:max_neighbors]

        items_with_neighbors = len(self._neighbors)
        total_pairs = sum(len(v) for v in self._neighbors.values())
        print(f"  [complement] {items_with_neighbors:,} items with neighbors, "
              f"{total_pairs:,} total pairs (lift ≥ {min_lift})")

        # ── 用户历史 ──
        if user_index is not None:
            self._uid_map = user_index.uid_map
            self._user_purchased = user_index.user_items
        else:
            self._uid_map = {}
            self._user_purchased = {}

        self._fallback_items = sorted(item_freq.keys(),
                                       key=lambda x: item_freq[x], reverse=True)[:300]

    def recall_one(self, user_id: str, k: int = 300) -> list[int]:
        int_uid = self._uid_map.get(str(user_id))
        if int_uid is None:
            return self._fallback_items[:k]

        purchased_arr = self._user_purchased.get(int_uid)
        if purchased_arr is None or len(purchased_arr) == 0:
            return self._fallback_items[:k]

        # 取最近 N 件购买作为种子
        seed_items = list(purchased_arr[-30:])  # 最近 30 件

        used = set()
        result = []

        # Phase 1: 从每个种子取 Lift 最高的邻居
        neighbor_pool = []
        for seed in reversed(seed_items):  # 最近购买优先
            for nb, lift, _ in self._neighbors.get(int(seed), []):
                if nb not in used:
                    neighbor_pool.append(nb)
                    used.add(nb)
                    if len(neighbor_pool) >= k:
                        break
            if len(neighbor_pool) >= k:
                break

        # 去重 + 排除已购买
        purchased_set = set(int(x) for x in purchased_arr)
        for nb in neighbor_pool:
            if nb not in purchased_set:
                result.append(nb)
                if len(result) >= k:
                    break

        # Phase 2: 不够 k 时用热门兜底
        if len(result) < k:
            for item in self._fallback_items:
                if item not in used and item not in purchased_set:
                    result.append(int(item))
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
