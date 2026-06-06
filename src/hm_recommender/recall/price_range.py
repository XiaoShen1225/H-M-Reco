"""
通道 6: 价格区间热门召回

价格区间热门召回：在用户偏好价格区间内推荐热门商品。
将商品按历史均价分为 N 个分位数桶，预计算每桶近 30 天热门，
根据用户历史购买均价定位偏好桶，加权轮询偏好桶及其相邻桶。
"""
import polars as pl
from datetime import timedelta
from ..utils import get_logger

logger = get_logger(__name__)

from .base import AbstractRecallChannel


class PriceRangeRecall(AbstractRecallChannel):
    """价格区间热门召回：在用户偏好价格区间内推荐热门商品

    将商品按历史均价分为 N 个分位数桶，预计算每桶近 30 天热门，
    根据用户历史购买均价定位偏好桶，加权轮询偏好桶及其相邻桶。
    """

    channel_name = "price_range"

    def __init__(self, history, n_buckets=25, top_per_bucket=500, user_index=None):
        self._n_buckets = n_buckets
        self._max_date = history["t_dat"].max()

        # 每商品平均价格
        art_price = history.group_by("article_id").agg(
            pl.col("price").mean().alias("_price"))

        # 价格分位数边界
        prices = art_price["_price"].sort().to_list()
        n = len(prices)
        self._edges = [prices[int(n * (i + 1) / n_buckets)] for i in range(n_buckets - 1)]

        # article → bucket
        art_ids = art_price["article_id"].to_list()
        art_prices = art_price["_price"].to_list()
        self._article_bucket = {
            int(aid): self._assign_bucket(p) for aid, p in zip(art_ids, art_prices)}
        del art_ids, art_prices

        # 每桶近 30 天热门 (Polars lazy + streaming join → group_by)
        bucket_df = pl.DataFrame({
            "article_id": list(self._article_bucket.keys()),
            "_bucket": list(self._article_bucket.values()),
        }, schema={"article_id": pl.Int32, "_bucket": pl.Int8})
        recent30 = history.filter(
            pl.col("t_dat") >= self._max_date - timedelta(days=30))

        bucket_hot_all = (
            recent30.lazy()
            .select(["article_id"])
            .with_columns(pl.col("article_id").cast(pl.Int32))
            .join(bucket_df.lazy(), on="article_id", how="inner")
            .group_by(["_bucket", "article_id"])
            .len()
            .sort(["_bucket", "len"], descending=[False, True])
            .collect(streaming=True)
        )
        self._bucket_hot = {}
        for b in range(n_buckets):
            b_df = bucket_hot_all.filter(pl.col("_bucket") == b).head(top_per_bucket)
            self._bucket_hot[b] = [int(a) for a in b_df["article_id"].to_list()]

        # 用户 → 偏好价格桶 (int_uid 编码)
        user_price = history.group_by("customer_id").agg(
            pl.col("price").mean().alias("_avg_price"))
        self._user_bucket = {}  # int_uid → bucket_idx
        if user_index is not None:
            self._uid_map = user_index.uid_map
        else:
            self._uid_map = {}
        for row in user_price.iter_rows(named=True):
            uid_str = str(row["customer_id"])
            if user_index is not None:
                int_uid = user_index.uid_map.get(uid_str)
                if int_uid is None:
                    continue
            else:
                int_uid = len(self._uid_map)
                self._uid_map[uid_str] = int_uid
            self._user_bucket[int_uid] = self._assign_bucket(row["_avg_price"])

        logger.info(f"  PriceRangeRecall: {n_buckets} 桶, "
              f"边界 {[f'{e:.4f}' for e in self._edges]}, "
              f"覆盖 {len(self._user_bucket)} 用户")

        # ── 预计算桶访问顺序和权重（只依赖 n_buckets，不依赖用户）──
        self._pref_order = {}      # pref → bucket visit order
        self._pref_weights = {}    # pref → {bucket: weight}
        self._pref_round = {}      # pref → round_robin list (filtered to active buckets)
        for pref in range(n_buckets):
            order = [pref]
            for d in range(1, n_buckets):
                lo, hi = pref - d, pref + d
                if lo >= 0:
                    order.append(lo)
                if hi < n_buckets:
                    order.append(hi)
            self._pref_order[pref] = order
            dist_w = {order[0]: 3}
            for b in order[1:3]:
                dist_w[b] = 2
            for b in order:
                dist_w.setdefault(b, 1)
            self._pref_weights[pref] = dist_w
            active = [b for b in order if self._bucket_hot.get(b)]
            rr = []
            for b in active:
                rr.extend([b] * dist_w.get(b, 1))
            self._pref_round[pref] = rr

        # 无偏好 fallback
        self._fallback_order = list(range(n_buckets))
        active_fb = [b for b in self._fallback_order if self._bucket_hot.get(b)]
        self._fallback_round = []
        for b in active_fb:
            self._fallback_round.extend([b] * 1)

    def _assign_bucket(self, price):
        for b, edge in enumerate(self._edges):
            if price < edge:
                return b
        return self._n_buckets - 1

    def recall_one(self, user_id: str | None = None, k: int = 40) -> list[int]:
        uid = str(user_id) if user_id is not None else None
        int_uid = self._uid_map.get(uid) if uid else None
        pref = self._user_bucket.get(int_uid) if int_uid is not None else None

        if pref is not None and pref in self._pref_round:
            round_order = self._pref_round[pref]
            order = self._pref_order[pref]
        else:
            round_order = self._fallback_round
            order = self._fallback_order

        active_buckets = [b for b in order if self._bucket_hot.get(b)]
        if not active_buckets:
            return []

        result = []
        seen = set()
        ptrs = {b: 0 for b in active_buckets}
        active = set(active_buckets)

        while len(result) < k and active:
            for b in round_order:
                if b not in active:
                    continue
                items = self._bucket_hot[b]
                p = ptrs[b]
                while p < len(items) and items[p] in seen:
                    p += 1
                if p >= len(items):
                    active.discard(b)
                    continue
                result.append(items[p])
                seen.add(items[p])
                ptrs[b] = p + 1
                if len(result) >= k:
                    break
        return result

    # ── 通道状态缓存 ──

    def save(self, cache_dir: str):
        import os, json, pathlib
        pathlib.Path(cache_dir).mkdir(parents=True, exist_ok=True)
        state = {
            "edges": self._edges,
            "n_buckets": self._n_buckets,
            "article_bucket": {str(k): v for k, v in self._article_bucket.items()},
            "user_bucket": {str(k): v for k, v in self._user_bucket.items()},
            "bucket_hot": {str(k): v for k, v in self._bucket_hot.items()},
            "uid_map": self._uid_map,
        }
        with open(os.path.join(cache_dir, "state.json"), "w") as f:
            json.dump(state, f)

    @classmethod
    def from_cache(cls, cache_dir: str, user_index=None):
        import os, json
        obj = cls.__new__(cls)
        obj._max_date = None
        obj._uid_map = {}
        with open(os.path.join(cache_dir, "state.json")) as f:
            s = json.load(f)
        obj._n_buckets = s["n_buckets"]
        obj._edges = s["edges"]
        obj._article_bucket = {int(k): v for k, v in s["article_bucket"].items()}
        obj._user_bucket = {int(k): v for k, v in s["user_bucket"].items()}
        obj._bucket_hot = {int(k): v for k, v in s["bucket_hot"].items()}
        if user_index is not None:
            obj._uid_map = user_index.uid_map
        else:
            obj._uid_map = s.get("uid_map", {})
        # 重建轮询结构 (纯计算，无 IO)
        obj._pref_order = {}
        obj._pref_weights = {}
        obj._pref_round = {}
        for pref in range(obj._n_buckets):
            order = [pref]
            for d in range(1, obj._n_buckets):
                lo, hi = pref - d, pref + d
                if lo >= 0: order.append(lo)
                if hi < obj._n_buckets: order.append(hi)
            obj._pref_order[pref] = order
            dist_w = {order[0]: 3}
            for b in order[1:3]: dist_w[b] = 2
            for b in order: dist_w.setdefault(b, 1)
            obj._pref_weights[pref] = dist_w
            active = [b for b in order if obj._bucket_hot.get(b)]
            rr = []
            for b in active: rr.extend([b] * dist_w.get(b, 1))
            obj._pref_round[pref] = rr
        obj._fallback_order = list(range(obj._n_buckets))
        active_fb = [b for b in obj._fallback_order if obj._bucket_hot.get(b)]
        obj._fallback_round = []
        for b in active_fb: obj._fallback_round.extend([b] * 1)
        return obj

    def recall_many(self, user_ids: list, k: int = 40) -> dict[str, list[int]]:
        result = {}
        for uid in user_ids:
            cands = self.recall_one(uid, k=k)
            if cands:
                result[str(uid)] = cands
        return result
