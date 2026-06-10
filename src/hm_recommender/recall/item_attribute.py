"""
通道: 物品属性召回 — 品类/颜色/部门/索引组偏好匹配

统计用户最常购买的属性值，从匹配商品池中轮询召回。
零行为依赖，属性索引从 articles 表即时构建。
"""
import json
import os
import pathlib
from collections import defaultdict, Counter
import polars as pl

import numpy as np

from .base import AbstractRecallChannel
from ..utils import get_logger

logger = get_logger(__name__)


class ItemAttributeRecall(AbstractRecallChannel):
    """物品属性召回：品类 + 颜色 + 部门 + 索引组偏好匹配"""

    channel_name = "item_attribute"

    ATTRS = ["product_type_name", "department_no", "index_group_name", "colour_group_name"]

    def __init__(self, articles, history, top_per_attr=200, user_index=None):
        self._top_per_attr = top_per_attr
        self._user_index = user_index

        # ── 属性值 → article_id 列表 ──
        self._attr_index = {}
        for attr in self.ATTRS:
            col = articles[attr].cast(str)
            grouped = (articles.group_by(col).agg(pl.col("article_id"))
                        .to_dict(as_series=False))
            self._attr_index[attr] = {
                str(k): [int(a) for a in v]
                for k, v in zip(grouped[attr], grouped["article_id"])
            }

        # ── article_id → {attr: value} 映射（供 _get_user_attrs 查询） ──
        art_df = articles.select(["article_id"] + self.ATTRS).with_columns(
            pl.col("article_id").cast(int))
        self._article_attrs = {}
        for row in art_df.iter_rows(named=True):
            aid = int(row["article_id"])
            self._article_attrs[aid] = {a: str(row[a]) for a in self.ATTRS}

        # ── 热门属性值（冷启动 fallback） ──
        self._top_attr_vals = {}
        for attr in self.ATTRS:
            vc = articles[attr].cast(str).value_counts().head(3)
            self._top_attr_vals[attr] = vc[attr].to_list()

        # ── global_pop ──
        if history is not None:
            self._global_pop = [int(a) for a in
                history["article_id"].value_counts().head(300)["article_id"].to_list()]
        else:
            self._global_pop = []

        logger.info(f"  ItemAttribute: {len(self.ATTRS)} 属性, "
              f"{len(self._article_attrs):,} 商品属性映射, "
              f"索引: {', '.join(f'{a}={len(self._attr_index[a])}' for a in self.ATTRS)}")

    def _get_user_attrs(self, uid: str) -> dict[str, list]:
        """统计用户历史购买中最常见的属性值（按频率降序，每属性最多 top 3）"""
        if self._user_index is None:
            return self._top_attr_vals

        items = self._user_index.get_items(uid)
        if items is None or len(items) == 0:
            return self._top_attr_vals

        counters = {a: Counter() for a in self.ATTRS}
        for aid in items:
            aid_int = int(aid)
            attrs = self._article_attrs.get(aid_int)
            if attrs is None:
                continue
            for a in self.ATTRS:
                counters[a][attrs[a]] += 1

        result = {}
        for a in self.ATTRS:
            top = [val for val, _ in counters[a].most_common(3)]
            if top:
                result[a] = top
        return result if result else self._top_attr_vals

    def recall_one(self, user_id: str, k: int = 200) -> list[int]:
        uid = str(user_id)
        user_attrs = self._get_user_attrs(uid)

        result = []
        seen = set()
        ptr = {a: 0 for a in user_attrs}

        while len(result) < k:
            added = False
            for attr, vals in user_attrs.items():
                for val in vals:
                    pool = self._attr_index.get(attr, {}).get(val, [])
                    p = ptr[attr]
                    while p < len(pool) and pool[p] in seen:
                        p += 1
                    if p < len(pool):
                        result.append(pool[p])
                        seen.add(pool[p])
                        ptr[attr] = p + 1
                        added = True
                        if len(result) >= k:
                            break
                if len(result) >= k:
                    break
            if not added:
                break

        # 填充 global_pop
        for aid in self._global_pop:
            if len(result) >= k:
                break
            if aid not in seen:
                result.append(aid)

        return result[:k]

    def recall_many(self, user_ids: list, k: int = 200) -> dict[str, list[int]]:
        result = {}
        for uid in user_ids:
            cands = self.recall_one(int(uid), k=k)
            if cands:
                result[int(uid)] = cands
        return result

    def save(self, cache_dir: str):
        pathlib.Path(cache_dir).mkdir(parents=True, exist_ok=True)
        state = {
            "attr_index": {a: {str(k): v for k, v in idx.items()}
                           for a, idx in self._attr_index.items()},
            "top_attr_vals": self._top_attr_vals,
            "global_pop": self._global_pop,
            "top_per_attr": self._top_per_attr,
        }
        # article_attrs 太大，保存为 json（只含 int key）
        with open(os.path.join(cache_dir, "state.json"), "w") as f:
            json.dump(state, f)
        with open(os.path.join(cache_dir, "article_attrs.json"), "w") as f:
            json.dump({str(k): v for k, v in self._article_attrs.items()}, f)

    @classmethod
    def from_cache(cls, cache_dir: str, user_index=None):
        obj = cls.__new__(cls)
        obj._user_index = user_index
        with open(os.path.join(cache_dir, "state.json")) as f:
            s = json.load(f)
        obj._attr_index = {a: {str(k): v for k, v in idx.items()}
                           for a, idx in s["attr_index"].items()}
        obj._top_attr_vals = s["top_attr_vals"]
        obj._global_pop = s["global_pop"]
        obj._top_per_attr = s.get("top_per_attr", 200)
        if os.path.exists(os.path.join(cache_dir, "article_attrs.json")):
            with open(os.path.join(cache_dir, "article_attrs.json")) as f:
                obj._article_attrs = {int(k): v for k, v in json.load(f).items()}
        else:
            obj._article_attrs = {}
        return obj
