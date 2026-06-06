"""
Content-Based Recall — 商品描述文本语义召回

用 SentenceTransformer 编码商品描述，用户风格画像 = 历史商品嵌入的
时间加权平均，与全量商品向量做点积取 top-k。基于内容语义，与现有
行为/共现/热度通道完全正交，可覆盖冷门/长尾商品。
"""
import numpy as np
import os as _os
import json as _json
from datetime import datetime, timedelta
from ..utils import get_logger

# 国内环境优先使用 HF 镜像
_os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

logger = get_logger(__name__)

from .base import AbstractRecallChannel


class ContentBasedRecall(AbstractRecallChannel):
    """商品描述文本语义召回

    用 sentence-transformers 编码 detail_desc，用户画像 = 历史商品
    嵌入的 recency-weighted average。L2 归一化后用余弦相似度检索。
    """

    channel_name = "content"

    def __init__(self, articles, history,
                 model_name="all-MiniLM-L6-v2",
                 top_k=300, user_index=None):
        self._top_k = top_k
        self._user_index = user_index
        self._model_name = model_name

        self._article_ids = np.array(articles["article_id"].to_list(), dtype=np.int32)

        self._item_to_idx: dict[int, int] = {}
        self._idx_to_item: dict[int, int] = {}
        self._uid_to_row: dict[str, int] = {}
        self._row_to_uid: dict[int, str] = {}

        self._model = None
        self._item_embs: np.ndarray | None = None
        self._user_vecs: np.ndarray | None = None

        # 冷启动 fallback
        pop_counts = history["article_id"].value_counts()
        self._global_pop = [int(a) for a in pop_counts.head(300)["article_id"].to_list()]

        self._build(articles, history)

    # ── 构建 ──

    def _build(self, articles, history):
        """编码商品描述 → 构建用户画像"""
        from sentence_transformers import SentenceTransformer

        logger.info(f"  ContentBased: 加载 {self._model_name} ...")
        self._model = SentenceTransformer(self._model_name)

        # ── 1. 商品文本 → 嵌入 ──
        logger.info(f"  ContentBased: 编码 {len(articles)} 商品描述 ...")
        descs = self._build_descriptions(articles)
        self._item_embs = self._model.encode(
            descs, batch_size=2048, show_progress_bar=True,
            convert_to_numpy=True, normalize_embeddings=True,
        ).astype(np.float32)
        logger.info(f"    item_embs: {self._item_embs.shape}")
        del descs

        # ── 2. 用户画像 ──
        logger.info("  ContentBased: 构建用户风格画像 ...")
        if self._user_index is not None:
            self._uid_to_row = self._user_index.uid_map
        else:
            user_ids = history["customer_id"].unique().to_list()
            self._uid_to_row = {str(u): i for i, u in enumerate(user_ids)}
        self._row_to_uid = {i: u for u, i in self._uid_to_row.items()}
        n_users = len(self._uid_to_row)
        dim = self._item_embs.shape[1]

        # recency decay: 半衰期 60 天
        max_dt = history["t_dat"].max()
        ref_date = (max_dt if isinstance(max_dt, datetime)
                    else datetime.strptime(str(max_dt)[:10], "%Y-%m-%d"))
        decay_lambda = np.log(2) / 60.0  # half-life = 60 days

        acc = np.zeros((n_users, dim), dtype=np.float32)
        weights = np.zeros(n_users, dtype=np.float32)

        for batch in history.select(["customer_id", "article_id", "t_dat"]).iter_slices(500000):
            for row in batch.iter_rows(named=True):
                uid = str(row["customer_id"])
                u = self._uid_to_row.get(uid)
                item_idx = self._item_to_idx.get(int(row["article_id"]))
                if u is None or item_idx is None:
                    continue
                dt = row["t_dat"]
                if not isinstance(dt, datetime):
                    dt = datetime.strptime(str(dt)[:10], "%Y-%m-%d")
                days = (ref_date - dt).days
                w = np.exp(-decay_lambda * max(days, 0))
                acc[u] += w * self._item_embs[item_idx]
                weights[u] += w

        # normalize
        for u in range(n_users):
            if weights[u] > 0:
                acc[u] /= weights[u]
        norms = np.linalg.norm(acc, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._user_vecs = acc / norms

        zero = (weights == 0).sum()
        logger.info(f"    user_vecs: {self._user_vecs.shape}  "
                     f"({100 * zero / n_users:.1f}% cold-start)")

    def _build_descriptions(self, articles):
        """拼接 detail_desc + 品类属性作为商品文本"""
        cols = ["article_id", "detail_desc", "product_type_name",
                "colour_group_name", "index_group_name"]
        descs = [""] * len(articles)
        for i, row in enumerate(articles.select(cols).iter_rows(named=True)):
            aid = int(row["article_id"])
            desc = (str(row["detail_desc"]) if row["detail_desc"] is not None else "")
            meta = f"{row['product_type_name']} | {row['colour_group_name']} | {row['index_group_name']}"
            full = f"{meta}. {desc}" if desc else meta
            descs[i] = full
            self._item_to_idx[aid] = i
            self._idx_to_item[i] = aid
        return descs

    # ── 召回 ──

    def recall_one(self, user_id: str, k: int | None = None) -> list[int]:
        if k is None:
            k = self._top_k
        result = self.recall_many([user_id], k=k)
        return result.get(str(user_id), self._global_pop[:k])

    def recall_many(self, user_ids: list, k: int | None = None) -> dict[str, list[int]]:
        if k is None:
            k = self._top_k

        n_items = len(self._item_to_idx)
        item_embs = self._item_embs

        result: dict[str, list[int]] = {}
        batch_size = 4096

        for i in range(0, len(user_ids), batch_size):
            batch_uids = [str(u) for u in user_ids[i:i + batch_size]]
            batch_rows = []
            batch_seeds = []
            for uid in batch_uids:
                r = self._uid_to_row.get(uid)
                batch_rows.append(r)
                seeds = []
                if self._user_index is not None:
                    for aid in self._user_index.get_items(uid):
                        idx = self._item_to_idx.get(int(aid))
                        if idx is not None:
                            seeds.append(idx)
                batch_seeds.append(seeds)

            # user vectors
            uf = np.stack([
                self._user_vecs[r] if r is not None
                else np.zeros(item_embs.shape[1], dtype=np.float32)
                for r in batch_rows
            ])
            scores = uf @ item_embs.T  # (B, N)

            # 屏蔽已购
            for j in range(len(batch_uids)):
                for idx in batch_seeds[j]:
                    if idx < n_items:
                        scores[j, idx] = -np.inf

            nk = min(k, n_items)
            top_idx = np.argpartition(-scores, nk - 1, axis=1)[:, :nk]

            for j, uid in enumerate(batch_uids):
                top = []
                for idx in top_idx[j]:
                    if scores[j, idx] <= -1e9:
                        continue
                    aid = self._idx_to_item.get(idx)
                    if aid is not None:
                        top.append(aid)
                        if len(top) >= k:
                            break
                result[uid] = top if top else self._global_pop[:k]

        return result

    # ── 缓存 ──

    def save(self, cache_dir: str):
        import pathlib
        pathlib.Path(cache_dir).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(_os.path.join(cache_dir, "content_embs.npz"),
                            item_embs=self._item_embs,
                            user_vecs=self._user_vecs)
        mappings = {
            "item_to_idx": {str(k): v for k, v in self._item_to_idx.items()},
            "idx_to_item": {str(k): v for k, v in self._idx_to_item.items()},
            "uid_to_row": self._uid_to_row,
            "global_pop": self._global_pop,
            "top_k": self._top_k,
            "model_name": self._model_name,
        }
        with open(_os.path.join(cache_dir, "content_mappings.json"), "w") as f:
            _json.dump(mappings, f)
        logger.info(f"  ContentBased saved → {cache_dir}")

    @classmethod
    def from_cache(cls, cache_dir: str, user_index=None):
        obj = cls.__new__(cls)
        obj._model = None
        obj._user_index = user_index
        obj._article_ids = None

        data = np.load(_os.path.join(cache_dir, "content_embs.npz"))
        obj._item_embs = data["item_embs"].astype(np.float32)
        obj._user_vecs = data["user_vecs"].astype(np.float32)

        with open(_os.path.join(cache_dir, "content_mappings.json")) as f:
            m = _json.load(f)
        obj._item_to_idx = {int(k): v for k, v in m["item_to_idx"].items()}
        obj._idx_to_item = {int(k): v for k, v in m["idx_to_item"].items()}
        obj._uid_to_row = m["uid_to_row"]
        obj._row_to_uid = {i: u for u, i in obj._uid_to_row.items()}
        obj._global_pop = m["global_pop"]
        obj._top_k = m.get("top_k", 300)
        obj._model_name = m.get("model_name", "all-MiniLM-L6-v2")
        return obj
