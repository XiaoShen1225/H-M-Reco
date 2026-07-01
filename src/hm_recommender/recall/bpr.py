"""
通道: BPR 矩阵分解召回 — Bayesian Personalized Ranking

隐式反馈贝叶斯个性化排序: 将 user-item 交互矩阵分解为低秩隐因子,
优化成对排序损失 (pairwise ranking) 而非逐点重建, 比 ALS 更适合推荐场景。
"""
import numpy as np
import os as _os
import json as _json
from scipy.sparse import csr_matrix
from ..utils import get_logger

logger = get_logger(__name__)

from .base import AbstractRecallChannel


class BPRRecall(AbstractRecallChannel):
    """User-Item BPR: 贝叶斯个性化排序 → top-k 召回

    构建 user-item 交互矩阵, 训练 BPR, 用 user_factors @ item_factors.T
    做批量点积推理。冷启动用户回退全局热门。
    """

    channel_name = "bpr"

    def __init__(self, articles, history, factors=128, learning_rate=0.01,
                 regularization=0.01, iterations=30, top_k=300,
                 user_index=None):
        self._factors = factors
        self._learning_rate = learning_rate
        self._regularization = regularization
        self._iterations = iterations
        self._top_k = top_k
        self._user_index = user_index

        self._article_ids = np.array(articles["article_id"].to_list(), dtype=np.int32)

        self._item_to_idx: dict[int, int] = {}
        self._idx_to_item: dict[int, int] = {}

        self._model = None
        self._user_factors: np.ndarray | None = None
        self._item_factors: np.ndarray | None = None

        self._uid_to_row: dict[str, int] = {}
        self._row_to_uid: dict[int, str] = {}

        pop_counts = history["article_id"].value_counts()
        self._global_pop = [int(a) for a in pop_counts.head(300)["article_id"].to_list()]

        self._build(history)

    def _build(self, history):
        """构建 user-item 矩阵 → 训练 BPR"""
        from implicit.bpr import BayesianPersonalizedRanking

        logger.info("  BPRRecall: 构建 user-item 矩阵...")

        item_ids = history["article_id"].unique().to_list()
        self._item_to_idx = {int(a): i for i, a in enumerate(item_ids)}
        self._idx_to_item = {i: int(a) for i, a in enumerate(item_ids)}
        n_items = len(self._item_to_idx)

        if self._user_index is not None:
            uid_map = self._user_index.uid_map
        else:
            user_ids = history["customer_id"].unique().to_list()
            uid_map = {int(u): i for i, u in enumerate(user_ids)}
        self._uid_to_row = uid_map
        self._row_to_uid = {i: u for u, i in uid_map.items()}
        n_users = len(uid_map)

        row_chunks, col_chunks, data_chunks = [], [], []
        for batch in history.select(["customer_id", "article_id"]).iter_slices(500000):
            r_list, c_list, d_list = [], [], []
            for row in batch.iter_rows(named=True):
                r = uid_map.get(int(row["customer_id"]))
                c = self._item_to_idx.get(int(row["article_id"]))
                if r is not None and c is not None:
                    r_list.append(r)
                    c_list.append(c)
                    d_list.append(1)
            if r_list:
                row_chunks.append(np.array(r_list, dtype=np.int32))
                col_chunks.append(np.array(c_list, dtype=np.int32))
                data_chunks.append(np.array(d_list, dtype=np.float32))

        rows = np.concatenate(row_chunks) if row_chunks else np.array([], dtype=np.int32)
        cols = np.concatenate(col_chunks) if col_chunks else np.array([], dtype=np.int32)
        vals = np.concatenate(data_chunks) if data_chunks else np.array([], dtype=np.float32)

        U = csr_matrix((vals, (rows, cols)), shape=(n_users, n_items))
        nnz = len(rows)
        del row_chunks, col_chunks, data_chunks, rows, cols, vals
        logger.info(f"    U: {n_users:,} users × {n_items:,} items, {nnz:,} nnz")

        logger.info(f"  BPRRecall: 训练 BPR (factors={self._factors}, lr={self._learning_rate}, "
                     f"reg={self._regularization}, iter={self._iterations})...")
        U.data = U.data.astype(np.float32)

        model = BayesianPersonalizedRanking(
            factors=self._factors,
            learning_rate=self._learning_rate,
            regularization=self._regularization,
            iterations=self._iterations,
            random_state=42,
        )
        model.fit(U, show_progress=False)
        U = None

        self._model = model
        self._user_factors = np.ascontiguousarray(model.user_factors.astype(np.float32))
        self._item_factors = np.ascontiguousarray(model.item_factors.astype(np.float32))
        logger.info(f"    user_factors: {self._user_factors.shape}, "
                     f"item_factors: {self._item_factors.shape}")

    def recall_one(self, user_id: str, k: int | None = None) -> list[int]:
        if k is None:
            k = self._top_k
        result = self.recall_many([user_id], k=k)
        return result.get(str(user_id), self._global_pop[:k])

    def recall_many(self, user_ids: list, k: int | None = None) -> dict[str, list[int]]:
        if k is None:
            k = self._top_k

        n_items = len(self._item_to_idx)
        item_factors = self._item_factors

        user_seeds: dict[str, list[int]] = {}
        result: dict[str, list[int]] = {}

        for uid in user_ids:
            uid_int = int(uid)
            seeds = []
            if self._user_index is not None:
                for aid in self._user_index.get_items(uid_int):
                    idx = self._item_to_idx.get(int(aid))
                    if idx is not None:
                        seeds.append(idx)
            user_seeds[uid_int] = seeds

        batch_size = 4096
        for i in range(0, len(user_ids), batch_size):
            batch_uids = [int(u) for u in user_ids[i:i + batch_size]]
            batch_rows = []
            batch_seeds = []
            for uid in batch_uids:
                r = self._uid_to_row.get(uid)
                batch_rows.append(r)
                batch_seeds.append(user_seeds.get(uid, []))

            factor_dim = self._user_factors.shape[1]
            uf = np.stack([self._user_factors[r] if r is not None
                           else np.zeros(factor_dim, dtype=np.float32)
                           for r in batch_rows])

            scores = uf @ item_factors.T

            for j in range(len(batch_uids)):
                for idx in batch_seeds[j]:
                    if idx < n_items:
                        scores[j, idx] = -np.inf

            nk = min(k, n_items)
            top_indices = np.argpartition(-scores, nk - 1, axis=1)[:, :nk]

            for j, uid in enumerate(batch_uids):
                top = []
                for idx in top_indices[j]:
                    if scores[j, idx] <= 0:
                        continue
                    aid = self._idx_to_item.get(idx)
                    if aid is not None:
                        top.append(aid)
                        if len(top) >= k:
                            break
                if top:
                    result[uid] = top
                else:
                    result[uid] = self._global_pop[:k]

        return result

    def save(self, cache_dir: str):
        import pathlib
        pathlib.Path(cache_dir).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(_os.path.join(cache_dir, "bpr_factors.npz"),
                            user_factors=self._user_factors,
                            item_factors=self._item_factors)
        mappings = {
            "item_to_idx": {str(k): v for k, v in self._item_to_idx.items()},
            "idx_to_item": {str(k): v for k, v in self._idx_to_item.items()},
            "uid_to_row": self._uid_to_row,
            "global_pop": self._global_pop,
            "factors": self._factors,
            "top_k": self._top_k,
        }
        with open(_os.path.join(cache_dir, "bpr_mappings.json"), "w") as f:
            _json.dump(mappings, f)
        logger.info(f"  BPR saved → {cache_dir}")

    @classmethod
    def from_cache(cls, cache_dir: str, user_index=None):
        obj = cls.__new__(cls)
        obj._model = None
        obj._user_index = user_index
        obj._article_ids = None
        obj._learning_rate = 0.01
        obj._regularization = 0.01
        obj._iterations = 30

        data = np.load(_os.path.join(cache_dir, "bpr_factors.npz"))
        obj._user_factors = data["user_factors"].astype(np.float32)
        obj._item_factors = data["item_factors"].astype(np.float32)

        with open(_os.path.join(cache_dir, "bpr_mappings.json")) as f:
            m = _json.load(f)
        obj._item_to_idx = {int(k): v for k, v in m["item_to_idx"].items()}
        obj._idx_to_item = {int(k): v for k, v in m["idx_to_item"].items()}
        obj._uid_to_row = m["uid_to_row"]
        obj._row_to_uid = {i: u for u, i in obj._uid_to_row.items()}
        obj._global_pop = m["global_pop"]
        obj._factors = m.get("factors", 128)
        obj._top_k = m.get("top_k", 300)
        return obj
