"""
通道: 共现协同过滤召回 — Item-based CF with Jaccard similarity

"买了 A 的用户也买了 B"：从历史交易构建 item-item 共现矩阵，
用 Jaccard 相似度归一化，为每个用户基于已购商品推荐相似商品。
"""
import numpy as np
from scipy.sparse import csr_matrix, lil_matrix
from ..utils import get_logger

logger = get_logger(__name__)

from .base import AbstractRecallChannel


class CooccurrenceRecall(AbstractRecallChannel):
    """Item-based CF: 购买共现 → Jaccard 相似度 → top-k 召回

    构建 user-item 二值矩阵，用 U^T @ U 高效计算共现次数，
    Jaccard 归一化后每个 item 保留 top-N 最相似 item。
    召回时累加用户已购 item 的相似度向量，返回 top-k。
    """

    channel_name = "cooccurrence"

    def __init__(self, articles, history, top_k=200, top_n_sim=200,
                 min_cooccur=2, user_index=None):
        self._top_k = top_k
        self._top_n_sim = top_n_sim
        self._min_cooccur = min_cooccur

        self._article_ids = np.array(articles["article_id"].to_list(), dtype=np.int32)

        self._user_index = user_index  # UserIndex instance (has get_items(str_uid))

        self._item_to_idx: dict[int, int] = {}
        self._idx_to_item: dict[int, int] = {}
        self._sim_matrix: csr_matrix | None = None

        # 冷启动 fallback: 全局热门
        pop_counts = history["article_id"].value_counts()
        self._global_pop = [int(a) for a in pop_counts.head(300)["article_id"].to_list()]

        self._build(history)

    def _build(self, history):
        """构建 user-item 矩阵 → 共现 → Jaccard 相似度"""
        logger.info("  CooccurrenceRecall: 构建 item-item 共现矩阵...")

        # 建立 item → col index 映射
        item_ids = history["article_id"].unique().to_list()
        self._item_to_idx = {int(a): i for i, a in enumerate(item_ids)}
        self._idx_to_item = {i: int(a) for i, a in enumerate(item_ids)}
        n_items = len(self._item_to_idx)

        # 建立 user → row index 映射（优先复用 UserIndex.uid_map）
        if self._user_index is not None:
            uid_map = self._user_index.uid_map
        else:
            user_ids = history["customer_id"].unique().to_list()
            uid_map = {str(u): i for i, u in enumerate(user_ids)}
        n_users = len(uid_map)

        # 构建 user-item 二值矩阵 (CSR) — 分 chunk 收集 numpy，避免 31.8M Python int
        row_chunks, col_chunks = [], []
        for batch in history.select(["customer_id", "article_id"]).iter_slices(500000):
            r_list, c_list = [], []
            for row in batch.iter_rows(named=True):
                r = uid_map.get(str(row["customer_id"]))
                c = self._item_to_idx.get(int(row["article_id"]))
                if r is not None and c is not None:
                    r_list.append(r)
                    c_list.append(c)
            if r_list:
                row_chunks.append(np.array(r_list, dtype=np.int32))
                col_chunks.append(np.array(c_list, dtype=np.int32))
        rows = np.concatenate(row_chunks) if row_chunks else np.array([], dtype=np.int32)
        cols = np.concatenate(col_chunks) if col_chunks else np.array([], dtype=np.int32)

        U = csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(n_users, n_items)
        )
        nnz = len(rows)
        del row_chunks, col_chunks, rows, cols
        logger.info(f"    U: {n_users:,} users x {n_items:,} items, {nnz:,} nnz")

        # 共现矩阵: C = U^T @ U → (n_items x n_items)
        # C[i,j] = 同时购买了 item_i 和 item_j 的用户数（默认 float64）
        UT = U.T.tocsr()
        C = UT @ U
        U = UT = None  # free memory
        C.data = C.data.astype(np.float32)  # 立即减半: float64→float32

        item_pop = np.array(C.diagonal(), dtype=np.float32).ravel()

        # Jaccard 归一化 — 直接在 CSR indptr 上迭代，跳过 LIL 转换（省 ~4 GB）
        sim = lil_matrix((n_items, n_items), dtype=np.float32)
        keep_count = 0

        for i in range(n_items):
            if item_pop[i] == 0:
                continue
            start, end = C.indptr[i], C.indptr[i+1]
            if start == end:
                continue

            scores = []
            for k in range(start, end):
                j = C.indices[k]
                co = C.data[k]
                if i == j or co < self._min_cooccur:
                    continue
                denom = item_pop[i] + item_pop[j] - co
                if denom > 0:
                    scores.append((j, co / denom))

            if scores:
                scores.sort(key=lambda x: x[1], reverse=True)
                for j, s in scores[:self._top_n_sim]:
                    sim[i, j] = s
                    keep_count += 1

        C = None  # 释放共现矩阵
        self._sim_matrix = sim.tocsr()
        logger.info(f"    sim: {n_items:,} items, {keep_count:,} edges "
                    f"(avg {keep_count/max(1,n_items):.0f}/item)")

    def recall_one(self, user_id: str, k: int | None = None) -> list[int]:
        if k is None:
            k = self._top_k
        result = self.recall_many([user_id], k=k)
        return result.get(str(user_id), [])

    def recall_many(self, user_ids: list, k: int | None = None) -> dict[str, list[int]]:
        if k is None:
            k = self._top_k

        result = {}
        n_items = len(self._item_to_idx)
        sim = self._sim_matrix

        for uid in user_ids:
            uid_str = str(uid)
            # 收集该用户已购 item 的 col index
            seed_indices = []
            if self._user_index is not None:
                items = self._user_index.get_items(uid_str)
                for aid in items:
                    aid_int = int(aid)
                    idx = self._item_to_idx.get(aid_int)
                    if idx is not None:
                        seed_indices.append(idx)

            if not seed_indices:
                result[uid_str] = self._global_pop[:k]
                continue

            # 稀疏累加: 取 seed items 的相似度行 → sum across seeds (CSR native, 无密集化)
            sub_sim = sim[seed_indices]  # (n_seeds, n_items) CSR
            scores = np.array(sub_sim.sum(axis=0)).ravel()

            # 标记已购 item 为 -inf
            for idx in seed_indices:
                scores[idx] = -np.inf

            # top-k
            n_needed = min(k, int(np.sum(scores > 0)))
            if n_needed == 0:
                result[uid_str] = self._global_pop[:k]
                continue

            top_indices = np.argpartition(-scores, min(n_needed, len(scores)) - 1)[:n_needed]
            top_indices = top_indices[np.argsort(-scores[top_indices])]

            top = []
            for idx in top_indices:
                if scores[idx] <= 0:
                    break
                aid = self._idx_to_item.get(idx)
                if aid is not None:
                    top.append(aid)
                    if len(top) >= k:
                        break
            if top:
                result[uid_str] = top
            else:
                result[uid_str] = self._global_pop[:k]

        return result

    # ── 通道状态缓存: 避免每次重建共现矩阵 ──

    def save(self, cache_dir: str):
        """保存共现矩阵 + 映射到磁盘"""
        import os, json, pathlib
        from scipy.sparse import save_npz
        pathlib.Path(cache_dir).mkdir(parents=True, exist_ok=True)
        save_npz(os.path.join(cache_dir, "sim_matrix.npz"), self._sim_matrix)
        mappings = {
            "item_to_idx": {str(k): v for k, v in self._item_to_idx.items()},
            "idx_to_item": {str(k): v for k, v in self._idx_to_item.items()},
            "global_pop": self._global_pop,
        }
        with open(os.path.join(cache_dir, "mappings.json"), "w") as f:
            json.dump(mappings, f)

    @classmethod
    def from_cache(cls, cache_dir: str, user_index=None):
        """从磁盘缓存加载共现矩阵，跳过构建共现的繁重计算"""
        import os, json
        from scipy.sparse import load_npz
        obj = cls.__new__(cls)
        obj._top_k = 200
        obj._top_n_sim = 200
        obj._min_cooccur = 2
        obj._user_index = user_index
        obj._article_ids = None
        obj._sim_matrix = load_npz(os.path.join(cache_dir, "sim_matrix.npz"))
        with open(os.path.join(cache_dir, "mappings.json")) as f:
            m = json.load(f)
        obj._item_to_idx = {int(k): v for k, v in m["item_to_idx"].items()}
        obj._idx_to_item = {int(k): v for k, v in m["idx_to_item"].items()}
        obj._global_pop = m["global_pop"]
        return obj
