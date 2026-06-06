"""
通道: SVD 矩阵分解召回 — TruncatedSVD 隐因子模型
"""
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from .base import AbstractRecallChannel
from ..utils import get_logger

logger = get_logger(__name__)


class SVDRecall(AbstractRecallChannel):
    """TruncatedSVD 矩阵分解召回

    对 user-item 二值矩阵做 SVD 分解（隐因子=128），
    用 user_factors @ item_factors.T 的分数召回相似商品。
    评分仅对热门商品子集 (top N) 计算，10x+ 加速。
    """

    channel_name = "svd"

    def __init__(self, articles, history, n_factors=512, top_k=200,
                 hot_pool_size=100000, user_index=None):
        self._top_k = top_k
        self._n_factors = n_factors
        self._article_ids = np.array(articles["article_id"].to_list(), dtype=np.int32)

        # 热门商品子集：仅对此池评分（大幅减少矩阵乘法规模）
        pop_counts = history["article_id"].value_counts()
        self._hot_items = set(int(a) for a in pop_counts.head(hot_pool_size)["article_id"].to_list())
        self._global_pop = [int(a) for a in pop_counts.head(300)["article_id"].to_list()]

        # 保存 user_index 引用以正确获取已购商品
        self._user_index = user_index

        # ── 构建 CSR 矩阵 ──
        self._uid_map, self._aid_to_col, self._svd, self._U, self._Vt = \
            self._build_svd(history)

    def _build_svd(self, history):
        """构建 user-item CSR 矩阵 → TruncatedSVD → user/item 隐向量"""
        logger.info(f"  SVDRecall: 构建 user-item 矩阵...")

        # 优先复用 UserIndex.uid_map
        if self._user_index is not None:
            uid_map = self._user_index.uid_map
        else:
            user_ids_list = history["customer_id"].unique().to_list()
            uid_map = {str(u): i for i, u in enumerate(user_ids_list)}

        item_ids_in_hist = history["article_id"].unique().to_list()
        aid_to_col = {int(a): i for i, a in enumerate(item_ids_in_hist)}

        # 分 chunk 收集 numpy，避免 31.8M Python int
        row_chunks, col_chunks = [], []
        for batch in history.select(["customer_id", "article_id"]).iter_slices(500000):
            r_list, c_list = [], []
            for row in batch.iter_rows(named=True):
                uid_str = str(row["customer_id"])
                aid = int(row["article_id"])
                r = uid_map.get(uid_str)
                c = aid_to_col.get(aid)
                if r is not None and c is not None:
                    r_list.append(r)
                    c_list.append(c)
            if r_list:
                row_chunks.append(np.array(r_list, dtype=np.int32))
                col_chunks.append(np.array(c_list, dtype=np.int32))
        rows = np.concatenate(row_chunks) if row_chunks else np.array([], dtype=np.int32)
        cols = np.concatenate(col_chunks) if col_chunks else np.array([], dtype=np.int32)

        n_users = len(uid_map)
        n_items = len(aid_to_col)
        logger.info(f"  SVDRecall: {n_users:,} users x {n_items:,} items, {len(rows):,} nnz")

        mat = csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(n_users, n_items)
        )
        del row_chunks, col_chunks, rows, cols
        mat.data = np.log1p(mat.data)

        logger.info(f"  SVDRecall: TruncatedSVD (k={self._n_factors})...")
        svd = TruncatedSVD(n_components=self._n_factors, n_iter=15, random_state=610)
        U = svd.fit_transform(mat)
        Vt = svd.components_
        logger.info(f"  SVDRecall: 完成, explained_var={svd.explained_variance_ratio_.sum():.3f}")

        # 立即转换 float32 并释放 float64
        U32 = U.astype(np.float32)
        Vt32 = Vt.astype(np.float32)
        del U, Vt
        return uid_map, aid_to_col, svd, U32, Vt32

    def _score_batch(self, user_ids):
        """批量打分: user_factors @ Vt → scores per user（仅热门商品池）

        只对 hot_pool 中的商品计算分数，减少矩阵乘法 ~20x。
        """
        # 筛选热门商品在 Vt 中的列索引
        hot_cols = np.array(
            [self._aid_to_col.get(aid) for aid in self._hot_items
             if aid in self._aid_to_col], dtype=np.int32)
        Vt_hot = self._Vt[:, hot_cols]  # (n_factors, n_hot)

        result = {}
        BATCH = 100

        for b_start in range(0, len(user_ids), BATCH):
            batch = user_ids[b_start:b_start + BATCH]
            u_rows = []
            uids_out = []

            for uid in batch:
                uid_str = str(uid)
                row_idx = self._uid_map.get(uid_str)
                if row_idx is not None:
                    u_rows.append(self._U[row_idx])
                    uids_out.append((uid_str, row_idx))
                else:
                    uids_out.append((uid_str, -1))

            if u_rows:
                U_batch = np.stack(u_rows, axis=0)
                scores_mat = U_batch @ Vt_hot  # (B, n_hot) instead of (B, ~100K)
                vi = 0
                for uid_str, row_idx in uids_out:
                    if row_idx >= 0:
                        result[uid_str] = (scores_mat[vi], hot_cols)
                        vi += 1
                    else:
                        result[uid_str] = (np.zeros(0, dtype=np.float32),
                                          np.zeros(0, dtype=np.int32))
            else:
                for uid_str, row_idx in uids_out:
                    result[uid_str] = (np.zeros(0, dtype=np.float32),
                                      np.zeros(0, dtype=np.int32))

        return result

    def recall_one(self, user_id: str, k: int | None = None) -> list[int]:
        if k is None:
            k = self._top_k
        return self.recall_many([user_id], k=k).get(str(user_id), [])

    def recall_many(self, user_ids: list, k: int | None = None) -> dict[str, list[int]]:
        if k is None:
            k = self._top_k

        score_map = self._score_batch(user_ids)
        idx_to_aid = {v: k for k, v in self._aid_to_col.items()}

        result = {}
        for uid in user_ids:
            uid_str = str(uid)
            entry = score_map.get(uid_str)
            if entry is None or len(entry[0]) == 0:
                # 冷启动 fallback: 返回全局热门
                result[uid_str] = self._global_pop[:k]
                continue

            scores, cols = entry

            # 排除已购商品 — 使用 UserIndex.get_items() 正确处理 str→int 键映射
            purchased = set()
            if self._user_index is not None:
                items = self._user_index.get_items(uid_str)
                for aid in items:
                    aid_int = int(aid)
                    col_idx = self._aid_to_col.get(aid_int)
                    if col_idx is not None:
                        purchased.add(col_idx)

            # argpartition top-k
            n_needed = min(k + len(purchased) + 5, len(scores))
            top_indices = np.argpartition(-scores, n_needed - 1)[:n_needed]
            top_indices = top_indices[np.argsort(-scores[top_indices])]

            top = []
            for i in top_indices:
                col_idx = cols[i]
                if col_idx in purchased:
                    continue
                aid = idx_to_aid.get(int(col_idx))
                if aid is not None:
                    top.append(int(aid))
                    if len(top) >= k:
                        break

            if top:
                result[uid_str] = top
            else:
                result[uid_str] = self._global_pop[:k]

        return result

    # ── 通道状态缓存: 避免每次拟合 SVD ──

    def save(self, cache_dir: str):
        """保存 SVD 因子矩阵 + 映射到磁盘"""
        import os, json, pathlib
        import numpy as np
        pathlib.Path(cache_dir).mkdir(parents=True, exist_ok=True)
        np.save(os.path.join(cache_dir, "U.npy"), self._U)
        np.save(os.path.join(cache_dir, "Vt.npy"), self._Vt)
        mappings = {
            "uid_map": self._uid_map,
            "aid_to_col": {str(k): v for k, v in self._aid_to_col.items()},
            "global_pop": self._global_pop,
            "hot_items": list(self._hot_items),
        }
        with open(os.path.join(cache_dir, "mappings.json"), "w") as f:
            json.dump(mappings, f)

    @classmethod
    def from_cache(cls, cache_dir: str, articles=None, user_index=None):
        """从磁盘缓存加载 SVD 因子，跳过 SVD 拟合"""
        import os, json
        import numpy as np
        obj = cls.__new__(cls)
        obj._top_k = 200
        obj._n_factors = 512
        obj._article_ids = np.array(articles["article_id"].to_list(), dtype=np.int32) if articles is not None else None
        obj._U = np.load(os.path.join(cache_dir, "U.npy")).astype(np.float32)
        obj._Vt = np.load(os.path.join(cache_dir, "Vt.npy")).astype(np.float32)
        with open(os.path.join(cache_dir, "mappings.json")) as f:
            m = json.load(f)
        obj._uid_map = m["uid_map"]
        obj._aid_to_col = {int(k): v for k, v in m["aid_to_col"].items()}
        obj._global_pop = m["global_pop"]
        obj._hot_items = set(m["hot_items"])
        obj._user_index = user_index
        obj._svd = None
        return obj
