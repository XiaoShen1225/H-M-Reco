"""
通道: 共现协同过滤召回 — Item-based CF with time-weighted Jaccard + visual fill

时间衰减共现 + numba 加速 + 视觉补充（Jaccard 优先，视觉仅填空位）
"""
import math
import numpy as np
from scipy.sparse import csr_matrix, lil_matrix
from numba import njit
from ..utils import get_logger

logger = get_logger(__name__)

from .base import AbstractRecallChannel


@njit(cache=True)
def _compute_jaccard_edges(indptr, indices, data, item_pop, min_cooccur, top_n):
    """numba: 从 CSR 共现矩阵计算 top-N Jaccard 边 → (src, dst, score) 数组"""
    n_items = len(item_pop)
    nnz = len(data)
    out_src = np.empty(nnz, dtype=np.int32)
    out_dst = np.empty(nnz, dtype=np.int32)
    out_score = np.empty(nnz, dtype=np.float32)
    out_count = 0

    for i in range(n_items):
        pop_i = item_pop[i]
        if pop_i <= 0.0:
            continue
        start = indptr[i]
        end = indptr[i + 1]
        n_edges = end - start
        row_cols = np.empty(n_edges, dtype=np.int32)
        row_scores = np.empty(n_edges, dtype=np.float32)
        row_n = 0

        for k in range(start, end):
            j = indices[k]
            co = data[k]
            if i == j or co < min_cooccur:
                continue
            denom = pop_i + item_pop[j] - co
            if denom > 0.0:
                score = co / denom
                if score > 0.0:
                    row_cols[row_n] = j
                    row_scores[row_n] = score
                    row_n += 1

        if row_n > top_n:
            cutoff = row_n - top_n
            part_idx = np.argpartition(row_scores[:row_n], cutoff)[cutoff:]
            sort_idx = part_idx[np.argsort(-row_scores[:row_n][part_idx])]
            keep = sort_idx[:top_n]
        else:
            keep = np.arange(row_n)

        for idx in keep:
            out_src[out_count] = i
            out_dst[out_count] = row_cols[idx]
            out_score[out_count] = row_scores[idx]
            out_count += 1

    return out_src[:out_count], out_dst[:out_count], out_score[:out_count]


class CooccurrenceRecall(AbstractRecallChannel):
    """Item-based CF: 时间加权共现 → Jaccard + 视觉补充 → top-k 召回

    时间衰减: weight = exp(-λ × days_ago)，λ 越大越重视近期购买。
    默认 λ=0.01 → 半衰期 ~69 天。
    """

    channel_name = "cooccurrence"

    def __init__(self, articles, history, top_k=200, top_n_sim=200,
                 min_cooccur=2, user_index=None, visual_sim_service=None,
                 time_weight_lambda=0.02):
        self._top_k = top_k
        self._top_n_sim = top_n_sim
        self._min_cooccur = min_cooccur
        self._visual_sim = visual_sim_service
        self._time_weight_lambda = time_weight_lambda

        self._article_ids = np.array(articles["article_id"].to_list(), dtype=np.int32)
        self._user_index = user_index

        self._item_to_idx: dict[int, int] = {}
        self._idx_to_item: dict[int, int] = {}
        self._sim_matrix: csr_matrix | None = None

        pop_counts = history["article_id"].value_counts()
        self._global_pop = [int(a) for a in pop_counts.head(300)["article_id"].to_list()]

        self._build(history)

    def _build(self, history):
        """构建时间加权 user-item 矩阵 → 共现 → numba Jaccard + 视觉补充"""
        lam = self._time_weight_lambda
        logger.info(f"  CooccurrenceRecall: 构建 item-item 共现矩阵 (λ={lam})...")
        use_visual = self._visual_sim is not None

        # 建立 item → col index 映射
        item_ids = history["article_id"].unique().to_list()
        self._item_to_idx = {int(a): i for i, a in enumerate(item_ids)}
        self._idx_to_item = {i: int(a) for i, a in enumerate(item_ids)}
        n_items = len(self._item_to_idx)

        # 建立 user → row index 映射
        if self._user_index is not None:
            uid_map = self._user_index.uid_map
        else:
            user_ids = history["customer_id"].unique().to_list()
            uid_map = {int(u): i for i, u in enumerate(user_ids)}
        n_users = len(uid_map)

        # 时间加权 user-item 矩阵 — 分 chunk 向量化计算权重
        max_date = history["t_dat"].max()
        row_chunks, col_chunks, val_chunks = [], [], []
        for batch in history.select(["customer_id", "article_id", "t_dat"]).iter_slices(500000):
            r_arr = np.empty(len(batch), dtype=np.int32)
            c_arr = np.empty(len(batch), dtype=np.int32)
            v_arr = np.empty(len(batch), dtype=np.float32)
            n = 0
            for row in batch.iter_rows(named=True):
                r = uid_map.get(int(row["customer_id"]))
                c = self._item_to_idx.get(int(row["article_id"]))
                if r is not None and c is not None:
                    r_arr[n] = r
                    c_arr[n] = c
                    days = (max_date - row["t_dat"]).days
                    v_arr[n] = math.exp(-lam * days)
                    n += 1
            row_chunks.append(r_arr[:n])
            col_chunks.append(c_arr[:n])
            val_chunks.append(v_arr[:n])

        rows = np.concatenate(row_chunks) if row_chunks else np.array([], dtype=np.int32)
        cols = np.concatenate(col_chunks) if col_chunks else np.array([], dtype=np.int32)
        vals = np.concatenate(val_chunks) if val_chunks else np.array([], dtype=np.float32)

        U = csr_matrix((vals, (rows, cols)), shape=(n_users, n_items), dtype=np.float32)
        nnz = len(rows)
        del row_chunks, col_chunks, val_chunks, rows, cols, vals
        logger.info(f"    U: {n_users:,} users x {n_items:,} items, {nnz:,} nnz (λ={lam})")

        # 加权共现: C = U^T @ U, U 的值是时间权重 → C[i,j] = Σ u exp(-λ·d_ui) · exp(-λ·d_uj)
        UT = U.T.tocsr()
        C = UT @ U
        U = UT = None
        C.data = C.data.astype(np.float32)
        logger.info(f"    C: {C.nnz:,} nnz")

        item_pop = np.array(C.diagonal(), dtype=np.float32).ravel()

        # ── numba 加速 Jaccard 计算 ──
        j_src, j_dst, j_scores = _compute_jaccard_edges(
            C.indptr, C.indices, C.data, item_pop,
            np.int32(self._min_cooccur), np.int32(self._top_n_sim))
        logger.info(f"    Jaccard edges: {len(j_src):,} (numba)")

        # 构建 sim LIL 矩阵：先填入 Jaccard top-N 边
        sim = lil_matrix((n_items, n_items), dtype=np.float32)
        jaccard_per_item = np.bincount(j_src, minlength=n_items)
        for idx in range(len(j_src)):
            i, j, s = j_src[idx], j_dst[idx], j_scores[idx]
            if s > 0:
                sim[i, j] = s
        C = None
        keep_j = len(j_src)

        # ── 视觉补充: 仅填充 Jaccard 边不足 top_n_sim 的 item ──
        vis_added = 0
        if use_visual:
            img_article_set = self._visual_sim.has_image
            vis_items = [aid for aid in item_ids if aid in img_article_set]
            logger.info(f"    visual: {len(vis_items):,}/{n_items:,} items have images")
            vis_neighbors = self._visual_sim.top_similar_batch(vis_items, k=50)

            for i in range(n_items):
                n_j = jaccard_per_item[i]
                if n_j >= self._top_n_sim:
                    continue
                aid_i = self._idx_to_item[i]
                if aid_i not in vis_neighbors:
                    continue
                jaccard_cols = set(sim[i].rows[0]) if n_j > 0 else set()
                slots = self._top_n_sim - n_j
                added = 0
                for nbr_aid, vis_sim in vis_neighbors[aid_i]:
                    j = self._item_to_idx.get(nbr_aid)
                    if j is None or i == j or j in jaccard_cols or vis_sim <= 0:
                        continue
                    sim[i, j] = vis_sim * 0.005  # 低权重，排在 Jaccard 边之后
                    vis_added += 1
                    added += 1
                    if added >= slots:
                        break

        self._sim_matrix = sim.tocsr()
        total = keep_j + vis_added
        logger.info(f"    sim: {n_items:,} items, {total:,} edges "
                    f"(Jaccard: {keep_j:,}, visual: {vis_added:,}, "
                    f"avg {total / max(1, n_items):.0f}/item)")

    def recall_one(self, user_id: str, k: int | None = None) -> list[int]:
        if k is None:
            k = self._top_k
        result = self.recall_many([user_id], k=k)
        return result.get(int(user_id), [])

    def recall_many(self, user_ids: list, k: int | None = None) -> dict[str, list[int]]:
        if k is None:
            k = self._top_k

        result = {}
        sim = self._sim_matrix
        n_items = sim.shape[1]
        # 预取 CSR 内部数组，避免属性访问开销
        sim_indptr = sim.indptr
        sim_indices = sim.indices
        sim_data = sim.data

        for uid in user_ids:
            uid_int = int(uid)
            if self._user_index is not None:
                items = self._user_index.get_items(uid_int)
                seed_indices = []
                for aid in items:
                    idx = self._item_to_idx.get(int(aid))
                    if idx is not None:
                        seed_indices.append(idx)
            else:
                seed_indices = []

            if not seed_indices:
                result[uid_int] = self._global_pop[:k]
                continue

            # 直接从 CSR 内部数组聚合到 compact 空间，避免 105K dense 数组
            cols_parts = [sim_indices[sim_indptr[s]:sim_indptr[s + 1]] for s in seed_indices]
            score_parts = [sim_data[sim_indptr[s]:sim_indptr[s + 1]] for s in seed_indices]
            cols_parts = [c for c in cols_parts if len(c) > 0]
            if not cols_parts:
                result[uid_int] = self._global_pop[:k]
                continue

            all_cols = np.concatenate(cols_parts)
            all_scores = np.concatenate(score_parts)
            # compact: 只聚合用户实际触碰的列，通常 ~20K（vs 105K 全集）
            unique_cols, inverse = np.unique(all_cols, return_inverse=True)
            agg_scores = np.bincount(inverse, weights=all_scores, minlength=len(unique_cols)).astype(np.float32)

            # 置零 seed items
            for s in seed_indices:
                pos = np.searchsorted(unique_cols, s)
                if pos < len(unique_cols) and unique_cols[pos] == s:
                    agg_scores[pos] = -np.inf

            n_needed = min(k, int(np.sum(agg_scores > 0)))
            if n_needed == 0:
                result[uid_int] = self._global_pop[:k]
                continue

            top_pos = np.argpartition(-agg_scores, n_needed - 1)[:n_needed]
            top_pos = top_pos[np.argsort(-agg_scores[top_pos])]

            top = []
            for pos in top_pos:
                if agg_scores[pos] <= 0:
                    break
                aid = self._idx_to_item.get(int(unique_cols[pos]))
                if aid is not None:
                    top.append(aid)
                    if len(top) >= k:
                        break
            if top:
                result[uid_int] = top
            else:
                result[uid_int] = self._global_pop[:k]

        return result

    # ── 通道状态缓存 ──

    def save(self, cache_dir: str):
        import os, json, pathlib
        from scipy.sparse import save_npz
        pathlib.Path(cache_dir).mkdir(parents=True, exist_ok=True)
        save_npz(os.path.join(cache_dir, "sim_matrix.npz"), self._sim_matrix)
        mappings = {
            "item_to_idx": {str(k): v for k, v in self._item_to_idx.items()},
            "idx_to_item": {str(k): v for k, v in self._idx_to_item.items()},
            "global_pop": self._global_pop,
            "time_weight_lambda": self._time_weight_lambda,
        }
        with open(os.path.join(cache_dir, "mappings.json"), "w") as f:
            json.dump(mappings, f)

    @classmethod
    def from_cache(cls, cache_dir: str, user_index=None):
        import os, json
        from scipy.sparse import load_npz
        obj = cls.__new__(cls)
        obj._top_k = 200
        obj._top_n_sim = 200
        obj._min_cooccur = 2
        obj._user_index = user_index
        obj._article_ids = None
        obj._visual_sim = None
        obj._sim_matrix = load_npz(os.path.join(cache_dir, "sim_matrix.npz"))
        with open(os.path.join(cache_dir, "mappings.json")) as f:
            m = json.load(f)
        obj._item_to_idx = {int(k): v for k, v in m["item_to_idx"].items()}
        obj._idx_to_item = {int(k): v for k, v in m["idx_to_item"].items()}
        obj._global_pop = m["global_pop"]
        obj._time_weight_lambda = m.get("time_weight_lambda", 0.01)
        return obj
