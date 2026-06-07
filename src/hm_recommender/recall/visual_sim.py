"""
共享视觉相似度服务：加载 FAISS 索引 + 嵌入，供召回通道和排序层复用

避免每个调用方重复加载 1.2 GB 嵌入矩阵。
"""
import os, json, pathlib
import numpy as np
import faiss
from ..utils import get_logger

logger = get_logger(__name__)

# 全局单例缓存
_instance = None


def get_visual_service(cache_dir=None, backbone="vit_b16"):
    """获取全局 VisualSimilarityService 单例"""
    global _instance
    if _instance is not None:
        return _instance
    _instance = VisualSimilarityService(cache_dir, backbone)
    return _instance


class VisualSimilarityService:
    """视觉相似度服务：item-item 余弦相似度 + top-k 相似商品查询

    从 VisualRecall 的缓存目录加载 FAISS 索引和嵌入矩阵，
    提供 O(1) 的 item-item 相似度查询和批量 top-k 搜索。

    Parameters
    ----------
    cache_dir : str or None
        VisualRecall 缓存根目录，None 则默认 output/cache/
    backbone : str
        "vit_b16" 或 "resnet50"
    """

    def __init__(self, cache_dir=None, backbone="vit_b16"):
        if cache_dir is None:
            cache_dir = self._default_cache_dir()
        cache_path = pathlib.Path(cache_dir) / f"visual_{backbone}"

        self._embeddings = np.load(str(cache_path / "embeddings.npy"))
        self._embed_dim = self._embeddings.shape[1]
        self._index = faiss.read_index(str(cache_path / "faiss.index"))
        self._img_aids = [int(a) for a in np.load(str(cache_path / "id_map.npy"))]
        self._aid_to_idx = {aid: i for i, aid in enumerate(self._img_aids)}
        self._idx_to_aid = dict(enumerate(self._img_aids))
        logger.info(f"  VisualSimilarityService loaded: {len(self._img_aids):,} items, "
                     f"{self._embed_dim}d, backbone={backbone}")

    @staticmethod
    def _default_cache_dir():
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))))
        return os.path.join(project_root, "output", "cache")

    # ── 相似度查询 ──

    def sim(self, aid1, aid2):
        """两个商品间的余弦相似度（无图片返回 0.0）"""
        i1, i2 = self._aid_to_idx.get(aid1), self._aid_to_idx.get(aid2)
        if i1 is None or i2 is None:
            return 0.0
        return float(np.dot(self._embeddings[i1], self._embeddings[i2]))

    def sim_vector(self, aid, candidate_aids):
        """aid 与候选列表的批量余弦相似度 → np.ndarray[float32]"""
        idx = self._aid_to_idx.get(aid)
        result = np.zeros(len(candidate_aids), dtype="float32")
        if idx is None:
            return result
        q_vec = self._embeddings[idx]
        valid = [(j, self._aid_to_idx.get(c)) for j, c in enumerate(candidate_aids)]
        valid = [(j, vi) for j, vi in valid if vi is not None]
        if valid:
            js, vis = zip(*valid)
            c_vecs = self._embeddings[list(vis)]
            result[list(js)] = c_vecs @ q_vec
        return result

    # ── Top-K 搜索 ──

    def top_similar(self, aid, k=50):
        """返回 top-k 视觉相似商品 (article_id list, scores array)"""
        idx = self._aid_to_idx.get(aid)
        if idx is None:
            return [], np.array([], dtype="float32")
        q_vec = self._embeddings[idx:idx+1]
        scores, neighbors = self._index.search(q_vec, min(k + 1, len(self._img_aids)))
        aids = []
        sims = []
        for j in range(neighbors.shape[1]):
            nbr_aid = self._idx_to_aid[neighbors[0, j]]
            if nbr_aid == aid:
                continue
            aids.append(nbr_aid)
            sims.append(float(scores[0, j]))
            if len(aids) >= k:
                break
        return aids, np.array(sims, dtype="float32")

    def top_similar_batch(self, aids, k=50):
        """批量 top-k 视觉相似 → {aid: [(similar_aid, score), ...]}"""
        result = {}
        valid_aids = [a for a in aids if a in self._aid_to_idx]
        if not valid_aids:
            return result
        indices = [self._aid_to_idx[a] for a in valid_aids]
        q_vecs = self._embeddings[np.array(indices)]
        search_k = min(k + 1, len(self._img_aids))
        scores, neighbors = self._index.search(q_vecs, search_k)
        for i, aid in enumerate(valid_aids):
            nbrs = []
            for j in range(neighbors.shape[1]):
                nbr_aid = self._idx_to_aid[neighbors[i, j]]
                if nbr_aid == aid:
                    continue
                nbrs.append((nbr_aid, float(scores[i, j])))
                if len(nbrs) >= k:
                    break
            result[aid] = nbrs
        return result

    # ── 用户画像 ──

    def user_sim_scores(self, user_purchased_aids, candidate_aids):
        """用户已购商品与候选列表的相似度特征

        Returns
        -------
        max_sim, top3_mean, latest_sim : float32 arrays (len(candidate_aids),)
        """
        # 限制已购种子数，避免内存爆炸
        MAX_SEEDS = 50
        purchased = list(user_purchased_aids)[-MAX_SEEDS:]
        seed_indices = [self._aid_to_idx.get(a) for a in purchased]
        seed_indices = [i for i in seed_indices if i is not None]
        if not seed_indices:
            n = len(candidate_aids)
            return np.zeros(n, dtype="float32"), np.zeros(n, dtype="float32"), np.zeros(n, dtype="float32")

        cand_indices = [self._aid_to_idx.get(a) for a in candidate_aids]
        valid = [(j, ci) for j, ci in enumerate(cand_indices) if ci is not None]
        if not valid:
            n = len(candidate_aids)
            return np.zeros(n, dtype="float32"), np.zeros(n, dtype="float32"), np.zeros(n, dtype="float32")

        js, cis = zip(*valid)
        c_vecs = self._embeddings[list(cis)]        # (n_valid, dim)
        s_vecs = self._embeddings[seed_indices]      # (n_seeds, dim)
        sim_matrix = c_vecs @ s_vecs.T               # (n_valid, n_seeds)

        max_sim = np.zeros(len(candidate_aids), dtype="float32")
        top3_mean = np.zeros(len(candidate_aids), dtype="float32")
        latest_sim = np.zeros(len(candidate_aids), dtype="float32")

        sim_np = sim_matrix  # already numpy
        max_sim[list(js)] = sim_np.max(axis=1)
        # top-3 mean (or less if fewer seeds)
        n_top = min(3, len(seed_indices))
        top3_mean[list(js)] = np.sort(sim_np, axis=1)[:, -n_top:].mean(axis=1)
        latest_sim[list(js)] = sim_np[:, -1]  # last seed = most recent purchase

        return max_sim, top3_mean, latest_sim

    @property
    def has_image(self):
        """返回 aid → bool 的快速查询 set"""
        return set(self._img_aids)
