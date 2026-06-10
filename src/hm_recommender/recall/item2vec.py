"""
通道: Item2Vec 召回 — Word2Vec 购买序列嵌入

将用户购买序列（按时间排序）作为 sentence，article_id 作为 word，
训练 Word2Vec 得到商品嵌入向量，用用户已购商品平均向量做近邻召回。
"""
import json
import os
import pathlib
from collections import defaultdict

import numpy as np
import polars as pl

from .base import AbstractRecallChannel
from ..utils import get_logger

logger = get_logger(__name__)


class Item2VecRecall(AbstractRecallChannel):
    """Word2Vec 商品嵌入召回

    用户购买序列 → Word2Vec 训练 → 每用户平均向量 → 余弦近邻 top-k
    """

    channel_name = "item2vec"

    def __init__(self, articles, history, vec_dim=128, window=5, min_count=5,
                 epochs=100, negative=5, ns_exponent=-0.5, sample=1e-5,
                 top_k=200, user_index=None):
        from gensim.models import Word2Vec

        self._top_k = top_k
        self._vec_dim = vec_dim
        self._user_index = user_index

        pop_counts = history["article_id"].value_counts()
        self._global_pop = [int(a) for a in pop_counts.head(300)["article_id"].to_list()]

        # ── 构建购买序列 ──
        logger.info(f"  Item2Vec: 构建购买序列 (vec_dim={vec_dim}, window={window})...")
        sequences = (
            history.sort(["customer_id", "t_dat"])
            .group_by("customer_id", maintain_order=True)
            .agg(pl.col("article_id").cast(str))
        )
        sentences = [list(row["article_id"]) for row in sequences.iter_rows(named=True)]
        logger.info(f"  Item2Vec: {len(sentences):,} 用户序列, "
              f"均长={np.mean([len(s) for s in sentences]):.1f}")

        # ── 训练 Word2Vec ──
        self._model = Word2Vec(
            sentences=sentences,
            vector_size=vec_dim,
            window=window,
            min_count=min_count,
            workers=4,
            epochs=epochs,
            negative=negative,
            ns_exponent=ns_exponent,
            sample=sample,
            seed=610,
        )
        del sentences

        # ── 提取向量矩阵 + article_id→row 映射 ──
        vocab = list(self._model.wv.index_to_key)
        self._article_vecs = self._model.wv.vectors.astype(np.float32)  # (n_vocab, vec_dim)
        self._aid_to_row = {int(aid): i for i, aid in enumerate(vocab)}
        self._row_to_aid = {i: int(aid) for i, aid in enumerate(vocab)}
        logger.info(f"  Item2Vec: 词汇量={len(vocab)}, 向量矩阵 {self._article_vecs.shape}")

        # L2 归一化（余弦相似度 = 点积）
        norms = np.linalg.norm(self._article_vecs, axis=1, keepdims=True) + 1e-10
        self._article_vecs /= norms

        # ── 预计算全局近邻（冷启动 fallback 用热门商品代表向量） ──
        self._build_user_cache()

    def _build_user_cache(self):
        """为所有用户预计算平均向量，缓存近邻结果"""
        if self._user_index is None:
            return

        logger.info(f"  Item2Vec: 预计算用户向量...")
        self._user_embeddings = {}  # int_uid → normalized avg vector
        batch_bad = 0
        for uid_int, int_uid in self._user_index.uid_map.items():
            items = self._user_index.get_items(uid_int)
            vecs = []
            for aid in items:
                row = self._aid_to_row.get(int(aid))
                if row is not None:
                    vecs.append(self._article_vecs[row])
            if vecs:
                avg = np.mean(vecs, axis=0)
                avg /= np.linalg.norm(avg) + 1e-10
                self._user_embeddings[int_uid] = avg.astype(np.float32)
            else:
                batch_bad += 1

        logger.info(f"  Item2Vec: {len(self._user_embeddings):,} 用户向量 ({batch_bad} 无向量)")

    def recall_one(self, user_id: str, k: int | None = None) -> list[int]:
        if k is None:
            k = self._top_k
        return self.recall_many([user_id], k=k).get(str(user_id), self._global_pop[:k])

    def recall_many(self, user_ids: list, k: int | None = None) -> dict[str, list[int]]:
        if k is None:
            k = self._top_k

        n_vocab = len(self._row_to_aid)
        result = {}
        BATCH = 200

        for i in range(0, len(user_ids), BATCH):
            batch = user_ids[i:i + BATCH]
            # 收集 batch 的用户向量
            batch_vecs = []
            batch_uids = []
            for uid in batch:
                uid_int = int(uid)
                int_uid = self._user_index.uid_map.get(uid_int) if self._user_index else None
                vec = self._user_embeddings.get(int_uid) if int_uid is not None else None
                if vec is not None:
                    batch_vecs.append(vec)
                    batch_uids.append((uid_int, True))
                else:
                    batch_uids.append((uid_int, False))

            if batch_vecs:
                # 批量点积 → top-k
                scores = np.dot(np.stack(batch_vecs), self._article_vecs.T)  # (B, n_vocab)
                n_needed = min(k + 10, n_vocab)
                top_indices = np.argpartition(-scores, n_needed - 1, axis=1)[:, :n_needed]
                # 按分数排序
                batch_sorted = np.take_along_axis(
                    top_indices, np.argsort(-np.take_along_axis(scores, top_indices, axis=1), axis=1), axis=1)

                vi = 0
                for uid_int, has_vec in batch_uids:
                    if has_vec:
                        top = []
                        seen = set()
                        for idx in batch_sorted[vi]:
                            aid = self._row_to_aid.get(int(idx))
                            if aid is not None and aid not in seen:
                                top.append(aid)
                                seen.add(aid)
                                if len(top) >= k:
                                    break
                        result[uid_int] = top if top else self._global_pop[:k]
                        vi += 1
                    else:
                        result[uid_int] = self._global_pop[:k]
            else:
                for uid_int, _ in batch_uids:
                    result[uid_int] = self._global_pop[:k]

        return result

    def save(self, cache_dir: str):
        pathlib.Path(cache_dir).mkdir(parents=True, exist_ok=True)
        np.save(os.path.join(cache_dir, "article_vecs.npy"), self._article_vecs)
        mappings = {
            "aid_to_row": {str(k): v for k, v in self._aid_to_row.items()},
            "row_to_aid": {str(k): v for k, v in self._row_to_aid.items()},
            "global_pop": self._global_pop,
            "vec_dim": self._vec_dim,
            "top_k": self._top_k,
        }
        with open(os.path.join(cache_dir, "mappings.json"), "w") as f:
            json.dump(mappings, f)

    @classmethod
    def from_cache(cls, cache_dir: str, articles=None, user_index=None):
        obj = cls.__new__(cls)
        obj._article_vecs = np.load(os.path.join(cache_dir, "article_vecs.npy")).astype(np.float32)
        with open(os.path.join(cache_dir, "mappings.json")) as f:
            m = json.load(f)
        obj._aid_to_row = {int(k): v for k, v in m["aid_to_row"].items()}
        obj._row_to_aid = {int(k): v for k, v in m["row_to_aid"].items()}
        obj._global_pop = m["global_pop"]
        obj._vec_dim = m.get("vec_dim", 128)
        obj._top_k = m.get("top_k", 200)
        obj._model = None
        obj._user_index = user_index
        obj._user_embeddings = {}
        if user_index is not None:
            obj._build_user_cache()
        return obj
