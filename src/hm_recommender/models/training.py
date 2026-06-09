"""
训练样本构造器（Polars 后端）
来源: hm_recommender_analysis.ipynb cell-9

注: 构造真实训练样本需已完成数据清洗和特征工程。
本模块负责正负样本采样和 label 生成。
负采样: 最少 1:30 (正:负), 纯随机采样（无 hard negative mining，避免 O(n²) 开销）。
"""
import gc
import os
import time
import pathlib
import numpy as np
import polars as pl
from ..config import NEG_SAMPLING_RATIO, NEG_MIN_PER_USER, MAX_NEG_PER_USER, RANDOM_SEED, TRAIN_CHUNK_USERS
from ..evaluation.metrics import ground_truth_from_transactions
from ..utils import get_logger

logger = get_logger(__name__)


class TrainingSampleBuilder:
    """从验证集 + 候选集构造带 label 的训练样本"""

    def __init__(self, cand_gen, feat_builder, valid, neg_ratio=NEG_SAMPLING_RATIO,
                 min_neg=NEG_MIN_PER_USER, max_neg=MAX_NEG_PER_USER):
        self.cand_gen = cand_gen
        self.feat_builder = feat_builder
        self.valid = valid
        self.neg_ratio = neg_ratio
        self.min_neg = min_neg
        self.max_neg = max_neg

    def build(self, user_sample_frac=None, save_path=None, chunk_users=TRAIN_CHUNK_USERS,
              cached_cands=None, cached_meta=None, cands_lazy=None, meta_lazy=None):
        """分块构造训练样本。

        cached_cands/cached_meta: (dict 模式，小数据量) 完整加载到内存的召回缓存。
        cands_lazy/meta_lazy:      (lazy 模式，大数据量) Polars LazyFrame，按 chunk 按需加载。
        """
        gt = ground_truth_from_transactions(self.valid)
        all_users = list(gt.keys())

        if cands_lazy is not None:
            cached_users = set(
                cands_lazy.select("customer_id").unique()
                .collect()["customer_id"].to_list()
            )
            all_users = [u for u in all_users if u in cached_users]
            logger.info(f"召回覆盖: {len(all_users):,}/{len(gt):,} 验证用户")
            del cached_users
        elif cached_cands is not None:
            all_users = [u for u in all_users if u in cached_cands]
            logger.info(f"使用预计算召回缓存: {len(all_users):,} 用户 (共 {len(cached_cands):,} 条缓存)")

        if user_sample_frac is not None:
            rng = np.random.RandomState(RANDOM_SEED)
            all_users = rng.choice(
                all_users,
                size=max(1, int(len(all_users) * user_sample_frac)),
                replace=False,
            ).tolist()
            logger.info(f"训练用户抽样: {len(all_users):,}/{len(gt):,}")

        rng = np.random.RandomState(RANDOM_SEED)
        report_every = max(1, len(all_users) // 10)
        tmpdir = None
        part_paths = []
        total_pos = 0
        total_neg = 0
        total_safeguard = 0

        try:
            for chunk_start in range(0, len(all_users), chunk_users):
                t0 = time.time()
                chunk_end = min(chunk_start + chunk_users, len(all_users))
                chunk = all_users[chunk_start:chunk_end]

                if cands_lazy is not None:
                    chunk_set = set(chunk)
                    chunk_cands_df = (
                        cands_lazy.filter(pl.col("customer_id").is_in(chunk_set))
                        .collect()
                    )
                    cands_dict = {}
                    for row in chunk_cands_df.iter_rows(named=True):
                        cands_dict[row["customer_id"]] = list(row["article_ids"])
                    del chunk_cands_df

                    recall_meta = None
                    if meta_lazy is not None:
                        chunk_meta_df = (
                            meta_lazy.filter(pl.col("customer_id").is_in(chunk_set))
                            .collect()
                        )
                        if chunk_meta_df.height > 0:
                            recall_meta = {}
                            for row in chunk_meta_df.iter_rows(named=True):
                                uid = row["customer_id"]
                                if uid not in recall_meta:
                                    recall_meta[uid] = {}
                                recall_meta[uid][row["article_id"]] = {
                                    "channel": row["channel"], "rank": row["rank"]}
                        del chunk_meta_df
                elif cached_cands is not None:
                    cands_dict = {uid: cached_cands[uid] for uid in chunk if uid in cached_cands}
                    recall_meta = {uid: cached_meta.get(uid, {}) for uid in chunk} if cached_meta else None
                else:
                    cands_dict = self.cand_gen.recall_many(chunk)
                    recall_meta = getattr(self.cand_gen, 'get_all_recall_meta', lambda _: None)(chunk)

                t_recall = time.time()

                pos_uids, pos_aids = [], []
                neg_uids, neg_aids = [], []

                for uid in chunk:
                    uid_int = int(uid)
                    cands = cands_dict.get(uid_int)
                    if not cands:
                        continue
                    true_items = gt.get(str(uid), gt.get(uid_int, set()))
                    true_set = set(true_items)
                    cands_set = set(cands)

                    pos_found = [aid for aid in true_items if aid in cands_set]
                    n_pos = len(pos_found)
                    if n_pos == 0:
                        safeguard_item = int(rng.choice(list(true_items), size=1)[0])
                        pos_found = [safeguard_item]
                        n_pos = 1
                        total_safeguard += 1

                    pos_uids.extend([uid_int] * n_pos)
                    pos_aids.extend(pos_found)

                    neg_pool = [c for c in cands if c not in true_set]
                    n_neg_target = max(self.min_neg, min(self.max_neg, int(n_pos * self.neg_ratio)))
                    n_neg = min(n_neg_target, len(neg_pool))

                    if n_neg > 0 and neg_pool:
                        sampled = rng.choice(neg_pool, size=n_neg, replace=False)
                        neg_uids.extend([uid_int] * n_neg)
                        neg_aids.extend(sampled.tolist())

                del cands_dict
                t_sample = time.time()

                n_pos_chunk = len(pos_uids)
                n_neg_chunk = len(neg_uids)
                if n_pos_chunk == 0:
                    continue

                total_pos += n_pos_chunk
                total_neg += n_neg_chunk

                samples = pl.DataFrame({
                    "customer_id": pos_uids + neg_uids,
                    "article_id": pos_aids + neg_aids,
                    "label": [1] * n_pos_chunk + [0] * n_neg_chunk,
                })
                del pos_uids, pos_aids, neg_uids, neg_aids

                # 打乱样本顺序，避免 pos→neg 固定排列影响训练
                samples = samples.sample(fraction=1.0, shuffle=True, seed=RANDOM_SEED + chunk_start)

                features = self.feat_builder.build_pair_features(
                    samples.select(["customer_id", "article_id"]), recall_meta=recall_meta)
                result_chunk = samples.hstack(features)
                del samples, features

                # 流式写入临时 parquet，避免 feature_parts 累积内存
                import tempfile
                if tmpdir is None:
                    tmpdir = tempfile.mkdtemp()
                part_path = os.path.join(tmpdir, f"part_{chunk_start//chunk_users:05d}.parquet")
                result_chunk.write_parquet(part_path)
                part_paths.append(part_path)
                del result_chunk
                gc.collect()
                t_feat = time.time()

                processed = chunk_end
                if processed % report_every < chunk_users or processed >= len(all_users):
                    logger.info(f"  chunk [{chunk_start:,}-{chunk_end:,}]: "
                          f"recall={t_recall-t0:.1f}s sample={t_sample-t_recall:.1f}s "
                          f"feat={t_feat-t_sample:.1f}s "
                          f"({total_pos} pos, {total_neg} neg)")

            logger.info(f"训练样本: {total_pos + total_neg:,}, 正样本: {total_pos}, "
                  f"比例 1:{total_neg/max(1,total_pos):.1f}"
                  f"{f', 保底用户: {total_safeguard:,}' if total_safeguard else ''}")

            if part_paths:
                result = pl.scan_parquet(part_paths).collect()
            else:
                result = pl.DataFrame()

            if save_path:
                pathlib.Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                result.write_parquet(save_path)
                logger.info(f"  训练样本已保存到 {save_path}")

            return result

        finally:
            import shutil
            if tmpdir:
                shutil.rmtree(tmpdir, ignore_errors=True)

    @staticmethod
    def load_samples(path):
        """从 parquet 加载已保存的训练样本"""
        return pl.read_parquet(path)
