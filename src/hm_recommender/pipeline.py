"""
期末交付核心：Pipeline 集成 + TimeSeriesSplit 五折交叉验证 + Submission 生成（Polars 后端）
"""
import time
import gc
import numpy as np
import polars as pl

from .config import (
    RANDOM_SEED, TOP_K, OUTPUT_DIR, FEAT_STORE_DIR, RECALL_CACHE_DIR,
    MODEL_PATH, ensure_output_dir, VISUAL_BACKBONE, get_cache_dirs,
    TRAIN_CHUNK_USERS, LGB_ENSEMBLE_MODELS,
)
from .data import load_data, split_train_valid, CustomerCleaner, ArticleCleaner, TransactionCleaner
from .recall.user_index import UserIndex
from .recall.fusion import MultiRecallFusion
from .features import FeatureBuilder
from .recall.visual_sim import get_visual_service
from .models import TrainingSampleBuilder, LGBMRanker
from .evaluation import ground_truth_from_transactions, mapk, recall_at_k, cv_significance_test
from .experiment import ChannelRegistry
from .utils import get_logger, memory_tracker, managed_memory

logger = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════
# 公共辅助函数
# ═══════════════════════════════════════════════════════════════

def _temporal_holdout_split(samples: pl.DataFrame, valid_txn: pl.DataFrame, holdout_frac: float = 0.5, min_valid: int = 100) -> tuple[pl.DataFrame, pl.DataFrame]:
    """时间维度训练/验证切分：验证期后 20% 天数仅在后期的用户作为验证集

    适用于 CV（交叉验证）：模拟"未来新用户"场景。
    替代方案: 评估模式用 _simple_holdout_split。

    Parameters
    ----------
    samples : pl.DataFrame with 'customer_id' column
    valid_txn : pl.DataFrame with 'customer_id' and 't_dat' columns
    holdout_frac : float — holdout 用户抽样比例
    min_valid : int — 最小验证样本数，不足时回退到随机划分

    Returns
    -------
    train_df, valid_df : pl.DataFrame
    """
    np.random.seed(RANDOM_SEED)
    valid_dates = sorted(valid_txn["t_dat"].unique().to_list())
    split_day = valid_dates[max(1, int(len(valid_dates) * 0.8)) - 1]
    valid_early = valid_txn.filter(pl.col("t_dat") <= split_day)
    valid_late = valid_txn.filter(pl.col("t_dat") > split_day)
    early_users = set(str(u) for u in valid_early["customer_id"].unique().to_list())
    late_users = set(str(u) for u in valid_late["customer_id"].unique().to_list())
    holdout_users = late_users - early_users
    holdout_list = list(holdout_users)[:max(1, int(len(holdout_users) * holdout_frac))]

    if len(holdout_list) >= min_valid:
        train_df = samples.filter(~samples["customer_id"].is_in(holdout_list))
        valid_df = samples.filter(samples["customer_id"].is_in(holdout_list))
    else:
        n_valid = max(min_valid, int(len(samples) * 0.1))
        idx = np.random.permutation(len(samples))
        train_df = samples.gather(idx[n_valid:].tolist())
        valid_df = samples.gather(idx[:n_valid].tolist())
    return train_df, valid_df


def _simple_holdout_split(samples: pl.DataFrame, valid_txn: pl.DataFrame,
                          valid_frac: float = 0.2, min_valid: int = 100) -> tuple[pl.DataFrame, pl.DataFrame]:
    """简单时间 80/20 切分：验证期前 80% 天数样本做训练，后 20% 做验证

    用于 generate_submission 评估模式的模型训练 early stopping。
    """
    np.random.seed(RANDOM_SEED)
    valid_dates = sorted(valid_txn["t_dat"].unique().to_list())
    split_day = valid_dates[max(1, int(len(valid_dates) * (1 - valid_frac))) - 1]
    valid_late = valid_txn.filter(pl.col("t_dat") > split_day)
    # 统一转为 int：customer_id 可能是 Utf8 或 Int32，str(u) 会破坏 Int32 类型匹配
    _raw = valid_late["customer_id"].unique().to_list()
    try:
        holdout_users = set(int(u) for u in _raw)
    except (ValueError, TypeError):
        holdout_users = set(str(u) for u in _raw)
    holdout_list = list(holdout_users)

    if len(holdout_list) >= min_valid:
        train_df = samples.filter(~samples["customer_id"].is_in(holdout_list))
        valid_df = samples.filter(samples["customer_id"].is_in(holdout_list))
    else:
        n_valid = max(min_valid, int(len(samples) * valid_frac))
        idx = np.random.permutation(len(samples))
        train_df = samples.gather(idx[n_valid:].tolist())
        valid_df = samples.gather(idx[:n_valid].tolist())
    return train_df, valid_df


def _rerank_channel_results(ch_name, results, feat_builder, reranker_model):
    """对单个通道的召回结果重排，返回 {uid: [reranked_items]}。

    results: {uid: [item_ids]} — 按原始排名排序
    返回: {uid: [item_ids]} — 按重排分数降序排列
    """
    uid_list, aid_list, rank_list = [], [], []
    for uid, items in results.items():
        for rank, aid in enumerate(items):
            uid_list.append(uid)
            aid_list.append(int(aid))
            rank_list.append(rank)

    if not uid_list:
        return results

    pairs = pl.DataFrame({"customer_id": uid_list, "article_id": aid_list})
    feats = feat_builder.build_cheap_features_for_channel(
        pairs, np.array(rank_list, dtype=np.float32))
    scores = reranker_model.predict_proba(feats)[:, 1]

    grouped = (
        pairs.with_columns(pl.Series("_score", scores))
        .sort("_score", descending=True)
        .group_by("customer_id")
        .agg(pl.col("article_id"))
    )
    return {row[0]: list(row[1]) for row in grouped.iter_rows()}


def _rerank_channels_batched(channel_results, feat_builder, channel_rerankers):
    """跨通道批量重排 + 全通道 parquet 写入准备。

    全部通道的 {uid: [aids]} → 合并为一张大表（含 channel 列标记归属）
    → 有重排器的通道：1 次 join + 1 次特征计算 → 各自模型打分
    → 无重排器的通道：透传，rank 保持原始顺序
    → 返回 (channel_results, parquet_dfs)
    """
    # 1. 合并全部通道为一张大表
    rows = []
    all_channels = list(channel_results.keys())
    for ch_name in all_channels:
        results = channel_results[ch_name]
        if not results:
            continue
        for uid, items in results.items():
            for rank, aid in enumerate(items):
                rows.append({
                    "customer_id": uid,
                    "article_id": int(aid),
                    "channel": ch_name,
                    "rank": rank,
                })

    if not rows:
        return channel_results, {}

    pairs_all = pl.DataFrame(rows, schema={
        "customer_id": pl.Int32, "article_id": pl.Int32,
        "channel": pl.Utf8, "rank": pl.Int32,
    }, orient="row")

    # 2. 分离有重排器和无重排器的通道
    rerank_channels = [ch for ch in all_channels if ch in channel_rerankers]
    pass_through = [ch for ch in all_channels if ch not in channel_rerankers]

    parquet_dfs = {}

    # 3. 有重排器通道：批量特征计算 + 各自打分
    if rerank_channels:
        rerank_pairs = pairs_all.filter(pl.col("channel").is_in(rerank_channels))
        if len(rerank_pairs) > 0:
            feats, channel_arr, joined = feat_builder.build_cheap_features_batched(
                rerank_pairs)

            for ch_name in rerank_channels:
                mask = channel_arr == ch_name
                if not mask.any():
                    continue
                idx = np.where(mask)[0]
                ch_feats = feats[idx]
                model = channel_rerankers[ch_name]
                scores = model.predict_proba(ch_feats)[:, 1]

                ch_pairs = joined.filter(pl.col("channel") == ch_name).select([
                    "customer_id", "article_id"
                ])
                ranked = (
                    ch_pairs
                    .with_columns(pl.Series("_score", scores))
                    .sort("_score", descending=True)
                    .group_by("customer_id")
                    .agg(pl.col("article_id"))
                )
                channel_results[ch_name] = {
                    row[0]: list(row[1]) for row in ranked.iter_rows()
                }

                # 构建 parquet-ready DF（按用户+新 rank）
                ranked_with_rank = (
                    ch_pairs
                    .with_columns(pl.Series("_score", scores))
                    .sort("_score", descending=True)
                    .with_columns(
                        pl.col("_score").rank(descending=True)
                        .over(partition_by="customer_id")
                        .cast(pl.Int32)
                        .alias("rank")
                    )
                    .select([
                        pl.col("customer_id").alias("user_id"),
                        pl.col("article_id"),
                        pl.col("rank"),
                    ])
                )
                parquet_dfs[ch_name] = ranked_with_rank

    # 4. 无重排器通道：透传原始顺序
    for ch_name in pass_through:
        ch_pairs = pairs_all.filter(pl.col("channel") == ch_name)
        if len(ch_pairs) == 0:
            continue
        pass_df = ch_pairs.select([
            pl.col("customer_id").alias("user_id"),
            pl.col("article_id"),
            (pl.col("rank") + 1).cast(pl.Int32).alias("rank"),
        ])
        parquet_dfs[ch_name] = pass_df

    return channel_results, parquet_dfs


def _predict_loop(fusion, feat_builder, ranker, all_users: list, top_k: int = 12,
                  chunk_users: int = None, channel_rerankers: dict | None = None,
                  save_reranked_dir: str | None = None
                  ) -> tuple[list[dict], int]:
    """分块召回+预测：逐通道召回 → 批量重排 → 融合 → 精排 → top-12

    目标: 每块 ~2M pairs（控制特征矩阵在 ~1.2 GB 以内）。
    channel_rerankers: {channel_name: sklearn_model}，有模型的通道先重排再融合。
    save_reranked_dir: 若提供，将每通道重排结果写入 {channel}_reranked.parquet。
    """
    import os, tempfile, shutil

    MAX_PAIRS_PER_CHUNK = 6_000_000  # 20K users × 300 candidates, 减少扫盘次数
    MIN_CHUNK_USERS = 500
    MAX_CHUNK_USERS = 30000
    EST_PAIRS_PER_USER = 500  # RECALL_CANDIDATE_LIMIT=500

    try:
        import psutil
        avail_gb = psutil.virtual_memory().available / (1024 ** 3)
        if avail_gb < 4:
            MAX_PAIRS_PER_CHUNK = 1_500_000
            MIN_CHUNK_USERS = 500
            EST_PAIRS_PER_USER = 500
    except ImportError:
        pass

    if chunk_users is None:
        chunk_users = max(MIN_CHUNK_USERS, min(MAX_CHUNK_USERS,
                         MAX_PAIRS_PER_CHUNK // EST_PAIRS_PER_USER))

    # 确保 cheap lookups 在主线程初始化
    if channel_rerankers and feat_builder._cheap_item_lookup is None:
        feat_builder._build_cheap_lookups()

    sub_tmpdir = tempfile.mkdtemp()
    sub_part_paths = []
    reranked_accum = {}  # {ch_name: [df_chunk, ...]} 累积重排结果用于 parquet 写入
    total_pairs = 0
    n_chunks = 0
    t_start = time.time()
    pos = 0
    n_users = len(all_users)
    pairs_history = []

    while pos < n_users:
        chunk_end = min(pos + chunk_users, n_users)
        chunk = all_users[pos:chunk_end]
        n_chunks += 1

        # ── Phase 1: 逐通道召回（并行）──
        channel_results = fusion.recall_channels_separately(chunk, parallel=True)

        # ── Phase 2: 批量重排（全通道一次 join + 特征计算）──
        t_cheap = time.time()
        if channel_rerankers:
            channel_results, parquet_dfs = _rerank_channels_batched(
                channel_results, feat_builder, channel_rerankers)
            for ch_name, df in parquet_dfs.items():
                if ch_name not in reranked_accum:
                    reranked_accum[ch_name] = []
                reranked_accum[ch_name].append(df)
            logger.info(f"    重排: {len(parquet_dfs)} 通道 ({time.time()-t_cheap:.1f}s)")
        else:
            t_cheap = 0

        # ── Phase 3: 融合 ──
        cands = fusion.fuse_channel_results(channel_results, chunk)
        recall_meta = fusion.get_all_recall_meta(user_ids=chunk)
        del channel_results

        if isinstance(cands, pl.DataFrame):
            # PerWindowFusion: DataFrame 直出，零 Python 转换
            pairs = cands
            del cands
            if len(pairs) == 0:
                pos = chunk_end
                continue
        elif isinstance(cands, dict):
            uid_list, aid_list = [], []
            for uid_int, aids in cands.items():
                if not aids:
                    continue
                for aid in aids:
                    uid_list.append(uid_int)
                    aid_list.append(int(aid))
            del cands
            if not uid_list:
                pos = chunk_end
                continue
            pairs = pl.DataFrame({
                "customer_id": pl.Series("customer_id", uid_list, dtype=pl.Int32),
                "article_id": pl.Series("article_id", aid_list, dtype=pl.Int32),
            })
            del uid_list, aid_list
        else:
            raise TypeError(f"不支持的融合结果类型: {type(cands)}")
        total_pairs += len(pairs)

        # ── Phase 4: 全特征 + 精排 ──
        t_feat = time.time()
        feats = feat_builder.build_pair_features(pairs, recall_meta=recall_meta)
        logger.info(f"    构建特征 ({len(pairs):,} pairs, {chunk_end-pos} users)..."
                    f" {time.time()-t_feat:.1f}s")

        scores = ranker.predict_proba(feats)
        pairs = pairs.with_columns(pl.Series("_score", scores))
        del feats, scores
        t_pred = time.time()

        submission_df = (
            pairs
            .with_columns(
                pl.col("_score")
                .rank(descending=True)
                .over(partition_by="customer_id")
                .alias("rank")
            )
            .filter(pl.col("rank") <= top_k)
            .sort(["customer_id", "rank"])
            .group_by("customer_id")
            .agg([
                pl.col("article_id").cast(pl.Utf8).str.pad_start(10, "0")
                .str.join(" ").alias("prediction"),
            ])
        )

        part_path = os.path.join(sub_tmpdir, f"sub_{n_chunks:05d}.parquet")
        submission_df.select(["customer_id", "prediction"]).write_parquet(part_path)
        sub_part_paths.append(part_path)

        n_pairs = len(pairs) if isinstance(pairs, pl.DataFrame) else 0
        del pairs, submission_df
        gc.collect()

        # ── 自适应块大小调整 ──
        n_users_in_chunk = chunk_end - pos
        pairs_per_user = n_pairs / max(n_users_in_chunk, 1)
        pairs_history.append(pairs_per_user)
        if len(pairs_history) > 3:
            pairs_history.pop(0)
        avg_ppu = sum(pairs_history) / len(pairs_history)
        if avg_ppu > 0:
            chunk_users = max(MIN_CHUNK_USERS, min(MAX_CHUNK_USERS,
                             int(MAX_PAIRS_PER_CHUNK / avg_ppu)))

        pos = chunk_end

        if n_chunks <= 3 or n_chunks % max(1, n_users // chunk_users // 10) == 0 or pos >= n_users:
            elapsed = time.time() - t_start
            eta = elapsed / max(pos, 1) * (n_users - pos)
            timing_parts = []
            if t_cheap:
                timing_parts.append(f"rerank={t_feat-t_cheap:.1f}s")
            timing_parts.append(f"feat={t_pred-t_feat:.1f}s")
            timing_parts.append(f"pred={time.time()-t_pred:.1f}s")
            logger.info(f"  预测: {pos:,}/{n_users:,} 用户 | {n_chunks} 块 | "
                  f"{elapsed:.0f}s 已用 | ETA {eta:.0f}s | "
                  f"{' '.join(timing_parts)}")

    if sub_part_paths:
        final_df = pl.scan_parquet(sub_part_paths).collect()
        submissions = final_df.to_dicts()
    else:
        submissions = []
    shutil.rmtree(sub_tmpdir, ignore_errors=True)

    # 写入 per-channel _reranked.parquet（含非重排通道的原始 rank 透传）
    if save_reranked_dir and reranked_accum:
        os.makedirs(save_reranked_dir, exist_ok=True)
        for ch_name, dfs in reranked_accum.items():
            ch_df = pl.concat(dfs)
            out_path = os.path.join(save_reranked_dir, f"{ch_name}_reranked.parquet")
            ch_df.write_parquet(out_path, compression="zstd")
        logger.info(f"  Per-channel reranked parquet → {save_reranked_dir}/ "
                    f"({len(reranked_accum)} 通道)")

    return submissions, total_pairs


def _cold_start_fill(submissions: list[dict], customers, history, fusion, top_k: int = 12,
                     target_users: set | None = None) -> list[dict]:
    """冷启动填充：补齐 submissions 中缺失的用户。

    target_users: 只补这个集合中的用户（None=所有 customers）。支持 int32 或 string。
    """
    # 归一化 target_users 类型，与 submissions 的 customer_id 类型一致
    if target_users is not None:
        sample_uid = submissions[0]["customer_id"] if submissions else None
        if sample_uid is not None and isinstance(sample_uid, int):
            target_users = {int(u) for u in target_users}
        else:
            target_users = {str(u) for u in target_users}
        src = target_users
    else:
        src = set(str(u) for u in customers["customer_id"].unique().to_list())

    predicted_ids = set(s["customer_id"] for s in submissions)
    missing_ids = src - predicted_ids
    if not missing_ids:
        return submissions

    global_trending = fusion._item_pop[:top_k] if fusion._item_pop else []
    if not global_trending:
        if isinstance(history, list):
            global_trending = history[:top_k]
        else:
            global_trending = history["article_id"].value_counts().head(top_k)["article_id"].to_list()
    fallback_pred = " ".join(f"{int(a):010d}" for a in global_trending[:top_k])
    for uid in missing_ids:
        submissions.append({"customer_id": uid, "prediction": fallback_pred})
    logger.info(f"  冷启动填充: {len(missing_ids):,} 用户")
    return submissions


def run_cross_validation(sample_frac=None, n_splits=5, resume=True):
    """时间维度 K 折交叉验证（防数据泄露，支持端点续跑）"""
    from datetime import timedelta
    import json, pathlib

    logger.info("=" * 60)
    logger.info("H&M 推荐系统 - 时间维度 K 折交叉验证")
    logger.info(f"random_state = {RANDOM_SEED}")
    logger.info("=" * 60)

    # ── 端点续跑：检查已完成的折 ──
    ensure_output_dir()
    ckpt_path = pathlib.Path(OUTPUT_DIR) / "cache" / "cv_checkpoint.json"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    fold_results = []
    completed_folds = set()

    if resume and ckpt_path.exists():
        try:
            with open(ckpt_path) as f:
                saved = json.load(f)
            fold_results = saved.get("fold_results", [])
            completed_folds = {r["fold"] for r in fold_results}
            if completed_folds:
                logger.info(f"[端点续跑] 已找到 {len(completed_folds)} 折: {sorted(completed_folds)}")
                for r in fold_results:
                    logger.info(f"  Fold {r['fold']}: MAP@12={r['map_at_12']}")
        except Exception as e:
            logger.warning(f"[警告] 读取检查点失败: {e}, 重新开始")

    articles, customers, transactions = load_data(sample_frac=sample_frac)
    transactions = transactions.sort("t_dat")

    # ── customer_id Utf8→Int32（UserIndex + 下游通道统一要求 Int32）──
    from .data.loader import build_user_id_mapping, convert_customer_ids
    cv_base = pathlib.Path(OUTPUT_DIR) / "cache"
    cv_base.mkdir(parents=True, exist_ok=True)
    int_to_str, str_to_int = build_user_id_mapping(customers, save_dir=str(cv_base))
    customers = convert_customer_ids(customers, str_to_int)
    transactions = convert_customer_ids(transactions, str_to_int)

    # ── 静态清洗：customers/articles 不随 fold 变化，计算一次复用 ──
    cust_cleaner = CustomerCleaner()
    art_cleaner = ArticleCleaner()
    customers_clean = cust_cleaner.fit_transform(customers)
    articles_clean = art_cleaner.fit_transform(articles)
    del customers, articles
    gc.collect(2)
    gc.freeze()  # 冻结静态对象避免每折 GC 重复扫描

    # ── 按时间构造 K 折 ──
    dates = transactions["t_dat"].unique().sort()
    n_dates = len(dates)
    fold_size = n_dates // (n_splits + 1)  # +1 保留最后的 holdout

    feature_names_ = None

    for fold in range(n_splits):
        if fold + 1 in completed_folds:
            logger.info(f"\n  Fold {fold + 1}/{n_splits} [已跳过 (从检查点)]")
            continue
        logger.info(f"\n{'─' * 40}")
        logger.info(f"Fold {fold + 1}/{n_splits}")
        logger.info(f"{'─' * 40}")

        t0 = time.time()

        # 第 fold 折：用前 (fold+1)*fold_size 天训练，下 fold_size 天验证
        train_cutoff_idx = (fold + 1) * fold_size
        valid_cutoff_idx = min((fold + 2) * fold_size, n_dates)

        train_end_date = dates[train_cutoff_idx - 1]
        valid_start_date = dates[train_cutoff_idx]
        valid_end_date = dates[valid_cutoff_idx - 1] if valid_cutoff_idx < n_dates else dates[-1]

        history = transactions.filter(pl.col("t_dat") <= train_end_date)
        valid = transactions.filter(
            (pl.col("t_dat") >= valid_start_date) & (pl.col("t_dat") <= valid_end_date)
        )

        logger.info(f"  训练: ~{train_end_date}, 验证: {valid_start_date} ~ {valid_end_date}")
        logger.info(f"  history={len(history):,}, valid={len(valid):,}")

        txn_cleaner = TransactionCleaner()

        txn_cleaner.fit(history)
        history_clean = txn_cleaner.transform(history, filter_price=False)
        valid_clean = txn_cleaner.transform(valid, filter_price=False)

        user_idx = UserIndex(history_clean)

        # ── 阶段 1: FeatureBuilder 先建（峰值内存隔离）──
        t_fb = time.time()
        fold_feat_dir = str(pathlib.Path(OUTPUT_DIR) / "cache" / f"cv_fold{fold+1}" / "features")
        with memory_tracker("feature_building", enable_tracemalloc=False):
            visual_svc = get_visual_service(
                get_cache_dirs(full=False)["cache_dir"], backbone=VISUAL_BACKBONE)
            feat_builder = FeatureBuilder(articles_clean, customers_clean, history_clean,
                                          store_dir=fold_feat_dir,
                                          visual_sim_service=visual_svc,
                                          user_index=user_idx)
        logger.info(f"  FeatureBuilder: {time.time()-t_fb:.1f}s")

        # ── 阶段 2: 召回通道 ──
        t_rc = time.time()
        registry = ChannelRegistry()
        channels = registry.build_all(articles_clean, history_clean, user_idx, customers_clean)
        fusion = registry.build_fusion(channels, history)  # 原始 history 计算 _item_pop，避免价格过滤扭曲热门排名
        logger.info(f"  召回通道: {time.time()-t_rc:.1f}s")

        gt = ground_truth_from_transactions(valid_clean)
        valid_users = list(gt.keys())

        # ── 召回缓存：本折自行构建 + 保存 ──
        import pathlib
        fold_cache_dir = str(pathlib.Path(OUTPUT_DIR) / "cache" / f"cv_fold{fold+1}" / "recall")
        if not MultiRecallFusion.recall_cache_exists(fold_cache_dir):
            t_save = time.time()
            fusion.save_recall_cache(valid_users, fold_cache_dir)
            logger.info(f"  召回缓存已保存: {fold_cache_dir} ({time.time()-t_save:.0f}s)")
        cands_lazy, meta_lazy = MultiRecallFusion.scan_recall_cache(fold_cache_dir)
        # recall 计算
        cands_for_recall = {}
        for row in cands_lazy.collect().iter_rows():
            cands_for_recall[int(row[0])] = [int(a) for a in row[1]]
        recall_100 = recall_at_k(gt, cands_for_recall, k=100)
        recall_300 = recall_at_k(gt, cands_for_recall, k=300)
        recall_500 = recall_at_k(gt, cands_for_recall, k=500)
        del cands_for_recall
        gc.collect()
        logger.info(f"  Recall@100={recall_100:.4f}  Recall@300={recall_300:.4f}  Recall@500={recall_500:.4f} (from cache)")

        sample_builder = TrainingSampleBuilder(fusion, feat_builder, valid_clean)
        t_samples = time.time()
        samples = sample_builder.build(
            user_sample_frac=0.1 if sample_frac else None,
            cands_lazy=cands_lazy, meta_lazy=meta_lazy, chunk_users=TRAIN_CHUNK_USERS)
        logger.info(f"  样本构建: {time.time()-t_samples:.1f}s")

        # ── 时间维度训练/验证切分 ──
        train_df, valid_df = _temporal_holdout_split(samples, valid)

        t_train = time.time()
        ranker = LGBMRanker()
        eval_info = ranker.fit(train_df, valid_df, n_models=LGB_ENSEMBLE_MODELS)
        logger.info(f"  模型训练: {time.time()-t_train:.1f}s (iter={eval_info.get('best_iteration', '?')})")

        # MAP@12: 在验证集上评估最终排序质量
        valid_scores = ranker.predict_proba(valid_df)
        valid_scored = valid_df.with_columns(
            pl.Series("_score", valid_scores))
        user_top12 = {}
        for (uid,), grp in valid_scored.group_by("customer_id"):
            top = grp.sort("_score", descending=True)["article_id"].head(12).to_list()
            user_top12[int(uid)] = [int(a) for a in top]
        valid_gt = {u: gt.get(str(u), gt.get(u, set())) for u in user_top12 if str(u) in gt or u in gt}
        fold_map12 = round(mapk(valid_gt, user_top12, k=12), 4)

        fold_ndcg = eval_info.get("valid_ndcg", eval_info.get("valid_map", 0.0))
        fold_time = time.time() - t0
        fold_results.append({
            "fold": fold + 1,
            "ndcg": round(fold_ndcg, 4),
            "map_at_12": fold_map12,
            "recall_at_100": round(recall_100, 4),
            "recall_at_300": round(recall_300, 4),
            "recall_at_500": round(recall_500, 4),
            "time_s": round(fold_time, 1),
        })
        logger.info(f"  Fold {fold + 1} NDCG: {fold_ndcg:.4f} MAP@12: {fold_map12:.4f} "
                    f"R@100={recall_100:.4f} R@300={recall_300:.4f} | 耗时: {fold_time:.1f}s")

        if feature_names_ is None:
            feature_names_ = ranker.feature_columns

        # ── 端点保存：每折完成后写入检查点 ──
        with open(ckpt_path, "w") as f:
            json.dump({"fold_results": fold_results, "n_splits": n_splits}, f, indent=2, ensure_ascii=False)
        logger.info(f"  [检查点已保存] {ckpt_path}")

        # ── 结构化内存释放（使用内存管理工具）──
        objects_to_cleanup = {
            "txn_cleaner": txn_cleaner,
            "fusion": fusion,
            "registry": registry,
            "feat_builder": feat_builder,
            "sample_builder": sample_builder,
            "samples": samples,
            "ranker": ranker,
            "valid_scores": valid_scores,
            "user_top12": user_top12,
        }

        # 通道字典也需要单独清理（解除循环引用）
        if "channels" in locals():
            objects_to_cleanup["channels"] = channels

        # 按依赖顺序释放：先释放派生对象，再释放基础对象
        cleanup_order = [
            "user_top12", "valid_scores", "samples", "sample_builder",
            "ranker", "valid_df", "train_df", "channels", "fusion",
            "registry", "feat_builder", "cands", "gt", "txn_cleaner",
        ]

        for name in cleanup_order:
            if name in objects_to_cleanup:
                obj = objects_to_cleanup[name]
                if obj is not None:
                    # 显式删除大对象
                    del obj
                    objects_to_cleanup[name] = None

        # 清理数据引用
        del history_clean, valid_clean, history, valid
        if "eval_info" in locals():
            del eval_info

        # 强制垃圾回收
        collected = gc.collect()
        logger.info(f"  [GC] 回收了 {collected:,} 个对象")

        # 打印当前内存状态（如果 psutil 可用）
        try:
            import psutil
            process = psutil.Process()
            mem_mb = process.memory_info().rss / (1024 * 1024)
            logger.info(f"  [内存] 当前 RSS: {mem_mb:.1f} MB")
        except ImportError:
            pass

    ndcgs = [r["ndcg"] for r in fold_results]
    mean_ndcg = np.mean(ndcgs)
    std_ndcg = np.std(ndcgs)
    maps = [r["map_at_12"] for r in fold_results]
    mean_map = np.mean(maps)
    std_map = np.std(maps)

    logger.info(f"\n{'=' * 60}")
    logger.info("五折交叉验证报告")
    logger.info(f"{'=' * 60}")
    for r in fold_results:
        logger.info(f"  Fold {r['fold']:<3} NDCG={r['ndcg']:.4f}  MAP@12={r['map_at_12']:.4f}  "
                    f"R@100={r['recall_at_100']:.4f}  R@300={r['recall_at_300']:.4f}")
    logger.info(f"  NDCG 均值 ± 方差: {mean_ndcg:.4f} ± {std_ndcg:.4f}")
    logger.info(f"  MAP@12 均值 ± 方差: {mean_map:.4f} ± {std_map:.4f}")
    mean_r100 = np.mean([r["recall_at_100"] for r in fold_results])
    mean_r300 = np.mean([r["recall_at_300"] for r in fold_results])
    logger.info(f"  Recall@100 均值: {mean_r100:.4f}  Recall@300 均值: {mean_r300:.4f}")

    # 统计显著性检验
    logger.info(f"\n  统计检验:")
    try:
        sig_result = cv_significance_test(ndcgs)
        verdict = "显著优于随机" if sig_result["significant"] else "未达显著水平"
        logger.info(f"    {sig_result['test_type']}: p={sig_result['p_value']:.4f} → {verdict}")
        logger.info(f"    95% CI: [{sig_result['ci_95'][0]:.4f}, {sig_result['ci_95'][1]:.4f}]")
    except Exception as e:
        sig_result = {"error": str(e)}
        logger.warning(f"    检验失败: {e}")

    logger.info(f"{'=' * 60}")

    return {
        "fold_details": fold_results,
        "mean_ndcg": round(mean_ndcg, 4),
        "std_ndcg": round(std_ndcg, 4),
        "mean_map12": round(mean_map, 4),
        "std_map12": round(std_map, 4),
        "feature_count": len(feature_names_) if feature_names_ else 0,
        "significance": sig_result,
    }


def generate_submission(articles: pl.DataFrame, customers: pl.DataFrame, transactions: pl.DataFrame,
                        eval_users: int | None = None, disabled_channels: list | None = None) -> pl.DataFrame | dict:
    """端到端生成 Kaggle Submission.csv 或 MAP 评估

    自动检测并复用 Feature Store / ItemCF 缓存，首次运行自动建立缓存。
    模型始终用最新时间切分训练，训练后导出 ONNX 加速推理。

    Parameters
    ----------
    eval_users : int | None — 评估模式: 只预测 N 个验证用户 + 计算 MAP + 保存 test.csv。
                None 时走全量 Submission 模式。
    disabled_channels : list | None — 禁用的召回通道名列表 (如 ["content", "svd"])
    """
    import pathlib

    mode = "评估" if eval_users else "Submission"
    logger.info(f"生成 {mode}.csv ...")
    t_total = time.time()

    history, valid, _ = split_train_valid(transactions)

    cc = CustomerCleaner().fit(customers)
    ac = ArticleCleaner().fit(articles)
    tc = TransactionCleaner().fit(history)
    c_clean = cc.transform(customers)
    a_clean = ac.transform(articles)
    h_clean = tc.transform(history, filter_price=False)
    v_clean = tc.transform(valid, filter_price=False)
    user_idx = UserIndex(h_clean)

    # ── FeatureBuilder — 自动缓存 ──
    feat_misc = pathlib.Path(FEAT_STORE_DIR) / "misc.json"
    if not feat_misc.exists():
        feat_misc = pathlib.Path(FEAT_STORE_DIR) / "misc.pkl"
    assert feat_misc.exists(), \
        f"Feature Store 不存在: {FEAT_STORE_DIR}\n请先运行: python scripts/prepare_features.py"
    logger.info("  Feature Store 缓存命中")
    feat_builder = FeatureBuilder.from_cache(
        FEAT_STORE_DIR, a_clean, c_clean, h_clean)

    # ── 召回通道 — 自动缓存 ──
    registry = ChannelRegistry()
    if disabled_channels:
        registry.disable(disabled_channels)

    channels = registry.build_all(a_clean, h_clean, user_idx, c_clean)
    fusion = registry.build_fusion(channels, history)

    del h_clean, a_clean, c_clean, user_idx
    gc.collect()

    # ── 召回缓存（必须预建）──
    import pathlib
    sub_cache_dir = str(pathlib.Path(RECALL_CACHE_DIR) / "submission")
    assert MultiRecallFusion.recall_cache_exists(sub_cache_dir), \
        f"召回缓存不存在: {sub_cache_dir}\n请先运行: python scripts/run_recall.py"
    logger.info("  召回缓存命中")
    # 使用 lazy scan 避免一次性加载全量 dict（节省 ~4.3GB 峰值）
    cands_lazy, meta_lazy = MultiRecallFusion.scan_recall_cache(sub_cache_dir)

    # ── 时序标签切分: 验证周前 75% 天数 → 训练，后 25% → 验证 ──
    valid_dates = sorted(valid["t_dat"].unique().to_list())
    n_val_dates = len(valid_dates)
    if n_val_dates >= 2:
        split_idx = max(1, int(n_val_dates * 0.75))
        split_date = valid_dates[split_idx - 1]
        v_train = v_clean.filter(pl.col("t_dat") <= split_date)
        v_val = v_clean.filter(pl.col("t_dat") > split_date)
        logger.info(f"  时序标签切分: train≤{split_date}, val>{split_date} "
                    f"(train_tx={len(v_train):,}, val_tx={len(v_val):,})")
    else:
        v_train = v_clean
        v_val = None

    logger.info("  构造训练样本 + 训练 LightGBM...")
    train_builder = TrainingSampleBuilder(fusion, feat_builder, v_train)
    train_df = train_builder.build(cands_lazy=cands_lazy, meta_lazy=meta_lazy,
                                   chunk_users=TRAIN_CHUNK_USERS)
    if v_val is not None:
        val_builder = TrainingSampleBuilder(fusion, feat_builder, v_val)
        valid_df = val_builder.build(cands_lazy=cands_lazy, meta_lazy=meta_lazy,
                                     chunk_users=TRAIN_CHUNK_USERS)
    else:
        valid_df = None

    ranker = LGBMRanker()
    eval_info = ranker.fit(train_df, valid_df)
    logger.info(f"  NDCG@12: {eval_info.get('valid_ndcg', 0):.4f}, "
          f"best_iter={eval_info.get('best_iteration', '?')}")
    del train_df, valid_df, v_train
    if v_val is not None:
        del v_val

    # ── 导出 ONNX + 加载加速推理 ──
    onnx_path = str(pathlib.Path(OUTPUT_DIR) / "lgb_model.onnx")
    try:
        ranker.export_onnx(onnx_path)
        ranker.load_onnx(onnx_path)
    except (ImportError, ModuleNotFoundError) as e:
        logger.warning(f"  ONNX 跳过 (模块缺失), 使用原生 LightGBM 推理: {e}")

    # ── 评估模式: 采样验证用户 → 预测 → MAP ──
    if eval_users is not None:
        gt = ground_truth_from_transactions(v_clean)
        all_gt_users = sorted(gt.keys())
        rng = np.random.RandomState(RANDOM_SEED)
        n_eval = min(eval_users, len(all_gt_users))
        eval_ids = sorted(rng.choice(all_gt_users, size=n_eval, replace=False).tolist())
        logger.info(f"  评估用户: {n_eval:,} / {len(all_gt_users):,}")

        popular_fallback = fusion._item_pop[:500] if fusion._item_pop else []
        submissions_list, total_pairs = _predict_loop(
            fusion, feat_builder, ranker, eval_ids, top_k=TOP_K)
        submissions_list = _cold_start_fill(
            submissions_list, customers, history, fusion, top_k=TOP_K,
            target_users=set(eval_ids))  # 只补评估用户，不扫全量 137 万

        # 构建 predictions dict → 计算 MAP
        preds = {}
        for s in submissions_list:
            preds[s["customer_id"]] = [int(a) for a in s["prediction"].split()]
        eval_gt = {u: gt[u] for u in eval_ids if u in gt}
        eval_preds = {u: p for u, p in preds.items() if u in eval_gt}
        map12 = round(mapk(eval_gt, eval_preds, k=12), 6)

        if popular_fallback:
            pop_preds = {u: popular_fallback[:12] for u in eval_gt}
            pop_map12 = round(mapk(eval_gt, pop_preds, k=12), 6)
            logger.info(f"  MAP@12: {map12:.6f} (热门 baseline: {pop_map12:.6f})")
        else:
            logger.info(f"  MAP@12: {map12:.6f}")

        pred_coverage = len(eval_preds) / max(1, len(eval_ids))
        logger.info(f"  预测覆盖率: {len(eval_preds)}/{len(eval_ids)} ({100*pred_coverage:.1f}%)")

        sub_df = pl.DataFrame(submissions_list)
        test_path = f"{OUTPUT_DIR}/test.csv"
        sub_df.write_csv(test_path)
        logger.info(f"  test.csv 已保存: {test_path}")

        del v_clean, valid
        gc.collect()

        ranker.save(MODEL_PATH)
        from .config import save_version_meta
        save_version_meta(extra={
            "ndcg": eval_info.get("valid_ndcg", 0),
            "best_iteration": eval_info.get("best_iteration", 0),
            "feature_count": len(ranker.feature_columns),
            "map_at_12": map12,
            "n_eval_users": n_eval,
        })

        logger.info(f"  总耗时 {time.time()-t_total:.0f}s")
        return {"map_at_12": map12, "n_eval_users": n_eval,
                "test_csv": test_path, "total_pairs": total_pairs}

    # ── 全量 Submission 模式 ──
    del v_clean, valid
    gc.collect()

    all_users = transactions["customer_id"].unique().to_list()
    submissions_list, total_pairs = _predict_loop(fusion, feat_builder, ranker, all_users, top_k=TOP_K)
    logger.info(f"  总 pairs: {total_pairs:,}, 预测用户: {len(submissions_list):,}")

    submissions_list = _cold_start_fill(submissions_list, customers, history, fusion, top_k=TOP_K)
    sub_df = pl.DataFrame(submissions_list)

    ensure_output_dir()
    path = f"{OUTPUT_DIR}/Submission.csv"
    sub_df.write_csv(path)

    ranker.save(MODEL_PATH)
    from .config import save_version_meta
    save_version_meta(extra={
        "ndcg": eval_info.get("valid_ndcg", 0),
        "best_iteration": eval_info.get("best_iteration", 0),
        "feature_count": len(ranker.feature_columns),
    })

    logger.info(f"Submission 已保存: {path} ({len(sub_df):,} 用户) "
          f"| 总耗时 {time.time()-t_total:.0f}s")
    return sub_df


if __name__ == "__main__":
    cv_result = run_cross_validation(sample_frac=0.1)
    logger.info(f"\n最终: NDCG = {cv_result['mean_ndcg']:.4f} ± {cv_result['std_ndcg']:.4f}")
    logger.info(f"      MAP@12 = {cv_result['mean_map12']:.4f} ± {cv_result['std_map12']:.4f}")
