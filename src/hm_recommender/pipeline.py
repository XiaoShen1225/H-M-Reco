"""
期末交付核心：Pipeline 集成 + TimeSeriesSplit 五折交叉验证 + Submission 生成（Polars 后端）
"""
import time
import gc
import pathlib
import numpy as np
import polars as pl

from .config import (
    RANDOM_SEED, TOP_K, OUTPUT_DIR,
    MODEL_PATH, ensure_output_dir, RECALL_CANDIDATE_LIMIT,
    TRAIN_CHUNK_USERS,
)
from .recall.fusion import MultiRecallFusion
from .features import FeatureBuilder
from .bpr_feature import add_bpr_score
from .models import TrainingSampleBuilder, LGBMRanker
from .evaluation import ground_truth_from_transactions, mapk, recall_at_k, cv_significance_test
from .experiment import ChannelRegistry
from .utils import get_logger, memory_tracker

logger = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════
# 公共辅助函数
# ═══════════════════════════════════════════════════════════════

def _add_bpr_score(df, layout):
    """BPR 特征包装: 缓存不可用时静默跳过"""
    import pathlib
    cache_dir = pathlib.Path(layout.feat_store_dir, "bpr")
    if (cache_dir / "bpr_factors.npz").exists():
        return add_bpr_score(df, layout)
    return df


def _add_freq_interactions(df):
    """用户频次 × BPR 交互: freq_tier × bpr_score"""
    cols = df.columns
    has_freq = "freq_tier" in cols
    exprs = []

    if has_freq and "bpr_score" in cols:
        exprs.append(
            (pl.col("freq_tier").cast(pl.Float32) * pl.col("bpr_score"))
            .alias("freq_tier_x_bpr"))

    if exprs:
        return df.with_columns(exprs)
    return df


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
    early_users = set(int(u) for u in valid_early["customer_id"].unique().to_list())
    late_users = set(int(u) for u in valid_late["customer_id"].unique().to_list())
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

    时序 80/20 切分用于模型训练 early stopping（tune_lgb.py 等调优脚本使用）。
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
                  save_reranked_dir: str | None = None,
                  bpr_cache_dir = None,
                  ) -> tuple[list[dict], int]:
    """分块召回+预测：逐通道召回 → 批量重排 → 融合 → 精排 → top-12

    目标: 每块 ~2M pairs（控制特征矩阵在 ~1.2 GB 以内）。
    channel_rerankers: {channel_name: sklearn_model}，有模型的通道先重排再融合。
    save_reranked_dir: 若提供，将每通道重排结果写入 {channel}_reranked.parquet。
    """
    import os, tempfile, shutil

    MAX_PAIRS_PER_CHUNK = 3_000_000  # 6K users × 500 candidates (~1.2 GB 特征矩阵)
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
        if bpr_cache_dir is not None:
            from .bpr_feature import compute_bpr_column
            feats = feats.with_columns(compute_bpr_column(pairs, bpr_cache_dir))
        feats = _add_freq_interactions(feats)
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


def run_cross_validation(sample_frac=None, n_splits=5, resume=True, ctx=None):
    """时间维度 K 折交叉验证（防数据泄露，支持端点续跑）。

    ctx: 可选 DataContext，复用已加载的静态数据。未提供时自动加载。
    """
    from datetime import timedelta
    import json
    from .config import VISUAL_BACKBONE, get_cache_dirs
    from .data import load_data, TransactionCleaner
    from .data.loader import convert_customer_ids
    from .recall.user_index import UserIndex
    from .recall.visual_sim import get_visual_service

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

    # ── 静态数据：优先复用 DataContext，否则手动加载 ──
    if ctx is not None:
        articles_clean = ctx.articles_clean
        customers_clean = ctx.customers_clean
        str_to_int = ctx.str_to_int
        transactions = ctx.transactions_raw.sort("t_dat")
        logger.info("  [DataContext] 复用已加载的静态数据")
    else:
        articles, customers, transactions = load_data(sample_frac=sample_frac)
        transactions = transactions.sort("t_dat")
        from .data.loader import build_user_id_mapping
        from .data import CustomerCleaner, ArticleCleaner
        cv_base = pathlib.Path(OUTPUT_DIR) / "cache"
        cv_base.mkdir(parents=True, exist_ok=True)
        _, str_to_int = build_user_id_mapping(customers, save_dir=str(cv_base))
        customers = convert_customer_ids(customers, str_to_int)
        transactions = convert_customer_ids(transactions, str_to_int)
        cust_cleaner = CustomerCleaner()
        art_cleaner = ArticleCleaner()
        customers_clean = cust_cleaner.fit_transform(customers)
        articles_clean = art_cleaner.fit_transform(articles)
        del customers, articles
        gc.collect(2)
        gc.freeze()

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
        eval_info = ranker.fit(train_df, valid_df)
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


# ═══════════════════════════════════════════════════════════════
# Pipeline 编排器
# ═══════════════════════════════════════════════════════════════

class Pipeline:
    """端到端推荐流水线编排器。

    编排 4 阶段: 召回 → 特征 → 训练 → 预测。
    消除各脚本中重复的 data loading / cleaning / ID mapping setup。

    Usage:
        ctx = DataContext()
        pl = Pipeline(ctx)
        pl.build_recall()          # Phase 1
        pl.build_features()        # Phase 2
        result = pl.train()        # Phase 3
        pl.predict()               # Phase 4: eval (MAP@12) / submit (Kaggle)
    """

    def __init__(self, ctx, disabled_channels=None):
        self.ctx = ctx
        self.cache = ctx.cache_layout
        self._disabled = disabled_channels or []
        self._ranker = None
        self._feat_builder = None

    # ── Phase 1: 召回 ──────────────────────────────────────

    def _recall_setup(self):
        """召回公共准备：通道注册、预算、权重、目标用户、通道实例。"""
        import os as _os
        ch_cache_dir = self.cache.channel_cache_dir
        rec_cache_dir = self.cache.recall_cache_dir
        pathlib.Path(ch_cache_dir).mkdir(parents=True, exist_ok=True)
        pathlib.Path(rec_cache_dir).mkdir(parents=True, exist_ok=True)

        registry = ChannelRegistry()
        if self._disabled:
            registry.disable(self._disabled)
        channels_enabled = registry.enabled_names()
        budgets = registry.get_budgets()
        weights = registry.get_weights()

        if self.cache.is_submission:
            target_users = self.ctx.all_customer_ids
        else:
            target_users = self.ctx.gt_users

        channels = registry.build_all(
            articles=self.ctx.articles_clean,
            history=self.ctx.history_clean,
            user_index=self.ctx.user_index,
            customers=self.ctx.customers_clean,
        )
        return ch_cache_dir, rec_cache_dir, channels_enabled, budgets, weights, target_users, channels

    def build_recall_channels(self, force=False):
        """Phase 1a: 逐通道召回 → per-channel parquet。"""
        import os as _os
        ch_cache_dir, _, channels_enabled, budgets, weights, target_users, channels = self._recall_setup()
        print(f"  目标用户: {len(target_users):,}")

        all_cached = all(
            _os.path.exists(_os.path.join(ch_cache_dir, f"{ch}.parquet"))
            for ch in channels_enabled)
        if all_cached and not force:
            print("  所有通道缓存已存在，跳过 (force=True 强制重建)")
            return self

        WRITE_CHUNK = 20000 if self.cache.is_submission else len(target_users)
        for ch_name in channels_enabled:
            ch_path = _os.path.join(ch_cache_dir, f"{ch_name}.parquet")
            if not force and _os.path.exists(ch_path):
                continue
            channel = channels[ch_name]
            budget = budgets.get(ch_name, 300)
            t0 = time.time()
            n_with = 0
            part_paths = []
            for ci in range(0, len(target_users), WRITE_CHUNK):
                chunk = target_users[ci:ci + WRITE_CHUNK]
                result = channel.recall_many(chunk, k=budget)
                n_with += sum(1 for v in result.values() if v)
                rows = []
                for uid in chunk:
                    aids = result.get(uid, [])
                    for rank, aid in enumerate(aids):
                        rows.append({"user_id": int(uid), "article_id": int(aid), "rank": rank})
                if rows:
                    part_path = _os.path.join(ch_cache_dir,
                        f"{ch_name}_{ci//WRITE_CHUNK:05d}.tmp.parquet")
                    pl.DataFrame(rows).write_parquet(part_path)
                    part_paths.append(part_path)
                del result, rows
            elapsed = time.time() - t0
            print(f"  {ch_name:20s}: {n_with:,}/{len(target_users):,} ({elapsed:.1f}s)")
            if part_paths:
                pl.scan_parquet(part_paths).sink_parquet(
                    ch_path, compression="zstd")
                for pp in part_paths:
                    _os.remove(pp)
            else:
                pl.DataFrame(
                    {"user_id": [], "article_id": [], "rank": []},
                    schema={"user_id": pl.Int32, "article_id": pl.Int32, "rank": pl.Int32}
                ).write_parquet(ch_path)

        print("  通道召回完成")
        return self

    def build_recall_fusion(self, force=False):
        """Phase 1b: RRF 融合 → recall_cands.parquet + recall_meta.parquet。

        前置: build_recall_channels() 已写入各通道 parquet。
        """
        import os as _os, shutil as _shutil
        ch_cache_dir, rec_cache_dir, channels_enabled, budgets, weights, _, _ = self._recall_setup()

        cands_path = _os.path.join(rec_cache_dir, "recall_cands.parquet")
        meta_path = _os.path.join(rec_cache_dir, "recall_meta.parquet")
        if _os.path.exists(cands_path) and _os.path.exists(meta_path) and not force:
            print("  融合缓存已存在，跳过 (force=True 强制重建)")
            return self

        all_users = sorted(
            pl.scan_parquet(_os.path.join(ch_cache_dir, f"{channels_enabled[0]}.parquet"))
            .select("user_id").unique().collect()["user_id"].to_list())
        print(f"  融合用户: {len(all_users):,}")

        if self.cache.is_submission:
            CHUNK = 10000
            from .recall.fusion import MultiRecallFusion as _MRF
            tmpdir = pathlib.Path(rec_cache_dir) / "_tmp_parts"
            tmpdir.mkdir(exist_ok=True)
            cand_parts, meta_parts = [], []

            channel_lazy = {}
            for ch_name in channels_enabled:
                ch_path = _os.path.join(ch_cache_dir, f"{ch_name}.parquet")
                channel_lazy[ch_name] = pl.scan_parquet(ch_path)

            for ci in range(0, len(all_users), CHUNK):
                chunk = all_users[ci:ci + CHUNK]
                chunk_min, chunk_max = chunk[0], chunk[-1]
                channel_dfs = {}
                for ch_name, lazy_df in channel_lazy.items():
                    df = (lazy_df
                          .filter((pl.col("user_id") >= chunk_min) & (pl.col("user_id") <= chunk_max))
                          .sort(["user_id", "rank"]).collect())
                    if df.height > 0:
                        channel_dfs[ch_name] = df
                if not channel_dfs:
                    continue
                cands_chunk, meta_chunk = _MRF.fuse_dataframes_weighted_rrf(
                    channel_dfs, weights, limit=RECALL_CANDIDATE_LIMIT)
                if cands_chunk:
                    cand_rows = [{"customer_id": uid, "article_ids": aids}
                                for uid, aids in cands_chunk.items()]
                    (tmpdir / f"cand_{ci//CHUNK:05d}.parquet").write_parquet(pl.DataFrame(cand_rows))
                    cand_parts.append(str(tmpdir / f"cand_{ci//CHUNK:05d}.parquet"))
                if meta_chunk:
                    meta_rows = []
                    for uid, meta in meta_chunk.items():
                        for aid, info in meta.items():
                            meta_rows.append({
                                "customer_id": uid, "article_id": int(aid),
                                "channel": info.get("channel", ""),
                                "rank": info.get("rank", 0),
                                "channel_rank": info.get("channel_rank", info.get("rank", 0)),
                            })
                    (tmpdir / f"meta_{ci//CHUNK:05d}.parquet").write_parquet(pl.DataFrame(meta_rows))
                    meta_parts.append(str(tmpdir / f"meta_{ci//CHUNK:05d}.parquet"))

            if cand_parts:
                pl.scan_parquet(cand_parts).sink_parquet(cands_path, compression="zstd")
            if meta_parts:
                pl.scan_parquet(meta_parts).sink_parquet(meta_path, compression="zstd")
            _shutil.rmtree(str(tmpdir), ignore_errors=True)
        else:
            fusion = MultiRecallFusion.from_channel_caches(
                ch_cache_dir, budgets=budgets, weights=weights, track_meta=True)
            cands = fusion.recall_many(all_users, limit=RECALL_CANDIDATE_LIMIT)
            rec_meta = fusion.get_all_recall_meta()
            fusion.save_recall_cache(all_users, rec_cache_dir, cands_dict=cands, recall_meta=rec_meta)
            del fusion, cands, rec_meta

        print("  融合缓存完成")
        return self

    def build_recall(self, force=False, n_users=None):
        """构建通道召回 + RRF 融合缓存（= channels + fusion 两步合一）。"""
        return self.build_recall_channels(force=force).build_recall_fusion(force=force)

    # ── Phase 2: 特征 ──────────────────────────────────────

    def build_features(self, force=False):
        """构建 FeatureBuilder + 写入 Feature Store。替代 scripts/prepare_features.py。"""
        feat_store_dir = self.cache.feat_store_dir
        feat_misc = pathlib.Path(feat_store_dir) / "misc.json"

        if feat_misc.exists() and not force:
            print(f"Feature Store 已存在: {feat_store_dir}")
            return self

        pathlib.Path(feat_store_dir).mkdir(parents=True, exist_ok=True)
        if not pathlib.Path(feat_store_dir, "user_id_map.json").exists():
            import json
            with open(pathlib.Path(feat_store_dir, "user_id_map.json"), "w") as f:
                json.dump(self.ctx.int_to_str, f)

        feat_builder = FeatureBuilder(
            self.ctx.articles_clean, self.ctx.customers_clean,
            self.ctx.history_clean, store_dir=feat_store_dir)
        feat_builder.save_precomputed(feat_store_dir)
        self._feat_builder = feat_builder
        print(f"Feature Store 已保存: {feat_store_dir}")
        return self

    # ── Phase 3: 训练 ──────────────────────────────────────

    def train(self, sample_frac=None):
        """训练 LightGBM ranker。返回 eval_info dict。"""
        from .evaluation.cv_utils import load_feature_builder as _lfb

        feat_builder = _lfb(
            self.cache.feat_store_dir,
            self.ctx.articles_clean,
            self.ctx.customers_clean,
            self.ctx.history_clean)
        self._feat_builder = feat_builder

        # 时序标签切分
        valid_train, valid_val = self._temporal_label_split(
            self.ctx.valid_clean, train_frac=0.75)

        # 加载召回缓存
        cands_path = pathlib.Path(self.cache.recall_cache_dir, "recall_cands.parquet")
        meta_path = pathlib.Path(self.cache.recall_cache_dir, "recall_meta.parquet")
        cands_lazy = pl.scan_parquet(str(cands_path))
        meta_lazy = pl.scan_parquet(str(meta_path)) if meta_path.exists() else None

        # 构建训练样本
        print("构造训练样本 ...")
        train_builder = TrainingSampleBuilder(None, feat_builder, valid_train)
        train_samples = train_builder.build(
            chunk_users=TRAIN_CHUNK_USERS, cands_lazy=cands_lazy, meta_lazy=meta_lazy)
        train_samples = _add_bpr_score(train_samples, self.cache)
        train_samples = _add_freq_interactions(train_samples)
        print(f"  训练样本: {train_samples.height:,} 行, "
              f"正={train_samples['label'].sum()}, "
              f"用户={train_samples['customer_id'].n_unique():,}")

        if valid_val is not None:
            val_builder = TrainingSampleBuilder(None, feat_builder, valid_val)
            val_samples = val_builder.build(
                chunk_users=TRAIN_CHUNK_USERS, cands_lazy=cands_lazy, meta_lazy=meta_lazy)
            val_samples = _add_bpr_score(val_samples, self.cache)
            val_samples = _add_freq_interactions(val_samples)
        else:
            val_samples = None

        ranker = LGBMRanker()
        eval_info = ranker.fit(train_samples, val_samples)
        self._ranker = ranker
        ranker.save(MODEL_PATH)
        print(f"模型已保存: {MODEL_PATH}")

        for k in sorted(eval_info.keys()):
            v = eval_info[k]
            print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")
        return eval_info

    def train_joint(self, train_cutoffs=None, sample_frac=None):
        """多窗口联合训练。

        训练窗口的 valid 周 100% 作为训练 label，
        最小 cutoff 窗口的 valid 周 100% 作为验证集（自动早停）。
        """
        from .data import DataContext
        from .cache import CacheLayout
        from .evaluation.cv_utils import load_feature_builder as _lfb

        if train_cutoffs is None:
            train_cutoffs = [70, 63, 56, 49, 42, 35, 28, 21, 14, 7]

        val_cutoff = min(train_cutoffs)  # 最小窗口自动做验证

        all_train_parts = []
        all_val_parts = []
        t_total = time.time()

        for cutoff in train_cutoffs:
            t0 = time.time()
            layout = CacheLayout.from_window(cutoff)
            ctx = DataContext(sample_frac=sample_frac, cache_layout=layout)

            feat_builder = _lfb(
                layout.feat_store_dir,
                ctx.articles_clean,
                ctx.customers_clean,
                ctx.history_clean)

            is_val = (cutoff == val_cutoff)
            valid_train = None if is_val else ctx.valid_clean
            valid_val = ctx.valid_clean if is_val else None

            cands_path = pathlib.Path(layout.recall_cache_dir, "recall_cands.parquet")
            meta_path = pathlib.Path(layout.recall_cache_dir, "recall_meta.parquet")
            cands_lazy = pl.scan_parquet(str(cands_path))
            meta_lazy = pl.scan_parquet(str(meta_path)) if meta_path.exists() else None

            # 训练样本 (含该窗口完整 valid 周)
            if valid_train is not None:
                tb = TrainingSampleBuilder(None, feat_builder, valid_train)
                samples = tb.build(
                    chunk_users=TRAIN_CHUNK_USERS, cands_lazy=cands_lazy, meta_lazy=meta_lazy)
                samples = _add_bpr_score(samples, layout)
                samples = _add_freq_interactions(samples)
                samples = samples.with_columns(
                    pl.concat_str([
                        pl.col("customer_id").cast(pl.Utf8),
                        pl.lit(f"_{cutoff}")
                    ]).alias("query_key")
                )
                all_train_parts.append(samples)
                print(f"  [{cutoff}d] train={samples.height:,}, pos={samples['label'].sum()}, "
                      f"users={samples['customer_id'].n_unique():,}, {time.time()-t0:.0f}s")
            else:
                print(f"  [{cutoff}d] 跳过训练, 用作验证", flush=True)

            # 验证样本 (仅 val_cutoff 窗口, 完整 week)
            if valid_val is not None:
                vb = TrainingSampleBuilder(None, feat_builder, valid_val)
                val_samples = vb.build(
                    chunk_users=TRAIN_CHUNK_USERS, cands_lazy=cands_lazy, meta_lazy=meta_lazy)
                val_samples = _add_bpr_score(val_samples, layout)
                val_samples = _add_freq_interactions(val_samples)
                val_samples = val_samples.with_columns(
                    pl.concat_str([
                        pl.col("customer_id").cast(pl.Utf8),
                        pl.lit(f"_{cutoff}")
                    ]).alias("query_key")
                )
                all_val_parts.append(val_samples)
                print(f"  [{cutoff}d] val={val_samples.height:,}, pos={val_samples['label'].sum()}")

            del ctx, feat_builder, valid_train, valid_val
            gc.collect()

        train_df = pl.concat(all_train_parts)
        del all_train_parts
        gc.collect()

        valid_df = pl.concat(all_val_parts) if all_val_parts else None
        del all_val_parts
        gc.collect()

        print(f"\n联合训练集: {train_df.height:,} 行, "
              f"用户-窗口={train_df['query_key'].n_unique():,}, "
              f"正样本={train_df['label'].sum():,} ({time.time()-t_total:.0f}s)")

        ranker = LGBMRanker()
        eval_info = ranker.fit(train_df, valid_df, group_col="query_key")
        self._ranker = ranker
        ranker.save(MODEL_PATH)
        print(f"模型已保存: {MODEL_PATH}")

        for k in sorted(eval_info.keys()):
            v = eval_info[k]
            print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")
        return eval_info

    def _temporal_label_split(self, valid, train_frac=0.75):
        """按时序切分验证标签。"""
        if valid is None:
            return None, None
        valid_dates = sorted(valid["t_dat"].unique().to_list())
        n_dates = len(valid_dates)
        if n_dates < 2:
            return valid, None
        split_idx = max(1, int(n_dates * train_frac))
        split_date = valid_dates[split_idx - 1]
        valid_train = valid.filter(pl.col("t_dat") <= split_date)
        valid_val = valid.filter(pl.col("t_dat") > split_date)
        print(f"  时序标签切分: train≤{split_date}, "
              f"train_tx={len(valid_train):,}, val_tx={len(valid_val):,}")
        return valid_train, valid_val

    # ── Phase 4: 预测 (eval / submit 统一入口) ──────────

    def _predict_common(self, model_path=None):
        """预测公共准备：加载特征构建器、模型、热门兜底、PerWindowFusion。"""
        if self._feat_builder is None:
            from .evaluation.cv_utils import load_feature_builder as _lfb
            self._feat_builder = _lfb(
                self.cache.feat_store_dir,
                self.ctx.articles_clean,
                self.ctx.customers_clean,
                self.ctx.history_clean)

        if self._ranker is None:
            self._ranker = LGBMRanker().load(model_path or MODEL_PATH)

        trending = (
            self.ctx.history_clean["article_id"].value_counts()
            .head(12)["article_id"].to_list())

        # ── 释放 predict 阶段不需要的大对象（~750 MB 回收）──
        # UserIndex 已将购买历史提取为 numpy，history_clean 不再需要
        self.ctx.history_clean = None
        # customers_clean: eval 模式不需要（_cold_start_fill 有 target_users），
        # 但 submit 模式 _predict_submit_impl 需要 all_customer_ids
        if not self.cache.is_submission:
            self.ctx.customers_clean = None
        # str_to_int dict (~110 MB): 仅 submission 输出时需 int_to_str，eval 完全不需要
        if not self.cache.is_submission and self.ctx.str_to_int is not None:
            self.ctx.str_to_int = None
        import gc; gc.collect()

        from .evaluation.cv_utils import PerWindowFusion
        fusion = PerWindowFusion(self.cache.recall_cache_dir, item_pop=trending)
        return trending, fusion

    def predict(self, n_users=None, n_rounds=1, resume_from=None, model_path=None):
        """统一预测入口。

        模式由 DataContext / CacheLayout 的 is_submission 自动决定：
        - submission: 全量 1.37M 用户 → Submission.csv
        - eval/CV:    验证期买家 → MAP@12 + test.csv

        Parameters
        ----------
        n_users : int | None — eval 用户数 (None=全体验证买家)
        n_rounds : int — 多轮采样评估 (不同 seed，报告 mean±std)
        resume_from : str | None — submission 断点续跑路径
        model_path : str | None — 模型路径 (默认 MODEL_PATH)
        """
        trending, fusion = self._predict_common(model_path)

        if self.cache.is_submission:
            return self._predict_submit_impl(fusion, trending, resume_from)
        else:
            return self._predict_eval_impl(fusion, trending, n_users, n_rounds)

    def _predict_eval_impl(self, fusion, trending, n_users, n_rounds):
        gt = self.ctx.gt
        all_gt_users = sorted(gt.keys())
        n_eval = min(n_users, len(all_gt_users)) if n_users else len(all_gt_users)

        map_scores = []
        submissions_list = None
        for rd in range(n_rounds):
            seed = RANDOM_SEED + rd
            rng = np.random.RandomState(seed)
            eval_ids = sorted(rng.choice(all_gt_users, size=n_eval, replace=False).tolist())
            if n_rounds > 1:
                print(f"\n--- Round {rd+1}/{n_rounds} (seed={seed}, {len(eval_ids):,} 用户) ---")

            submissions_list, _ = _predict_loop(
                fusion, self._feat_builder, self._ranker, eval_ids, top_k=TOP_K,
                bpr_cache_dir=self.cache)
            submissions_list = _cold_start_fill(
                submissions_list, self.ctx.customers_clean, trending, fusion,
                top_k=TOP_K, target_users=set(eval_ids))

            preds = {}
            for s in submissions_list:
                preds[s["customer_id"]] = [int(a) for a in s["prediction"].split()]
            eval_gt = {u: gt[u] for u in eval_ids if u in gt}
            eval_preds = {u: p for u, p in preds.items() if u in eval_gt}
            map12 = round(mapk(eval_gt, eval_preds, k=12), 6)
            map_scores.append(map12)

            if n_rounds == 1:
                pop_fb = fusion._item_pop[:12] if fusion._item_pop else []
                if pop_fb:
                    pop_map12 = round(mapk(eval_gt, {u: pop_fb for u in eval_gt}, k=12), 6)
                    print(f"MAP@12: {map12:.6f} (热门 baseline: {pop_map12:.6f})")
                else:
                    print(f"MAP@12: {map12:.6f}")

        if n_rounds > 1:
            print(f"\nMAP@12: {np.mean(map_scores):.6f} ± {np.std(map_scores):.6f} ({n_rounds} rounds)")

        test_path = f"{OUTPUT_DIR}/test.csv"
        test_sub = [
            {**s, "customer_id": self.ctx.int_to_str.get(str(s["customer_id"]), str(s["customer_id"]))}
            for s in submissions_list]
        pl.DataFrame(test_sub).write_csv(test_path)
        print(f"test.csv: {test_path}")

        return {"map_scores": map_scores, "submissions": submissions_list}

    def _predict_submit_impl(self, fusion, trending, resume_from):
        all_users = self.ctx.all_customer_ids
        print(f"全量用户: {len(all_users):,}", flush=True)

        prev_submissions = []
        if resume_from:
            if not pathlib.Path(resume_from).exists():
                raise FileNotFoundError(f"恢复文件不存在: {resume_from}")
            prev_df = pl.read_parquet(resume_from)
            prev_df = prev_df.with_columns(
                pl.col("customer_id").replace_strict(self.ctx.str_to_int).cast(pl.Int32))
            completed = set(prev_df["customer_id"].to_list())
            all_users = [u for u in all_users if u not in completed]
            prev_submissions = prev_df.to_dicts()
            print(f"恢复模式: 跳过 {len(completed):,} 用户, 剩余 {len(all_users):,}")

        import ctypes as _ct
        gc.collect()
        try:
            _ct.windll.psapi.EmptyWorkingSet(_ct.windll.kernel32.GetCurrentProcess())
        except Exception:
            pass

        print("  进入 predict loop...", flush=True)
        submissions_list, _ = _predict_loop(
            fusion, self._feat_builder, self._ranker, all_users, top_k=TOP_K,
            bpr_cache_dir=self.cache)
        print(f"  predict loop 完成, {len(submissions_list):,} 用户", flush=True)

        submissions_list = _cold_start_fill(
            submissions_list, self.ctx.customers_clean, trending, fusion,
            top_k=TOP_K, target_users=set(all_users))
        submissions_list = prev_submissions + submissions_list

        sub_list_str = [
            {**s, "customer_id": self.ctx.int_to_str.get(str(s["customer_id"]), str(s["customer_id"]))}
            for s in submissions_list]
        sub_df = pl.DataFrame(sub_list_str)

        ckpt_path = f"{OUTPUT_DIR}/Submission.parquet"
        sub_df.write_parquet(ckpt_path)
        csv_path = f"{OUTPUT_DIR}/Submission.csv"
        sub_df.write_csv(csv_path)
        print(f"Submission: {csv_path} ({len(sub_df):,} 用户)")
        return sub_df

    # ── 通道评估 ──────────────────────────────────────────

    def eval_channels(self, ablate=False, k_values=(100, 300)):
        """通道评估 + 可选消融。"""
        from .evaluation.harness import EvalHarness
        h = EvalHarness(cache_layout=self.cache, ctx=self.ctx)
        if ablate:
            results = {}
            all_channels = h.registry.enabled_names()
            # full fusion baseline
            results["full"] = h.evaluate_fusion(k_values=k_values)
            for ch in all_channels:
                ablated = [c for c in all_channels if c != ch]
                if not ablated:
                    continue
                tmp_registry = ChannelRegistry()
                tmp_registry.set_active(ablated)
                budgets = tmp_registry.get_budgets()
                weights = tmp_registry.get_weights()
                results[f"ablate_{ch}"] = h.evaluate_fusion(
                    budgets=budgets, weights=weights, k_values=k_values)
            return results
        return {
            "channels": h.evaluate_channels(k_values=k_values),
            "fusion": h.evaluate_fusion(k_values=k_values),
        }


if __name__ == "__main__":
    cv_result = run_cross_validation(sample_frac=0.1)
    logger.info(f"\n最终: NDCG = {cv_result['mean_ndcg']:.4f} ± {cv_result['std_ndcg']:.4f}")
    logger.info(f"      MAP@12 = {cv_result['mean_map12']:.4f} ± {cv_result['std_map12']:.4f}")
