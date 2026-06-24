"""
融合召回缓存构建（独立脚本）— 从通道 parquet 读取 → 融合 → 写入 recall_cands/recall_meta

用法:
    python scripts/fusion.py                  # eval 模式: 全量用户 + meta
    python scripts/fusion.py --full           # 生产模式: 分块融合 + 全量用户
    python scripts/fusion.py -n 5000          # 采样 5000 用户
    python scripts/fusion.py --full -n 50000  # 生产模式 50000 用户

前置条件: 通道 parquet 已使用 Int32 user_id (由 _base.py prepare_data 转换)
"""
import sys, os, time, argparse

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.config import get_cache_dirs, RECALL_CANDIDATE_LIMIT, ensure_output_dir
from hm_recommender.recall.fusion import MultiRecallFusion
from hm_recommender.experiment import ChannelRegistry

CHANNELS = ChannelRegistry().enabled_names()


def main():
    p = argparse.ArgumentParser(description="融合召回缓存构建")
    p.add_argument("--users", "-n", type=int, default=None, help="用户数 (default: 全量)")
    p.add_argument("--full", action="store_true", help="生产模式: 全量数据")
    p.add_argument("--seed", type=int, default=42, help="用户采样随机种子")
    args = p.parse_args()

    ensure_output_dir()
    cache_dirs = get_cache_dirs(full=args.full)
    ch_cache_dir = cache_dirs["channel_cache_dir"]
    rec_cache_dir = cache_dirs["recall_cache_dir"]
    t_total = time.time()

    # 检查通道 parquet 是否存在
    import polars as pl
    for ch in CHANNELS:
        ch_path = os.path.join(ch_cache_dir, f"{ch}.parquet")
        if not os.path.exists(ch_path):
            print(f"错误: 通道 parquet 不存在: {ch_path}")
            print(f"请先运行 run_recall.py 生成通道缓存")
            sys.exit(1)

    # 加载通道 → 融合器
    print("[1/3] 加载通道缓存 ...")
    t1 = time.time()
    budgets = ChannelRegistry().get_budgets()
    weights = ChannelRegistry().get_weights()
    track_meta = True  # 始终追踪 meta，保证 train/predict 特征一致
    fusion = MultiRecallFusion.from_channel_caches(
        ch_cache_dir, budgets=budgets, weights=weights, track_meta=track_meta)

    # 获取用户列表（从第一个通道 parquet 的 user_id 列）
    first_ch = CHANNELS[0]
    all_users_raw = (
        pl.scan_parquet(os.path.join(ch_cache_dir, f"{first_ch}.parquet"))
        .select("user_id")
        .unique()
        .collect()["user_id"]
        .to_list()
    )
    all_users = sorted(int(u) for u in all_users_raw)
    print(f"  用户数: {len(all_users):,} ({time.time()-t1:.1f}s)")

    # 采样
    if args.users and args.users < len(all_users):
        import numpy as np
        rng = np.random.RandomState(args.seed)
        all_users = rng.choice(all_users, size=args.users, replace=False).tolist()
        print(f"  用户采样: {args.users:,}")

    # ── 融合 + 缓存 ──
    print(f"[2/3] 融合 ({len(all_users):,} 用户) ...")
    t2 = time.time()
    import pathlib, tempfile, shutil, gc
    pathlib.Path(rec_cache_dir).mkdir(parents=True, exist_ok=True)

    if args.full:
        # ── 全量模式: 范围过滤 + Polars 分区 group_by RRF ──
        # recall_range_df 利用 parquet predicate pushdown（只读相关 row group）
        # 每 chunk 内 4 分区 group_by，避免单次 100M+ 行哈希爆炸
        CHUNK = 50000
        RRF_K = 60
        limit = RECALL_CANDIDATE_LIMIT
        tmpdir = tempfile.mkdtemp()
        part_paths = []
        meta_part_paths = []
        total_chunks = (len(all_users) + CHUNK - 1) // CHUNK

        # ── 冷启动兜底: 时间衰减 trending (half-life=7天) ──
        t_gp = time.time()
        from hm_recommender.data.loader import load_data
        _, _, full_tx = load_data()
        max_date = full_tx["t_dat"].max()
        lam = __import__("numpy").log(2) / 7
        global_pop = (
            full_tx
            .with_columns(
                ((max_date - pl.col("t_dat")).dt.total_days().cast(pl.Float32) * (-lam)).exp().alias("w"))
            .group_by("article_id").agg(pl.col("w").sum().alias("score"))
            .sort("score", descending=True).head(limit)["article_id"].to_list()
        )
        global_pop = [int(a) for a in global_pop]
        del full_tx
        print(f"  全局热门兜底: {len(global_pop)} items ({time.time()-t_gp:.1f}s)")

        for ci in range(0, len(all_users), CHUNK):
            chunk = all_users[ci:ci + CHUNK]
            chunk_min, chunk_max = chunk[0], chunk[-1]
            t_chunk = time.time()

            # 1. 各通道读 Polars DataFrame（范围过滤，零 group_by）
            dfs = []
            for ch_name in CHANNELS:
                ch = fusion.channels[ch_name]
                df_ch = ch.recall_range_df(chunk_min, chunk_max)
                if df_ch.height == 0:
                    continue
                w = weights.get(ch_name, 1)
                budget = budgets.get(ch_name, 100)
                df_ch = (df_ch
                    .filter(pl.col("rank") < budget)
                    .with_columns([
                        pl.lit(ch_name).alias("channel"),
                        pl.lit(w, dtype=pl.Float32).alias("weight"),
                        (pl.lit(w, dtype=pl.Float32) / (RRF_K + 1 + pl.col("rank").cast(pl.Float32)))
                        .alias("rrf_score"),
                    ]).select(["user_id", "article_id", "rrf_score", "rank", "channel"]))
                dfs.append(df_ch)

            # 2. RRF 融合（有通道数据时）
            cands_chunk = {}
            meta_rows = []
            n_total = 0

            if dfs:
                df = pl.concat(dfs)
                del dfs
                n_total = df.height

                # 按 user_id 分 4 区各自 group_by
                N_PARTS = 4
                part_size = max(1, (chunk_max - chunk_min + 1) // N_PARTS)
                agg_parts = []
                for p in range(N_PARTS):
                    p_min = chunk_min + p * part_size
                    p_max = p_min + part_size - 1 if p < N_PARTS - 1 else chunk_max
                    part = df.filter((pl.col("user_id") >= p_min) & (pl.col("user_id") <= p_max))
                    if part.height == 0:
                        continue
                    agg = part.group_by(["user_id", "article_id"]).agg([
                        pl.col("rrf_score").sum(),
                        pl.col("channel").gather(pl.col("rank").arg_min()).alias("best_ch"),
                        pl.col("rank").min().alias("best_ch_rank"),
                    ])
                    agg_parts.append(agg)
                del df

                if agg_parts:
                    agg_df = pl.concat(agg_parts).sort(["user_id", "rrf_score"], descending=[False, True])
                    del agg_parts
                    top_df = agg_df.group_by("user_id").head(limit)
                    del agg_df

                    # 收集融合结果
                    for row in top_df.iter_rows(named=True):
                        uid = int(row["user_id"])
                        aid = int(row["article_id"])
                        cands_chunk.setdefault(uid, []).append(aid)
                        meta_rows.append((uid, aid, str(row["best_ch"]), int(row["best_ch_rank"])))
                    del top_df

            # 3. 冷启动补全: 不满 300 的用户用全局热门填充
            backfill_users = 0
            backfill_items = 0
            for uid in chunk:
                existing = cands_chunk.get(uid, [])
                if len(existing) < limit:
                    existing_set = set(existing)
                    for aid in global_pop:
                        if aid not in existing_set:
                            existing.append(aid)
                            existing_set.add(aid)
                            meta_rows.append((uid, aid, "backfill", RECALL_CANDIDATE_LIMIT))
                            backfill_items += 1
                            if len(existing) >= limit:
                                break
                    backfill_users += 1

            # 4. 写入 cands + meta
            if cands_chunk:
                part_df = pl.DataFrame({
                    "customer_id": pl.Series(list(cands_chunk.keys()), dtype=pl.Int32),
                    "article_ids": list(cands_chunk.values()),
                }).sort("customer_id")
                part_path = os.path.join(tmpdir, f"part_{ci//CHUNK:05d}.parquet")
                part_df.write_parquet(part_path)
                part_paths.append(part_path)

            if meta_rows:
                meta_df = pl.DataFrame(meta_rows, schema={
                    "customer_id": pl.Int32, "article_id": pl.Int32,
                    "channel": pl.Utf8, "rank": pl.Int32,
                }, orient="row").sort(["customer_id", "article_id"])
                meta_part_path = os.path.join(tmpdir, f"meta_{ci//CHUNK:05d}.parquet")
                meta_df.write_parquet(meta_part_path)
                meta_part_paths.append(meta_part_path)

            backfill_info = f", backfill {backfill_users} users +{backfill_items}" if backfill_users else ""
            print(f"  chunk {ci//CHUNK + 1}/{total_chunks}: {n_total:,} 行 → "
                  f"{len(cands_chunk):,} users, {len(meta_rows):,} meta"
                  f"{backfill_info} "
                  f"({time.time()-t_chunk:.0f}s)")
            del cands_chunk, meta_rows, chunk; gc.collect()

        if part_paths:
            pl.scan_parquet(part_paths).sink_parquet(
                os.path.join(rec_cache_dir, "recall_cands.parquet"), compression="zstd")
        else:
            pl.DataFrame(schema={"customer_id": pl.Int32, "article_ids": pl.List(pl.Int32)}
                         ).write_parquet(os.path.join(rec_cache_dir, "recall_cands.parquet"))
        if meta_part_paths:
            pl.scan_parquet(meta_part_paths).sink_parquet(
                os.path.join(rec_cache_dir, "recall_meta.parquet"), compression="zstd")
        else:
            pl.DataFrame(schema={"customer_id": pl.Int32, "article_id": pl.Int32,
                                 "channel": pl.Utf8, "rank": pl.Int32}
                         ).write_parquet(os.path.join(rec_cache_dir, "recall_meta.parquet"))
        shutil.rmtree(tmpdir, ignore_errors=True)
    else:
        # ── eval 模式: 加载训练数据，计算 trending 兜底 ──
        from hm_recommender.data.loader import load_data, convert_customer_ids
        import json
        map_path = os.path.join(ch_cache_dir, "user_id_map.json")
        with open(map_path) as f:
            int_to_str = json.load(f)
        str_to_int = {v: int(k) for k, v in int_to_str.items()}

        _, _, transactions = load_data()
        transactions = convert_customer_ids(transactions, str_to_int)
        max_date = transactions["t_dat"].max()
        from datetime import timedelta
        _cv_cutoff = os.environ.get("HM_CV_CUTOFF_DAYS")
        if _cv_cutoff is not None:
            max_date = max_date - timedelta(days=int(_cv_cutoff))
        valid_start = max_date - timedelta(days=7)
        train_tx = transactions.filter(pl.col("t_dat") < valid_start)

        # 时间衰减 trending (half-life=7)
        import numpy as np
        lam = np.log(2) / 7
        global_pop_df = (
            train_tx
            .with_columns(
                ((max_date - pl.col("t_dat")).dt.total_days().cast(pl.Float32) * (-lam)).exp().alias("w"))
            .group_by("article_id").agg(pl.col("w").sum().alias("score"))
            .sort("score", descending=True).head(RECALL_CANDIDATE_LIMIT)
        )
        global_pop = [int(a) for a in global_pop_df["article_id"].to_list()]
        del train_tx

        cands = fusion.recall_many(all_users, limit=RECALL_CANDIDATE_LIMIT)
        rec_meta = fusion.get_all_recall_meta(all_users)

        # 冷启动补全
        backfill_n = 0
        for uid in all_users:
            uid_int = int(uid)
            existing = cands.get(uid_int, [])
            if len(existing) < RECALL_CANDIDATE_LIMIT:
                existing_set = set(existing)
                for aid in global_pop:
                    if aid not in existing_set:
                        existing.append(aid)
                        existing_set.add(aid)
                        # meta: channel="backfill", rank=999
                        rec_meta.setdefault(uid_int, {})[aid] = {"channel": "backfill", "rank": RECALL_CANDIDATE_LIMIT, "channel_rank": RECALL_CANDIDATE_LIMIT}
                        if len(existing) >= RECALL_CANDIDATE_LIMIT:
                            break
                backfill_n += 1
        print(f"  冷启动兜底: {backfill_n} users")

        fusion.save_recall_cache(all_users, rec_cache_dir, cands_dict=cands, recall_meta=rec_meta)

    print(f"  融合完成 ({time.time()-t2:.1f}s)")

    # ── Recall 评估 ──
    if not args.full:
        print("[3/3] Recall@k 评估 ...")
        from hm_recommender.data import TransactionCleaner
        from hm_recommender.evaluation import ground_truth_from_transactions, recall_at_k

        valid = transactions.filter(
            (pl.col("t_dat") >= valid_start) & (pl.col("t_dat") <= max_date))
        tc = TransactionCleaner()
        tc.fit(transactions.filter(pl.col("t_dat") < valid_start))
        valid_clean = tc.transform(valid, filter_price=False)
        gt = ground_truth_from_transactions(valid_clean)

        cands = MultiRecallFusion.load_recall_cache(rec_cache_dir)[0]
        for k in [100, 300, 500]:
            r = recall_at_k(gt, cands, k=k)
            print(f"  Recall@{k:>3} = {r:.4f}")
    else:
        print("[3/3] 跳过 (生产模式无 GT)")

    print(f"\n总耗时: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    main()
