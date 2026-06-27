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
    # 过滤异常用户 (user_id=0 在 cache_full 旧缓存中有 ~3.5 亿候选行)
    if 0 in all_users:
        all_users.remove(0)
        print(f"  已过滤异常用户 user_id=0")
    print(f"  用户数: {len(all_users):,} ({time.time()-t1:.1f}s)")

    # 采样
    sampled = False
    if args.users and args.users < len(all_users):
        import numpy as np
        rng = np.random.RandomState(args.seed)
        all_users = sorted(rng.choice(all_users, size=args.users, replace=False).tolist())
        sampled = True
        print(f"  用户采样: {args.users:,}")

    # ── 融合 + 缓存 ──
    print(f"[2/3] 融合 ({len(all_users):,} 用户) ...")
    t2 = time.time()
    import pathlib, tempfile, shutil, gc
    pathlib.Path(rec_cache_dir).mkdir(parents=True, exist_ok=True)

    if args.full:
        # ── 全量模式: 分块范围过滤 (predicate pushdown) + 向量化 RRF ──
        CHUNK = 15000
        limit = RECALL_CANDIDATE_LIMIT
        tmpdir = tempfile.mkdtemp()
        part_paths = []
        meta_part_paths = []
        total_chunks = (len(all_users) + CHUNK - 1) // CHUNK

        # 冷启动兜底: 时间衰减 trending (half-life=7天)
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

            # 1. 各通道范围过滤 + budget 裁剪
            channel_dfs = {}
            for ch_name in CHANNELS:
                ch = fusion.channels[ch_name]
                df_ch = ch.recall_range_df(chunk_min, chunk_max)
                if df_ch.height == 0:
                    continue
                budget = budgets.get(ch_name, 100)
                channel_dfs[ch_name] = (
                    df_ch.filter(pl.col("rank") < budget)
                    .select(["user_id", "article_id", "rank"])
                )

            # 2. 向量化 RRF 融合 (统一实现)
            n_total = sum(df.height for df in channel_dfs.values())
            cands_chunk, meta_chunk = MultiRecallFusion.fuse_dataframes_weighted_rrf(
                channel_dfs, weights, limit=limit)
            del channel_dfs

            # 3. 冷启动补全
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
                            meta_chunk.setdefault(uid, {})[aid] = {
                                "channel": "backfill", "rank": limit, "channel_rank": limit}
                            backfill_items += 1
                            if len(existing) >= limit:
                                break
                    backfill_users += 1

            # 4. 写入 part
            if cands_chunk:
                part_df = pl.DataFrame({
                    "customer_id": pl.Series(list(cands_chunk.keys()), dtype=pl.Int32),
                    "article_ids": list(cands_chunk.values()),
                }).sort("customer_id")
                part_path = os.path.join(tmpdir, f"part_{ci//CHUNK:05d}.parquet")
                part_df.write_parquet(part_path)
                part_paths.append(part_path)

            if meta_chunk:
                meta_rows = []
                for uid, items in meta_chunk.items():
                    for aid, info in items.items():
                        meta_rows.append({
                            "customer_id": uid, "article_id": int(aid),
                            "channel": info["channel"], "rank": int(info["rank"]),
                            "channel_rank": int(info.get("channel_rank", info["rank"])),
                        })
                meta_df = pl.DataFrame(meta_rows, schema={
                    "customer_id": pl.Int32, "article_id": pl.Int32,
                    "channel": pl.Utf8, "rank": pl.Int32, "channel_rank": pl.Int32,
                }, orient="row").sort(["customer_id", "article_id"])
                meta_part_path = os.path.join(tmpdir, f"meta_{ci//CHUNK:05d}.parquet")
                meta_df.write_parquet(meta_part_path)
                meta_part_paths.append(meta_part_path)

            bf_info = f", backfill {backfill_users} users +{backfill_items}" if backfill_users else ""
            print(f"  chunk {ci//CHUNK + 1}/{total_chunks}: {n_total:,} 行 → "
                  f"{len(cands_chunk):,} users{bf_info} ({time.time()-t_chunk:.0f}s)")
            del cands_chunk, meta_chunk, chunk; gc.collect()

        # 5. 合并 parts → 最终缓存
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
                                 "channel": pl.Utf8, "rank": pl.Int32, "channel_rank": pl.Int32}
                         ).write_parquet(os.path.join(rec_cache_dir, "recall_meta.parquet"))
        shutil.rmtree(tmpdir, ignore_errors=True)
    else:
        # ── eval 模式: 分块范围过滤 + 向量化 RRF 融合 ──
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

        # ── 向量化 RRF 融合 ──
        limit = RECALL_CANDIDATE_LIMIT
        tmpdir = tempfile.mkdtemp()
        part_paths = []
        meta_part_paths = []

        if sampled:
            # 采样用户: is_in 过滤 (用户稀疏，范围分块会抓到非采样用户)
            user_set = set(all_users)
            channel_dfs = {}
            for ch_name in CHANNELS:
                ch_path = os.path.join(ch_cache_dir, f"{ch_name}.parquet")
                df_ch = (
                    pl.scan_parquet(ch_path)
                    .filter(pl.col("user_id").is_in(user_set))
                    .sort(["user_id", "rank"])
                    .collect()
                )
                budget = budgets.get(ch_name, 100)
                channel_dfs[ch_name] = (
                    df_ch.filter(pl.col("rank") < budget)
                    .select(["user_id", "article_id", "rank"])
                )
                print(f"  {ch_name}: {channel_dfs[ch_name].height:,} 行")
            n_total = sum(df.height for df in channel_dfs.values())
            cands, rec_meta = MultiRecallFusion.fuse_dataframes_weighted_rrf(
                channel_dfs, weights, limit=limit)
            del channel_dfs

            # 冷启动补全
            backfill_n = 0
            for uid in all_users:
                uid_int = int(uid)
                existing = cands.get(uid_int, [])
                if len(existing) < limit:
                    existing_set = set(existing)
                    for aid in global_pop:
                        if aid not in existing_set:
                            existing.append(aid)
                            existing_set.add(aid)
                            rec_meta.setdefault(uid_int, {})[aid] = {
                                "channel": "backfill", "rank": limit, "channel_rank": limit}
                            if len(existing) >= limit:
                                break
                    backfill_n += 1
            print(f"  融合: {n_total:,} 行 → {len(cands):,} users, "
                  f"冷启动兜底: {backfill_n} users")
        else:
            # 全量用户: 范围分块 (用户 ID 连续稠密)
            CHUNK = 15000
            total_chunks = (len(all_users) + CHUNK - 1) // CHUNK

            for ci in range(0, len(all_users), CHUNK):
                chunk = all_users[ci:ci + CHUNK]
                chunk_min, chunk_max = chunk[0], chunk[-1]
                t_chunk = time.time()

                # 1. 各通道范围过滤
                channel_dfs = {}
                for ch_name in CHANNELS:
                    ch = fusion.channels[ch_name]
                    df_ch = ch.recall_range_df(chunk_min, chunk_max)
                    if df_ch.height == 0:
                        continue
                    budget = budgets.get(ch_name, 100)
                    channel_dfs[ch_name] = (
                        df_ch.filter(pl.col("rank") < budget)
                        .select(["user_id", "article_id", "rank"])
                    )

                # 2. 向量化 RRF 融合
                n_total = sum(df.height for df in channel_dfs.values())
                cands_chunk, meta_chunk = MultiRecallFusion.fuse_dataframes_weighted_rrf(
                    channel_dfs, weights, limit=limit)
                del channel_dfs

                # 3. 冷启动补全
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
                                meta_chunk.setdefault(uid, {})[aid] = {
                                    "channel": "backfill", "rank": limit, "channel_rank": limit}
                                backfill_items += 1
                                if len(existing) >= limit:
                                    break
                        backfill_users += 1

                # 4. 写入 part
                if cands_chunk:
                    part_df = pl.DataFrame({
                        "customer_id": pl.Series(list(cands_chunk.keys()), dtype=pl.Int32),
                        "article_ids": list(cands_chunk.values()),
                    }).sort("customer_id")
                    part_path = os.path.join(tmpdir, f"part_{ci//CHUNK:05d}.parquet")
                    part_df.write_parquet(part_path)
                    part_paths.append(part_path)

                if meta_chunk:
                    meta_rows = []
                    for uid, items in meta_chunk.items():
                        for aid, info in items.items():
                            meta_rows.append({
                                "customer_id": uid, "article_id": int(aid),
                                "channel": info["channel"], "rank": int(info["rank"]),
                                "channel_rank": int(info.get("channel_rank", info["rank"])),
                            })
                    meta_df = pl.DataFrame(meta_rows, schema={
                        "customer_id": pl.Int32, "article_id": pl.Int32,
                        "channel": pl.Utf8, "rank": pl.Int32, "channel_rank": pl.Int32,
                    }, orient="row").sort(["customer_id", "article_id"])
                    meta_part_path = os.path.join(tmpdir, f"meta_{ci//CHUNK:05d}.parquet")
                    meta_df.write_parquet(meta_part_path)
                    meta_part_paths.append(meta_part_path)

                bf_info = f", backfill {backfill_users} users +{backfill_items}" if backfill_users else ""
                print(f"  chunk {ci//CHUNK + 1}/{total_chunks}: {n_total:,} 行 → "
                      f"{len(cands_chunk):,} users{bf_info} ({time.time()-t_chunk:.0f}s)")
                del cands_chunk, meta_chunk, chunk; gc.collect()

            # 5. 合并 parts → 最终缓存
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
                                     "channel": pl.Utf8, "rank": pl.Int32, "channel_rank": pl.Int32}
                             ).write_parquet(os.path.join(rec_cache_dir, "recall_meta.parquet"))
            shutil.rmtree(tmpdir, ignore_errors=True)

        if sampled:
            fusion.save_recall_cache(all_users, rec_cache_dir, cands_dict=cands, recall_meta=rec_meta)
            os.rmdir(tmpdir)  # 采样路径未使用 tmpdir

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
