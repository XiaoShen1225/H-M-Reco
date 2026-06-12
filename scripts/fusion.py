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
        CHUNK = 50000
        tmpdir = tempfile.mkdtemp()
        part_paths = []
        meta_part_paths = []

        for ci in range(0, len(all_users), CHUNK):
            chunk = all_users[ci:ci + CHUNK]
            cands_chunk = fusion.recall_many(chunk, limit=RECALL_CANDIDATE_LIMIT)
            if cands_chunk:
                part_df = pl.DataFrame({
                    "customer_id": pl.Series(list(cands_chunk.keys()), dtype=pl.Int32),
                    "article_ids": list(cands_chunk.values()),
                }).sort("customer_id")
                part_path = os.path.join(tmpdir, f"part_{ci//CHUNK:05d}.parquet")
                part_df.write_parquet(part_path)
                part_paths.append(part_path)
            # 逐 chunk 提取 meta (LRU cache 容量=50K, 刚好覆盖一个 chunk)
            chunk_meta = fusion.get_all_recall_meta(chunk)
            if chunk_meta:
                meta_rows = []
                for uid, items in chunk_meta.items():
                    for aid, info in items.items():
                        meta_rows.append((int(uid), int(aid),
                                         str(info["channel"]), int(info["rank"])))
                meta_df = pl.DataFrame(meta_rows, schema={
                    "customer_id": pl.Int32, "article_id": pl.Int32,
                    "channel": pl.Utf8, "rank": pl.Int32,
                }, orient="row").sort(["customer_id", "article_id"])
                meta_part_path = os.path.join(tmpdir, f"meta_{ci//CHUNK:05d}.parquet")
                meta_df.write_parquet(meta_part_path)
                meta_part_paths.append(meta_part_path)
                del meta_rows, meta_df
            if (ci // max(1, CHUNK)) % 10 == 0:
                print(f"  chunk {ci//CHUNK + 1}: {len(chunk)} users → {len(cands_chunk)} recalled")
            del cands_chunk, chunk, chunk_meta; gc.collect()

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
        cands = fusion.recall_many(all_users, limit=RECALL_CANDIDATE_LIMIT)
        rec_meta = fusion.get_all_recall_meta(all_users)
        fusion.save_recall_cache(all_users, rec_cache_dir, cands_dict=cands, recall_meta=rec_meta)

    print(f"  融合完成 ({time.time()-t2:.1f}s)")

    # ── Recall 评估 ──
    if not args.full:
        print("[3/3] Recall@k 评估 ...")
        from hm_recommender.data.loader import load_data, convert_customer_ids
        from hm_recommender.data import TransactionCleaner
        from hm_recommender.evaluation import ground_truth_from_transactions, recall_at_k

        import json
        map_path = os.path.join(ch_cache_dir, "user_id_map.json")
        with open(map_path) as f:
            int_to_str = json.load(f)
        str_to_int = {v: int(k) for k, v in int_to_str.items()}

        _, _, transactions = load_data()
        transactions = convert_customer_ids(transactions, str_to_int)
        max_date = transactions["t_dat"].max()
        from datetime import timedelta
        valid_start = max_date - timedelta(days=7)
        valid = transactions.filter(pl.col("t_dat") >= valid_start)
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
