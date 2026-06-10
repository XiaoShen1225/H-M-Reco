"""统一召回入口: 逐通道召回 → 缓存 → Union merge → 计算 Recall@k

用法:
    python scripts/run_recall.py                  # 全量用户
    python scripts/run_recall.py -n 5000          # 5000 用户
    python scripts/run_recall.py --force          # 强制重建所有通道缓存
    python scripts/run_recall.py -n 2000 -s 0.05  # 5% 采样 + 2000 用户
    python scripts/run_recall.py --full           # 生产模式: 全量数据 + 全量用户
"""
import sys, os, time, subprocess, argparse

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.config import get_cache_dirs, RECALL_CANDIDATE_LIMIT, ensure_output_dir
from hm_recommender.recall.fusion import MultiRecallFusion
from hm_recommender.evaluation import ground_truth_from_transactions, recall_at_k
from hm_recommender.experiment import ChannelRegistry

CHANNELS = ChannelRegistry().enabled_names()
RECALL_CHANNELS_DIR = os.path.join(BASE, "scripts", "recall_channels")


def run_channel(ch_name, users, force, sample, full):
    """运行单通道召回脚本"""
    script = os.path.join(RECALL_CHANNELS_DIR, f"recall_{ch_name}.py")
    cmd = [sys.executable, script]
    if users:
        cmd.extend(["-n", str(users)])
    if force:
        cmd.append("--force")
    if sample:
        cmd.extend(["-s", str(sample)])
    if full:
        cmd.append("--full")

    print(f"\n{'='*50}")
    print(f"[run_recall] 启动通道: {ch_name}")
    print(f"{'='*50}")
    result = subprocess.run(cmd, cwd=BASE)
    if result.returncode != 0:
        print(f"[run_recall] 警告: {ch_name} 返回码 {result.returncode}")
    return result.returncode == 0


def main():
    p = argparse.ArgumentParser(description="统一召回入口")
    p.add_argument("--users", "-n", type=int, default=None, help="用户数 (default: 全量)")
    p.add_argument("--force", "-f", action="store_true", help="强制重建所有通道缓存")
    p.add_argument("--sample", "-s", type=float, default=None, help="采样比例")
    p.add_argument("--full", action="store_true", help="生产模式: 全量 transactions + 全量 customers")
    p.add_argument("--skip-channels", action="store_true", help="跳过 Phase 1 通道召回 (仅重新融合)")
    p.add_argument("--skip-recall-rate", action="store_true", help="跳过 Recall@k 计算")
    args = p.parse_args()

    ensure_output_dir()
    cache_dirs = get_cache_dirs(full=args.full)
    ch_cache_dir = cache_dirs["channel_cache_dir"]
    rec_cache_dir = cache_dirs["recall_cache_dir"]
    t_total = time.time()

    # ── 第一阶段: 逐通道召回 + 缓存 ──
    if not args.skip_channels:
        print("\n[Phase 1] 逐通道召回 → 缓存")
        for ch_name in CHANNELS:
            run_channel(ch_name, args.users, args.force, args.sample, args.full)
        print("\n[!] 通道 parquet 仍为 Utf8 user_id，需运行 convert_user_id.py --all 转换")
    else:
        print("\n[Phase 1] 跳过 (--skip-channels)")

    # ── 第二阶段: Union merge + 缓存合并结果 ──
    print(f"\n[Phase 2] Union merge ...")
    t1 = time.time()
    budgets = ChannelRegistry().get_budgets()
    weights = ChannelRegistry().get_weights()
    fusion = MultiRecallFusion.from_channel_caches(ch_cache_dir, budgets=budgets, weights=weights, track_meta=not args.full)

    # 从任一通道缓存获取用户列表（只读 user_id 列 + projection pushdown）
    import polars as pl
    first_ch = CHANNELS[0]
    all_users = sorted(
        pl.scan_parquet(os.path.join(ch_cache_dir, f"{first_ch}.parquet"))
        .select("user_id")
        .unique()
        .collect()["user_id"]
        .to_list()
    )
    print(f"  用户数: {len(all_users):,}")

    # 缓存合并结果
    import pathlib, tempfile, shutil, gc, json
    pathlib.Path(rec_cache_dir).mkdir(parents=True, exist_ok=True)

    if args.full:
        # 生产模式: 分块融合 + 写入标准格式 parquet，避免 OOM
        CHUNK = 50000
        tmpdir = tempfile.mkdtemp()
        part_paths = []

        for ci in range(0, len(all_users), CHUNK):
            chunk = all_users[ci:ci + CHUNK]
            cands_chunk = fusion.recall_many(chunk, limit=RECALL_CANDIDATE_LIMIT)
            if cands_chunk:
                part_df = pl.DataFrame({
                    "customer_id": pl.Series("customer_id", list(cands_chunk.keys()), dtype=pl.Int32),
                    "article_ids": list(cands_chunk.values()),
                })
                part_path = os.path.join(tmpdir, f"part_{ci//CHUNK:05d}.parquet")
                part_df.write_parquet(part_path)
                part_paths.append(part_path)
            if (ci // CHUNK) % 5 == 0:
                print(f"  merge chunk {ci//CHUNK + 1}: {len(chunk)} users → {len(cands_chunk)} 召回")
            del cands_chunk, chunk; gc.collect()

        # 合并所有分块 → 标准格式 recall_cands.parquet
        if part_paths:
            pl.scan_parquet(part_paths).sink_parquet(
                os.path.join(rec_cache_dir, "recall_cands.parquet"), compression="zstd")
        else:
            pl.DataFrame({"customer_id": [], "article_ids": []},
                         schema={"customer_id": pl.Int32, "article_ids": pl.List(pl.Int32)}
                         ).write_parquet(os.path.join(rec_cache_dir, "recall_cands.parquet"))

        # 写入空 meta（生产模式无 meta，保持格式兼容）
        pl.DataFrame({"customer_id": [], "article_id": [], "channel": [], "rank": []},
                     schema={"customer_id": pl.Int32, "article_id": pl.Int32, "channel": pl.Utf8, "rank": pl.Int32}
                     ).write_parquet(os.path.join(rec_cache_dir, "recall_meta.parquet"))
        shutil.rmtree(tmpdir, ignore_errors=True)
        cands = {}
    else:
        # 评估模式: 用户数少，直接全量合并
        cands = fusion.recall_many(all_users, limit=RECALL_CANDIDATE_LIMIT)
        rec_meta = fusion.get_all_recall_meta()
        fusion.save_recall_cache(all_users, rec_cache_dir, cands_dict=cands, recall_meta=rec_meta)

    print(f"  合并缓存: {rec_cache_dir} ({time.time()-t1:.1f}s)")

    # ── 第三阶段: 计算 Recall@k ──
    if args.full:
        print("\n[Phase 3] 跳过 Recall@k (生产模式无 ground truth)")

    if not args.skip_recall_rate and not args.full:
        print(f"\n[Phase 3] Recall@k 评估 ...")
        from hm_recommender.data.loader import load_data
        from hm_recommender.data import TransactionCleaner

        _, _, transactions = load_data()
        max_date = transactions["t_dat"].max()
        from datetime import timedelta
        valid_start = max_date - timedelta(days=7)
        valid = transactions.filter(pl.col("t_dat") >= valid_start)
        tc = TransactionCleaner()
        tc.fit(transactions.filter(pl.col("t_dat") < valid_start))
        valid_clean = tc.transform(valid, filter_price=False)
        gt = ground_truth_from_transactions(valid_clean)

        for k in [100, 300, 500]:
            r = recall_at_k(gt, cands, k=k)
            print(f"  Recall@{k:>3} = {r:.4f}")

    print(f"\n总耗时: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    main()
