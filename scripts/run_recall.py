"""统一召回入口: 6 通道内存召回 → 写 parquet → RRF 融合

优化: 数据加载一次，6 通道共享，消除 6 次 subprocess + 6 次重复加载。
通道 parquet 仍独立写入（支持权重调优），融合直接在内存完成。

用法:
    python scripts/run_recall.py               # eval 模式全量
    python scripts/run_recall.py --full        # 生产模式
    python scripts/run_recall.py -n 5000       # 5000 用户采样
    python scripts/run_recall.py --force       # 强制重建通道缓存
    python scripts/run_recall.py --skip-recall-rate   # 跳过 Recall@k
    HM_CV_CUTOFF_DAYS=7 python scripts/run_recall.py  # CV 窗口
"""
import sys, os, time, argparse, pathlib, gc, json
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import numpy as np
import polars as pl

from hm_recommender.config import (
    get_cache_dirs, RECALL_CANDIDATE_LIMIT, RECALL_CACHE_K,
    RANDOM_SEED, ensure_output_dir,
)
from hm_recommender.data.loader import load_data, build_user_id_mapping, convert_customer_ids
from hm_recommender.data import TransactionCleaner
from hm_recommender.recall import UserIndex, MultiRecallFusion
from hm_recommender.experiment import ChannelRegistry
from hm_recommender.evaluation import ground_truth_from_transactions, recall_at_k

CHANNELS = ChannelRegistry().enabled_names()


def _load_and_prepare(sample_frac, n_users, full):
    """加载数据 + 清洗 + customer_id→Int32 + 构建 UserIndex。一次性完成。"""
    articles, customers, transactions = load_data(sample_frac=sample_frac)

    # customer_id Utf8→Int32
    cache_dirs = get_cache_dirs(full=full)
    ch_cache_dir = cache_dirs["channel_cache_dir"]
    int_to_str, str_to_int = build_user_id_mapping(customers, save_dir=ch_cache_dir)
    customers = convert_customer_ids(customers, str_to_int)
    transactions = convert_customer_ids(transactions, str_to_int)

    max_date = transactions["t_dat"].max()

    # CV 滑动窗口: 将 max_date 前移 N 天
    cv_cutoff = os.environ.get("HM_CV_CUTOFF_DAYS")
    if cv_cutoff is not None:
        max_date = max_date - timedelta(days=int(cv_cutoff))

    if full:
        tc = TransactionCleaner().fit(transactions)
        history_clean = tc.transform(transactions, filter_price=False)
        user_idx = UserIndex(history_clean)
        all_users = sorted(customers["customer_id"].unique().to_list())
        if n_users and n_users < len(all_users):
            rng = np.random.RandomState(RANDOM_SEED)
            all_users = sorted(rng.choice(all_users, size=n_users, replace=False).tolist())
        gt_users = all_users
        valid_clean = None
    else:
        valid_start = max_date - timedelta(days=7)
        history = transactions.filter(pl.col("t_dat") < valid_start)
        valid = transactions.filter(
            (pl.col("t_dat") >= valid_start) & (pl.col("t_dat") <= max_date)
        )
        del transactions

        tc = TransactionCleaner().fit(history)
        history_clean = tc.transform(history, filter_price=False)
        user_idx = UserIndex(history_clean)
        valid_clean = tc.transform(valid, filter_price=False)
        gt_users = sorted(valid_clean["customer_id"].unique().to_list())
        if n_users and n_users < len(gt_users):
            rng = np.random.RandomState(RANDOM_SEED)
            gt_users = sorted(rng.choice(gt_users, size=n_users, replace=False).tolist())

    return articles, customers, history_clean, user_idx, gt_users, valid_clean


def _recall_one_channel(name, channel, user_ids, budget):
    """单通道召回 → 返回 (name, {uid: [aids]})"""
    t0 = time.time()
    result = channel.recall_many(user_ids, k=budget)
    elapsed = time.time() - t0
    n_with = sum(1 for v in result.values() if v)
    print(f"  {name:20s}: {n_with:,}/{len(user_ids):,} users ({elapsed:.1f}s)")
    return name, result


def _channel_results_to_df(channel_results, user_ids):
    """将 {uid: [aids]} 转为 DataFrame (user_id, article_id, rank)"""
    rows = []
    for uid in user_ids:
        aids = channel_results.get(uid, [])
        for rank, aid in enumerate(aids):
            rows.append({"user_id": int(uid), "article_id": int(aid), "rank": rank})
    return pl.DataFrame(rows) if rows else pl.DataFrame(
        {"user_id": [], "article_id": [], "rank": []},
        schema={"user_id": pl.Int32, "article_id": pl.Int32, "rank": pl.Int32},
    )


def _write_recall_meta(user_ids, channel_results, rec_cache_dir):
    """写入 recall_meta.parquet: (customer_id, article_id, channel, rank)"""
    rows = []
    for uid in user_ids:
        for ch_name, cands in channel_results.items():
            uids = int(uid)
            if uids not in cands:
                continue
            for rank, aid in enumerate(cands[uids]):
                rows.append({
                    "customer_id": uids,
                    "article_id": int(aid),
                    "channel": ch_name,
                    "rank": rank,
                })
    meta_df = pl.DataFrame(rows) if rows else pl.DataFrame(
        {"customer_id": [], "article_id": [], "channel": [], "rank": []},
        schema={"customer_id": pl.Int32, "article_id": pl.Int32, "channel": pl.Utf8, "rank": pl.Int32},
    )
    meta_path = os.path.join(rec_cache_dir, "recall_meta.parquet")
    meta_df.write_parquet(meta_path)


def main():
    p = argparse.ArgumentParser(description="统一召回入口 (内存优化版)")
    p.add_argument("--users", "-n", type=int, default=None, help="用户数 (default: 全量 GT 用户)")
    p.add_argument("--force", "-f", action="store_true", help="强制重建所有通道缓存")
    p.add_argument("--sample", "-s", type=float, default=None, help="采样比例")
    p.add_argument("--full", action="store_true", help="生产模式")
    p.add_argument("--skip-recall-rate", action="store_true", help="跳过 Recall@k 计算")
    args = p.parse_args()

    ensure_output_dir()
    cache_dirs = get_cache_dirs(full=args.full)
    ch_cache_dir = cache_dirs["channel_cache_dir"]
    rec_cache_dir = cache_dirs["recall_cache_dir"]
    pathlib.Path(ch_cache_dir).mkdir(parents=True, exist_ok=True)
    pathlib.Path(rec_cache_dir).mkdir(parents=True, exist_ok=True)
    t_total = time.time()

    # ── 阶段 0: 加载数据 (一次) ──
    print("\n[Phase 0] 加载数据 ...")
    articles, customers, history_clean, user_idx, gt_users, valid_clean = \
        _load_and_prepare(args.sample, args.users, args.full)
    print(f"  GT 用户: {len(gt_users):,}")

    # ── 阶段 1: 逐通道内存召回 + 写 parquet ──
    print(f"\n[Phase 1] 逐通道召回 ({len(CHANNELS)} 通道) → 缓存 ...")
    registry = ChannelRegistry()
    budgets = registry.get_budgets()
    weights = registry.get_weights()

    # 构建所有通道实例 (共享 data, 无 subprocess)
    channels = registry.build_all(
        articles=articles, history=history_clean,
        user_index=user_idx, customers=customers,
    )

    # 检查缓存: 若所有通道 parquet 已存在且非 --force，跳过 Phase 1
    all_cached = True
    for ch_name in CHANNELS:
        ch_path = os.path.join(ch_cache_dir, f"{ch_name}.parquet")
        if not os.path.exists(ch_path):
            all_cached = False
            break

    if all_cached and not args.force:
        print("  所有通道缓存已存在，跳过 (--force 强制重建)")
    else:
        # 串行召回 (每个通道结果写入 parquet)
        for ch_name in CHANNELS:
            ch_path = os.path.join(ch_cache_dir, f"{ch_name}.parquet")
            if not args.force and os.path.exists(ch_path):
                print(f"  {ch_name:20s}: 缓存已存在，跳过")
                continue

            channel = channels[ch_name]
            budget = budgets.get(ch_name, RECALL_CACHE_K)
            name, result = _recall_one_channel(ch_name, channel, gt_users, budget)
            df = _channel_results_to_df(result, gt_users)
            df.write_parquet(ch_path)
            del result, df

    # ── 阶段 2: RRF 内存融合 ──
    print(f"\n[Phase 2] RRF 融合 ...")
    t1 = time.time()

    # 从 parquet 加载通道结果 (lazy，几乎零开销)
    fusion = MultiRecallFusion.from_channel_caches(
        ch_cache_dir, budgets=budgets, weights=weights, track_meta=not args.full)
    all_users = sorted(
        pl.scan_parquet(os.path.join(ch_cache_dir, f"{CHANNELS[0]}.parquet"))
        .select("user_id").unique().collect()["user_id"].to_list()
    )
    print(f"  用户数: {len(all_users):,}")

    if args.full:
        # 生产模式: 分块融合 (范围过滤 + 4 分区 group_by)
        CHUNK = 50000
        tmpdir = pathlib.Path(rec_cache_dir) / "_tmp_parts"
        tmpdir.mkdir(exist_ok=True)
        part_paths = []

        for ci in range(0, len(all_users), CHUNK):
            chunk = all_users[ci:ci + CHUNK]
            chunk_min, chunk_max = chunk[0], chunk[-1]
            # 范围过滤: 只召回该 chunk 内的用户
            cands_chunk = fusion.recall_range_df(chunk_min, chunk_max)
            if cands_chunk.height > 0:
                # recall_range_df 返回 customer_id → article_ids 格式
                grouped = (
                    cands_chunk
                    .filter(pl.col("customer_id").is_in(chunk))
                    .group_by("customer_id", maintain_order=True)
                    .agg(pl.col("article_ids").first())
                )
                part_path = tmpdir / f"part_{ci//CHUNK:05d}.parquet"
                grouped.write_parquet(str(part_path))
                part_paths.append(str(part_path))

        if part_paths:
            pl.scan_parquet(part_paths).sink_parquet(
                os.path.join(rec_cache_dir, "recall_cands.parquet"), compression="zstd")
        else:
            pl.DataFrame({"customer_id": [], "article_ids": []},
                         schema={"customer_id": pl.Int32, "article_ids": pl.List(pl.Int32)}
                         ).write_parquet(os.path.join(rec_cache_dir, "recall_cands.parquet"))
        # 生产模式无 meta
        pl.DataFrame({"customer_id": [], "article_id": [], "channel": [], "rank": []},
                     schema={"customer_id": pl.Int32, "article_id": pl.Int32,
                             "channel": pl.Utf8, "rank": pl.Int32}
                     ).write_parquet(os.path.join(rec_cache_dir, "recall_meta.parquet"))
        import shutil
        shutil.rmtree(str(tmpdir), ignore_errors=True)
        cands = {}
    else:
        cands = fusion.recall_many(all_users, limit=RECALL_CANDIDATE_LIMIT)
        rec_meta = fusion.get_all_recall_meta()
        fusion.save_recall_cache(all_users, rec_cache_dir, cands_dict=cands, recall_meta=rec_meta)

    print(f"  融合完成 ({time.time()-t1:.1f}s)")

    # ── 阶段 3: Recall@k 评估 ──
    if not args.skip_recall_rate and not args.full and valid_clean is not None:
        print(f"\n[Phase 3] Recall@k 评估 ...")
        gt = ground_truth_from_transactions(valid_clean)
        for k in [100, 300, 500]:
            r = recall_at_k(gt, cands, k=k)
            print(f"  Recall@{k:>3} = {r:.4f}")
    elif args.full:
        print("\n[Phase 3] 跳过 (生产模式)")

    print(f"\n总耗时: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    main()
