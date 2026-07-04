"""
融合管线性能基准测试。
用法: python scripts/bench_fusion.py [--chunks 20] [--phase baseline|lazy|rowgroup|direct]
"""
import os, sys, time, gc, json, pathlib, argparse

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))

import polars as pl
try:
    import psutil
    _proc = psutil.Process()
    def rss_mb():
        return _proc.memory_info().rss / (1024 * 1024)
except ImportError:
    def rss_mb():
        return 0.0

from hm_recommender.cache import CacheLayout
from hm_recommender.experiment import ChannelRegistry
from hm_recommender.config import RECALL_CANDIDATE_LIMIT
from hm_recommender.recall.fusion import MultiRecallFusion, CachedChannel

BENCH_DIR = pathlib.Path(__file__).parent.parent / "output" / "bench_baseline"


def run_baseline(n_chunks: int = 20):
    """当前 eager 管线的基准计时。"""
    cache = CacheLayout.submission()
    ch_cache_dir = cache.channel_cache_dir
    rec_cache_dir = cache.recall_cache_dir

    registry = ChannelRegistry()
    channels_enabled = registry.enabled_names()
    weights = registry.get_weights()

    # 检查通道 parquet 是否存在
    for ch_name in channels_enabled:
        ch_path = os.path.join(ch_cache_dir, f"{ch_name}.parquet")
        if not os.path.exists(ch_path):
            raise FileNotFoundError(f"通道缓存不存在: {ch_path}，请先运行 prepare.py --submit")

    all_users = sorted(
        pl.scan_parquet(os.path.join(ch_cache_dir, f"{channels_enabled[0]}.parquet"))
        .select("user_id").unique().collect()["user_id"].to_list())
    total_users = len(all_users)
    print(f"总用户: {total_users:,}")

    CHUNK = 20000
    total_chunks = min(n_chunks, (total_users + CHUNK - 1) // CHUNK)

    channel_lazy = {}
    for ch_name in channels_enabled:
        ch_path = os.path.join(ch_cache_dir, f"{ch_name}.parquet")
        channel_lazy[ch_name] = pl.scan_parquet(ch_path)

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    tmpdir = BENCH_DIR / "_tmp_parts"
    tmpdir.mkdir(exist_ok=True)
    cand_parts, meta_parts = [], []

    timings = []
    t_start = time.time()
    peak_mem = 0.0

    for ci in range(0, total_chunks * CHUNK, CHUNK):
        chunk_idx = ci // CHUNK
        print(f"  chunk {chunk_idx}/{total_chunks}...", flush=True)
        chunk = all_users[ci:ci + CHUNK]
        chunk_min, chunk_max = chunk[0], chunk[-1]

        t_scan_start = time.time()
        channel_dfs = {}
        for ch_name, lazy_df in channel_lazy.items():
            df = (lazy_df
                  .filter((pl.col("user_id") >= chunk_min) & (pl.col("user_id") <= chunk_max))
                  .sort(["user_id", "rank"]).collect())
            if df.height > 0:
                channel_dfs[ch_name] = df
        t_scan_end = time.time()

        t_fuse_start = time.time()
        if channel_dfs:
            cands_chunk, meta_chunk = MultiRecallFusion.fuse_dataframes_weighted_rrf(
                channel_dfs, weights, limit=RECALL_CANDIDATE_LIMIT)
        else:
            cands_chunk, meta_chunk = {}, {}
        t_fuse_end = time.time()

        del channel_dfs

        t_write_start = time.time()
        if cands_chunk:
            cand_rows = [{"customer_id": uid, "article_ids": aids}
                        for uid, aids in cands_chunk.items()]
            cand_path = str(tmpdir / f"cand_{chunk_idx:05d}.parquet")
            pl.DataFrame(cand_rows).write_parquet(cand_path)
            cand_parts.append(cand_path)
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
            meta_path_tmp = str(tmpdir / f"meta_{chunk_idx:05d}.parquet")
            pl.DataFrame(meta_rows).write_parquet(meta_path_tmp)
            meta_parts.append(meta_path_tmp)
        t_write_end = time.time()

        del cands_chunk, meta_chunk
        gc.collect()

        mem_now = rss_mb()
        if mem_now > peak_mem:
            peak_mem = mem_now

        chunk_timing = {
            "chunk": chunk_idx,
            "users": len(chunk),
            "scan_s": round(t_scan_end - t_scan_start, 2),
            "fuse_s": round(t_fuse_end - t_fuse_start, 2),
            "write_s": round(t_write_end - t_write_start, 2),
            "total_s": round(t_write_end - t_scan_start, 2),
            "rss_mb": round(mem_now, 1),
        }
        timings.append(chunk_timing)
        print(f"    scan={chunk_timing['scan_s']:.1f}s fuse={chunk_timing['fuse_s']:.1f}s "
              f"write={chunk_timing['write_s']:.1f}s mem={chunk_timing['rss_mb']:.0f}MB", flush=True)

    # 合并最终输出
    cands_final = BENCH_DIR / "recall_cands.parquet"
    meta_final = BENCH_DIR / "recall_meta.parquet"
    if cand_parts:
        pl.scan_parquet(cand_parts).sink_parquet(str(cands_final), compression="zstd")
    if meta_parts:
        pl.scan_parquet(meta_parts).sink_parquet(str(meta_final), compression="zstd")

    # 清理临时文件
    import shutil
    shutil.rmtree(str(tmpdir), ignore_errors=True)

    total_time = time.time() - t_start
    report = {
        "phase": "baseline",
        "chunks": total_chunks,
        "users_per_chunk": 20000,
        "total_users": total_chunks * 20000,
        "total_time_s": round(total_time, 1),
        "peak_rss_mb": round(peak_mem, 1),
        "chunk_timings": timings,
        "avg_scan_s": round(sum(t["scan_s"] for t in timings) / len(timings), 2),
        "avg_fuse_s": round(sum(t["fuse_s"] for t in timings) / len(timings), 2),
        "avg_write_s": round(sum(t["write_s"] for t in timings) / len(timings), 2),
        "avg_total_s": round(sum(t["total_s"] for t in timings) / len(timings), 2),
    }
    report_path = BENCH_DIR / "timing.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\nBaseline 完成: {total_time:.0f}s, peak RSS={peak_mem:.0f}MB")
    print(f"平均每 chunk: scan={report['avg_scan_s']:.1f}s fuse={report['avg_fuse_s']:.1f}s "
          f"write={report['avg_write_s']:.1f}s")
    print(f"结果已保存: {BENCH_DIR}")
    return report


def run_lazy(n_chunks: int = 20):
    """Lazy fusion 管线 —— 单次 collect，消除中间物化。"""
    cache = CacheLayout.submission()
    ch_cache_dir = cache.channel_cache_dir
    rec_cache_dir = cache.recall_cache_dir

    registry = ChannelRegistry()
    channels_enabled = registry.enabled_names()
    weights = registry.get_weights()

    all_users = sorted(
        pl.scan_parquet(os.path.join(ch_cache_dir, f"{channels_enabled[0]}.parquet"))
        .select("user_id").unique().collect()["user_id"].to_list())
    total_users = len(all_users)
    print(f"总用户: {total_users:,}")

    CHUNK = 20000
    total_chunks = min(n_chunks, (total_users + CHUNK - 1) // CHUNK)

    channel_lazy = {}
    for ch_name in channels_enabled:
        ch_path = os.path.join(ch_cache_dir, f"{ch_name}.parquet")
        channel_lazy[ch_name] = pl.scan_parquet(ch_path)

    lazy_dir = pathlib.Path(__file__).parent.parent / "output" / "bench_lazy"
    lazy_dir.mkdir(parents=True, exist_ok=True)
    tmpdir = lazy_dir / "_tmp_parts"
    tmpdir.mkdir(exist_ok=True)
    cand_parts, meta_parts = [], []

    timings = []
    t_start = time.time()
    peak_mem = 0.0

    for ci in range(0, total_chunks * CHUNK, CHUNK):
        chunk_idx = ci // CHUNK
        print(f"  chunk {chunk_idx}/{total_chunks}...", flush=True)
        chunk = all_users[ci:ci + CHUNK]
        chunk_min, chunk_max = chunk[0], chunk[-1]

        t_prep_start = time.time()
        lazy_frames = []
        for ch_name, lazy_df in channel_lazy.items():
            w = weights.get(ch_name, 1)
            lf = (
                lazy_df
                .filter((pl.col("user_id") >= chunk_min) & (pl.col("user_id") <= chunk_max))
                .sort(["user_id", "rank"])
                .with_columns([
                    (pl.lit(w, dtype=pl.Float32) / (60 + 1.0 + pl.col("rank").cast(pl.Float32))).alias("score"),
                    pl.lit(ch_name).alias("channel"),
                ])
                .select(["user_id", "article_id", "score", "rank", "channel"])
            )
            lazy_frames.append(lf)
        t_prep_end = time.time()

        t_fuse_start = time.time()
        cands_chunk, meta_chunk = MultiRecallFusion.fuse_lazy_weighted_rrf(
            lazy_frames, limit=RECALL_CANDIDATE_LIMIT)
        t_fuse_end = time.time()

        del lazy_frames

        t_write_start = time.time()
        if cands_chunk:
            cand_rows = [{"customer_id": uid, "article_ids": aids}
                        for uid, aids in cands_chunk.items()]
            cand_path = str(tmpdir / f"cand_{chunk_idx:05d}.parquet")
            pl.DataFrame(cand_rows).write_parquet(cand_path)
            cand_parts.append(cand_path)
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
            meta_path_tmp = str(tmpdir / f"meta_{chunk_idx:05d}.parquet")
            pl.DataFrame(meta_rows).write_parquet(meta_path_tmp)
            meta_parts.append(meta_path_tmp)
        t_write_end = time.time()

        del cands_chunk, meta_chunk
        gc.collect()

        mem_now = rss_mb()
        if mem_now > peak_mem:
            peak_mem = mem_now

        chunk_timing = {
            "chunk": chunk_idx,
            "users": len(chunk),
            "prep_s": round(t_prep_end - t_prep_start, 2),
            "fuse_s": round(t_fuse_end - t_fuse_start, 2),
            "write_s": round(t_write_end - t_write_start, 2),
            "total_s": round(t_write_end - t_prep_start, 2),
            "rss_mb": round(mem_now, 1),
        }
        timings.append(chunk_timing)
        print(f"    prep={chunk_timing['prep_s']:.1f}s fuse={chunk_timing['fuse_s']:.1f}s "
              f"write={chunk_timing['write_s']:.1f}s mem={chunk_timing['rss_mb']:.0f}MB", flush=True)

    cands_final = lazy_dir / "recall_cands.parquet"
    meta_final = lazy_dir / "recall_meta.parquet"
    if cand_parts:
        pl.scan_parquet(cand_parts).sink_parquet(str(cands_final), compression="zstd")
    if meta_parts:
        pl.scan_parquet(meta_parts).sink_parquet(str(meta_final), compression="zstd")

    import shutil
    shutil.rmtree(str(tmpdir), ignore_errors=True)

    total_time = time.time() - t_start
    report = {
        "phase": "lazy",
        "chunks": total_chunks,
        "total_time_s": round(total_time, 1),
        "peak_rss_mb": round(peak_mem, 1),
        "chunk_timings": timings,
        "avg_prep_s": round(sum(t["prep_s"] for t in timings) / len(timings), 2),
        "avg_fuse_s": round(sum(t["fuse_s"] for t in timings) / len(timings), 2),
        "avg_write_s": round(sum(t["write_s"] for t in timings) / len(timings), 2),
        "avg_total_s": round(sum(t["total_s"] for t in timings) / len(timings), 2),
    }
    report_path = lazy_dir / "timing.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\nLazy 完成: {total_time:.0f}s, peak RSS={peak_mem:.0f}MB")
    print(f"平均每 chunk: prep={report['avg_prep_s']:.1f}s fuse={report['avg_fuse_s']:.1f}s "
          f"write={report['avg_write_s']:.1f}s")

    # 与 baseline 对比
    baseline_cands = BENCH_DIR / "recall_cands.parquet"
    if baseline_cands.exists():
        bl = pl.read_parquet(baseline_cands).sort("customer_id")
        cl = pl.read_parquet(cands_final).sort("customer_id")
        match = bl.equals(cl)
        print(f"Correctness vs baseline: {'PASS' if match else 'FAIL'}")
        report["correctness"] = "PASS" if match else "FAIL"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    return report


def run_direct(n_chunks: int = 20):
    """Lazy + 直接 Parquet 写出 —— 消除 iter_rows() Python dict 往返。"""
    cache = CacheLayout.submission()
    ch_cache_dir = cache.channel_cache_dir

    registry = ChannelRegistry()
    channels_enabled = registry.enabled_names()
    weights = registry.get_weights()

    all_users = sorted(
        pl.scan_parquet(os.path.join(ch_cache_dir, f"{channels_enabled[0]}.parquet"))
        .select("user_id").unique().collect()["user_id"].to_list())
    total_users = len(all_users)
    print(f"总用户: {total_users:,}")

    CHUNK = 20000
    total_chunks = min(n_chunks, (total_users + CHUNK - 1) // CHUNK)

    channel_lazy = {}
    for ch_name in channels_enabled:
        ch_path = os.path.join(ch_cache_dir, f"{ch_name}.parquet")
        channel_lazy[ch_name] = pl.scan_parquet(ch_path)

    direct_dir = pathlib.Path(__file__).parent.parent / "output" / "bench_direct"
    direct_dir.mkdir(parents=True, exist_ok=True)
    tmpdir = direct_dir / "_tmp_parts"
    tmpdir.mkdir(exist_ok=True)
    cand_parts, meta_parts = [], []

    timings = []
    t_start = time.time()
    peak_mem = 0.0

    for ci in range(0, total_chunks * CHUNK, CHUNK):
        chunk_idx = ci // CHUNK
        print(f"  chunk {chunk_idx}/{total_chunks}...", flush=True)
        chunk = all_users[ci:ci + CHUNK]
        chunk_min, chunk_max = chunk[0], chunk[-1]

        t_prep_start = time.time()
        lazy_frames = []
        for ch_name, lazy_df in channel_lazy.items():
            w = weights.get(ch_name, 1)
            lf = (
                lazy_df
                .filter((pl.col("user_id") >= chunk_min) & (pl.col("user_id") <= chunk_max))
                .sort(["user_id", "rank"])
                .with_columns([
                    (pl.lit(w, dtype=pl.Float32) / (60 + 1.0 + pl.col("rank").cast(pl.Float32))).alias("score"),
                    pl.lit(ch_name).alias("channel"),
                ])
                .select(["user_id", "article_id", "score", "rank", "channel"])
            )
            lazy_frames.append(lf)
        t_prep_end = time.time()

        t_fuse_start = time.time()
        topk_df = MultiRecallFusion.fuse_lazy_weighted_rrf_df(
            lazy_frames, limit=RECALL_CANDIDATE_LIMIT)
        t_fuse_end = time.time()

        del lazy_frames

        t_write_start = time.time()
        if topk_df.height > 0:
            cand_path = str(tmpdir / f"cand_{chunk_idx:05d}.parquet")
            topk_df.select([
                pl.col("user_id").alias("customer_id"),
                pl.col("article_id").alias("article_ids"),
            ]).write_parquet(cand_path)
            cand_parts.append(cand_path)

            meta_path_tmp = str(tmpdir / f"meta_{chunk_idx:05d}.parquet")
            topk_df.select([
                pl.col("user_id").alias("customer_id"),
                pl.col("article_id"),
                pl.col("best_ch").alias("channel"),
                pl.col("best_ch_rank").alias("channel_rank"),
            ]).explode(["article_id", "channel", "channel_rank"]).with_columns(
                pl.int_range(0, pl.len()).over("customer_id").alias("rank"),
            ).write_parquet(meta_path_tmp)
            meta_parts.append(meta_path_tmp)
        t_write_end = time.time()

        del topk_df
        gc.collect()

        mem_now = rss_mb()
        if mem_now > peak_mem:
            peak_mem = mem_now

        chunk_timing = {
            "chunk": chunk_idx,
            "users": len(chunk),
            "prep_s": round(t_prep_end - t_prep_start, 2),
            "fuse_s": round(t_fuse_end - t_fuse_start, 2),
            "write_s": round(t_write_end - t_write_start, 2),
            "total_s": round(t_write_end - t_prep_start, 2),
            "rss_mb": round(mem_now, 1),
        }
        timings.append(chunk_timing)
        print(f"    prep={chunk_timing['prep_s']:.1f}s fuse={chunk_timing['fuse_s']:.1f}s "
              f"write={chunk_timing['write_s']:.1f}s mem={chunk_timing['rss_mb']:.0f}MB", flush=True)

    cands_final = direct_dir / "recall_cands.parquet"
    meta_final = direct_dir / "recall_meta.parquet"
    if cand_parts:
        pl.scan_parquet(cand_parts).sink_parquet(str(cands_final), compression="zstd")
    if meta_parts:
        pl.scan_parquet(meta_parts).sink_parquet(str(meta_final), compression="zstd")

    import shutil
    shutil.rmtree(str(tmpdir), ignore_errors=True)

    total_time = time.time() - t_start
    report = {
        "phase": "direct",
        "chunks": total_chunks,
        "total_time_s": round(total_time, 1),
        "peak_rss_mb": round(peak_mem, 1),
        "chunk_timings": timings,
        "avg_prep_s": round(sum(t["prep_s"] for t in timings) / len(timings), 2),
        "avg_fuse_s": round(sum(t["fuse_s"] for t in timings) / len(timings), 2),
        "avg_write_s": round(sum(t["write_s"] for t in timings) / len(timings), 2),
        "avg_total_s": round(sum(t["total_s"] for t in timings) / len(timings), 2),
    }
    report_path = direct_dir / "timing.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\nDirect 完成: {total_time:.0f}s, peak RSS={peak_mem:.0f}MB")
    print(f"平均每 chunk: prep={report['avg_prep_s']:.1f}s fuse={report['avg_fuse_s']:.1f}s "
          f"write={report['avg_write_s']:.1f}s")

    baseline_cands = BENCH_DIR / "recall_cands.parquet"
    if baseline_cands.exists():
        bl = pl.read_parquet(baseline_cands).sort("customer_id")
        cl = pl.read_parquet(cands_final).sort("customer_id")
        match = bl.equals(cl)
        print(f"Correctness vs baseline: {'PASS' if match else 'FAIL'}")
        report["correctness"] = "PASS" if match else "FAIL"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--chunks", type=int, default=20)
    p.add_argument("--phase", choices=["baseline", "lazy", "rowgroup", "direct"], default="baseline")
    args = p.parse_args()

    if args.phase == "baseline":
        run_baseline(args.chunks)
    elif args.phase == "lazy":
        run_lazy(args.chunks)
    elif args.phase == "direct":
        run_direct(args.chunks)
    else:
        print(f"Phase '{args.phase}' 尚未实现")
