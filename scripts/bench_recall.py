"""
召回通道性能基准测试。
用法: python scripts/bench_recall.py [--chunks 3] [--phase baseline|phase_a|phase_b|phase_c]
"""
import os, sys, time, gc, json, pathlib, argparse, shutil, tempfile

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))

import polars as pl
import numpy as np
try:
    import psutil
    _proc = psutil.Process()
    def rss_mb():
        return _proc.memory_info().rss / (1024 * 1024)
except ImportError:
    def rss_mb():
        return 0.0

from hm_recommender.cache import CacheLayout
from hm_recommender.data import DataContext
from hm_recommender.pipeline import Pipeline

BASE_OUTPUT = pathlib.Path(__file__).parent.parent / "output"
BASELINE_DIR = BASE_OUTPUT / "bench_recall_baseline"

PHASE_DIRS = {
    "baseline": BASELINE_DIR,
    "phase_a": BASE_OUTPUT / "bench_recall_phase_a",
    "phase_b": BASE_OUTPUT / "bench_recall_phase_b",
    "phase_c": BASE_OUTPUT / "bench_recall_phase_c",
}


def run_phase(phase: str, n_chunks: int = 3, parallel: bool = False):
    """运行召回基准测试。"""
    cache = CacheLayout.submission()
    ctx = DataContext(cache_layout=cache)
    pipeline = Pipeline(ctx)

    ch_cache_dir, rec_cache_dir, channels_enabled, budgets, _, target_users, channels = \
        pipeline._recall_setup()

    # 仅使用构建成功的通道（某些通道可能因缺少依赖被禁用）
    available = [ch for ch in channels_enabled if ch in channels]
    skipped = [ch for ch in channels_enabled if ch not in channels]
    if skipped:
        print(f"  跳过不可用通道: {skipped}")

    CHUNK_USERS = 20000
    total_users = min(n_chunks * CHUNK_USERS, len(target_users))
    n_chunks = min(n_chunks, total_users // CHUNK_USERS)
    print(f"Phase: {phase} | 用户: {total_users:,} | {n_chunks} chunks × {CHUNK_USERS}")

    # Temp dir for per-channel parquets (needed for fusion step)
    tmpdir = tempfile.mkdtemp()
    ch_tmp = os.path.join(tmpdir, "channels")
    os.makedirs(ch_tmp, exist_ok=True)

    timings = []
    ch_timings = {}  # ch_name → [per_chunk_times]
    peak_mem = 0.0
    t_total_start = time.time()

    # ── 通道阶段 ──
    print(f"\n--- 通道召回 ({len(available)} channels){' [并行]' if parallel else ''} ---")

    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _run_channel(ch_name):
        channel = channels[ch_name]
        budget = budgets.get(ch_name, 300)
        t_ch_start = time.time()
        ch_times = []
        part_paths = []
        for ci in range(n_chunks):
            pos = ci * CHUNK_USERS
            chunk = target_users[pos:pos + CHUNK_USERS]

            t0 = time.time()
            result = channel.recall_many(chunk, k=budget)
            t_recall = time.time()

            rows = []
            for uid in chunk:
                aids = result.get(uid, [])
                for rank, aid in enumerate(aids):
                    rows.append({"user_id": int(uid), "article_id": int(aid), "rank": rank})

            t_build = time.time()
            if rows:
                part_path = os.path.join(ch_tmp, f"{ch_name}_{ci:05d}.parquet")
                pl.DataFrame(rows).write_parquet(part_path)
                part_paths.append(part_path)
            del result, rows
            t_write = time.time()

            ct = {"chunk": ci, "users": len(chunk),
                  "recall_s": round(t_recall - t0, 3),
                  "build_s": round(t_build - t_recall, 3),
                  "write_s": round(t_write - t_build, 3),
                  "total_s": round(t_write - t0, 3)}
            ch_times.append(ct)
            print(f"  {ch_name:20s} chunk {ci}: recall={ct['recall_s']:.1f}s "
                  f"build={ct['build_s']:.1f}s write={ct['write_s']:.1f}s", flush=True)

        ch_total = time.time() - t_ch_start
        print(f"  {ch_name:20s} TOTAL: {ch_total:.1f}s", flush=True)

        # Merge parts into single parquet
        ch_path = os.path.join(ch_tmp, f"{ch_name}.parquet")
        if part_paths:
            pl.scan_parquet(part_paths).sink_parquet(ch_path, compression="zstd")
            for pp in part_paths:
                os.remove(pp)

        avg = lambda key: round(sum(t[key] for t in ch_times) / len(ch_times), 3) if ch_times else 0
        return ch_name, {
            "total_s": round(ch_total, 1),
            "chunks": ch_times,
            "avg_recall_s": avg("recall_s"),
            "avg_build_s": avg("build_s"),
            "avg_write_s": avg("write_s"),
            "avg_total_s": avg("total_s"),
        }

    if parallel:
        n_parallel = min(2, len(available))
        with ThreadPoolExecutor(max_workers=n_parallel) as ex:
            futures = {ex.submit(_run_channel, ch_name): ch_name for ch_name in available}
            for f in as_completed(futures):
                ch_name, ct = f.result()
                ch_timings[ch_name] = ct
                mem_now = rss_mb()
                if mem_now > peak_mem:
                    peak_mem = mem_now
    else:
        for ch_name in available:
            _, ct = _run_channel(ch_name)
            ch_timings[ch_name] = ct
            mem_now = rss_mb()
            if mem_now > peak_mem:
                peak_mem = mem_now

    t_channels_done = time.time()

    # ── 融合阶段 ──
    print(f"\n--- 融合 ---")
    t_fuse_start = time.time()

    from hm_recommender.experiment import ChannelRegistry
    registry = ChannelRegistry()
    weights = registry.get_weights()

    all_users_chunk = target_users[:total_users]
    cand_parts = []
    meta_parts = []

    FUSE_CHUNK = 40000
    for ci in range(0, len(all_users_chunk), FUSE_CHUNK):
        fuse_chunk = all_users_chunk[ci:ci + FUSE_CHUNK]
        lazy_parts = []
        for ch_name in available:
            ch_path = os.path.join(ch_tmp, f"{ch_name}.parquet")
            if os.path.exists(ch_path):
                w = weights.get(ch_name, 1)
                lazy_parts.append(
                    pl.scan_parquet(ch_path)
                    .filter(pl.col("user_id").is_in(fuse_chunk))
                    .with_columns([
                        (pl.lit(w) / (60.0 + 1.0 + pl.col("rank").cast(pl.Float32))).alias("_rrf"),
                        pl.lit(ch_name).alias("_ch"),
                        pl.col("rank").alias("_cr"),
                    ])
                )

        if lazy_parts:
            fused = (
                pl.concat(lazy_parts)
                .group_by(["user_id", "article_id"])
                .agg([
                    pl.col("_rrf").sum(),
                    pl.col("_ch").first(),
                    pl.col("_cr").first(),
                ])
                .sort(["user_id", "_rrf"], descending=[False, True])
                .group_by("user_id")
                .agg([
                    pl.col("article_id").head(500).alias("article_ids"),
                    pl.col("_ch").head(500),
                    pl.col("_cr").head(500),
                ])
                .collect()
            )

            cand_df = fused.select(["user_id", "article_ids"])
            cand_parts.append(cand_df)

            meta_df = (
                fused
                .explode(["article_ids", "_ch", "_cr"])
                .select(
                    pl.col("user_id").alias("customer_id"),
                    pl.col("article_ids").alias("article_id"),
                    pl.col("_ch").alias("channel"),
                    pl.col("_cr").alias("channel_rank"),
                    (pl.col("_cr").rank("ordinal").over("user_id") - 1).alias("rank"),
                )
            )
            meta_parts.append(meta_df)

    if cand_parts:
        cands_df = pl.concat(cand_parts)
        meta_df = pl.concat(meta_parts)
    else:
        cands_df = pl.DataFrame(schema={"user_id": pl.Int32, "article_ids": pl.List(pl.Int32)})
        meta_df = pl.DataFrame(schema={"customer_id": pl.Int32, "article_id": pl.Int32,
                                       "channel": pl.Utf8, "channel_rank": pl.Int32, "rank": pl.Int32})

    t_fuse_done = time.time()
    fuse_time = t_fuse_done - t_fuse_start

    total_time = time.time() - t_total_start

    # ── 汇总报告 ──
    report = {
        "phase": phase,
        "users": total_users,
        "chunks": n_chunks,
        "total_time_s": round(total_time, 1),
        "channels_s": round(t_channels_done - t_total_start, 1),
        "fusion_s": round(fuse_time, 1),
        "peak_rss_mb": round(peak_mem, 1),
        "channel_timings": ch_timings,
    }

    out_dir = PHASE_DIRS[phase]
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "timing.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    cands_df.write_parquet(out_dir / "recall_cands.parquet")
    meta_df.write_parquet(out_dir / "recall_meta.parquet")

    # ── 与 baseline 对比 ──
    if phase != "baseline":
        bl_dir = BASELINE_DIR
        bl_cands = bl_dir / "recall_cands.parquet"
        bl_meta = bl_dir / "recall_meta.parquet"
        if bl_cands.exists():
            bl_c = pl.read_parquet(bl_cands).sort("user_id")
            cl_c = cands_df.sort("user_id")
            if bl_c.shape == cl_c.shape:
                match = bl_c.equals(cl_c)
            else:
                match = False
            print(f"Candidates vs baseline: {'PASS' if match else 'FAIL'} (shapes: {bl_c.shape} vs {cl_c.shape})")
            if not match:
                # Check common users
                common = bl_c.join(cl_c, on="user_id", how="inner")
                diffs = common.filter(
                    pl.col("article_ids") != pl.col("article_ids_right")
                )
                print(f"  Common users: {common.height}, Diffs: {diffs.height}")
            report["correctness"] = "PASS" if match else "FAIL"
            with open(out_dir / "timing.json", "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)

        bl_timing = bl_dir / "timing.json"
        if bl_timing.exists():
            with open(bl_timing) as f:
                bl_report = json.load(f)
            delta = total_time - bl_report["total_time_s"]
            print(f"\n{phase} vs baseline: {total_time:.0f}s vs {bl_report['total_time_s']:.0f}s "
                  f"({delta:+.0f}s, {100*delta/bl_report['total_time_s']:+.1f}%)")

    # Per-channel summary
    print(f"\n--- Summary ---")
    for ch_name, ct in ch_timings.items():
        print(f"  {ch_name:20s}: {ct['total_s']:.0f}s (avg {ct['avg_recall_s']:.1f}s recall + "
              f"{ct['avg_build_s']:.1f}s build + {ct['avg_write_s']:.1f}s write)")
    print(f"  融合: {fuse_time:.0f}s")
    print(f"  总计: {total_time:.0f}s, peak RSS={peak_mem:.0f}MB")
    print(f"结果已保存: {out_dir}")

    shutil.rmtree(tmpdir, ignore_errors=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--chunks", type=int, default=3)
    p.add_argument("--phase", choices=["baseline", "phase_a", "phase_b", "phase_c"], default="baseline")
    p.add_argument("--parallel", action="store_true", help="并行运行通道")
    args = p.parse_args()
    run_phase(args.phase, args.chunks, parallel=args.parallel)
