"""
预测管线性能基准测试。
用法: python scripts/bench_predict.py [--chunks 10] [--phase baseline|bpr|preload|visual|post]
"""
import os, sys, time, gc, json, pathlib, argparse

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
from hm_recommender.pipeline import Pipeline, _add_freq_interactions
from hm_recommender.config import RECALL_CANDIDATE_LIMIT

BASE_OUTPUT = pathlib.Path(__file__).parent.parent / "output"
BASELINE_DIR = BASE_OUTPUT / "bench_predict_baseline"

PHASE_DIRS = {
    "baseline": BASELINE_DIR,
    "bpr": BASE_OUTPUT / "bench_predict_bpr",
    "preload": BASE_OUTPUT / "bench_predict_preload",
    "visual": BASE_OUTPUT / "bench_predict_visual",
    "post": BASE_OUTPUT / "bench_predict_post",
}


def run_phase(phase: str, n_chunks: int = 10):
    """运行一个优化 phase 并计时。"""
    cache = CacheLayout.submission()
    ctx = DataContext(cache_layout=cache)
    pipeline = Pipeline(ctx)

    trending, fusion = pipeline._predict_common()
    feat_builder = pipeline._feat_builder
    ranker = pipeline._ranker

    bpr_cache_dir = os.path.join(cache.feat_store_dir, "bpr")
    if not os.path.isdir(bpr_cache_dir):
        bpr_cache_dir = None

    all_users_raw = pl.scan_parquet(
        os.path.join(cache.recall_cache_dir, "recall_cands.parquet")
    ).select("customer_id").unique().collect()["customer_id"].to_list()
    all_users = sorted(int(u) for u in all_users_raw)
    n_total = len(all_users)
    print(f"Phase: {phase} | 总用户: {n_total:,}")

    CHUNK_USERS = 6000
    total_chunks = min(n_chunks, (n_total + CHUNK_USERS - 1) // CHUNK_USERS)

    import tempfile, shutil
    sub_tmpdir = tempfile.mkdtemp()
    sub_part_paths = []

    timings = []
    t_start = time.time()
    peak_mem = 0.0
    pos = 0

    for ci in range(total_chunks):
        chunk_end = min(pos + CHUNK_USERS, n_total)
        chunk = all_users[pos:chunk_end]
        print(f"  chunk {ci}/{total_chunks} ({len(chunk)} users)...", flush=True)

        t0 = time.time()
        channel_results = fusion.recall_channels_separately(chunk, parallel=True)
        t_recall = time.time()

        cands = fusion.fuse_channel_results(channel_results, chunk)
        recall_meta = fusion.get_all_recall_meta(user_ids=chunk)
        del channel_results
        t_fusion = time.time()

        pairs = cands
        del cands
        if len(pairs) == 0:
            pos = chunk_end
            continue

        feats = feat_builder.build_pair_features(pairs, recall_meta=recall_meta)
        if bpr_cache_dir is not None:
            from hm_recommender.bpr_feature import compute_bpr_column
            t_bpr0 = time.time()
            feats = feats.with_columns(compute_bpr_column(pairs, bpr_cache_dir))
            t_bpr = time.time()
        else:
            t_bpr0 = t_bpr = t_fusion
        feats = _add_freq_interactions(feats)
        t_feat = time.time()

        scores = ranker.predict_proba(feats)
        pairs = pairs.with_columns(pl.Series("_score", scores))
        del feats, scores
        t_lgbm = time.time()

        submission_df = (
            pairs
            .with_columns(
                pl.col("_score").rank(descending=True)
                .over(partition_by="customer_id").alias("rank")
            )
            .filter(pl.col("rank") <= 12)
            .sort(["customer_id", "rank"])
            .group_by("customer_id")
            .agg([
                pl.col("article_id").cast(pl.Utf8).str.pad_start(10, "0")
                .str.join(" ").alias("prediction"),
            ])
        )
        part_path = os.path.join(sub_tmpdir, f"sub_{ci:05d}.parquet")
        submission_df.select(["customer_id", "prediction"]).write_parquet(part_path)
        sub_part_paths.append(part_path)
        n_pairs = len(pairs)
        del pairs, submission_df
        gc.collect()
        t_write = time.time()

        pos = chunk_end

        mem_now = rss_mb()
        if mem_now > peak_mem:
            peak_mem = mem_now

        chunk_timing = {
            "chunk": ci, "users": len(chunk), "pairs": n_pairs,
            "prep_s": round(t_fusion - t0, 3),
            "feat_s": round(t_feat - t_fusion, 3),
            "feat_main_s": round(t_bpr0 - t_fusion, 3),
            "bpr_s": round(t_bpr - t_bpr0, 3),
            "feat_tail_s": round(t_feat - t_bpr, 3),
            "lgbm_s": round(t_lgbm - t_feat, 3),
            "write_s": round(t_write - t_lgbm, 3),
            "total_s": round(t_write - t0, 3),
            "rss_mb": round(mem_now, 1),
        }
        timings.append(chunk_timing)
        print(f"    prep={chunk_timing['prep_s']:.1f}s feat={chunk_timing['feat_s']:.1f}s "
              f"(bpr={chunk_timing['bpr_s']:.1f}s) lgbm={chunk_timing['lgbm_s']:.1f}s "
              f"write={chunk_timing['write_s']:.1f}s mem={chunk_timing['rss_mb']:.0f}MB", flush=True)

    t_post0 = time.time()
    if sub_part_paths:
        final_df = pl.scan_parquet(sub_part_paths).collect()
        submissions = final_df.to_dicts()
    else:
        submissions = []
    t_post = time.time()

    total_time = time.time() - t_start
    avg = lambda key: round(sum(t[key] for t in timings) / len(timings), 3) if timings else 0

    report = {
        "phase": phase,
        "chunks": total_chunks,
        "total_time_s": round(total_time, 1),
        "post_s": round(t_post - t_post0, 3),
        "peak_rss_mb": round(peak_mem, 1),
        "chunk_timings": timings,
        "avg_prep_s": avg("prep_s"), "avg_feat_s": avg("feat_s"),
        "avg_feat_main_s": avg("feat_main_s"), "avg_bpr_s": avg("bpr_s"),
        "avg_lgbm_s": avg("lgbm_s"), "avg_write_s": avg("write_s"),
        "avg_total_s": avg("total_s"),
    }

    out_dir = PHASE_DIRS[phase]
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "timing.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    sub_path = out_dir / "Submission.parquet"
    if sub_part_paths:
        pl.scan_parquet(sub_part_paths).sink_parquet(str(sub_path), compression="zstd")
    shutil.rmtree(sub_tmpdir, ignore_errors=True)

    # 与 baseline 对比
    baseline_sub = BASELINE_DIR / "Submission.parquet"
    if baseline_sub.exists() and phase != "baseline":
        bl = pl.read_parquet(baseline_sub).sort("customer_id")
        cl = pl.read_parquet(sub_path).sort("customer_id")
        if bl.shape == cl.shape:
            match = bl.equals(cl)
        else:
            match = False
        print(f"Correctness vs baseline: {'PASS' if match else 'FAIL'}")
        report["correctness"] = "PASS" if match else "FAIL"
        with open(out_dir / "timing.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    # 与 baseline 对比时间
    baseline_timing = BASELINE_DIR / "timing.json"
    if baseline_timing.exists() and phase != "baseline":
        with open(baseline_timing) as f:
            bl_report = json.load(f)
        delta = total_time - bl_report["total_time_s"]
        print(f"\n{phase} vs baseline: {total_time:.0f}s vs {bl_report['total_time_s']:.0f}s "
              f"({delta:+.0f}s, {100*delta/bl_report['total_time_s']:+.1f}%)")
        print(f"BPR avg: {report['avg_bpr_s']:.1f}s vs {bl_report['avg_bpr_s']:.1f}s "
              f"({report['avg_bpr_s']-bl_report['avg_bpr_s']:+.1f}s)")

    print(f"\nPhase '{phase}' 完成: {total_time:.0f}s, peak RSS={peak_mem:.0f}MB")
    print(f"平均每 chunk: prep={report['avg_prep_s']:.1f}s feat={report['avg_feat_s']:.1f}s "
          f"(bpr={report['avg_bpr_s']:.1f}s) lgbm={report['avg_lgbm_s']:.1f}s")
    print(f"结果已保存: {out_dir}")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--chunks", type=int, default=3)
    p.add_argument("--phase", choices=["baseline", "bpr", "preload", "visual", "post"], default="baseline")
    args = p.parse_args()
    run_phase(args.phase, args.chunks)
