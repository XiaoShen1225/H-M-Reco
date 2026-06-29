"""对 8 个原始通道 parquet 按 ["user_id", "rank"] 原地排序，保证 predicate pushdown 效率

用法: python scripts/sort_channels.py [--full]
  --full  操作 cache_full (生产), 默认 cache (评估)
"""

import sys, os, time, pathlib, tempfile, shutil, argparse

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
from hm_recommender.cache import CacheLayout
from hm_recommender.experiment import ChannelRegistry
import polars as pl

p = argparse.ArgumentParser()
p.add_argument("--full", action="store_true", help="操作 cache_full")
args = p.parse_args()

layout = CacheLayout.submission() if args.full else CacheLayout.from_env()
ch_dir = layout.channel_cache_dir
channels = ChannelRegistry().enabled_names()

print(f"模式: {'cache_full' if args.full else layout.cache_dir}, 通道: {channels}\n")

for ch in channels:
    fpath = pathlib.Path(ch_dir) / f"{ch}.parquet"
    if not fpath.exists():
        print(f"  [{ch}] 跳过 (不存在)")
        continue

    t0 = time.time()
    size_mb = fpath.stat().st_size / 1e6
    print(f"  [{ch}] {size_mb:.0f} MB ...", flush=True)

    tmp_path = str(fpath) + ".tmp"
    try:
        pl.scan_parquet(str(fpath)).sort(["user_id", "rank"]).sink_parquet(
            tmp_path, compression="zstd")
        shutil.move(tmp_path, str(fpath))
        print(f"    完成 ({time.time()-t0:.0f}s)", flush=True)
    except Exception as e:
        pathlib.Path(tmp_path).unlink(missing_ok=True)
        print(f"    失败: {e}")
        sys.exit(1)

print(f"\n全部完成")
