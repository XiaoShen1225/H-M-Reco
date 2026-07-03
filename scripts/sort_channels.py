"""对 8 个原始通道 parquet 按 ["user_id", "rank"] 原地排序，保证 predicate pushdown 效率

用法: python scripts/sort_channels.py --cutoff 0      # 单个窗口
      python scripts/sort_channels.py --submit         # 提交模式 (cache_full/)
"""

import sys, os, time, pathlib, tempfile, shutil, argparse

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
from hm_recommender.cache import CacheLayout
from hm_recommender.experiment import ChannelRegistry
import polars as pl

p = argparse.ArgumentParser()
p.add_argument("--cutoff", "-c", type=int, default=None, help="窗口天数 (默认 0)")
p.add_argument("--submit", action="store_true", help="提交模式 (cache_full/)")
args = p.parse_args()

if args.submit:
    layout = CacheLayout.submission()
elif args.cutoff is not None:
    layout = CacheLayout.from_window(args.cutoff)
else:
    layout = CacheLayout.from_window(0)
ch_dir = layout.channel_cache_dir
channels = ChannelRegistry().enabled_names()

print(f"模式: {'cache_full' if args.submit else layout.cache_dir}, 通道: {channels}\n")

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
