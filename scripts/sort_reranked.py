"""对已有 _reranked.parquet 按 ["user_id", "rank"] 原地排序，保证 predicate pushdown 效率"""
import sys, os, time, pathlib, tempfile, shutil

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
from hm_recommender.config import get_cache_dirs
import polars as pl

cache_dirs = get_cache_dirs(full=True)
ch_dir = cache_dirs["channel_cache_dir"]

files = sorted(pathlib.Path(ch_dir).glob("*_reranked.parquet"))
print(f"找到 {len(files)} 个 _reranked.parquet")

for fpath in files:
    t0 = time.time()
    size_mb = fpath.stat().st_size / 1e6
    print(f"\n{fpath.name} ({size_mb:.0f} MB) ...", flush=True)

    tmp_path = str(fpath) + ".tmp"
    try:
        pl.scan_parquet(str(fpath)).sort(["user_id", "rank"]).sink_parquet(
            tmp_path, compression="zstd")
        shutil.move(tmp_path, str(fpath))
        print(f"  完成 ({time.time()-t0:.0f}s)", flush=True)
    except Exception as e:
        pathlib.Path(tmp_path).unlink(missing_ok=True)
        print(f"  失败: {e}")
        sys.exit(1)

print(f"\n全部完成")
