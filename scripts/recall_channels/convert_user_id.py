"""
将通道 parquet 的 user_id 从 string 转为 int32，保存映射供后续环节使用

用法: python scripts/recall_channels/convert_user_id.py [--full]

前置: 通道 parquet 已由 run_recall.py 生成（user_id 为 string）
产出: 通道 parquet 中 user_id 变为 int32，映射保存为 user_id_map.json
"""
import sys, os, time, json, gc, argparse

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, "src"))

import polars as pl
import numpy as np
from hm_recommender.config import get_cache_dirs, DATA_DIR
from hm_recommender.experiment import ChannelRegistry

parser = argparse.ArgumentParser()
parser.add_argument("--full", action="store_true", help="生产模式: 操作 cache_full/")
args = parser.parse_args()

cache_dir = get_cache_dirs(full=args.full)
CHANNEL_CACHE = cache_dir["channel_cache_dir"]
MAP_JSON = os.path.join(CHANNEL_CACHE, "user_id_map.json")

ALL_CHANNELS = ChannelRegistry().enabled_names()
print(f"目标通道: {ALL_CHANNELS}")

# 检查是否全部已转换
all_done = True
for ch in ALL_CHANNELS:
    parquet_path = os.path.join(CHANNEL_CACHE, f"{ch}.parquet")
    if not os.path.exists(parquet_path):
        continue
    col_type = pl.scan_parquet(parquet_path).collect_schema().get("user_id")
    if col_type != pl.Int32:
        all_done = False
        break
if all_done:
    print("所有通道已是 int32，无需转换。")
    sys.exit(0)

# ═══════════════════════════════════════════════
# Step 1: 从 customers 表获取全量用户 ID
# ═══════════════════════════════════════════════
print("加载 customers 表 ...")
all_uids = pl.read_csv(os.path.join(DATA_DIR, "customers.csv")).select("customer_id").to_series()
print(f"  全量用户: {len(all_uids):,}")

# ═══════════════════════════════════════════════
# Step 2: 构建 int32 双向映射
# ═══════════════════════════════════════════════
uid_cat = all_uids.cast(pl.Categorical)
n_users = len(uid_cat)
int_to_str = dict(zip(
    uid_cat.to_physical().to_numpy().astype(np.int32),
    uid_cat.cat.get_categories(),
))
str_to_int = {v: k for k, v in int_to_str.items()}
print(f"\n全局唯一用户: {n_users:,}")

with open(MAP_JSON, "w") as f:
    json.dump({str(k): v for k, v in int_to_str.items()}, f)
print(f"映射(JSON)已保存: {MAP_JSON}")

# 构建并保存 Parquet 版映射 (供其他脚本直接用 Polars 加载)
uid_map = pl.DataFrame({
    "user_id": uid_cat.cat.get_categories(),
    "user_int": pl.Series("user_int", range(n_users), dtype=pl.Int32),
})
MAP_PARQUET = os.path.join(CHANNEL_CACHE, "user_id_map.parquet")
uid_map.write_parquet(MAP_PARQUET)
print(f"映射(Parquet)已保存: {MAP_PARQUET}")
del all_uids, uid_cat; gc.collect()

# ═══════════════════════════════════════════════
# Step 3: 逐通道转换 (lazy sink，内存恒定)
# ═══════════════════════════════════════════════
print(f"\n转换 {len(ALL_CHANNELS)} 个通道 ...")
for ch in ALL_CHANNELS:
    parquet_path = os.path.join(CHANNEL_CACHE, f"{ch}.parquet")
    if not os.path.exists(parquet_path):
        continue
    col_type = pl.scan_parquet(parquet_path).collect_schema().get("user_id")
    if col_type == pl.Int32:
        continue

    # 处理 apply_reranker 可能遗留的 _orig 备份
    orig_backup = parquet_path.replace(".parquet", "_orig.parquet")
    str_backup = parquet_path.replace(".parquet", "_str.parquet")

    if os.path.exists(str_backup):
        print(f"  [{ch}] 跳过: _str 备份已存在")
        continue

    t0 = time.time()

    # 备份原始 string 版本
    if os.path.exists(orig_backup):
        # apply_reranker 已备份原始文件，从 _orig 转换
        os.rename(parquet_path, parquet_path.replace(".parquet", "_reranked_str.parquet"))
        os.rename(orig_backup, parquet_path.replace(".parquet", "_working.parquet"))
        src_path = parquet_path.replace(".parquet", "_working.parquet")
    else:
        # 当前文件就是原始，备份后转换
        os.rename(parquet_path, str_backup)
        src_path = str_backup

    try:
        (
            pl.scan_parquet(src_path)
            .join(uid_map.lazy(), on="user_id")
            .drop("user_id")
            .rename({"user_int": "user_id"})
            .select(["user_id", "article_id", "rank"])
            .sink_parquet(parquet_path, compression="zstd")
        )
    except Exception:
        # 恢复原始文件
        if os.path.exists(parquet_path):
            os.remove(parquet_path)
        os.rename(src_path, parquet_path)
        raise

    # 清理临时文件
    if os.path.exists(src_path) and src_path != str_backup:
        os.remove(src_path)

    elapsed = time.time() - t0
    n_rows = pl.scan_parquet(parquet_path).select(pl.len()).collect().item()
    print(f"  [{ch}] {n_rows:,} 行, {elapsed:.0f}s")

print("\n完成")
