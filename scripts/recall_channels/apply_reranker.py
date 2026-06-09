"""
应用通道内重排器 — 加载训练好的 LightGBM 模型，重排通道 parquet

用法: python scripts/recall_channels/apply_reranker.py [--channel rule] [--all] [--full]

性能规范: 遵循 hm-performance-rules (规则 #9, #10, #11)
  - 规则 #9: 禁止 .to_list() 大列 → categorical + to_physical()
  - 规则 #10: 禁止 Polars 字符串列排序 → numpy lexsort
  - 规则 #11: 大表 join 分批 → lazy scan + slice + batch collect
"""
import sys, os, gc, time
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.config import get_cache_dirs
from hm_recommender.data.loader import load_data
from hm_recommender.experiment import ChannelRegistry
from datetime import timedelta
import polars as pl
import numpy as np
import pickle

BATCH_SIZE = 300_000

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--channel", "-c", default=None, help="单个通道名")
parser.add_argument("--all", action="store_true", help="全部活跃通道")
parser.add_argument("--full", action="store_true", help="生产模式: 操作 cache_full/")
args = parser.parse_args()

cache_dir = get_cache_dirs(full=args.full)
CHANNEL_CACHE = cache_dir["channel_cache_dir"]
MODEL_DIR = os.path.join(cache_dir["channel_state_dir"], "reranker")

ALL_CHANNELS = ChannelRegistry().enabled_names()

if args.all:
    channels = ALL_CHANNELS
elif args.channel:
    channels = [args.channel]
else:
    print("请指定 --channel <name> 或 --all")
    sys.exit(1)

# ═══════════════════════════════════════════════
# 1. 构建特征查找表（Polars DF，保留在内存 — 仅 ~100K+137万行）
# ═══════════════════════════════════════════════
print("加载数据 ...")
articles, customers, trans = load_data()
md = trans["t_dat"].max()
v_start = md - timedelta(days=7)
history = trans.filter(pl.col("t_dat") < v_start)
del trans, customers; gc.collect()
print(f"  history: {len(history):,}")

print("构建特征查找表 ...")
t0 = time.time()
global_avg_price = history["price"].mean()

# ── 商品特征表 (105K 行, ~10 列) ──
item_pop_df = history["article_id"].value_counts().rename({"count": "global_pop"})
item_price_df = history.group_by("article_id").agg([
    pl.col("price").median().alias("median_price"),
    pl.col("t_dat").min().alias("first_txn"),
    pl.col("t_dat").max().alias("last_txn"),
])
recent_start = md - timedelta(days=30)
recent_pop_df = (history
    .filter(pl.col("t_dat") >= recent_start)["article_id"]
    .value_counts().rename({"count": "recent_pop"}))

item_features = (articles
    .select(["article_id", "product_type_name", "index_group_name", "colour_group_name"])
    .join(item_pop_df, on="article_id", how="left")
    .join(recent_pop_df, on="article_id", how="left")
    .join(item_price_df, on="article_id", how="left")
    .with_columns([
        pl.col("global_pop").fill_null(1),
        pl.col("recent_pop").fill_null(0),
        pl.col("median_price").fill_null(global_avg_price),
        pl.col("first_txn").fill_null(md),
        pl.col("last_txn").fill_null(md),
    ])
)
del item_pop_df, recent_pop_df, item_price_df; gc.collect()

# 品类内热度排名
type_rank_df = (item_features
    .sort(["product_type_name", "global_pop"], descending=[False, True])
    .with_columns(pl.arange(1, pl.len() + 1).over("product_type_name").alias("item_type_rank"))
    .select(["article_id", "product_type_name", "item_type_rank"])
)
item_features = item_features.join(type_rank_df, on=["article_id", "product_type_name"])
del type_rank_df; gc.collect()

# 只保留 join 需要的列，统一类型
item_lookup = item_features.select([
    pl.col("article_id").cast(pl.Int64),
    "global_pop", "recent_pop", "median_price", "first_txn", "last_txn",
    "product_type_name", "index_group_name", "colour_group_name", "item_type_rank",
])
del item_features; gc.collect()
print(f"  item_lookup: {item_lookup.height:,} 行")

# ── 用户特征表（全量 137万 → 后续按需过滤） ──
user_hist_agg = history.group_by("customer_id").agg([
    pl.col("article_id").count().alias("buy_count"),
    pl.col("t_dat").min().alias("first_date"),
    pl.col("t_dat").max().alias("last_date"),
    pl.col("price").mean().alias("avg_price"),
    pl.col("article_id").n_unique().alias("unique_items"),
])

user_features = user_hist_agg.with_columns([
    pl.col("customer_id").cast(pl.Utf8),
    ((pl.col("last_date") - pl.col("first_date")).dt.total_days().clip(0, 365)).alias("active_days"),
    pl.col("buy_count").cast(pl.Int32),
    pl.col("unique_items").cast(pl.Int32),
    pl.col("avg_price").fill_null(global_avg_price),
]).select(["customer_id", "buy_count", "active_days", "avg_price", "unique_items"])
del user_hist_agg; gc.collect()

# 用户品类偏好
user_type_hist = (history
    .select(["customer_id", "article_id"])
    .join(articles.select(["article_id", "product_type_name"]), on="article_id")
    .with_columns(pl.col("customer_id").cast(pl.Utf8))
)
user_type_counts = user_type_hist.group_by(
    ["customer_id", "product_type_name"]
).agg(pl.len().alias("cnt"))
del user_type_hist; gc.collect()

user_total = user_type_counts.group_by("customer_id").agg(pl.col("cnt").sum().alias("total_cnt"))
user_type_pref = (user_type_counts
    .join(user_total, on="customer_id")
    .with_columns((pl.col("cnt") / pl.col("total_cnt")).alias("affinity"))
    .sort(["customer_id", "cnt"], descending=[False, True])
    .group_by("customer_id")
    .agg([
        pl.col("product_type_name").head(5).alias("top_types"),
        pl.col("affinity").head(5).alias("top_affinities"),
    ])
)
del user_type_counts, user_total; gc.collect()

user_features = user_features.join(user_type_pref, on="customer_id", how="left")
del user_type_pref; gc.collect()

# 只保留 join 需要的列
user_lookup = user_features.select([
    pl.col("customer_id").cast(pl.Utf8),
    "buy_count", "active_days", "avg_price", "unique_items",
    "top_types", "top_affinities",
])
del user_features; gc.collect()
print(f"  user_lookup: {user_lookup.height:,} 行")
print(f"  准备完成 ({time.time()-t0:.0f}s)")

# ═══════════════════════════════════════════════
# 2. 逐通道重排（并行，规则 #11: lazy scan + 分批 join）
# ═══════════════════════════════════════════════

def _rerank_one_channel(ch, item_lookup, user_lookup, model_dir, channel_cache,
                         default_us, md_ns_int, main_groups, basic_colours, batch_size):
    """重排单个通道 parquet，返回 (ch, msg)。"""
    model_path = os.path.join(model_dir, f"{ch}_reranker_v2.pkl")
    if not os.path.exists(model_path):
        return ch, f"跳过: 模型不存在 ({model_path})"
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    parquet_path = os.path.join(channel_cache, f"{ch}.parquet")
    if not os.path.exists(parquet_path):
        return ch, f"跳过: parquet 不存在 ({parquet_path})"

    backup_path = parquet_path.replace(".parquet", "_orig.parquet")
    if os.path.exists(backup_path):
        return ch, "跳过: 已重排 (备份存在)"

    t0 = time.time()

    # ── 规则 #9: 用 categorical 获取 int uid ──
    df_meta = pl.read_parquet(parquet_path).select(["user_id", "article_id"])
    uid_cat = df_meta["user_id"].cast(pl.Categorical)
    cat_to_str = dict(zip(
        uid_cat.to_physical().unique(maintain_order=True).to_list(),
        uid_cat.cat.get_categories(),
    ))
    n_total = df_meta.height
    n_users = len(cat_to_str)

    uid_ints = uid_cat.to_physical().to_numpy().astype(np.int32)
    aids_all = df_meta["article_id"].to_numpy().astype(np.int32)
    del df_meta, uid_cat; gc.collect()

    lazy = pl.scan_parquet(parquet_path)

    # ── 规则 #11: lazy scan + slice → 分批 join + 特征 + 预测 ──
    # 断点续传: scores 用 memmap 落盘，每 batch 保存 checkpoint
    ckpt_path = parquet_path.replace(".parquet", "_scores.dat")
    ckpt_batch_path = parquet_path.replace(".parquet", "_ckpt.txt")
    n_batches = (n_total + batch_size - 1) // batch_size

    start_batch = 0
    if os.path.exists(ckpt_path) and os.path.exists(ckpt_batch_path):
        with open(ckpt_batch_path) as f:
            start_batch = int(f.read().strip()) + 1
        all_scores = np.memmap(ckpt_path, dtype=np.float32, mode='r+', shape=(n_total,))
        print(f"  [{ch}] 断点续传: batch {start_batch+1}/{n_batches}")
    else:
        all_scores = np.memmap(ckpt_path, dtype=np.float32, mode='w+', shape=(n_total,))

    for b in range(start_batch, n_batches):
        start = b * batch_size
        end = min(start + batch_size, n_total)

        batch = lazy.slice(start, end - start).collect()
        batch = batch.with_columns([
            pl.col("user_id").cast(pl.Utf8),
            pl.col("article_id").cast(pl.Int64),
        ])

        batch = (batch
            .join(item_lookup, on="article_id", how="left")
            .join(user_lookup, left_on="user_id", right_on="customer_id", how="left")
        )

        batch = batch.with_columns([
            pl.col("buy_count").fill_null(default_us["buy_count"]),
            pl.col("active_days").fill_null(default_us["active_days"]),
            pl.col("avg_price").fill_null(default_us["avg_price"]),
            pl.col("unique_items").fill_null(default_us["unique_items"]),
        ])

        n = len(batch)

        rank_arr = batch["rank"].to_numpy().astype(np.float32)
        gpop = batch["global_pop"].to_numpy().astype(np.float32)
        rpop = batch["recent_pop"].to_numpy().astype(np.float32)
        median_p = batch["median_price"].to_numpy().astype(np.float32)
        first_ts = batch["first_txn"].to_numpy().astype(np.int64)
        last_ts = batch["last_txn"].to_numpy().astype(np.int64)
        ptype = batch["product_type_name"].to_numpy()
        idxgrp = batch["index_group_name"].to_numpy()
        colour = batch["colour_group_name"].to_numpy()
        buy_cnt = batch["buy_count"].to_numpy().astype(np.float32)
        active_d = batch["active_days"].to_numpy().astype(np.float32)
        avg_p = batch["avg_price"].to_numpy().astype(np.float32)
        unique_i = batch["unique_items"].to_numpy().astype(np.float32)
        top_types = batch["top_types"].to_numpy()
        top_aff = batch["top_affinities"].to_numpy()
        type_rank_col = batch["item_type_rank"].to_numpy().astype(np.float32)

        feats = np.empty((n, 19), dtype=np.float32)

        feats[:, 0] = rank_arr / 300.0
        feats[:, 1] = 1.0 / (rank_arr + 1)
        feats[:, 2] = np.log1p(gpop)
        feats[:, 3] = np.log1p(rpop)
        trend_ratio = np.divide(rpop, np.maximum(gpop, 1))
        feats[:, 4] = trend_ratio

        days_scale = np.float64(1.0 / 86400_000_000_000)
        item_age = np.minimum((md_ns_int - first_ts) * days_scale, 365).astype(np.float32)
        item_rec = np.minimum((md_ns_int - last_ts) * days_scale, 365).astype(np.float32)
        feats[:, 5] = item_age
        feats[:, 6] = item_rec

        feats[:, 7] = np.log1p(buy_cnt)
        feats[:, 8] = np.log1p(unique_i)
        feats[:, 9] = np.minimum(active_d, 365)
        feats[:, 16] = np.log1p(np.maximum(avg_p, 1))

        u_price = np.maximum(avg_p, 1)
        price_ratio = np.divide(median_p, np.maximum(u_price, 1e-6))
        feats[:, 15] = 1.0 / (1.0 + np.abs(np.log(np.maximum(price_ratio, 1e-6))))

        feats[:, 13] = np.array([g in main_groups for g in idxgrp], dtype=np.float32)
        feats[:, 14] = np.array([c in basic_colours for c in colour], dtype=np.float32)
        feats[:, 17] = 1.0 / np.maximum(type_rank_col, 1)

        for i in range(n):
            p = ptype[i] if ptype[i] is not None else ""
            tt = list(top_types[i]) if top_types[i] is not None else []
            if p in tt:
                feats[i, 10] = 1.0
                pos = tt.index(p)
                feats[i, 11] = pos + 1.0
                aff_list = list(top_aff[i]) if top_aff[i] is not None else []
                feats[i, 12] = aff_list[pos] if pos < len(aff_list) else 0.0
            else:
                feats[i, 10] = 0.0
                feats[i, 11] = 6.0
                feats[i, 12] = 0.0
            feats[i, 18] = trend_ratio[i] * feats[i, 10]

        all_scores[start:end] = model.predict_proba(feats)[:, 1]
        all_scores.flush()
        with open(ckpt_batch_path, 'w') as f:
            f.write(str(b))

        del batch, feats; gc.collect()

    # ── 规则 #9 + #10: int uid + numpy lexsort ──
    sort_idx = np.lexsort((aids_all, -all_scores.astype(np.float64), uid_ints))
    sorted_uid_ints = uid_ints[sort_idx]
    sorted_aids = aids_all[sort_idx]
    del uid_ints, aids_all, sort_idx; gc.collect()

    new_ranks = np.empty(n_total, dtype=np.int32)
    run_start = 0
    for i in range(1, n_total + 1):
        if i == n_total or sorted_uid_ints[i] != sorted_uid_ints[run_start]:
            new_ranks[run_start:i] = np.arange(0, i - run_start, dtype=np.int32)
            run_start = i

    sorted_uids = [cat_to_str[i] for i in sorted_uid_ints]
    del sorted_uid_ints

    # ── 写回 ──
    backup_path = parquet_path.replace(".parquet", "_orig.parquet")
    if not os.path.exists(backup_path):
        os.rename(parquet_path, backup_path)

    out_df = pl.DataFrame({
        "user_id": sorted_uids,
        "article_id": sorted_aids,
        "rank": new_ranks,
    }).with_columns([
        pl.col("article_id").cast(pl.Int32),
        pl.col("rank").cast(pl.Int32),
    ])
    out_df.write_parquet(parquet_path, compression="zstd")

    # 清理断点文件
    for p in [ckpt_path, ckpt_batch_path]:
        if os.path.exists(p):
            os.remove(p)

    del out_df, all_scores, sorted_uids, sorted_aids, new_ranks
    gc.collect()

    elapsed = time.time() - t0
    return ch, f"{n_total:,} 行, {n_users:,} 用户 | {elapsed:.0f}s"


default_us = {
    "buy_count": 1, "active_days": 0, "avg_price": global_avg_price, "unique_items": 1,
    "top_types": [], "top_affinities": [],
}
md_ns_int = np.datetime64(md, 'ns').astype(np.int64)
main_groups = {"Ladieswear", "Menswear", "Baby/Children", "Divided"}
basic_colours = {"Black", "White", "Grey", "Navy", "Blue"}

from concurrent.futures import ThreadPoolExecutor, as_completed

print(f"\n并行重排 {len(channels)} 个通道 ...")
with ThreadPoolExecutor(max_workers=min(len(channels), 8)) as ex:
    futures = {
        ex.submit(_rerank_one_channel, ch, item_lookup, user_lookup,
                  MODEL_DIR, CHANNEL_CACHE, default_us, md_ns_int,
                  main_groups, basic_colours, BATCH_SIZE): ch
        for ch in channels
    }
    for f in as_completed(futures):
        ch, msg = f.result()
        print(f"  [{ch}] {msg}")

print(f"\n全部完成 ({time.time()-t0:.0f}s)")
