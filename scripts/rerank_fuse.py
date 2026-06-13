"""
合并重排+融合 — 单进程 8 通道并行 rerank → 实时 chunk 级 RRF 融合

用法:
    python scripts/rerank_fuse.py              # eval 模式
    python scripts/rerank_fuse.py --full       # 生产模式
    python scripts/rerank_fuse.py --full -f    # 强制覆盖已有缓存

设计:
  Phase 1: 8 线程并行, 每个通道扫描自身 parquet 一次 → 重排 → 按用户 chunk 分割写 part
  Phase 2: 逐 chunk 收集 8 通道 part → RRF 融合 → 写 recall_cands part
  Phase 3: 合并 part → {ch}_reranked.parquet + recall_cands.parquet

  每个通道只扫描一次 (vs 原方案 reranker 扫一次 + fusion 再扫一次),
  融合从内存中的 per-chunk parts 直接计算, 省去 fusion 的独立扫盘。
"""
import sys, os, gc, time, argparse, json, pathlib, warnings, tempfile, shutil
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import polars as pl
import numpy as np
import pickle
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta

from hm_recommender.config import get_cache_dirs, RECALL_CANDIDATE_LIMIT, ensure_output_dir
from hm_recommender.data.loader import load_data, build_user_id_mapping, convert_customer_ids
from hm_recommender.experiment import ChannelRegistry

# ── CLI ──
parser = argparse.ArgumentParser()
parser.add_argument("--full", action="store_true", help="生产模式: 操作 cache_full/")
parser.add_argument("--force", "-f", action="store_true", help="强制覆盖已有 _reranked.parquet")
parser.add_argument("--chunk", type=int, default=50000, help="每 chunk 用户数 (default: 50000)")
args = parser.parse_args()

ensure_output_dir()
cache_dirs = get_cache_dirs(full=args.full)
CH_CACHE = cache_dirs["channel_cache_dir"]
REC_CACHE = cache_dirs["recall_cache_dir"]
MODEL_DIR = os.path.join(cache_dirs["channel_state_dir"], "reranker")
CHUNK_USERS = args.chunk
BATCH_SIZE = 1_000_000  # Polars 行批大小

ENABLED = ChannelRegistry().enabled_names()
WEIGHTS = ChannelRegistry().get_weights()

# ═══════════════════════════════════════════════
# 1. 加载数据 + 构建特征查找表
# ═══════════════════════════════════════════════
t_total = time.time()
print("加载数据 ...")
articles, customers, trans = load_data()
int_to_str, str_to_int = build_user_id_mapping(customers)
trans = convert_customer_ids(trans, str_to_int)
md = trans["t_dat"].max()
v_start = md - timedelta(days=7)
history = trans.filter(pl.col("t_dat") < v_start)
del trans, customers; gc.collect()
print(f"  history: {len(history):,}")

print("构建特征查找表 ...")
t0 = time.time()
global_avg_price = history["price"].mean()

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
    ]))
del item_pop_df, recent_pop_df, item_price_df; gc.collect()

type_rank_df = (item_features
    .sort(["product_type_name", "global_pop"], descending=[False, True])
    .with_columns(pl.arange(1, pl.len() + 1).over("product_type_name").alias("item_type_rank"))
    .select(["article_id", "product_type_name", "item_type_rank"]))
item_features = item_features.join(type_rank_df, on=["article_id", "product_type_name"])
del type_rank_df; gc.collect()

item_lookup = item_features.select([
    pl.col("article_id").cast(pl.Int64),
    "global_pop", "recent_pop", "median_price", "first_txn", "last_txn",
    "product_type_name", "index_group_name", "colour_group_name", "item_type_rank",
])
del item_features; gc.collect()
print(f"  item_lookup: {item_lookup.height:,} 行")

user_hist_agg = history.group_by("customer_id").agg([
    pl.col("article_id").count().alias("buy_count"),
    pl.col("t_dat").min().alias("first_date"),
    pl.col("t_dat").max().alias("last_date"),
    pl.col("price").mean().alias("avg_price"),
    pl.col("article_id").n_unique().alias("unique_items"),
])
user_features = user_hist_agg.with_columns([
    pl.col("customer_id").cast(pl.Int32),
    ((pl.col("last_date") - pl.col("first_date")).dt.total_days().clip(0, 365)).alias("active_days"),
    pl.col("buy_count").cast(pl.Int32),
    pl.col("unique_items").cast(pl.Int32),
    pl.col("avg_price").fill_null(global_avg_price),
]).select(["customer_id", "buy_count", "active_days", "avg_price", "unique_items"])
del user_hist_agg; gc.collect()

user_type_hist = (history
    .select(["customer_id", "article_id"])
    .join(articles.select(["article_id", "product_type_name"]), on="article_id")
    .with_columns(pl.col("customer_id").cast(pl.Int32)))
user_type_counts = user_type_hist.group_by(
    ["customer_id", "product_type_name"]).agg(pl.len().alias("cnt"))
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
    ]))
del user_type_counts, user_total; gc.collect()
user_features = user_features.join(user_type_pref, on="customer_id", how="left")
del user_type_pref; gc.collect()

user_lookup = user_features.select([
    pl.col("customer_id").cast(pl.Int32),
    "buy_count", "active_days", "avg_price", "unique_items",
    "top_types", "top_affinities",
])
del user_features; gc.collect()
print(f"  user_lookup: {user_lookup.height:,} 行 (int32 key)")
print(f"  准备完成 ({time.time()-t0:.0f}s)")

DEFAULT_US = {
    "buy_count": 1, "active_days": 0, "avg_price": global_avg_price, "unique_items": 1,
    "top_types": [], "top_affinities": [],
}
MD_NS_INT = np.datetime64(md, 'ns').astype(np.int64)
MAIN_GROUPS = {"Ladieswear", "Menswear", "Baby/Children", "Divided"}
BASIC_COLOURS = {"Black", "White", "Grey", "Navy", "Blue"}
DAYS_SCALE = np.float64(1.0 / 86400_000_000_000)

# ═══════════════════════════════════════════════
# 2. 加载 reranker 模型
# ═══════════════════════════════════════════════
print("\n加载重排器模型 ...")
models = {}
for ch in ENABLED:
    mp = os.path.join(MODEL_DIR, f"{ch}_reranker_v2.pkl")
    if os.path.exists(mp):
        with open(mp, "rb") as f:
            models[ch] = pickle.load(f)
        print(f"  [{ch}] ✓")
    else:
        print(f"  [{ch}] ✗ 模型不存在: {mp}")
del articles, history; gc.collect()

# ═══════════════════════════════════════════════
# 3. 获取全量用户列表 + chunk 映射
# ═══════════════════════════════════════════════
first_ch = ENABLED[0]
first_ch_path = os.path.join(CH_CACHE, f"{first_ch}.parquet")
all_users_raw = (
    pl.scan_parquet(first_ch_path).select("user_id").unique()
    .collect()["user_id"].to_list())
all_users = sorted(int(u) for u in all_users_raw)
n_chunks = (len(all_users) + CHUNK_USERS - 1) // CHUNK_USERS
print(f"\n全量用户: {len(all_users):,}  → {n_chunks} chunks × ~{CHUNK_USERS}")

# 构建 uid → chunk_idx 快速映射 (numpy searchsorted)
_all_users_arr = np.array(all_users, dtype=np.int32)
_chunk_starts = np.arange(0, len(all_users), CHUNK_USERS, dtype=np.int32)


def _uid_to_chunk(uid_arr):
    """向量化: 将 user_id 数组映射到 chunk 索引。不在 all_users 中的返回 -1。"""
    pos = np.searchsorted(_all_users_arr, uid_arr)
    # searchsorted 返回插入位置, 如果 uid 在列表中, _all_users_arr[pos] == uid
    valid = (pos < len(_all_users_arr)) & (_all_users_arr[pos] == uid_arr)
    ci = np.full(len(uid_arr), -1, dtype=np.int32)
    ci[valid] = pos[valid] // CHUNK_USERS
    return ci


# ═══════════════════════════════════════════════
# 4. 特征工程 (numpy, 复刻 apply_reranker.py)
# ═══════════════════════════════════════════════
def _build_features(batch):
    """构建 19 维 numpy 特征矩阵。batch 已 join item_lookup + user_lookup。"""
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

    item_age = np.minimum((MD_NS_INT - first_ts) * DAYS_SCALE, 365).astype(np.float32)
    item_rec = np.minimum((MD_NS_INT - last_ts) * DAYS_SCALE, 365).astype(np.float32)
    feats[:, 5] = item_age
    feats[:, 6] = item_rec

    feats[:, 7] = np.log1p(buy_cnt)
    feats[:, 8] = np.log1p(unique_i)
    feats[:, 9] = np.minimum(active_d, 365)
    feats[:, 16] = np.log1p(np.maximum(avg_p, 1))

    u_price = np.maximum(avg_p, 1)
    price_ratio = np.divide(median_p, np.maximum(u_price, 1e-6))
    feats[:, 15] = 1.0 / (1.0 + np.abs(np.log(np.maximum(price_ratio, 1e-6))))

    feats[:, 13] = np.array([g in MAIN_GROUPS for g in idxgrp], dtype=np.float32)
    feats[:, 14] = np.array([c in BASIC_COLOURS for c in colour], dtype=np.float32)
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

    return feats


# ═══════════════════════════════════════════════
# 5. Phase 1: 逐通道重排 + 按 chunk 分割写 part (8 并行)
# ═══════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"Phase 1: 并行重排 ({len(models)} 通道) → 按 chunk 写 part")
print(f"{'='*60}")

tmpdir = tempfile.mkdtemp()
# rerank_parts[ch] = {chunk_idx: part_path}
rerank_parts = {ch: {} for ch in models}


def _process_channel_full(ch):
    """扫描通道 parquet 一次 → 重排 → 按用户 chunk 分割 → 写 per-chunk parts。
    返回 (ch, n_rows, elapsed_secs)。"""
    t1 = time.time()
    parquet_path = os.path.join(CH_CACHE, f"{ch}.parquet")
    if not os.path.exists(parquet_path):
        return ch, 0, 0.0, f"parquet 不存在"

    lazy = pl.scan_parquet(parquet_path)
    n_total = lazy.select(pl.len()).collect().item()
    model = models[ch]

    # memmap 中间存储
    ckpt_tmp = tempfile.mkdtemp()
    scores_mmap = np.memmap(os.path.join(ckpt_tmp, "s.dat"), dtype=np.float32, mode='w+', shape=(n_total,))
    uids_mmap = np.memmap(os.path.join(ckpt_tmp, "u.dat"), dtype=np.int32, mode='w+', shape=(n_total,))
    aids_mmap = np.memmap(os.path.join(ckpt_tmp, "a.dat"), dtype=np.int32, mode='w+', shape=(n_total,))

    n_batches = (n_total + BATCH_SIZE - 1) // BATCH_SIZE
    offset = 0
    for b in range(n_batches):
        start = b * BATCH_SIZE
        end = min(start + BATCH_SIZE, n_total)
        batch = lazy.slice(start, end - start).collect()
        batch = batch.with_columns([
            pl.col("user_id").cast(pl.Int32),
            pl.col("article_id").cast(pl.Int64),
        ])

        # join lookup tables
        batch = (batch
            .join(item_lookup, on="article_id", how="left")
            .join(user_lookup, left_on="user_id", right_on="customer_id", how="left"))
        batch = batch.with_columns([
            pl.col("buy_count").fill_null(DEFAULT_US["buy_count"]),
            pl.col("active_days").fill_null(DEFAULT_US["active_days"]),
            pl.col("avg_price").fill_null(DEFAULT_US["avg_price"]),
            pl.col("unique_items").fill_null(DEFAULT_US["unique_items"]),
        ])

        feats = _build_features(batch)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            scores = model.predict_proba(feats)[:, 1]

        n = len(batch)
        scores_mmap[offset:offset + n] = scores.astype(np.float32)
        uids_mmap[offset:offset + n] = batch["user_id"].to_numpy().astype(np.int32)
        aids_mmap[offset:offset + n] = batch["article_id"].to_numpy().astype(np.int32)
        offset += n
        del batch, feats, scores

    # 排序: (user_id, -score)
    order = np.lexsort((-scores_mmap[:offset], uids_mmap[:offset]))
    uids_sorted = uids_mmap[:offset][order]
    aids_sorted = aids_mmap[:offset][order]
    scores_sorted = scores_mmap[:offset][order]
    del order, scores_mmap, uids_mmap, aids_mmap
    shutil.rmtree(ckpt_tmp, ignore_errors=True)

    # 计算 per-user rank
    boundaries = np.concatenate([[0], np.where(np.diff(uids_sorted) != 0)[0] + 1, [len(uids_sorted)]])
    ranks = np.empty(len(uids_sorted), dtype=np.int32)
    for bi in range(len(boundaries) - 1):
        s, e = boundaries[bi], boundaries[bi + 1]
        ranks[s:e] = np.arange(0, e - s, dtype=np.int32)

    # 每个唯一 user → chunk_idx
    unique_uids = uids_sorted[boundaries[:-1]]
    chunk_per_uid = _uid_to_chunk(unique_uids)
    chunk_per_row = np.repeat(chunk_per_uid, np.diff(boundaries))

    # 写 per-chunk parts
    parts = {}
    for ci in range(n_chunks):
        mask = chunk_per_row == ci
        if mask.sum() == 0:
            continue
        part_path = os.path.join(tmpdir, f"{ch}_part_{ci:05d}.parquet")
        pl.DataFrame({
            "user_id": uids_sorted[mask],
            "article_id": aids_sorted[mask],
            "rank": ranks[mask],
            "_score": scores_sorted[mask],
        }).write_parquet(part_path)
        parts[ci] = part_path

    elapsed = time.time() - t1
    return ch, offset, elapsed, "OK", parts


# 启动并行
n_workers = min(len(models), 4)  # 限 4 线程控制内存 (每线程 memmap ~3GB)
with ThreadPoolExecutor(max_workers=n_workers) as ex:
    futures = {ex.submit(_process_channel_full, ch): ch for ch in models}
    for f in as_completed(futures):
        ch, n_rows, elapsed, msg, parts = f.result()
        rerank_parts[ch] = parts
        print(f"  [{ch}] {n_rows:,} 行 → {len(parts)} chunks ({elapsed:.0f}s) {msg}")

# ═══════════════════════════════════════════════
# 6. Phase 2: 逐 chunk RRF 融合 (Polars 分区 group_by + meta)
# ═══════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"Phase 2: 逐 chunk RRF 融合 ({n_chunks} chunks)")
print(f"{'='*60}")

fusion_parts = []
meta_part_paths = []
k_rrf = 60
limit = RECALL_CANDIDATE_LIMIT

# ── 冷启动兜底: 时间衰减 trending (half-life=7天) ──
t_gp = time.time()
from hm_recommender.data.loader import load_data
_, _, full_tx = load_data()
max_date = full_tx["t_dat"].max()
lam = __import__("numpy").log(2) / 7
global_pop = (
    full_tx
    .with_columns(
        ((max_date - pl.col("t_dat")).dt.total_days().cast(pl.Float32) * (-lam)).exp().alias("w"))
    .group_by("article_id").agg(pl.col("w").sum().alias("score"))
    .sort("score", descending=True).head(limit)["article_id"].to_list()
)
global_pop = [int(a) for a in global_pop]
del full_tx
print(f"  全局热门兜底: {len(global_pop)} items ({time.time()-t_gp:.1f}s)")

for ci in range(n_chunks):
    t_c = time.time()
    chunk_users = all_users[ci * CHUNK_USERS: (ci + 1) * CHUNK_USERS]

    # 收集所有通道在此 chunk 的 part → Polars DataFrame
    dfs = []
    for ch in models:
        pp = rerank_parts.get(ch, {}).get(ci)
        if pp and os.path.exists(pp):
            df_ch = pl.read_parquet(pp).select(["user_id", "article_id", "rank"])
            w = WEIGHTS.get(ch, 1)
            df_ch = df_ch.with_columns([
                pl.lit(ch).alias("channel"),
                pl.lit(w, dtype=pl.Float32).alias("weight"),
                (pl.lit(w, dtype=pl.Float32) / (k_rrf + 1 + pl.col("rank").cast(pl.Float32)))
                .alias("rrf_score"),
            ])
            dfs.append(df_ch)

    # RRF 融合 (有通道数据时)
    cands_chunk = {}
    meta_rows = []

    if dfs:
        df = pl.concat(dfs)
        del dfs

        # 按 user_id 分区 group_by（4 分区，避免单次 120M 行 group_by 卡死）
        uids_chunk = df["user_id"].unique().sort()
        if uids_chunk.len() > 0:
            u_min, u_max = uids_chunk.min(), uids_chunk.max()
            N_PARTS = 4
            part_size = max(1, (u_max - u_min + 1) // N_PARTS)
            agg_parts = []
            for p in range(N_PARTS):
                p_min = u_min + p * part_size
                p_max = p_min + part_size - 1 if p < N_PARTS - 1 else u_max
                part = df.filter((pl.col("user_id") >= p_min) & (pl.col("user_id") <= p_max))
                if part.height == 0:
                    continue
                agg = part.group_by(["user_id", "article_id"]).agg([
                    pl.col("rrf_score").sum(),
                    pl.col("channel").gather(pl.col("rank").arg_min()).alias("best_ch"),
                    pl.col("rank").min().alias("best_ch_rank"),
                ])
                agg_parts.append(agg)
            del df

            if agg_parts:
                agg_df = pl.concat(agg_parts).sort(["user_id", "rrf_score"], descending=[False, True])
                del agg_parts
                top_df = agg_df.group_by("user_id").head(limit)
                del agg_df

                for row in top_df.iter_rows(named=True):
                    uid = int(row["user_id"])
                    aid = int(row["article_id"])
                    cands_chunk.setdefault(uid, []).append(aid)
                    meta_rows.append((uid, aid, str(row["best_ch"]), int(row["best_ch_rank"])))
                del top_df

    # 冷启动补全: 不满 300 的用户用全局热门填充
    backfill_users = 0
    for uid in chunk_users:
        existing = cands_chunk.get(uid, [])
        if len(existing) < limit:
            existing_set = set(existing)
            for aid in global_pop:
                if aid not in existing_set:
                    existing.append(aid)
                    existing_set.add(aid)
                    meta_rows.append((uid, aid, "backfill", RECALL_CANDIDATE_LIMIT))
                    if len(existing) >= limit:
                        break
            backfill_users += 1

    # 写 cands part
    if cands_chunk:
        fpart_path = os.path.join(tmpdir, f"fusion_part_{ci:05d}.parquet")
        pl.DataFrame({
            "customer_id": pl.Series(list(cands_chunk.keys()), dtype=pl.Int32),
            "article_ids": list(cands_chunk.values()),
        }).write_parquet(fpart_path)
        fusion_parts.append(fpart_path)

    # 写 meta part
    if meta_rows:
        meta_part_path = os.path.join(tmpdir, f"fusion_meta_{ci:05d}.parquet")
        pl.DataFrame(meta_rows, schema={
            "customer_id": pl.Int32, "article_id": pl.Int32,
            "channel": pl.Utf8, "rank": pl.Int32,
        }, orient="row").sort(["customer_id", "article_id"]).write_parquet(meta_part_path)
        meta_part_paths.append(meta_part_path)

    if (ci + 1) % 5 == 0 or ci == n_chunks - 1:
        bf = f", backfill {backfill_users}" if backfill_users else ""
        print(f"  chunk {ci+1}/{n_chunks} ({len(cands_chunk)} users, "
              f"{len(meta_rows):,} meta{bf}) {time.time()-t_c:.0f}s", flush=True)

    del cands_chunk, meta_rows; gc.collect()

# ═══════════════════════════════════════════════
# 7. Phase 3: 合并 part → 最终 parquet
# ═══════════════════════════════════════════════
print(f"\n{'='*60}")
print("Phase 3: 合并 part → 最终 parquet")
print(f"{'='*60}")
t_merge = time.time()

pathlib.Path(REC_CACHE).mkdir(parents=True, exist_ok=True)

# 合并各通道 _reranked.parquet
for ch in models:
    parts = sorted([p for ci, p in rerank_parts.get(ch, {}).items()])
    if not parts:
        continue
    out_path = os.path.join(CH_CACHE, f"{ch}_reranked.parquet")
    if os.path.exists(out_path) and not args.force:
        print(f"  [{ch}] 跳过 (已存在, 用 -f 覆盖)")
        continue
    pl.scan_parquet(parts).select(["user_id", "article_id", "rank"]).sort(["user_id", "rank"]).sink_parquet(
        out_path, compression="zstd")
    print(f"  [{ch}] → {ch}_reranked.parquet ({len(parts)} parts)")

# 合并 recall_cands.parquet
cands_path = os.path.join(REC_CACHE, "recall_cands.parquet")
if fusion_parts:
    pl.scan_parquet(fusion_parts).sort("customer_id").sink_parquet(cands_path, compression="zstd")
    print(f"  recall_cands.parquet ({len(fusion_parts)} parts)")

# 合并 recall_meta.parquet
meta_path = os.path.join(REC_CACHE, "recall_meta.parquet")
if meta_part_paths:
    pl.scan_parquet(meta_part_paths).sort(["customer_id", "article_id"]).sink_parquet(
        meta_path, compression="zstd")
    print(f"  recall_meta.parquet ({len(meta_part_paths)} parts)")
else:
    pl.DataFrame(schema={"customer_id": pl.Int32, "article_id": pl.Int32,
                         "channel": pl.Utf8, "rank": pl.Int32}).write_parquet(meta_path)

print(f"  合并完成 ({time.time()-t_merge:.0f}s)")

# 清理
shutil.rmtree(tmpdir, ignore_errors=True)

print(f"\n{'='*60}")
print(f"总耗时: {time.time()-t_total:.0f}s")
print(f"产出:")
print(f"  {CH_CACHE}/{{ch}}_reranked.parquet × {len(models)}")
print(f"  {cands_path}")
