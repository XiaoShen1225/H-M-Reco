"""BPR 隐语义特征: 将预训练 user/item 因子点积作为 LGBM 特征列

用法:
    from hm_recommender.bpr_feature import add_bpr_score
    df = add_bpr_score(df, layout)  # 自动加载 layout.feat_store_dir/bpr/
"""
import json, pathlib
import numpy as np
import polars as pl

# 模块级缓存：预加载的 BPR 因子 + searchsorted 索引数组，跨 chunk 复用
_cache = None


def _load_bpr_cache(cache_dir):
    """加载 BPR 数据并构建向量化索引（模块级缓存，仅首次加载）。"""
    global _cache
    if _cache is not None:
        return _cache

    if hasattr(cache_dir, "feat_store_dir"):
        cache_dir = pathlib.Path(cache_dir.feat_store_dir, "bpr")
    else:
        cache_dir = pathlib.Path(cache_dir)

    npz_path = cache_dir / "bpr_factors.npz"
    map_path = cache_dir / "bpr_mappings.json"

    if not npz_path.exists() or not map_path.exists():
        _cache = False
        return False

    data = np.load(npz_path)
    user_factors = data["user_factors"]
    item_factors = data["item_factors"]

    with open(map_path) as f:
        mappings = json.load(f)
    uid_to_row = {int(k): v for k, v in mappings["uid_to_row"].items()}
    item_to_idx = {int(k): v for k, v in mappings["item_to_idx"].items()}

    # 构建排序后的 searchsorted 索引数组
    uid_keys = np.array(list(uid_to_row.keys()), dtype=np.int32)
    uid_vals = np.array(list(uid_to_row.values()), dtype=np.int32)
    uid_order = np.argsort(uid_keys)
    uid_keys_sorted = uid_keys[uid_order]
    uid_rows_sorted = uid_vals[uid_order]

    aid_keys = np.array(list(item_to_idx.keys()), dtype=np.int32)
    aid_vals = np.array(list(item_to_idx.values()), dtype=np.int32)
    aid_order = np.argsort(aid_keys)
    aid_keys_sorted = aid_keys[aid_order]
    aid_idxs_sorted = aid_vals[aid_order]

    _cache = {
        "user_factors": user_factors,
        "item_factors": item_factors,
        "uid_keys_sorted": uid_keys_sorted,
        "uid_rows_sorted": uid_rows_sorted,
        "aid_keys_sorted": aid_keys_sorted,
        "aid_idxs_sorted": aid_idxs_sorted,
    }
    return _cache


def compute_bpr_column(df: pl.DataFrame, cache_dir) -> pl.Series:
    """仅返回 bpr_score 列（向量化：searchsorted + batch dot）。

    用法:
        feats = feats.with_columns(compute_bpr_column(pairs, layout))
    """
    c = _load_bpr_cache(cache_dir)
    if c is False:
        return pl.Series("bpr_score", np.zeros(len(df), dtype=np.float32))

    uids = df["customer_id"].to_numpy().astype(np.int32)
    aids = df["article_id"].to_numpy().astype(np.int32)
    n = len(uids)
    scores = np.zeros(n, dtype=np.float32)

    # searchsorted 批量查找 user row
    uid_pos = np.searchsorted(c["uid_keys_sorted"], uids)
    uid_in_range = uid_pos < len(c["uid_keys_sorted"])
    uid_pos_safe = np.where(uid_in_range, uid_pos, 0)
    uid_valid = uid_in_range & (c["uid_keys_sorted"][uid_pos_safe] == uids)
    u_rows = np.full(n, -1, dtype=np.int32)
    u_rows[uid_valid] = c["uid_rows_sorted"][uid_pos_safe[uid_valid]]

    # searchsorted 批量查找 item idx
    aid_pos = np.searchsorted(c["aid_keys_sorted"], aids)
    aid_in_range = aid_pos < len(c["aid_keys_sorted"])
    aid_pos_safe = np.where(aid_in_range, aid_pos, 0)
    aid_valid = aid_in_range & (c["aid_keys_sorted"][aid_pos_safe] == aids)
    i_rows = np.full(n, -1, dtype=np.int32)
    i_rows[aid_valid] = c["aid_idxs_sorted"][aid_pos_safe[aid_valid]]

    # batch dot product
    mask = (u_rows >= 0) & (i_rows >= 0)
    if mask.any():
        u_vecs = c["user_factors"][u_rows[mask]]
        i_vecs = c["item_factors"][i_rows[mask]]
        scores[mask] = np.sum(u_vecs * i_vecs, axis=1)

    return pl.Series("bpr_score", scores)


def add_bpr_score(df: pl.DataFrame, cache_dir) -> pl.DataFrame:
    """为每行 (user, item) 计算 user_factors @ item_factors 点积。

    Parameters
    ----------
    df : DataFrame — 必须含 customer_id, article_id 列
    cache_dir : str | pathlib.Path | CacheLayout — BPR 缓存目录或 CacheLayout

    Returns
    -------
    DataFrame — 添加了 bpr_score 列
    """
    col = compute_bpr_column(df, cache_dir)
    return df.with_columns(col)
