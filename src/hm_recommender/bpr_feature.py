"""BPR 隐语义特征: 将预训练 user/item 因子点积作为 LGBM 特征列

用法:
    from hm_recommender.bpr_feature import add_bpr_score
    df = add_bpr_score(df, layout)  # 自动加载 layout.feat_store_dir/bpr/
"""
import json, pathlib
import numpy as np
import polars as pl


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
    # 支持传入 CacheLayout
    if hasattr(cache_dir, "feat_store_dir"):
        cache_dir = pathlib.Path(cache_dir.feat_store_dir, "bpr")
    else:
        cache_dir = pathlib.Path(cache_dir)

    npz_path = cache_dir / "bpr_factors.npz"
    map_path = cache_dir / "bpr_mappings.json"

    if not npz_path.exists() or not map_path.exists():
        return df

    data = np.load(npz_path)
    user_factors = data["user_factors"]
    item_factors = data["item_factors"]

    with open(map_path) as f:
        mappings = json.load(f)
    uid_to_row = {int(k): v for k, v in mappings["uid_to_row"].items()}
    item_to_idx = {int(k): v for k, v in mappings["item_to_idx"].items()}

    uids = df["customer_id"].to_numpy()
    aids = df["article_id"].to_numpy()
    scores = np.zeros(len(df), dtype=np.float32)

    for i in range(len(df)):
        r = uid_to_row.get(int(uids[i]))
        c = item_to_idx.get(int(aids[i]))
        if r is not None and c is not None:
            scores[i] = float(np.dot(user_factors[r], item_factors[c]))

    return df.with_columns(pl.Series("bpr_score", scores))


def compute_bpr_column(df: pl.DataFrame, cache_dir) -> pl.Series:
    """仅返回 bpr_score 列（用于追加到已有特征矩阵）。

    用法:
        feats = feats.with_columns(compute_bpr_column(pairs, layout))
    """
    if hasattr(cache_dir, "feat_store_dir"):
        cache_dir = pathlib.Path(cache_dir.feat_store_dir, "bpr")
    else:
        cache_dir = pathlib.Path(cache_dir)

    npz_path = cache_dir / "bpr_factors.npz"
    map_path = cache_dir / "bpr_mappings.json"

    if not npz_path.exists() or not map_path.exists():
        return pl.Series("bpr_score", np.zeros(len(df), dtype=np.float32))

    data = np.load(npz_path)
    user_factors = data["user_factors"]
    item_factors = data["item_factors"]

    with open(map_path) as f:
        mappings = json.load(f)
    uid_to_row = {int(k): v for k, v in mappings["uid_to_row"].items()}
    item_to_idx = {int(k): v for k, v in mappings["item_to_idx"].items()}

    uids = df["customer_id"].to_numpy()
    aids = df["article_id"].to_numpy()
    scores = np.zeros(len(df), dtype=np.float32)

    for i in range(len(df)):
        r = uid_to_row.get(int(uids[i]))
        c = item_to_idx.get(int(aids[i]))
        if r is not None and c is not None:
            scores[i] = float(np.dot(user_factors[r], item_factors[c]))

    return pl.Series("bpr_score", scores)
