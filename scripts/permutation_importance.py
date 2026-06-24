"""
Permutation Importance 特征审计（原则二：唯一可信的特征重要性证据）

直接使用训练时的 recall_cands.parquet + recall_meta.parquet，
确保审计的特征矩阵与模型训练时完全一致。

用法:
    python scripts/permutation_importance.py              # 全量特征审计
    python scripts/permutation_importance.py -n 3000      # 3000 用户采样
    python scripts/permutation_importance.py --top 20     # 只审计 gain top 20
"""
import sys, os, time, argparse, json, gc
import numpy as np
import polars as pl

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.config import (
    get_cache_dirs, MODEL_PATH, RANDOM_SEED, TOP_K, VISUAL_BACKBONE,
)
from hm_recommender.data import load_data, CustomerCleaner, ArticleCleaner, TransactionCleaner
from hm_recommender.data.loader import convert_customer_ids
from hm_recommender.recall.user_index import UserIndex
from hm_recommender.recall.visual_sim import get_visual_service
from hm_recommender.features import FeatureBuilder
from hm_recommender.models import LGBMRanker
from hm_recommender.evaluation import ground_truth_from_transactions, mapk
from datetime import timedelta

TEMPORAL_FEATURES = {
    "item_sales_7d", "item_sales_14d", "item_sales_30d", "item_sales_60d", "item_sales_90d",
    "item_rank_7d", "item_rank_14d", "item_rank_30d",
    "item_days_since_last", "item_is_new_arrival",
    "item_active_span", "item_days_since_first_sale",
    "item_sales_count", "item_unique_customers",
    "user_sales_7d", "user_sales_30d", "user_sales_60d", "user_sales_90d",
    "user_days_since_last", "user_days_active", "user_days_since_first",
    "user_purchase_freq_trend", "user_avg_interval", "user_basket_size_avg",
    "item_sales_trend", "item_sales_temporal_decay",
    "item_lifetime_ratio", "item_popularity_ratio",
    "user_activity_density", "user_recency_score",
    "vis_sim_latest",
}


def load_fusion_cache(rec_cache_dir, uids_subset):
    """从 recall_cands.parquet + recall_meta.parquet 加载真实融合缓存。"""
    import pathlib
    cands_path = os.path.join(rec_cache_dir, "recall_cands.parquet")
    meta_path = os.path.join(rec_cache_dir, "recall_meta.parquet")

    cands_lazy = pl.scan_parquet(cands_path)
    uid_min, uid_max = int(min(uids_subset)), int(max(uids_subset))

    # 候选列表
    cands_df = cands_lazy.filter(
        (pl.col("customer_id") >= uid_min) & (pl.col("customer_id") <= uid_max)
    ).collect()
    chunk_set = set(int(u) for u in uids_subset)
    cands_dict = {}
    for row in cands_df.iter_rows(named=True):
        uid = int(row["customer_id"])
        if uid in chunk_set:
            cands_dict[uid] = [int(a) for a in row["article_ids"]]

    # 召回元数据
    recall_meta = {}
    if pathlib.Path(meta_path).exists():
        meta_lazy = pl.scan_parquet(meta_path)
        meta_df = meta_lazy.filter(
            (pl.col("customer_id") >= uid_min) & (pl.col("customer_id") <= uid_max)
        ).collect()
        for row in meta_df.iter_rows(named=True):
            uid = int(row["customer_id"])
            if uid in chunk_set:
                aid = int(row["article_id"])
                recall_meta.setdefault(uid, {})[aid] = {
                    "channel": row["channel"], "rank": int(row["rank"]),
                }

    return cands_dict, recall_meta


def main():
    p = argparse.ArgumentParser(description="Permutation Importance 特征审计")
    p.add_argument("--users", "-n", type=int, default=3000, help="评估用户数")
    p.add_argument("--top", type=int, default=None, help="只审计 gain top N 特征")
    p.add_argument("--repeats", type=int, default=3, help="每特征打乱次数")
    args = p.parse_args()

    print("=" * 70)
    print("Permutation Importance 特征审计 (真实融合缓存)")
    print(f"用户数: {args.users:,}, 打乱次数: {args.repeats}")
    print("=" * 70)

    cache_dirs = get_cache_dirs(full=False)
    feat_store_dir = cache_dirs["feat_store_dir"]
    rec_cache_dir = cache_dirs["recall_cache_dir"]
    ch_cache_dir = cache_dirs["channel_cache_dir"]

    # ── 1. 加载数据 ──
    print("\n[1/5] 加载数据 ...")
    t0 = time.time()
    articles, customers, transactions = load_data()

    map_path = os.path.join(ch_cache_dir, "user_id_map.json")
    if not os.path.exists(map_path):
        map_path = os.path.join(feat_store_dir, "user_id_map.json")
    with open(map_path) as f:
        int_to_str = json.load(f)
    str_to_int = {v: int(k) for k, v in int_to_str.items()}
    customers = convert_customer_ids(customers, str_to_int)
    transactions = convert_customer_ids(transactions, str_to_int)

    max_date = transactions["t_dat"].max()
    valid_start = max_date - timedelta(days=7)
    history = transactions.filter(pl.col("t_dat") < valid_start)
    valid = transactions.filter(pl.col("t_dat") >= valid_start)
    del transactions

    cc = CustomerCleaner().fit(customers)
    ac = ArticleCleaner().fit(articles)
    tc = TransactionCleaner().fit(history)
    c_clean = cc.transform(customers)
    a_clean = ac.transform(articles)
    h_clean = tc.transform(history, filter_price=False)
    v_clean = tc.transform(valid, filter_price=False)
    gt = ground_truth_from_transactions(v_clean)

    # ── 2. 特征 + 模型 ──
    print("\n[2/5] 加载 Feature Store + 模型 ...")
    visual_svc = get_visual_service(
        str(os.path.dirname(rec_cache_dir)), backbone=VISUAL_BACKBONE)
    user_idx = UserIndex(h_clean)
    feat_builder = FeatureBuilder.from_cache(
        feat_store_dir, a_clean, c_clean, h_clean,
        visual_sim_service=visual_svc, user_index=user_idx)

    # 预加载 Feature Store 表到内存
    for name in ["user_feat", "user_price", "fav", "cust_profile", "user_season", "user_season_div"]:
        feat_builder._fs_paths.pop(name, None)
    uidt_path = os.path.join(feat_store_dir, "user_item_dates.parquet")
    if os.path.exists(uidt_path):
        feat_builder._user_item_dates_df = pl.read_parquet(uidt_path)
        feat_builder._fs_paths.pop("user_item_dates", None)
    if feat_builder._user_cat_flat_dir is not None:
        cat_dfs = []
        for cat in feat_builder._cat_cols:
            cat_path = os.path.join(feat_builder._user_cat_flat_dir, f"{cat}.parquet")
            if os.path.exists(cat_path):
                cat_dfs.append(pl.read_parquet(cat_path).with_columns(pl.lit(cat).alias("cat_col")))
        if cat_dfs:
            feat_builder._user_cat_flat_all = pl.concat(cat_dfs)
        feat_builder._user_cat_flat_dir = None
    else:
        feat_builder._user_cat_flat_all = None

    feat_builder._visual_sim = visual_svc
    feat_builder._user_index = user_idx
    feat_builder._visual_feature_names = ["vis_sim_max", "vis_sim_top3_mean", "vis_sim_latest"]
    feat_builder.feature_names_ = feat_builder._build_feature_names()
    feat_names = feat_builder.feature_names_

    ranker = LGBMRanker().load(MODEL_PATH)
    model_fnames = ranker.model.feature_name()
    # 确保 order 一致
    assert list(feat_names) == list(model_fnames), \
        f"Feature mismatch! Builder has {len(feat_names)}, model has {len(model_fnames)}"
    print(f"  特征数: {len(feat_names)} (与模型一致), 耗时: {time.time()-t0:.0f}s")

    # ── 3. 采样用户 ──
    print(f"\n[3/5] 采样 {args.users:,} 用户 ...")
    gt_users = sorted(gt.keys())
    rng = np.random.RandomState(RANDOM_SEED)
    eval_ids = sorted(rng.choice(
        gt_users, size=min(args.users, len(gt_users)), replace=False).tolist())

    # ── 4. 加载真实融合缓存 + 构建特征矩阵 ──
    print("\n[4/5] 加载真实融合缓存 + 构建特征矩阵 ...")
    t2 = time.time()
    cands_dict, recall_meta = load_fusion_cache(rec_cache_dir, eval_ids)

    uid_list, aid_list = [], []
    for uid_int, aids in cands_dict.items():
        for aid in aids:
            uid_list.append(uid_int)
            aid_list.append(int(aid))

    print(f"  候选对: {len(uid_list):,}, 用户: {len(cands_dict):,}")

    pairs = pl.DataFrame({
        "customer_id": pl.Series("customer_id", uid_list, dtype=pl.Int32),
        "article_id": pl.Series("article_id", aid_list, dtype=pl.Int32),
    })
    feats = feat_builder.build_pair_features(pairs, recall_meta=recall_meta)
    X_base = feats.select(feat_names).to_numpy(order="c")
    del feats
    print(f"  特征矩阵: {X_base.shape}, {time.time()-t2:.0f}s")

    # 预计算用户分组索引
    uid_arr = np.array(uid_list, dtype=np.int32)
    user_to_indices = {}
    for i, uid in enumerate(uid_arr):
        user_to_indices.setdefault(uid, []).append(i)

    # ── 5. Baseline + Permutation Importance ──
    print("\n[5/5] Baseline MAP@12 + 逐特征 Permutation Importance ...")

    def predict_top12(X):
        scores = ranker.predict_proba(X)
        preds = {}
        for uid in eval_ids:
            idx = user_to_indices.get(uid, [])
            if not idx:
                preds[uid] = []
                continue
            user_scores = scores[idx]
            top_k_local = np.argsort(user_scores)[::-1][:TOP_K]
            preds[uid] = [int(aid_list[int(idx[k])]) for k in top_k_local]
        return preds

    eval_gt = {u: gt[u] for u in eval_ids if u in gt}

    def compute_map(preds):
        ep = {u: p for u, p in preds.items() if u in eval_gt}
        return mapk(eval_gt, ep, k=12)

    # Baseline
    baseline_preds = predict_top12(X_base)
    baseline_map = compute_map(baseline_preds)
    print(f"  Baseline MAP@12: {baseline_map:.6f}")

    # 决定审计哪些特征
    if args.top:
        print(f"  LightGBM gain 筛选 top {args.top} ...")
        gain_imp = ranker.model.feature_importance(importance_type="gain")
        top_idx = np.argsort(gain_imp)[::-1][:args.top]
        audit_features = [(feat_names[i], i) for i in top_idx]
    else:
        audit_features = [(name, i) for i, name in enumerate(feat_names)]

    print(f"  审计 {len(audit_features)} 特征 x {args.repeats} 次打乱")
    print(f"  {'特征':<42} {'Delta MAP@12':>14} {'类型':>12}")
    print(f"  {'-'*42} {'-'*14} {'-'*12}")

    results = []
    t_start = time.time()
    for fi, (fname, fidx) in enumerate(audit_features):
        deltas = []
        for rep in range(args.repeats):
            X_shuffled = X_base.copy()
            rng.shuffle(X_shuffled[:, fidx])
            preds = predict_top12(X_shuffled)
            m = compute_map(preds)
            deltas.append(baseline_map - m)

        mean_delta = np.mean(deltas)
        std_delta = np.std(deltas)
        is_temporal = "TEMPORAL" if fname in TEMPORAL_FEATURES else ""
        results.append((fname, mean_delta, std_delta, is_temporal))

        if (fi + 1) % 10 == 0 or fi < 3:
            elapsed = time.time() - t_start
            eta = elapsed / (fi + 1) * (len(audit_features) - fi - 1)
            print(f"  [{fi+1}/{len(audit_features)}] {elapsed:.0f}s, ETA {eta:.0f}s")

    # ── 排序输出 ──
    results.sort(key=lambda x: -x[1])

    print(f"\n{'='*70}")
    print(f"Permutation Importance (Baseline MAP@12={baseline_map:.6f})")
    print(f"{'='*70}")
    print(f"{'Rank':<6} {'Feature':<42} {'Delta MAP@12':>14} {'Std':>10} {'Type':>12}")
    print("-" * 84)

    n_temporal_top20 = n_temporal_top30 = 0
    for i, (name, delta, std, flag) in enumerate(results):
        marker = " <<<" if flag else ""
        print(f"{i+1:<6} {name:<42} {delta:>14.6f} {std:>10.6f} {flag:>12}{marker}")
        if i < 20 and flag:
            n_temporal_top20 += 1
        if i < 30 and flag:
            n_temporal_top30 += 1

    print(f"\n  Top 20 中时间特征: {n_temporal_top20}/20 ({n_temporal_top20*5:.0f}%)")
    print(f"  Top 30 中时间特征: {n_temporal_top30}/30 ({n_temporal_top30*100/30:.0f}%)")

    # ── 类别汇总 ──
    print(f"\n{'='*70}")
    print("按类别汇总")
    print(f"{'='*70}")
    from collections import defaultdict
    cat_deltas = defaultdict(list)
    for name, delta, std, _ in results:
        if name in TEMPORAL_FEATURES:
            cat_deltas["TEMPORAL"].append(delta)
        elif name.startswith("recall_channel"):
            cat_deltas["RECALL"].append(delta)
        elif "_code" in name or "_fav_code" in name:
            cat_deltas["CATEGORY"].append(delta)
        elif name.startswith("user_") and ("bought" in name or "count" in name or "share" in name):
            cat_deltas["USER_CATEGORY"].append(delta)
        elif "vis_sim" in name:
            cat_deltas["VISUAL"].append(delta)
        elif "season" in name:
            cat_deltas["SEASON"].append(delta)
        else:
            cat_deltas["OTHER"].append(delta)

    for cat, deltas in sorted(cat_deltas.items(), key=lambda x: -np.mean(x[1])):
        n_pos = sum(1 for d in deltas if d > 0.0001)
        n_neg = sum(1 for d in deltas if d < -0.0001)
        print(f"  {cat:<20}: mean={np.mean(deltas):.6f}, max={np.max(deltas):.6f}, "
              f"n={len(deltas)}, pos={n_pos}, neg={n_neg}")

    # ── 红线：建议删除的特征 ──
    print(f"\n{'='*70}")
    print("建议删除的特征 (Delta < 0 且 |Delta| > 0.0005, 或 Delta ≈ 0)")
    print(f"{'='*70}")
    to_drop = []
    for name, delta, std, flag in results:
        if delta < -0.0005:
            to_drop.append((name, delta, "NOISE (打乱后MAP上升)"))
        elif abs(delta) < 0.00005 and std < 0.00005:
            to_drop.append((name, delta, "DEAD (贡献为零)"))
    for name, delta, reason in to_drop:
        print(f"  {name:<42} delta={delta:+.6f}  {reason}")
    print(f"  共 {len(to_drop)} 个特征建议删除")

    print(f"\n总耗时: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
