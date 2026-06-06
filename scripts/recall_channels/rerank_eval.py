"""
通道内重排序评估 — 训练 LightGBM 重排器，对比 MRR + R@k 分布

用法: python scripts/recall_channels/rerank_eval.py [--channel rule] [--sample 0.1]
"""
import sys, os, gc, time
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.config import get_cache_dirs
from hm_recommender.recall.fusion import CachedChannel
from hm_recommender.evaluation import ground_truth_from_transactions
from hm_recommender.data.loader import load_data
from hm_recommender.data import TransactionCleaner
from datetime import timedelta
import polars as pl
import numpy as np
import lightgbm as lgb
import random
from hm_recommender.config import RANDOM_SEED

# ── 参数 ──
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--channel", "-c", default="rule")
parser.add_argument("--sample", "-s", type=float, default=None)
parser.add_argument("--force", "-f", action="store_true")
args = parser.parse_args()

CHANNEL = args.channel
SAMPLE = args.sample

cache_dir = get_cache_dirs(full=False)
CHANNEL_CACHE = cache_dir["channel_cache_dir"]
MODEL_DIR = os.path.join(cache_dir["channel_state_dir"], "reranker")
os.makedirs(MODEL_DIR, exist_ok=True)

# ═══════════════════════════════════════════════
# 1. 加载数据
# ═══════════════════════════════════════════════
print("加载数据 ...")
articles, customers, trans = load_data()
md = trans["t_dat"].max()
v_start = md - timedelta(days=7)
history = trans.filter(pl.col("t_dat") < v_start)
valid = trans.filter(pl.col("t_dat") >= v_start)
tc = TransactionCleaner()
tc.fit(history)
valid_clean = tc.transform(valid, filter_price=False)
gt = ground_truth_from_transactions(valid_clean)
gt_users_all = list(gt.keys())
del trans, valid, valid_clean; gc.collect()
print(f"  GT users: {len(gt_users_all):,}")

if SAMPLE:
    random.seed(RANDOM_SEED)
    n_sample = max(int(len(gt_users_all) * SAMPLE), 1000)
    gt_users_sample = sorted(random.sample(gt_users_all, n_sample))
    gt = {u: gt[u] for u in gt_users_sample}
    gt_users = gt_users_sample
    print(f"  采样: {len(gt_users):,} 用户")
else:
    gt_users = gt_users_all

# ═══════════════════════════════════════════════
# 2. 加载通道候选
# ═══════════════════════════════════════════════
print(f"\n加载 [{CHANNEL}] 通道候选 ...")
parquet_path = os.path.join(CHANNEL_CACHE, f"{CHANNEL}.parquet")
if not os.path.exists(parquet_path):
    print(f"  错误: {parquet_path} 不存在")
    sys.exit(1)

cc = CachedChannel(CHANNEL, parquet_path)
raw_cands = cc.recall_many(gt_users, k=300)
del cc; gc.collect()

# ═══════════════════════════════════════════════
# 3. 预计算特征查询表
# ═══════════════════════════════════════════════
print("预计算特征查询表 ...")
t0 = time.time()

# ── 商品映射 ──
aid_to_type = dict(zip(articles["article_id"], articles["product_type_name"].cast(pl.Utf8)))
aid_to_idxgrp = dict(zip(articles["article_id"], articles["index_group_name"].cast(pl.Utf8)))
aid_to_colour = dict(zip(articles["article_id"], articles["colour_group_name"].cast(pl.Utf8)))
aid_to_dept = dict(zip(articles["article_id"], articles["department_no"].cast(pl.Int32)))

# ── 商品统计 ──
item_pop = history["article_id"].value_counts()
item_pop_dict = dict(zip(item_pop["article_id"], item_pop["count"]))
# 价格 (从交易取中位数)
item_price_df = history.group_by("article_id").agg([
    pl.col("price").median().alias("median_price"),
    pl.col("t_dat").min().alias("first_txn"),
    pl.col("t_dat").max().alias("last_txn"),
])
item_price_dict = {}
item_first_dict = {}
item_last_dict = {}
for row in item_price_df.iter_rows(named=True):
    aid = int(row["article_id"])
    item_price_dict[aid] = float(row["median_price"]) if row["median_price"] is not None else 0.0
    item_first_dict[aid] = row["first_txn"]
    item_last_dict[aid] = row["last_txn"]

# 近期热度 (30天)
recent_start = md - timedelta(days=30)
recent_hist = history.filter(pl.col("t_dat") >= recent_start)
recent_pop = recent_hist["article_id"].value_counts()
recent_pop_dict = dict(zip(recent_pop["article_id"], recent_pop["count"]))
del recent_hist; gc.collect()

# 品类内热度排行
type_item_ranks: dict[str, dict[int, int]] = {}
for ptype, grp in articles.group_by("product_type_name"):
    type_name = str(ptype)
    aids = grp["article_id"].to_list()
    sorted_aids = sorted(aids, key=lambda a: item_pop_dict.get(a, 0), reverse=True)
    type_item_ranks[type_name] = {int(a): i + 1 for i, a in enumerate(sorted_aids)}

# ── 用户画像 ──
user_hist_agg = history.group_by("customer_id").agg([
    pl.col("article_id").count().alias("buy_count"),
    pl.col("t_dat").min().alias("first_date"),
    pl.col("t_dat").max().alias("last_date"),
    pl.col("price").mean().alias("avg_price"),
    pl.col("price").std().alias("std_price"),
    pl.col("article_id").n_unique().alias("unique_items"),
])
user_stats = {}
for row in user_hist_agg.iter_rows(named=True):
    uid = str(row["customer_id"])
    ad = (row["last_date"] - row["first_date"]).days
    user_stats[uid] = {
        "buy_count": int(row["buy_count"]),
        "active_days": max(ad, 0),
        "avg_price": float(row["avg_price"]) if row["avg_price"] is not None else 0.0,
        "unique_items": int(row["unique_items"]),
        "last_date": row["last_date"],
    }
del user_hist_agg; gc.collect()

# 用户品类偏好 (top5 + 购买次数)
user_type_counts: dict[str, dict[str, int]] = {}
user_type_total: dict[str, int] = {}
for row in history.select(["customer_id", "article_id"]).join(
    articles.select(["article_id", "product_type_name"]), on="article_id"
).iter_rows(named=True):
    uid = str(row["customer_id"])
    ptype = str(row["product_type_name"])
    if uid not in user_type_counts:
        user_type_counts[uid] = {}
    user_type_counts[uid][ptype] = user_type_counts[uid].get(ptype, 0) + 1
    user_type_total[uid] = user_type_total.get(uid, 0) + 1

user_top_types = {}
user_type_affinity: dict[str, dict[str, float]] = {}
for uid, counts in user_type_counts.items():
    sorted_types = sorted(counts.items(), key=lambda x: -x[1])[:5]
    user_top_types[uid] = [t for t, _ in sorted_types]
    total = user_type_total.get(uid, 1)
    user_type_affinity[uid] = {t: c / total for t, c in counts.items()}

del user_type_counts; gc.collect()

# ── 全局商品均价 (用于填充没有交易记录的商品) ──
global_avg_price = history["price"].mean()

print(f"  准备完成 ({time.time()-t0:.0f}s)")

# ═══════════════════════════════════════════════
# 4. 构建特征矩阵
# ═══════════════════════════════════════════════
print("构建特征矩阵 ...")
t1 = time.time()

feat_names = [
    # 通道排名
    "rank_norm", "rank_inv",
    # 商品热度
    "log_global_pop", "log_recent_pop", "trend_ratio",
    # 商品生命周期
    "item_age_days", "item_recency_days",
    # 用户画像
    "log_user_buy_count", "log_user_unique_items", "user_active_days",
    # 品类匹配
    "type_match", "type_rank", "type_affinity",
    "idxgrp_match", "colour_match",
    # 价格匹配
    "price_match", "log_user_avg_price",
    # 品类内热度
    "item_type_rank_inv",
    # 交叉: 近期趋势 × 品类匹配
    "trend_x_type_match",
]

feat_rows = []
labels = []
uids_out = []

for uid in gt_users:
    candidates = raw_cands.get(uid, [])
    if not candidates:
        continue
    gt_set = set(gt.get(uid, []))
    us = user_stats.get(uid, {
        "buy_count": 1, "active_days": 0, "avg_price": global_avg_price,
        "unique_items": 1, "last_date": md,
    })
    utypes = user_top_types.get(uid, [])
    utype_aff = user_type_affinity.get(uid, {})
    user_last = us["last_date"]

    for rank, aid in enumerate(candidates):
        ptype = str(aid_to_type.get(aid, ""))
        idxgrp = str(aid_to_idxgrp.get(aid, ""))
        colour = str(aid_to_colour.get(aid, ""))
        dept = int(aid_to_dept.get(aid, -1))

        # ── 商品特征 ──
        pop = item_pop_dict.get(aid, 1)
        rpop = recent_pop_dict.get(aid, 0)
        i_price = item_price_dict.get(aid, global_avg_price)
        first_t = item_first_dict.get(aid, md)
        last_t = item_last_dict.get(aid, md)

        # ── 排名 ──
        rank_norm = rank / 300.0
        rank_inv = 1.0 / (rank + 1)

        # ── 热度 ──
        log_global_pop = np.log1p(pop)
        log_recent_pop = np.log1p(rpop)
        trend_ratio = rpop / max(pop, 1)

        # ── 生命周期 ──
        item_age_days = min((md - first_t).days, 365) if first_t is not None else 365
        item_recency_days = min((md - last_t).days, 365) if last_t is not None else 365

        # ── 用户 ──
        log_user_buy = np.log1p(us["buy_count"])
        log_user_unique = np.log1p(us["unique_items"])
        user_active = min(us["active_days"], 365)
        log_user_avg_price = np.log1p(max(us["avg_price"], 1))

        # ── 品类匹配 ──
        type_match = 1 if ptype in utypes else 0
        type_rank = utypes.index(ptype) + 1 if ptype in utypes else 6
        type_affinity = utype_aff.get(ptype, 0.0)
        idxgrp_match = 1 if idxgrp in {"Ladieswear", "Menswear", "Baby/Children", "Divided"} else 0
        colour_match = 1 if colour in {"Black", "White", "Grey", "Navy", "Blue"} else 0

        # ── 价格匹配 ──
        u_price = max(us["avg_price"], 1)
        price_ratio = i_price / max(u_price, 1e-6)
        price_match = 1.0 / (1.0 + abs(np.log(max(price_ratio, 1e-6))))

        # ── 品类内热度 ──
        type_ranks = type_item_ranks.get(ptype, {})
        item_type_rank = type_ranks.get(aid, len(type_ranks))
        item_type_rank_inv = 1.0 / max(item_type_rank, 1)

        # ── 交叉 ──
        trend_x_type = trend_ratio * type_match

        feats = [
            rank_norm, rank_inv,
            log_global_pop, log_recent_pop, trend_ratio,
            item_age_days, item_recency_days,
            log_user_buy, log_user_unique, user_active,
            type_match, type_rank, type_affinity,
            idxgrp_match, colour_match,
            price_match, log_user_avg_price,
            item_type_rank_inv,
            trend_x_type,
        ]
        feat_rows.append(feats)
        labels.append(1 if aid in gt_set else 0)
        uids_out.append(uid)

X = np.array(feat_rows, dtype=np.float32)
y = np.array(labels, dtype=np.int32)
n_total = len(y)
n_pos = y.sum()
print(f"  特征矩阵: {X.shape}, 正样本率: {n_pos/n_total:.4f} ({n_pos}/{n_total})")
print(f"  耗时: {time.time()-t1:.0f}s")

# ═══════════════════════════════════════════════
# 5. 用户级 80/20 划分
# ═══════════════════════════════════════════════
unique_users = list(raw_cands.keys())
random.seed(RANDOM_SEED)
random.shuffle(unique_users)
split = int(len(unique_users) * 0.8)
train_users = set(unique_users[:split])
test_users = set(unique_users[split:])

train_idx = [i for i, u in enumerate(uids_out) if u in train_users]
test_idx = [i for i, u in enumerate(uids_out) if u in test_users]

X_train_all, y_train_all = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

# 负采样: 保留所有正样本 + 每个用户随机 50 个负样本
print(f"\n负采样: 原始 {len(X_train_all):,} 样本 ({y_train_all.sum()} pos)")
pos_mask = y_train_all == 1
pos_idx = np.where(pos_mask)[0]
neg_idx = np.where(~pos_mask)[0]
n_neg_sample = min(len(neg_idx), len(pos_idx) * 50)
neg_sample_idx = np.random.RandomState(RANDOM_SEED).choice(neg_idx, n_neg_sample, replace=False)

use_idx = np.concatenate([pos_idx, neg_sample_idx])
X_train = X_train_all[use_idx]
y_train = y_train_all[use_idx]
print(f"  训练: {len(X_train):,} ({y_train.sum()} pos, ratio={y_train.sum()/len(y_train):.3f})")
del X_train_all, y_train_all; gc.collect()

# ═══════════════════════════════════════════════
# 6. 训练 LightGBM (Binary)
# ═══════════════════════════════════════════════
print("\n训练 LightGBM (Binary) ...")

scale_pos = (len(y_train) - y_train.sum()) / max(y_train.sum(), 1)
pos_weight = min(scale_pos, 50.0)
print(f"  scale_pos_weight={pos_weight:.1f}")

model = lgb.LGBMClassifier(
    objective="binary",
    metric="auc",
    n_estimators=200,
    num_leaves=63,
    max_depth=8,
    learning_rate=0.03,
    min_child_samples=20,
    scale_pos_weight=pos_weight,
    subsample=0.8,
    colsample_bytree=0.7,
    reg_lambda=0.5,
    reg_alpha=0.1,
    random_state=RANDOM_SEED,
    verbose=-1,
    device="gpu",
)
model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    eval_metric="auc",
    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)],
)
print(f"  best_iteration: {model.best_iteration_}")

# ═══════════════════════════════════════════════
# 7. 评估
# ═══════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"重排对比 (Test {len(test_users):,} 用户)")
print(f"{'='*60}")

# 预测测试集分数
scores = model.predict(X_test)

# 按用户组织
test_user_data = {}
for i, (idx, score) in enumerate(zip(test_idx, scores)):
    uid = uids_out[idx]
    if uid not in test_user_data:
        test_user_data[uid] = {"rank": [], "label": [], "score": []}
    test_user_data[uid]["rank"].append(feat_rows[idx][0] * 300)
    test_user_data[uid]["label"].append(y_test[i])
    test_user_data[uid]["score"].append(score)

def compute_metrics(user_data, key="rank"):
    results = {"MRR": [], "R@10": [], "R@20": [], "R@50": [],
               "R@100": [], "R@200": [], "R@300": []}
    for uid, d in user_data.items():
        labels = d["label"]
        vals = d[key]
        order = np.argsort(vals)[::-1] if key == "score" else np.argsort(vals)
        found_rank = next((r + 1 for r, idx in enumerate(order) if labels[idx] == 1), 301)
        results["MRR"].append(1.0 / found_rank)
        for k in [10, 20, 50, 100, 200, 300]:
            hits = sum(labels[i] for i in order[:k])
            total = sum(labels)
            results[f"R@{k}"].append(hits / max(total, 1))
    return {k: np.mean(v) for k, v in results.items()}

orig_m = compute_metrics(test_user_data, key="rank")
new_m = compute_metrics(test_user_data, key="score")

print(f"\n{'指标':<12} {'原始通道':>10} {'重排后':>10} {'提升':>10}")
print("-" * 42)
for metric in ["MRR", "R@10", "R@20", "R@50", "R@100", "R@200", "R@300"]:
    o, n = orig_m[metric], new_m[metric]
    d = n - o
    pct = f"+{d/o*100:.1f}%" if o > 0 else "N/A"
    print(f"{metric:<12} {o:>10.4f} {n:>10.4f} {d:>+10.4f} ({pct})")

# ── 保存 ──
improvement = new_m["R@50"] - orig_m["R@50"]
if improvement > 0:
    model_path = os.path.join(MODEL_DIR, f"{CHANNEL}_reranker_v2.pkl")
    import pickle
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"\n模型已保存 → {model_path}")
    print("特征重要性:")
    for name, imp in sorted(zip(feat_names, model.feature_importances_), key=lambda x: -x[1]):
        bar = "█" * int(imp / model.feature_importances_.max() * 30)
        print(f"  {name:<25} {imp:>8.0f} {bar}")
else:
    print(f"\n重排无提升 (ΔR@50={improvement:.4f})")

print(f"\n总耗时: {time.time()-t0:.0f}s")
