"""
通道内重排序评估 — 训练 LightGBM 重排器，对比 MRR + R@k 分布

用法: python scripts/recall_channels/rerank_eval.py [--channel rule] [--sample 0.1]
"""
import sys, os, gc, time
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.config import get_cache_dirs, RANDOM_SEED
from hm_recommender.recall.fusion import CachedChannel
from hm_recommender.evaluation.harness import EvalHarness
import polars as pl
import numpy as np
import lightgbm as lgb
import random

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
# 1. 数据加载 + GT + FeatureBuilder（统一框架）
# ═══════════════════════════════════════════════
print("加载数据 ...")
h = EvalHarness(full=False, valid_days=7)

gt_users_all = h.gt_users
gt_full = h.gt
if SAMPLE:
    random.seed(RANDOM_SEED)
    n_sample = max(int(len(gt_users_all) * SAMPLE), 1000)
    gt_users_sample = sorted(random.sample(gt_users_all, n_sample))
    gt = {u: gt_full[u] for u in gt_users_sample}
    gt_users = gt_users_sample
    print(f"  采样: {len(gt_users):,} 用户")
else:
    gt = gt_full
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
# 3. 用 FeatureBuilder 构建 19 廉价特征（替代 ~170 行 dict lookup）
# ═══════════════════════════════════════════════
print("构建特征矩阵 (FeatureBuilder)...")
t1 = time.time()

feat_builder = h.build_feature_builder()
feat_builder._build_cheap_lookups()

feat_names = [
    "rank_norm", "rank_inv",
    "log_global_pop", "log_recent_pop", "trend_ratio",
    "item_age_days", "item_recency_days",
    "log_user_buy_count", "log_user_unique_items", "user_active_days",
    "type_match", "type_rank", "type_affinity",
    "idxgrp_match", "colour_match",
    "price_match", "log_user_avg_price",
    "item_type_rank_inv",
    "trend_x_type_match",
]

rows = []
labels = []
uids_out = []
rank_list = []
for uid in gt_users:
    candidates = raw_cands.get(uid, [])
    if not candidates:
        continue
    gt_set = set(gt.get(uid, []))
    for rank, aid in enumerate(candidates):
        rows.append({"customer_id": uid, "article_id": int(aid)})
        uids_out.append(uid)
        labels.append(1 if int(aid) in gt_set else 0)
        rank_list.append(float(rank))

pairs_df = pl.DataFrame(rows, schema={
    "customer_id": pl.Int32, "article_id": pl.Int32,
}, orient="row")
ranks = np.array(rank_list, dtype=np.float32)
X = feat_builder.build_cheap_features_for_channel(pairs_df, ranks)
del rank_list
y = np.array(labels, dtype=np.int32)
n_total = len(y)
n_pos = y.sum()
print(f"  特征矩阵: {X.shape}, 正样本率: {n_pos/n_total:.4f} ({n_pos}/{n_total})")
print(f"  耗时: {time.time()-t1:.0f}s")

# ═══════════════════════════════════════════════
# 4. 用户级 80/20 划分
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

# 用户内负采样（与精排 TrainingSampleBuilder 对齐）
RERANK_NEG_RATIO = 100
RERANK_MIN_NEG = 100
RERANK_MAX_NEG = 200

print(f"\n用户内负采样: 原始 {len(X_train_all):,} 样本 ({y_train_all.sum()} pos)")
rng = np.random.RandomState(RANDOM_SEED)
# 预分组: {uid: [train_idx_positions]}
train_uids_arr = np.array([uids_out[i] for i in train_idx], dtype=np.int64)
user_to_local = {}
for local_i, uid in enumerate(train_uids_arr):
    user_to_local.setdefault(uid, []).append(local_i)

use_mask = np.zeros(len(train_idx), dtype=bool)
total_pos_used, total_neg_used = 0, 0
for uid in train_users:
    local_idx = user_to_local.get(uid)
    if local_idx is None:
        continue
    pos_local = [i for i in local_idx if y_train_all[i] == 1]
    neg_local = [i for i in local_idx if y_train_all[i] == 0]
    n_pos = len(pos_local)
    if n_pos == 0:
        continue
    n_neg_target = max(RERANK_MIN_NEG, min(RERANK_MAX_NEG, int(n_pos * RERANK_NEG_RATIO)))
    n_neg = min(n_neg_target, len(neg_local))
    if n_neg > 0:
        chosen_neg = rng.choice(neg_local, size=n_neg, replace=False)
        for pi in pos_local:
            use_mask[pi] = True
        for ni in chosen_neg:
            use_mask[ni] = True
        total_pos_used += n_pos
        total_neg_used += n_neg

use_idx = np.where(use_mask)[0]
X_train = X_train_all[use_idx]
y_train = y_train_all[use_idx]
print(f"  训练: {len(X_train):,} ({y_train.sum()} pos, ratio={y_train.sum()/len(y_train):.3f}, "
      f"{total_pos_used} pos + {total_neg_used} neg from {len(train_users):,} users)")
del X_train_all, y_train_all, user_to_local, train_uids_arr; gc.collect()

# ═══════════════════════════════════════════════
# 5. 训练 LightGBM (Binary)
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
    device="cpu",
)
model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    eval_metric="auc",
    feature_name=feat_names,
    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)],
)
print(f"  best_iteration: {model.best_iteration_}")

# 清除 sklearn feature_names_in_，后续 predict/predict_proba 都用裸 numpy，避免 UserWarning
for attr in ("feature_names_in_", "_n_features_in"):
    try:
        delattr(model, attr)
    except AttributeError:
        pass

# ═══════════════════════════════════════════════
# 6. 评估
# ═══════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"重排对比 (Test {len(test_users):,} 用户)")
print(f"{'='*60}")

scores = model.predict(X_test)

test_user_data = {}
feat_idx_map = {u: [] for u in test_users}
for i, idx in enumerate(test_idx):
    uid = uids_out[idx]
    if uid not in test_user_data:
        test_user_data[uid] = {"rank": [], "label": [], "score": []}
    test_user_data[uid]["rank"].append(ranks[idx])
    test_user_data[uid]["label"].append(y_test[i])
    test_user_data[uid]["score"].append(scores[i])


def compute_metrics(user_data, key="rank"):
    results = {"MRR": [], "R@10": [], "R@20": [], "R@50": [],
               "R@100": [], "R@200": [], "R@300": []}
    for uid, d in user_data.items():
        labels_list = d["label"]
        vals = d[key]
        order = np.argsort(vals)[::-1] if key == "score" else np.argsort(vals)
        found_rank = next((r + 1 for r, idx in enumerate(order) if labels_list[idx] == 1), 301)
        results["MRR"].append(1.0 / found_rank)
        for k in [10, 20, 50, 100, 200, 300]:
            hits = sum(labels_list[i] for i in order[:k])
            total = sum(labels_list)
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

print(f"\n总耗时: {time.time()-t1:.0f}s")
