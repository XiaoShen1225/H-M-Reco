"""用旧模型配置重训 70d + 跨窗口评估，测试时间泛化是否来自模型超参"""
import sys, os, time, json, gc, pathlib
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import numpy as np
import polars as pl

from hm_recommender.config import OUTPUT_DIR, RANDOM_SEED, TOP_K, LGB_ENSEMBLE_MODELS
from hm_recommender.data import load_data, CustomerCleaner, ArticleCleaner, TransactionCleaner
from hm_recommender.data.loader import convert_customer_ids
from hm_recommender.models import LGBMRanker
from hm_recommender.pipeline import _predict_loop, _cold_start_fill
from hm_recommender.evaluation import ground_truth_from_transactions, mapk
from hm_recommender.evaluation.cv_utils import PerWindowFusion, load_feature_builder, load_user_id_map
from hm_recommender.models.training import TrainingSampleBuilder

# ── 旧模型配置 (2026-06-21 baseline) ──
OLD_PARAMS = {
    "objective": "lambdarank",
    "metric": ["ndcg", "map"],
    "boosting": "gbdt",
    "num_leaves": 63,
    "max_depth": 7,
    "learning_rate": 0.03,
    "feature_fraction": 1.0,
    "min_data_in_leaf": 100,
    "lambda_l1": 1.0,
    "lambda_l2": 10.0,
    "min_sum_hessian_in_leaf": 0.01,
    "lambdarank_truncation_level": 25,
    "feature_pre_filter": False,
    "verbose": -1,
    "random_state": RANDOM_SEED,
    "eval_at": [12],
}
OLD_ENSEMBLE = 1  # 单模型，非 ensemble
N_EVAL = 5000
MODEL_CUTOFF = 70
EVAL_CUTOFFS = [42, 21, 0]

# ── 加载数据 ──
print("加载数据...")
articles_raw, customers_raw, transactions_raw = load_data()
eval_ch_dir = os.path.join(BASE, "output", "cache", "recall_channels")
eval_fs_dir = os.path.join(BASE, "output", "cache", "features")
str_to_int = load_user_id_map(eval_ch_dir, eval_fs_dir)
customers = convert_customer_ids(customers_raw, str_to_int)
transactions = convert_customer_ids(transactions_raw, str_to_int)
del customers_raw
cc = CustomerCleaner().fit(customers)
ac = ArticleCleaner().fit(articles_raw)
c_clean = cc.transform(customers)
a_clean = ac.transform(articles_raw)
max_date = transactions["t_dat"].max()

def build_window(cutoff):
    """构建单窗口训练样本"""
    w_max_date = max_date - pl.duration(days=cutoff) if cutoff > 0 else max_date
    valid_start = w_max_date - pl.duration(days=7)
    history = transactions.filter(pl.col("t_dat") < valid_start)
    valid_tx = transactions.filter(
        (pl.col("t_dat") >= valid_start) & (pl.col("t_dat") <= w_max_date))
    tc = TransactionCleaner().fit(history)
    h_clean = tc.transform(history, filter_price=False)
    valid_clean = tc.transform(valid_tx, filter_price=False)
    gt = ground_truth_from_transactions(valid_clean)
    global_trending = (h_clean["article_id"].value_counts()
                       .head(max(500, 12))["article_id"].to_list())

    feat_store_dir = os.path.join(BASE, "output", "cache_cv", f"cutoff_{cutoff}d", "features")
    feat_builder = load_feature_builder(feat_store_dir, a_clean, c_clean, h_clean)
    rec_cache_dir = os.path.join(BASE, "output", "cache_cv", f"cutoff_{cutoff}d", "recall")
    cands_lazy = pl.scan_parquet(os.path.join(rec_cache_dir, "recall_cands.parquet"))
    meta_path = os.path.join(rec_cache_dir, "recall_meta.parquet")
    meta_lazy = pl.scan_parquet(meta_path) if pathlib.Path(meta_path).exists() else None
    sb = TrainingSampleBuilder(None, feat_builder, valid_clean)
    samples = sb.build(chunk_users=15000, cands_lazy=cands_lazy, meta_lazy=meta_lazy)
    return samples, feat_builder, global_trending, gt, h_clean, valid_clean, valid_start, w_max_date, rec_cache_dir

# ── 训练 70d 模型（旧配置）──
print(f"\n构建 cutoff={MODEL_CUTOFF}d 样本...")
t0 = time.time()
samples, feat_builder, global_trending, gt, h_clean, v_clean, valid_start, valid_end, rec_cache_dir = build_window(MODEL_CUTOFF)
print(f"  样本: {samples.height:,}, GT: {len(gt):,}, 耗时 {time.time()-t0:.0f}s")

all_uids = samples["customer_id"].unique().to_list()
rng = np.random.RandomState(RANDOM_SEED)
rng.shuffle(all_uids)
n_v = int(len(all_uids) * 0.2)
valid_users = set(all_uids[:n_v])
train_users = set(all_uids[n_v:])
train_df = samples.filter(pl.col("customer_id").is_in(train_users))
valid_df = samples.filter(pl.col("customer_id").is_in(valid_users))
print(f"  训练 {len(train_users):,} 用户, 验证 {len(valid_users):,} 用户")

print(f"\n训练旧配置模型: boosting=gbdt, nl=63, md=7, single model")
t_train = time.time()
ranker = LGBMRanker(params=OLD_PARAMS)
ranker.fit(train_df, valid_df, n_models=OLD_ENSEMBLE)
print(f"  训练完成: {time.time()-t_train:.0f}s")

# 保存到独立目录避免覆盖
model_dir = pathlib.Path(OUTPUT_DIR) / "cache_cv" / "cutoff_70d_oldcfg" / "model"
model_dir.mkdir(parents=True, exist_ok=True)
ranker.save(str(model_dir / "lgb_model.txt"))

# ── 自身窗口评估 ──
gt_users = sorted(gt.keys())
eval_ids = [u for u in gt_users if u not in train_users]
rng2 = np.random.RandomState(RANDOM_SEED)
eval_ids = sorted(rng2.choice(eval_ids, size=min(N_EVAL, len(eval_ids)), replace=False).tolist())
fusion = PerWindowFusion(rec_cache_dir, item_pop=global_trending)
subs, _ = _predict_loop(fusion, feat_builder, ranker, eval_ids, top_k=TOP_K)
subs = _cold_start_fill(subs, c_clean, global_trending, fusion, top_k=TOP_K, target_users=set(eval_ids))
preds = {s["customer_id"]: [int(a) for a in s["prediction"].split()] for s in subs}
egt = {u: gt[u] for u in eval_ids if u in gt}
ep = {u: p for u, p in preds.items() if u in egt}
self_map12 = mapk(egt, ep, k=12)
print(f"\n  自身窗口 MAP@12: {self_map12:.6f}")
del train_df, valid_df, samples, feat_builder, fusion
gc.collect()

# ── 跨窗口评估 ──
print(f"\n{'='*50}")
print(f"跨窗口泛化: 70d 旧配置模型 → {EVAL_CUTOFFS}")
print(f"{'='*50}")
for cutoff in EVAL_CUTOFFS:
    t0 = time.time()
    _, fb, gtrend, gt2, hc, vc, vs, ve, rc_dir = build_window(cutoff)
    gt2_users = sorted(gt2.keys())
    eids = sorted(rng2.choice(gt2_users, size=min(N_EVAL, len(gt2_users)), replace=False).tolist())
    fusion2 = PerWindowFusion(rc_dir, item_pop=gtrend)
    subs2, _ = _predict_loop(fusion2, fb, ranker, eids, top_k=TOP_K)
    subs2 = _cold_start_fill(subs2, c_clean, gtrend, fusion2, top_k=TOP_K, target_users=set(eids))
    preds2 = {s["customer_id"]: [int(a) for a in s["prediction"].split()] for s in subs2}
    egt2 = {u: gt2[u] for u in eids if u in gt2}
    ep2 = {u: p for u, p in preds2.items() if u in egt2}
    m12 = mapk(egt2, ep2, k=12)
    delta = MODEL_CUTOFF - cutoff
    print(f"  +{delta:>2}d  → cutoff={cutoff:>3}d: MAP@12={m12:.6f} | {time.time()-t0:.0f}s")
    del fb, fusion2, gt2, hc, vc
    gc.collect()

print(f"\n自身窗口: {self_map12:.6f}")
print("旧配置: boosting=gbdt, nl=63, md=7, ensemble=1")
