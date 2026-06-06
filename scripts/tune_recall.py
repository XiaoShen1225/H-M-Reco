"""Optuna 调参: 搜索最优 channel budget + weight 组合, 最大化 Recall@300

读 eval 模式 parquet 缓存（cache/recall_channels/），无泄漏。
"""
import sys, os
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import json
import optuna
import polars as pl
import numpy as np
from datetime import timedelta
from hm_recommender.config import get_cache_dirs, RECALL_CACHE_K, RECALL_CANDIDATE_LIMIT
from hm_recommender.recall.fusion import MultiRecallFusion, CachedChannel
from hm_recommender.evaluation import ground_truth_from_transactions, recall_at_k
from hm_recommender.data.loader import load_data
from hm_recommender.data import TransactionCleaner

optuna.logging.set_verbosity(optuna.logging.WARNING)

CHANNEL_NAMES = ["rule", "price_range", "profile",
                 "repurchase", "cooccurrence", "item2vec",
                 "trending", "complement"]
TOTAL_BUDGET = RECALL_CACHE_K  # 300
FUSION_STRATEGY = "weighted_rrf"
N_TRIALS = 100
SEED = 610
EVAL_USERS = 15000

# ── 数据（eval 模式） ──
print("加载数据...")
_, _, transactions = load_data()
max_date = transactions["t_dat"].max()
valid_start = max_date - timedelta(days=7)
valid = transactions.filter(pl.col("t_dat") >= valid_start)
tc = TransactionCleaner()
tc.fit(transactions.filter(pl.col("t_dat") < valid_start))
gt = ground_truth_from_transactions(tc.transform(valid, filter_price=False))
print(f"  验证用户: {len(gt):,}")

# ── 读 eval 模式 parquet ──
cache_dir = get_cache_dirs(full=False)["channel_cache_dir"]
cached_channels = {}
for ch in CHANNEL_NAMES:
    path = os.path.join(cache_dir, f"{ch}.parquet")
    if os.path.exists(path):
        cached_channels[ch] = CachedChannel(ch, path)
        print(f"  加载缓存: {ch}")
    else:
        print(f"  无缓存: {ch}")

rng = np.random.default_rng(SEED)
all_users = sorted(set(gt.keys()) & set().union(*[
    set(pl.read_parquet(os.path.join(cache_dir, f"{ch}.parquet"))["user_id"].unique().to_list())
    for ch in CHANNEL_NAMES if os.path.exists(os.path.join(cache_dir, f"{ch}.parquet"))
]))
sample_users = sorted(rng.choice(all_users, min(30000, len(all_users)), replace=False))
eval_users = sample_users[:EVAL_USERS]
print(f"  调参用户: {len(eval_users):,}")
del all_users


def evaluate(budgets, weights):
    fusion = MultiRecallFusion(channels=cached_channels, budgets=budgets, weights=weights,
                               track_meta=False, fusion_strategy=FUSION_STRATEGY)
    cands = fusion.recall_many(eval_users, limit=TOTAL_BUDGET)
    gt_eval = {u: gt[u] for u in eval_users if u in gt}
    return recall_at_k(gt_eval, cands, k=100), recall_at_k(gt_eval, cands, k=300)


def objective(trial):
    budgets = {ch: 300 for ch in CHANNEL_NAMES}

    weights = {ch: trial.suggest_int(f"w_{ch}", 1, 10) for ch in CHANNEL_NAMES}
    r100, r300 = evaluate(budgets, weights)
    trial.set_user_attr("recall100", float(r100))
    return r300


def main():
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    def callback(study, trial):
        w = {ch: trial.params[f"w_{ch}"] for ch in CHANNEL_NAMES}
        print(f"  [{trial.number:>3}] R@300={trial.value:.4f}  R@100={trial.user_attrs['recall100']:.4f}  "
              f"w={[w[c] for c in CHANNEL_NAMES]}")

    study.optimize(objective, n_trials=N_TRIALS, callbacks=[callback], show_progress_bar=False)

    best = study.best_params
    best_r100 = study.best_trial.user_attrs.get("recall100", 0)
    best_budgets = {ch: 300 for ch in CHANNEL_NAMES}
    best_weights = {ch: best[f"w_{ch}"] for ch in CHANNEL_NAMES}

    print(f"\n=== Best: R@300={study.best_value:.4f}  R@100={best_r100:.4f} ===")
    print(f"  budgets: {best_budgets}")
    print(f"  weights: {best_weights}")

    result = {"recall300": float(study.best_value), "recall100": float(best_r100),
              "budgets": best_budgets, "weights": best_weights}
    path = os.path.join(BASE, "output", "tune_recall_best.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n保存到: {path}")


if __name__ == "__main__":
    main()
