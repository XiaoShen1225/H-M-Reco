"""Optuna 调参: 搜索最优 channel weight 组合, 最大化三窗口平均 Recall@500

在 70d/35d/0d 三个 CV 窗口上评估，防止权重对单时间窗口过拟合。
每窗口采样 10000 用户，向量化 RRF 融合。
"""
import sys, os
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import json
import optuna
import polars as pl
import numpy as np
from datetime import timedelta
from hm_recommender.config import RECALL_CANDIDATE_LIMIT
from hm_recommender.evaluation import ground_truth_from_transactions, recall_at_k
from hm_recommender.data.loader import load_data, convert_customer_ids
from hm_recommender.data import TransactionCleaner
from hm_recommender.experiment import ChannelRegistry
from hm_recommender.evaluation.cv_utils import load_user_id_map
from hm_recommender.recall.fusion import MultiRecallFusion

optuna.logging.set_verbosity(optuna.logging.WARNING)

CHANNEL_NAMES = ChannelRegistry().enabled_names()
FINAL_LIMIT = RECALL_CANDIDATE_LIMIT  # 500
N_TRIALS = 100
SEED = 610
EVAL_USERS_PER_WINDOW = 10000
CUTOFFS = [70, 35, 0]  # 三窗口，时间跨度最大
RRF_K = 60

# ── 预加载共享数据 ──
print("加载共享数据...")
articles, customers_raw, transactions_raw = load_data()

# ID 映射 (所有 CV 窗口共享同一映射)
eval_ch_dir = os.path.join(BASE, "output", "cache", "recall_channels")
eval_fs_dir = os.path.join(BASE, "output", "cache", "features")
str_to_int = load_user_id_map(eval_ch_dir, eval_fs_dir)

customers = convert_customer_ids(customers_raw, str_to_int)
transactions = convert_customer_ids(transactions_raw, str_to_int)
max_date = transactions["t_dat"].max()
del customers_raw, transactions_raw, customers
print(f"  交易: {transactions.height:,}, 最大日期: {max_date}")

# ── 每窗口构建 GT + 加载通道数据 ──
window_data = {}
rng = np.random.default_rng(SEED)

for cutoff in CUTOFFS:
    print(f"\n窗口 cutoff={cutoff}d ...")
    w_max_date = max_date - timedelta(days=cutoff) if cutoff > 0 else max_date
    w_valid_start = w_max_date - timedelta(days=7)

    train_tx = transactions.filter(pl.col("t_dat") < w_valid_start)
    valid_tx = transactions.filter(
        (pl.col("t_dat") >= w_valid_start) & (pl.col("t_dat") <= w_max_date))

    tc = TransactionCleaner()
    tc.fit(train_tx)
    valid_clean = tc.transform(valid_tx, filter_price=False)
    gt = ground_truth_from_transactions(valid_clean)
    del train_tx, valid_tx, valid_clean

    # 加载通道数据
    cv_ch_dir = os.path.join(BASE, "output", "cache_cv", f"cutoff_{cutoff}d", "recall_channels")
    ch_users = set()
    for ch in CHANNEL_NAMES:
        ch_path = os.path.join(cv_ch_dir, f"{ch}.parquet")
        if os.path.exists(ch_path):
            ch_users.update(
                pl.read_parquet(ch_path).select("user_id").unique()["user_id"].to_list())

    available = sorted(set(gt.keys()) & ch_users)
    n_sample = min(EVAL_USERS_PER_WINDOW, len(available))
    sampled = sorted(rng.choice(available, n_sample, replace=False).tolist())
    eval_set = set(sampled)
    print(f"  可用: {len(available):,}, 采样: {n_sample:,}")

    # 预加载通道 DataFrames
    channel_frames = {}
    total_rows = 0
    for ch in CHANNEL_NAMES:
        ch_path = os.path.join(cv_ch_dir, f"{ch}.parquet")
        if os.path.exists(ch_path):
            df = (
                pl.scan_parquet(ch_path)
                .filter(pl.col("user_id").is_in(eval_set))
                .select([
                    pl.col("user_id").cast(pl.Int32),
                    pl.col("article_id").cast(pl.Int32),
                    pl.col("rank").cast(pl.Int32),
                ])
                .collect()
            )
            channel_frames[ch] = df
            total_rows += df.height
    print(f"  通道数据: {total_rows:,} 行, {len(channel_frames)} 通道")

    window_data[cutoff] = {
        "channel_frames": channel_frames,
        "gt": {u: gt[u] for u in sampled if u in gt},
    }
    del gt, ch_users, available, sampled, eval_set

del transactions, articles

# ── 评估 ──
def evaluate(weights):
    """三窗口平均 Recall"""
    r100s, r500s = [], []
    for cutoff in CUTOFFS:
        wd = window_data[cutoff]
        cands, _ = MultiRecallFusion.fuse_dataframes_weighted_rrf(
            wd["channel_frames"], weights, limit=FINAL_LIMIT, k=RRF_K)
        r100s.append(recall_at_k(wd["gt"], cands, k=100))
        r500s.append(recall_at_k(wd["gt"], cands, k=FINAL_LIMIT))
    return float(np.mean(r100s)), float(np.mean(r500s))


def objective(trial):
    weights = {ch: trial.suggest_int(f"w_{ch}", 1, 10) for ch in CHANNEL_NAMES}
    r100, r500 = evaluate(weights)
    trial.set_user_attr("recall100", r100)
    return r500


def main():
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    def callback(study, trial):
        w = {ch: trial.params[f"w_{ch}"] for ch in CHANNEL_NAMES}
        print(f"  [{trial.number:>3}] R@500={trial.value:.4f}  "
              f"R@100={trial.user_attrs['recall100']:.4f}  "
              f"w={[w[c] for c in CHANNEL_NAMES]}")

    study.optimize(objective, n_trials=N_TRIALS, callbacks=[callback], show_progress_bar=False)

    best = study.best_params
    best_r100 = study.best_trial.user_attrs.get("recall100", 0)
    best_weights = {ch: best[f"w_{ch}"] for ch in CHANNEL_NAMES}

    print(f"\n=== Best: R@500={study.best_value:.4f}  R@100={best_r100:.4f} ===")
    print(f"  weights: {best_weights}")

    # 逐窗口最优 Recall
    print("\n逐窗口最优权重评估:")
    for cutoff in CUTOFFS:
        wd = window_data[cutoff]
        cands, _ = MultiRecallFusion.fuse_dataframes_weighted_rrf(
            wd["channel_frames"], best_weights, limit=FINAL_LIMIT, k=RRF_K)
        r100 = recall_at_k(wd["gt"], cands, k=100)
        r500 = recall_at_k(wd["gt"], cands, k=FINAL_LIMIT)
        print(f"  cutoff={cutoff}d: R@100={r100:.4f}  R@500={r500:.4f}")

    result = {
        "recall500": float(study.best_value),
        "recall100": float(best_r100),
        "weights": best_weights,
        "limit": FINAL_LIMIT,
        "cutoffs": CUTOFFS,
        "users_per_window": EVAL_USERS_PER_WINDOW,
    }
    path = os.path.join(BASE, "output", "tune_recall_best.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n保存到: {path}")

    # Top-5
    print("\nTop-5 trials:")
    for i, t in enumerate(sorted(study.trials, key=lambda x: x.value, reverse=True)[:5]):
        w = {ch: t.params[f"w_{ch}"] for ch in CHANNEL_NAMES}
        print(f"  #{i+1} R@500={t.value:.4f}  w={w}")


if __name__ == "__main__":
    main()
