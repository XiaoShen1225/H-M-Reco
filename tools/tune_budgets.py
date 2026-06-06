"""
Optuna 调优召回通道 budget 分配

依赖: pip install optuna

用法:
    # 先缓存召回结果
    python tools/cache_recall.py -n 2000

    # 调参
    python tools/tune_budgets.py -t 100
"""
import sys, os, json
from datetime import timedelta

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import polars as pl
import optuna

from hm_recommender.data.loader import load_data, split_train_valid
from hm_recommender.config import CACHE_DIR

RECALL_CACHE_DIR = os.path.join(CACHE_DIR, "recall_cands")

# ── 导入缓存模块的函数 ──
sys.path.insert(0, BASE)
from tools.cache_recall import load_cached, evaluate_union, load_ground_truth


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("-t", "--trials", type=int, default=100,
                   help="Optuna trial 数 (default: 100)")
    p.add_argument("--storage", type=str, default=None,
                   help="Optuna storage URL (如 sqlite:///budgets.db, 默认内存)")
    p.add_argument("--study-name", type=str, default="budget_tuning")
    args = p.parse_args()

    # ── 加载缓存 ──
    print("Loading cached recall results...")
    channels = load_cached()
    ch_names = sorted(channels.keys())
    print(f"  Channels: {ch_names}")

    # ── 加载 GT ──
    _, _, transactions = load_data()
    max_date = transactions["t_dat"].max()
    valid_start = max_date - timedelta(days=7)
    gt_set = load_ground_truth(transactions, valid_start)

    # ── 测试用户（取缓存中有的）──
    all_users = sorted({uid for lookup in channels.values() for uid in lookup})
    print(f"  Users: {len(all_users)}")

    # ── 基线（均匀分配）──
    uniform_budget = {ch: 300 // len(ch_names) for ch in ch_names}
    # 补齐余数给第一个通道
    remainder = 300 - sum(uniform_budget.values())
    uniform_budget[ch_names[0]] += remainder

    rec, zero, hit, gt = evaluate_union(channels, uniform_budget, all_users, gt_set)
    print(f"\nBaseline (均匀分配 {uniform_budget}):")
    print(f"  Recall@300: {rec:.4f} ({hit}/{gt})  zero={zero:.1f}%")

    # ── Optuna ──
    study = optuna.create_study(
        direction="maximize",
        study_name=args.study_name,
        storage=args.storage,
        load_if_exists=True,
    )

    def objective(trial):
        budgets = {}
        remaining = 300
        for i, ch in enumerate(ch_names):
            low = 0
            high = remaining - (len(ch_names) - i - 1)  # 至少给后面每个留 1
            if high < low:
                high = low
            if i == len(ch_names) - 1:
                b = remaining
            else:
                b = trial.suggest_int(ch, low, max(high, low))
            budgets[ch] = b
            remaining -= b

        rec, zero, hit, gt = evaluate_union(channels, budgets, all_users, gt_set)
        return rec

    print(f"\nOptuna tuning ({args.trials} trials)...")
    study.optimize(objective, n_trials=args.trials)

    # ── 结果 ──
    print(f"\n{'='*55}")
    print(f"  Best trial: #{study.best_trial.number}")
    print(f"  Best recall@300: {study.best_value:.4f}")
    print(f"  Best budgets: {study.best_params}")
    print(f"{'='*55}")

    best_rec, best_zero, best_hit, best_gt = evaluate_union(
        channels, study.best_params, all_users, gt_set)
    print(f"\nBest result:")
    print(f"  Recall@300: {best_rec:.4f} ({best_hit}/{best_gt})  zero={best_zero:.1f}%")
    print(f"  Lift vs uniform: {(best_rec - rec) / rec * 100:+.1f}%")


if __name__ == "__main__":
    main()
