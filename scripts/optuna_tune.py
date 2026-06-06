"""
Optuna 预算调参 — 全通道 budget 分配优化，目标 Recall@100

流程:
  1. 构建所有通道（含 ItemCF 共现矩阵）
  2. 每个通道以 max_budget=150 预计算召回候选
  3. Optuna trial: 对每个通道采样 budget → 截取 top-k → union+dedup → recall@100

用法:
    python optuna_tune.py                          # 默认 200 trials, 2000 用户
    python optuna_tune.py -n 5000 -t 300           # 5000 用户, 300 trials
    python optuna_tune.py --storage sqlite:///recall.db  # 持久化
"""
import sys, os, time, gc, json
import argparse

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import optuna
import numpy as np
import polars as pl
from datetime import timedelta

from hm_recommender.data.loader import load_data
from hm_recommender.experiment import ChannelRegistry

CANDIDATE_LIMIT = 100  # 目标候选池大小
PRE_BUDGET = 150       # 预计算时每个通道取的最大候选数


def parse_args():
    p = argparse.ArgumentParser(description="Optuna 全通道预算调参 (Recall@100)")
    p.add_argument("-n", "--users", type=int, default=2000,
                   help="评估用户数 (default: 2000)")
    p.add_argument("-t", "--trials", type=int, default=100,
                   help="Optuna trial 数 (default: 100)")
    p.add_argument("--storage", type=str, default=None,
                   help="Optuna storage URL")
    p.add_argument("--study", type=str, default="recall_budget_100",
                   help="Study 名称")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    gc.collect()

    # ── 加载数据 ──
    articles, customers, transactions = load_data()
    max_date = transactions["t_dat"].max()
    valid_start = max_date - timedelta(days=7)
    history = transactions.filter(pl.col("t_dat") < valid_start)
    valid_tx = transactions.filter(pl.col("t_dat") >= valid_start)

    # ── Ground truth ──
    gt = (valid_tx.group_by("customer_id")
          .agg(pl.col("article_id").unique().alias("gt_items")))
    gt_users_all = [str(u) for u in gt["customer_id"].to_list()]
    gt_items = {str(u): set(int(a) for a in items)
                for u, items in zip(gt["customer_id"].to_list(),
                                    gt["gt_items"].to_list())}

    import random
    random.seed(610)
    n_test = min(args.users, len(gt_users_all))
    test_users = random.sample(gt_users_all, n_test)
    test_gt = {u: gt_items[u] for u in test_users if gt_items.get(u)}
    n_gt_items = sum(len(v) for v in test_gt.values())
    print(f"用户: {n_test:,}, GT items: {n_gt_items:,}", flush=True)

    # ── 构建所有启用通道 ──
    registry = ChannelRegistry()
    channels = registry.build_all(articles=articles, history=history,
                                  customers=customers)
    ch_names = sorted(channels.keys())
    print(f"通道 ({len(ch_names)}): {ch_names} | 构建: {time.time()-t0:.0f}s", flush=True)

    # ── 预计算各通道候选 (budget=PRE_BUDGET) ──
    print(f"预计算候选列表 (每通道 budget={PRE_BUDGET})...", flush=True)
    channel_cands = {}
    for ch_name in ch_names:
        print(f"  {ch_name}...", end=" ", flush=True)
        ch_t0 = time.time()
        gen = channels[ch_name]
        if hasattr(gen, "recall_many_batch"):
            cands_dict = gen.recall_many_batch(test_users, k=PRE_BUDGET)
        elif hasattr(gen, "recall_many"):
            cands_dict = gen.recall_many(test_users, k=PRE_BUDGET)
        else:
            cands_dict = {}
            for uid in test_users:
                c = gen.recall_one(uid, k=PRE_BUDGET)
                if c:
                    cands_dict[str(uid)] = c
        channel_cands[ch_name] = cands_dict
        n_items = sum(len(v) for v in cands_dict.values())
        n_users = len(cands_dict)
        print(f"{n_items:,} items / {n_users} users ({time.time()-ch_t0:.1f}s)", flush=True)

    pre_time = time.time() - t0
    print(f"预计算完成: {pre_time:.0f}s\n", flush=True)

    # ── Optuna 目标函数 ──
    def objective(trial):
        budgets = {}
        for ch_name in ch_names:
            budgets[ch_name] = trial.suggest_int(f"{ch_name}_budget", 5, PRE_BUDGET)

        total_hit = 0
        for uid in test_users:
            g = test_gt.get(uid, set())
            if not g:
                continue
            used = set()
            merged = []
            # 按注册表顺序 union+dedup
            for ch_name in ch_names:
                cands = channel_cands.get(ch_name, {}).get(uid, [])
                b = budgets[ch_name]
                for aid in cands[:b]:
                    if aid not in used:
                        merged.append(aid)
                        used.add(aid)
                        if len(merged) >= CANDIDATE_LIMIT:
                            break
                if len(merged) >= CANDIDATE_LIMIT:
                    break
            total_hit += len(g & set(merged))

        recall = total_hit / n_gt_items if n_gt_items > 0 else 0
        trial.set_user_attr("budgets", budgets)
        return recall

    print(f"启动 Optuna ({args.trials} trials, {len(ch_names)} 通道)...", flush=True)
    study = optuna.create_study(
        study_name=args.study,
        storage=args.storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=610),
    )
    study.optimize(objective, n_trials=args.trials)

    # ── 结果 ──
    best = study.best_trial
    best_budgets = best.user_attrs.get("budgets", {})

    print(f"\n{'='*60}")
    print(f"  Optuna 调参结果 — Recall@{CANDIDATE_LIMIT}")
    print(f"{'='*60}")
    print(f"  Best Recall@{CANDIDATE_LIMIT}: {best.value:.4f}")
    print(f"  Budgets:")
    for ch in ch_names:
        print(f"    {ch:>16}: {best_budgets.get(ch, '?'):>4}")

    # 默认配置的 recall
    default_budgets = {ch: 50 for ch in ch_names}
    dh, dg = 0, 0
    for uid in test_users:
        g = test_gt.get(uid, set())
        if not g:
            continue
        dg += len(g)
        used = set()
        merged = []
        for ch_name in ch_names:
            cands = channel_cands.get(ch_name, {}).get(uid, [])
            for aid in cands[:default_budgets[ch_name]]:
                if aid not in used:
                    merged.append(aid)
                    used.add(aid)
                    if len(merged) >= CANDIDATE_LIMIT:
                        break
            if len(merged) >= CANDIDATE_LIMIT:
                break
        dh += len(g & set(merged))
    default_recall = dh / dg if dg > 0 else 0

    print(f"\n  默认 budget=50 Recall@{CANDIDATE_LIMIT}: {default_recall:.4f}")
    print(f"  Optuna 提升: {best.value - default_recall:+.4f}")

    # Top-10 trials
    trials = sorted(study.trials, key=lambda t: t.value or 0, reverse=True)
    print(f"\n  Top-10 trials:")
    header = f"  {'Rank':>4}  {'Recall@100':>10}"
    for ch in ch_names:
        header += f"  {ch:>6}"
    print(header)
    for i, t in enumerate(trials[:10]):
        b = t.user_attrs.get("budgets", {})
        if not b:
            continue
        line = f"  {i+1:>4}  {t.value:>10.4f}"
        for ch in ch_names:
            line += f"  {b.get(ch, 0):>6}"
        print(line)

    total_time = time.time() - t0
    print(f"\n  总耗时: {total_time:.0f}s")

    # 保存结果
    out = {
        "candidate_limit": CANDIDATE_LIMIT,
        "best_recall": best.value,
        "best_budgets": best_budgets,
        "default_recall": default_recall,
        "n_users": n_test,
        "n_trials": args.trials,
        "channels": ch_names,
        "top10": [{f"rank": i+1, "recall": t.value,
                   "budgets": t.user_attrs.get("budgets", {})}
                  for i, t in enumerate(trials[:10])],
    }
    with open("optuna_result.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"  结果已保存: optuna_result.json")


if __name__ == "__main__":
    main()
