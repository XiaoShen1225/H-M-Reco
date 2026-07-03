"""Optuna 调优通道权重，优化 R@500（纯召回评估，无需训练 LGBM）

用法:
    python scripts/tune_channel_weights.py -n 50              # 全用户搜索
    python scripts/tune_channel_weights.py --tier low -n 50   # 分 tier 搜索
    python scripts/tune_channel_weights.py --all-tiers -n 30  # 依次搜 low/mid/high

每个 trial ~2s: 融合(1s) + R@500 计算(1s)，无需特征/训练/预测。
"""
import sys, os, time, json, gc, argparse, pathlib

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import optuna
import numpy as np
import polars as pl
from datetime import timedelta

from hm_recommender.config import OUTPUT_DIR, RANDOM_SEED, RECALL_CANDIDATE_LIMIT
from hm_recommender.cache import CacheLayout
from hm_recommender.data import DataContext, TransactionCleaner
from hm_recommender.evaluation import ground_truth_from_transactions
from hm_recommender.recall.fusion import MultiRecallFusion, CachedChannel
from hm_recommender.experiment import ChannelRegistry

optuna.logging.set_verbosity(optuna.logging.WARNING)

CHANNEL_NAMES = ChannelRegistry().enabled_names()
CV_CACHE = pathlib.Path(OUTPUT_DIR) / "cache_cv"
TIERS = ["low", "mid", "high"]
# 非相邻窗口，保证泛化验证
EVAL_CUTOFFS = [0, 21, 42]


def _recall_at_ks(cands_dict, gt, ks=(100, 300, 500)):
    """计算多个 Recall@k: cands_dict {uid: [items]}, gt {uid: set(items)}"""
    total_gt = 0
    hits = {k: 0 for k in ks}
    for uid, true_items in gt.items():
        if uid not in cands_dict:
            continue
        total_gt += len(true_items)
        cands = cands_dict[uid]
        for k in ks:
            hits[k] += len(set(cands[:k]) & true_items)
    denom = max(1, total_gt)
    return {k: round(hits[k] / denom, 6) for k in ks}


# ──────────── 全局共享数据 ────────────

print("加载共享数据 ...", flush=True)
t0 = time.time()
ctx = DataContext(cache_layout=CacheLayout.from_window(0))
_user_tier_df = ctx.user_freq_tier

# 通道缓存 (只加载需要的 cutoff)
_CHANNEL_CACHE = {}
for _c in EVAL_CUTOFFS:
    _ch_dir = CV_CACHE / f"cutoff_{_c}d" / "recall_channels"
    _cached = {}
    for _ch in CHANNEL_NAMES:
        _p = _ch_dir / f"{_ch}.parquet"
        if _p.exists():
            _cached[_ch] = CachedChannel(_ch, str(_p))
    _CHANNEL_CACHE[_c] = _cached

# GT 数据 (只需 valid transactions + GT)
# 注: transactions_raw 的 customer_id 已是 Int32, GT keys 直接就是 int
_MAX_DATE = ctx.transactions_raw["t_dat"].max()
_CUTOFF_GT = {}
for _c in EVAL_CUTOFFS:
    _ref = _MAX_DATE - timedelta(days=_c)
    _vs = _ref - timedelta(days=7)
    _ve = _ref
    _v = ctx.transactions_raw.filter(
        (pl.col("t_dat") >= _vs) & (pl.col("t_dat") <= _ve))
    _tc = TransactionCleaner().fit(ctx.transactions_raw.filter(pl.col("t_dat") < _vs))
    _v_cl = _tc.transform(_v, filter_price=False)
    _CUTOFF_GT[_c] = ground_truth_from_transactions(_v_cl)
    del _tc

del ctx
gc.collect()
print(f"  就绪 ({time.time()-t0:.0f}s)")


def _fuse_and_eval(cutoff, weights, tier=None):
    """融合通道并计算 R@500。tier 为 None 时评估全量用户。"""
    cached = _CHANNEL_CACHE[cutoff]
    fusion = MultiRecallFusion(
        channels=cached, budgets={ch: 300 for ch in CHANNEL_NAMES},
        weights=weights, track_meta=False, fusion_strategy="weighted_rrf",
    )
    gt_full = _CUTOFF_GT[cutoff]
    all_users = sorted(gt_full.keys())

    # 按 tier 过滤
    if tier is not None:
        tier_users = set(
            _user_tier_df.filter(pl.col("freq_tier") == tier)["user_id"].to_list())
        gt_sub = {u: gt_full[u] for u in all_users if u in tier_users}
    else:
        gt_sub = gt_full

    # 抽样 (加速评估)
    gt_users = sorted(gt_sub.keys())
    if len(gt_users) > 5000:
        rng = np.random.RandomState(RANDOM_SEED)
        sampled = set(rng.choice(gt_users, size=5000, replace=False).tolist())
        gt_sub = {u: gt_sub[u] for u in sampled}

    cands = fusion.recall_many(list(gt_sub.keys()), limit=500)
    recalls = _recall_at_ks(cands, gt_sub)
    return recalls  # {"R@100": ..., "R@300": ..., "R@500": ...}


def objective(trial):
    weights = {ch: trial.suggest_int(ch, 1, 15) for ch in CHANNEL_NAMES}
    t0 = time.time()
    all_recalls = {k: [] for k in (100, 300, 500)}
    for c in EVAL_CUTOFFS:
        r = _fuse_and_eval(c, weights, tier=_ACTIVE_TIER)
        for k, v in r.items():
            all_recalls[k].append(v)
    score = float(np.mean(all_recalls[500]))  # 优化目标: R@500
    w_str = ",".join(f"{ch}={weights[ch]}" for ch in CHANNEL_NAMES)
    tier_tag = f"[{_ACTIVE_TIER}] " if _ACTIVE_TIER else ""
    r_str = " ".join(f"R@{k}={np.mean(v):.4f}" for k, v in all_recalls.items())
    print(f"  [{trial.number:>3}] {tier_tag}w=[{w_str}] "
          f"{r_str} ({time.time()-t0:.0f}s)", flush=True)
    return score


def main():
    global _ACTIVE_TIER
    p = argparse.ArgumentParser()
    p.add_argument("-n", type=int, default=50)
    p.add_argument("--tier", choices=TIERS, default=None,
                   help="仅优化指定频次分层")
    p.add_argument("--all-tiers", action="store_true",
                   help="依次搜索 low/mid/high 三层权重")
    args = p.parse_args()

    tiers_to_run = TIERS if args.all_tiers else ([args.tier] if args.tier else [None])

    all_results = {}
    for tier in tiers_to_run:
        _ACTIVE_TIER = tier
        tier_tag = f" [tier={tier}]" if tier else ""
        print(f"\n{'='*60}")
        print(f"通道权重调优{tier_tag}: {args.n} trials, "
              f"窗口={EVAL_CUTOFFS}, 优化目标=R@500")
        print(f"通道: {CHANNEL_NAMES}\n")

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=610),
        )
        study.optimize(objective, n_trials=args.n, show_progress_bar=False)

        best = {ch: study.best_params[ch] for ch in CHANNEL_NAMES}
        print(f"\n最佳权重{tier_tag} (R@500={study.best_value:.4f}):")
        print(f"  {best}")

        result_path = pathlib.Path(BASE) / "output" / (
            f"tune_channel_weights_{tier}.json" if tier
            else "tune_channel_weights_best.json")
        result_path.parent.mkdir(parents=True, exist_ok=True)
        with open(result_path, "w") as f:
            json.dump({
                "r500_avg": float(study.best_value),
                "tier": tier,
                "weights": best,
            }, f, indent=2)
        print(f"  保存: {result_path}")

        # Top-3
        for i, t in enumerate(sorted(study.trials, key=lambda x: x.value, reverse=True)[:3]):
            w = {ch: t.params[ch] for ch in CHANNEL_NAMES}
            print(f"  #{i+1} R@500={t.value:.4f}  w={w}")

        all_results[tier or "all"] = best

    if args.all_tiers:
        print(f"\n{'='*60}")
        print("三层权重汇总 (供 experiment.py TIER_WEIGHTS 使用):")
        print(f"  {all_results}")


if __name__ == "__main__":
    main()
