"""统一调优入口: 召回参数 + 通道权重 + LightGBM 超参

用法:
    python scripts/tune.py --mode recall              # 召回通道权重 (R@500)
    python scripts/tune.py --mode channel-weights     # 通道权重 (MAP@12)
    python scripts/tune.py --mode lgb                 # LightGBM 超参
    python scripts/tune.py --mode recall -t 50        # 50 trials
"""
import sys, os, argparse
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))


def _tune_recall(args):
    """Optuna 调召回通道权重，最大化三窗口平均 Recall@500。"""
    import json, gc
    import optuna
    import polars as pl
    import numpy as np
    from datetime import timedelta

    from hm_recommender.cache import CacheLayout
    from hm_recommender.config import RECALL_CANDIDATE_LIMIT, RANDOM_SEED
    from hm_recommender.data import DataContext, TransactionCleaner
    from hm_recommender.evaluation import ground_truth_from_transactions, recall_at_k
    from hm_recommender.experiment import ChannelRegistry
    from hm_recommender.recall.fusion import MultiRecallFusion

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    CHANNEL_NAMES = ChannelRegistry().enabled_names()
    FINAL_LIMIT = RECALL_CANDIDATE_LIMIT
    RRF_K = 60
    N_TRIALS = args.trials
    EVAL_USERS_PER_WINDOW = args.users
    CUTOFFS = [70, 35, 0]

    # ── 预加载共享数据 (DataContext 一站式) ──
    print("加载共享数据...")
    ctx = DataContext(cache_layout=CacheLayout.from_window(0))
    transactions = ctx.transactions_raw
    max_date = transactions["t_dat"].max()
    str_to_int = ctx.str_to_int
    print(f"  交易: {transactions.height:,}, 最大日期: {max_date}")

    # ── 每窗口构建 GT + 加载通道数据 ──
    window_data = {}
    rng = np.random.default_rng(RANDOM_SEED)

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

    del transactions
    gc.collect()

    def evaluate(weights):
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

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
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
    out_path = os.path.join(BASE, "output", "tune_recall_best.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n保存到: {out_path}")

    print("\nTop-5 trials:")
    for i, t in enumerate(sorted(study.trials, key=lambda x: x.value, reverse=True)[:5]):
        w = {ch: t.params[f"w_{ch}"] for ch in CHANNEL_NAMES}
        print(f"  #{i+1} R@500={t.value:.4f}  w={w}")


def main():
    p = argparse.ArgumentParser(description="统一调优")
    p.add_argument("--mode", choices=["recall", "channel-weights", "lgb"],
                   default="recall", help="调优模式")
    p.add_argument("--trials", "-t", type=int, default=100, help="Optuna trial 数")
    p.add_argument("--users", "-n", type=int, default=10000, help="每窗口评估用户数")
    p.add_argument("--sample", "-s", type=float, default=None, help="采样比例 (lgb 模式)")
    args = p.parse_args()

    if args.mode == "recall":
        _tune_recall(args)
    elif args.mode == "channel-weights":
        print("请直接运行: python scripts/tune_channel_weights.py")
        sys.exit(0)
    elif args.mode == "lgb":
        print("请直接运行: python scripts/tune_lgb.py")
        sys.exit(0)


if __name__ == "__main__":
    main()
