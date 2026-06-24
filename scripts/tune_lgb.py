"""
Optuna LightGBM 超参调优 — 目标 valid MAP@12

用法:
    python scripts/tune_lgb.py                     # 全量数据
    python scripts/tune_lgb.py -s 0.05 -t 50       # 5% 采样, 50 trials
    python scripts/tune_lgb.py --storage sqlite:///lgb_tune.db  # 持久化
"""
import sys, os, time, argparse, pathlib, json, gc

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import optuna
import numpy as np
import polars as pl
import lightgbm as lgb
from datetime import timedelta

from hm_recommender.config import (
    get_cache_dirs, MODEL_PATH, RANDOM_SEED, LGB_NUM_ROUNDS, LGB_EARLY_STOPPING,
    DROPPED_FEATURES, ensure_output_dir, TRAIN_CHUNK_USERS, VISUAL_BACKBONE,
)
from hm_recommender.data import load_data, CustomerCleaner, ArticleCleaner, TransactionCleaner
from hm_recommender.features import FeatureBuilder
from hm_recommender.models import TrainingSampleBuilder, LGBMRanker
from hm_recommender.pipeline import _simple_holdout_split
from hm_recommender.recall import MultiRecallFusion, UserIndex
from hm_recommender.experiment import ChannelRegistry


def parse_args():
    p = argparse.ArgumentParser(description="Optuna LightGBM 超参调优")
    p.add_argument("--sample", "-s", type=float, default=None, help="采样比例 (default: 全量)")
    p.add_argument("--trials", "-t", type=int, default=100, help="Optuna trial 数")
    p.add_argument("--storage", type=str, default=None, help="Optuna storage URL")
    p.add_argument("--study", type=str, default="lgb_ranker_v2", help="Study 名称")
    return p.parse_args()


def prepare_data(sample_frac):
    """加载数据、清洗、构建特征 — 与 train.py 完全一致的流程"""
    ensure_output_dir()
    cache_dirs = get_cache_dirs(full=False)
    feat_store_dir = cache_dirs["feat_store_dir"]
    ch_cache_dir = cache_dirs["channel_cache_dir"]

    assert pathlib.Path(feat_store_dir, "misc.json").exists(), \
        "Feature Store 不存在，请先运行: python scripts/prepare_features.py"
    assert pathlib.Path(ch_cache_dir).is_dir(), \
        "通道缓存不存在，请先运行: python scripts/run_recall.py"

    t0 = time.time()
    articles, customers, transactions = load_data(sample_frac=sample_frac)

    max_date = transactions["t_dat"].max()
    valid_start = max_date - timedelta(days=7)
    history = transactions.filter(pl.col("t_dat") < valid_start)
    valid = transactions.filter(pl.col("t_dat") >= valid_start)

    cc = CustomerCleaner().fit(customers)
    ac = ArticleCleaner().fit(articles)
    tc = TransactionCleaner().fit(history)
    c_clean = cc.transform(customers)
    a_clean = ac.transform(articles)
    h_clean = tc.transform(history, filter_price=False)
    v_clean = tc.transform(valid, filter_price=False)

    print("加载 Feature Store ...")
    from hm_recommender.recall.visual_sim import get_visual_service
    visual_svc = get_visual_service(
        cache_dirs["cache_dir"], backbone=VISUAL_BACKBONE)
    user_idx = UserIndex(h_clean)
    feat_builder = FeatureBuilder.from_cache(
        feat_store_dir, a_clean, c_clean, h_clean,
        visual_sim_service=visual_svc, user_index=user_idx)

    print("加载召回融合 ...")
    registry = ChannelRegistry()
    fusion = MultiRecallFusion.from_channel_caches(
        ch_cache_dir, budgets=registry.get_budgets(), weights=registry.get_weights(),
        track_meta=True)

    print("构造训练样本 ...")
    sample_builder = TrainingSampleBuilder(fusion, feat_builder, v_clean)
    samples = sample_builder.build(chunk_users=TRAIN_CHUNK_USERS)
    train_df, valid_df = _simple_holdout_split(samples, valid)
    del samples
    gc.collect()

    print(f"数据准备完成 ({time.time()-t0:.0f}s): train={len(train_df):,}, valid={len(valid_df):,}")
    return train_df, valid_df


def get_train_valid_arrays(train_df, valid_df):
    """转为 LightGBM 所需的 numpy 数组 + group 信息（预先计算一次，全部 trial 复用）"""
    exclude = {"customer_id", "article_id", "label"} | DROPPED_FEATURES
    feat_cols = [c for c in train_df.columns if c not in exclude]

    train_df = train_df.sort("customer_id")
    valid_df = valid_df.sort("customer_id")

    X_train = train_df.select(feat_cols).cast(pl.Float32).to_numpy(order="c")
    y_train = train_df.select("label").cast(pl.Float32).to_numpy(order="c").ravel()
    train_groups = train_df.group_by("customer_id", maintain_order=True).len()["len"].to_list()

    X_valid = valid_df.select(feat_cols).cast(pl.Float32).to_numpy(order="c")
    y_valid = valid_df.select("label").cast(pl.Float32).to_numpy(order="c").ravel()
    valid_groups = valid_df.group_by("customer_id", maintain_order=True).len()["len"].to_list()

    return feat_cols, X_train, y_train, train_groups, X_valid, y_valid, valid_groups


def main():
    args = parse_args()
    t_total = time.time()

    train_df, valid_df = prepare_data(args.sample)
    feat_cols, X_train, y_train, train_groups, X_valid, y_valid, valid_groups = \
        get_train_valid_arrays(train_df, valid_df)

    dtrain = lgb.Dataset(X_train, label=y_train, group=train_groups, feature_name=feat_cols)
    dvalid = lgb.Dataset(X_valid, label=y_valid, group=valid_groups, reference=dtrain)

    del train_df, valid_df, X_train, y_train, X_valid, y_valid; gc.collect()

    def objective(trial):
        params = {
            "objective": "lambdarank",
            "metric": ["ndcg", "map"],
            "boosting": "gbdt",
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "bagging_freq": trial.suggest_int("bagging_freq", 1, 10),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 500, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 500.0, log=True),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 100.0, log=True),
            "min_sum_hessian_in_leaf": trial.suggest_float("min_sum_hessian_in_leaf", 1e-6, 1.0, log=True),
            "lambdarank_truncation_level": trial.suggest_int("lambdarank_truncation_level", 10, 50),
            "feature_pre_filter": False,
            "eval_at": [12],
            "verbose": -1,
            "random_state": RANDOM_SEED,
            "num_threads": 4,
        }

        callbacks = [
            lgb.early_stopping(LGB_EARLY_STOPPING),
        ]

        model = lgb.train(
            params,
            dtrain,
            num_boost_round=LGB_NUM_ROUNDS,
            valid_sets=[dtrain, dvalid],
            valid_names=["train", "valid"],
            callbacks=callbacks,
        )

        best_score = model.best_score["valid"]
        # 取 map@12，兼容 map@12 和 map@12(v2) 等变体
        map_keys = [k for k in best_score if "map" in k.lower()]
        map_val = best_score[map_keys[0]] if map_keys else 0.0

        trial.set_user_attr("best_iteration", model.best_iteration)
        trial.set_user_attr("best_ndcg", best_score.get("ndcg@12", 0))
        for k, v in best_score.items():
            trial.set_user_attr(f"score_{k}", v)

        return map_val

    print(f"\n启动 Optuna ({args.trials} trials) ...")
    study = optuna.create_study(
        study_name=args.study,
        storage=args.storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED),
    )
    study.optimize(objective, n_trials=args.trials)

    # ── 结果 ──
    best = study.best_trial
    print(f"\n{'='*60}")
    print(f"  Best MAP@12: {best.value:.6f}")
    print(f"  Best iteration: {best.user_attrs.get('best_iteration', '?')}")
    print(f"  Params:")
    for k, v in best.params.items():
        print(f"    {k}: {v}")

    # 更新 config
    print(f"\n  建议更新 config.py LGB_PARAMS:")
    print(f"  LGB_PARAMS = {{")
    print(f"      \"objective\": \"lambdarank\",")
    print(f"      \"metric\": [\"ndcg\", \"map\"],")
    print(f"      \"boosting\": \"gbdt\",")
    for k in ["num_leaves", "max_depth", "learning_rate", "feature_fraction",
               "bagging_fraction", "bagging_freq", "min_data_in_leaf",
               "min_child_weight", "lambda_l1", "lambda_l2",
               "min_sum_hessian_in_leaf", "lambdarank_truncation_level"]:
        v = best.params[k]
        if isinstance(v, float):
            print(f"      \"{k}\": {v:.5g},")
        else:
            print(f"      \"{k}\": {v},")
    print(f"      \"verbose\": -1,")
    print(f"      \"random_state\": RANDOM_SEED,")
    print(f"      \"feature_pre_filter\": False,")
    print(f"      \"eval_at\": [12],")
    print(f"  }}")

    print(f"\n  总耗时: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    main()
