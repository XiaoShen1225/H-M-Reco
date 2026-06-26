"""Optuna 调优通道权重，优化端到端 MAP@12（内存内快速评估）

用法:
    python scripts/tune_channel_weights.py -n 50      # 搜索最优权重
    python scripts/tune_channel_weights.py -n 100     # 更多 trial
    python scripts/tune_channel_weights.py --validate  # Top-3 权重 10 窗口验证

每个 trial ~60s: 融合(5s) + 特征加载(2s) + 样本构建(15s) + 训练(20s) + 评估(10s)
"""
import sys, os, re, time, json, gc, argparse, pathlib

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import optuna
import numpy as np
import polars as pl
from datetime import timedelta

from hm_recommender.config import (
    get_cache_dirs, OUTPUT_DIR, RANDOM_SEED, TOP_K,
    TRAIN_CHUNK_USERS, RECALL_CANDIDATE_LIMIT, LGB_PARAMS,
)
from hm_recommender.data import load_data, CustomerCleaner, ArticleCleaner, TransactionCleaner
from hm_recommender.data.loader import convert_customer_ids
from hm_recommender.models import TrainingSampleBuilder, LGBMRanker
from hm_recommender.evaluation import ground_truth_from_transactions, mapk
from hm_recommender.evaluation.cv_utils import load_feature_builder, load_user_id_map, PerWindowFusion
from hm_recommender.recall.fusion import MultiRecallFusion, CachedChannel
from hm_recommender.experiment import ChannelRegistry
from hm_recommender.pipeline import _predict_loop, _cold_start_fill

optuna.logging.set_verbosity(optuna.logging.WARNING)

CHANNEL_NAMES = ChannelRegistry().enabled_names()
CV_CACHE = pathlib.Path(OUTPUT_DIR) / "cache_cv"
EXP_PATH = pathlib.Path(BASE) / "src/hm_recommender/experiment.py"
ORIG_EXP = EXP_PATH.read_text(encoding="utf-8")

# ── 快速评估配置 ──
N_TRAIN_USERS = 5000
N_EVAL_USERS = 2000


def _set_weights(weights):
    content = EXP_PATH.read_text(encoding="utf-8")
    for ch, w in weights.items():
        content = re.sub(
            rf'("{ch}"\s*:\s*\{{\s*"module".*?"weight":\s*)\d+',
            rf'\g<1>{w}',
            content,
        )
    EXP_PATH.write_text(content, encoding="utf-8")


def _restore_weights():
    EXP_PATH.write_text(ORIG_EXP, encoding="utf-8")


# ──────────── 全局共享数据 (加载一次) ────────────

print("加载共享数据 ...", flush=True)
t0 = time.time()
_articles, _customers, _tx = load_data()

os.environ["HM_CV_CUTOFF_DAYS"] = "0"
_cd = get_cache_dirs(full=False)
_s2i = load_user_id_map(_cd["channel_cache_dir"], _cd["feat_store_dir"])
_customers_int = convert_customer_ids(_customers, _s2i)
_tx_int = convert_customer_ids(_tx, _s2i)
del _customers, _tx

# 预加载各 cutoff 的通道 parquet
_CHANNEL_CACHE = {}
for _c in [0, 7, 14, 21]:
    _ch_dir = CV_CACHE / f"cutoff_{_c}d" / "recall_channels"
    _cached = {}
    for _ch in CHANNEL_NAMES:
        _p = _ch_dir / f"{_ch}.parquet"
        if _p.exists():
            _cached[_ch] = CachedChannel(_ch, str(_p))
    _CHANNEL_CACHE[_c] = _cached

# 预加载各 cutoff 的 Feature Store + 交易数据
_MAX_DATE = _tx_int["t_dat"].max()
_CUTOFF_DATA = {}
for _c in [0, 7, 14]:
    os.environ["HM_CV_CUTOFF_DAYS"] = str(_c)
    _cd = get_cache_dirs(full=False)
    _ref = _MAX_DATE - timedelta(days=_c)
    _vs = _ref - timedelta(days=7)
    _ve = _ref
    _h = _tx_int.filter(pl.col("t_dat") < _vs)
    _v = _tx_int.filter((pl.col("t_dat") >= _vs) & (pl.col("t_dat") <= _ve))
    _tc = TransactionCleaner().fit(_h)
    _cc = CustomerCleaner().fit(_customers_int)
    _ac = ArticleCleaner().fit(_articles)
    _c_cl = _cc.transform(_customers_int)
    _a_cl = _ac.transform(_articles)
    _h_cl = _tc.transform(_h, filter_price=False)
    _v_cl = _tc.transform(_v, filter_price=False)
    _gt = ground_truth_from_transactions(_v_cl)
    _fb = load_feature_builder(_cd["feat_store_dir"], _a_cl, _c_cl, _h_cl)
    _trending = (_h_cl["article_id"].value_counts()
                 .head(max(RECALL_CANDIDATE_LIMIT, 12))["article_id"].to_list())
    _CUTOFF_DATA[_c] = dict(
        feat_builder=_fb, gt=_gt, v_clean=_v_cl, h_cl=_h_cl, c_cl=_c_cl,
        trending=_trending, rec_cache_dir=_cd["recall_cache_dir"],
        feat_store_dir=_cd["feat_store_dir"],
    )
    del _tc, _cc, _ac
del _tx_int
gc.collect()
print(f"  就绪 ({time.time()-t0:.0f}s)")


def _fuse_and_eval(cutoff, weights):
    """用指定权重融合通道并评估 MAP@12。返回 (map12, preds_dict)。"""
    cached = _CHANNEL_CACHE[cutoff]
    budgets = {ch: 300 for ch in CHANNEL_NAMES}
    fusion = MultiRecallFusion(
        channels=cached, budgets=budgets, weights=weights,
        track_meta=True, fusion_strategy="weighted_rrf",
    )

    cdata = _CUTOFF_DATA[cutoff]
    v_clean = cdata["v_clean"]
    gt = cdata["gt"]
    gt_users = sorted(gt.keys())

    if N_TRAIN_USERS < len(gt_users):
        rng = np.random.RandomState(RANDOM_SEED)
        sampled = set(rng.choice(gt_users, size=N_TRAIN_USERS, replace=False).tolist())
        v_clean = v_clean.filter(pl.col("customer_id").is_in(sampled))
        gt_sub = {u: gt[u] for u in sampled if u in gt}
        gt_users = sorted(gt_sub.keys())
    else:
        gt_sub = gt

    # 融合 (内存)
    all_users = v_clean["customer_id"].unique().to_list()
    cands, meta = fusion.recall_many_with_meta(all_users, limit=300)
    cands_df = cands.with_columns(pl.col("user_id").alias("customer_id")).drop("user_id")
    if meta is not None:
        meta_df = meta.with_columns(pl.col("user_id").alias("customer_id")).drop("user_id")
    else:
        meta_df = None

    # 写临时文件 (TrainingSampleBuilder 需要 parquet 路径)
    rec_dir = cdata["rec_cache_dir"]
    cands_path = pathlib.Path(rec_dir) / "recall_cands.parquet"
    meta_path = pathlib.Path(rec_dir) / "recall_meta.parquet"
    cands_df.write_parquet(str(cands_path))
    if meta_df is not None:
        meta_df.write_parquet(str(meta_path))

    # 训练样本
    cands_lazy = pl.scan_parquet(str(cands_path))
    meta_lazy = pl.scan_parquet(str(meta_path)) if meta_path.exists() else None
    sample_builder = TrainingSampleBuilder(None, cdata["feat_builder"], v_clean)
    samples = sample_builder.build(
        chunk_users=TRAIN_CHUNK_USERS, cands_lazy=cands_lazy, meta_lazy=meta_lazy)

    # 训练/验证切分
    all_uids = samples["customer_id"].unique().to_list()
    rng = np.random.RandomState(RANDOM_SEED)
    rng.shuffle(all_uids)
    n_val = int(len(all_uids) * 0.1)
    v_set = set(all_uids[:n_val]) if n_val > 0 else set()
    t_set = set(all_uids[n_val:]) if n_val > 0 else set(all_uids)

    ranker = LGBMRanker()
    if v_set:
        ranker.fit(
            samples.filter(pl.col("customer_id").is_in(t_set)),
            samples.filter(pl.col("customer_id").is_in(v_set)),
            n_models=1)
    else:
        ranker.fit(samples, n_models=1)

    # 评估
    eval_ids = sorted(gt_users)
    if N_EVAL_USERS < len(eval_ids):
        rng2 = np.random.RandomState(RANDOM_SEED + 1)
        eval_ids = sorted(rng2.choice(eval_ids, size=N_EVAL_USERS, replace=False).tolist())

    pf = PerWindowFusion(rec_dir, item_pop=cdata["trending"])
    subs, _ = _predict_loop(pf, cdata["feat_builder"], ranker, eval_ids, top_k=TOP_K)
    subs = _cold_start_fill(subs, _customers_int, cdata["trending"], pf,
                            top_k=TOP_K, target_users=set(eval_ids))

    preds = {}
    for s in subs:
        preds[s["customer_id"]] = [int(a) for a in s["prediction"].split()]
    eg = {u: gt_sub[u] for u in eval_ids if u in gt_sub}
    ep = {u: p for u, p in preds.items() if u in eg}

    del samples, ranker, cands_df
    gc.collect()

    return round(mapk(eg, ep, k=12), 6)


def objective(trial):
    weights = {ch: trial.suggest_int(ch, 1, 15) for ch in CHANNEL_NAMES}
    t0 = time.time()

    maps = []
    for cutoff in [0, 7, 14]:
        m = _fuse_and_eval(cutoff, weights)
        maps.append(m)

    score = float(np.mean(maps))
    w_str = ",".join(f"{ch}={weights[ch]}" for ch in CHANNEL_NAMES)
    print(f"  [{trial.number:>3}] w=[{w_str}] "
          f"MAP@12={score:.6f} (avg of {maps}) ({time.time()-t0:.0f}s)",
          flush=True)

    return score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-n", type=int, default=50)
    p.add_argument("--validate", action="store_true")
    args = p.parse_args()

    os.environ.pop("HM_CV_CUTOFF_DAYS", None)
    print(f"\n通道权重调优: {args.n} trials, "
          f"评估窗口=[0,7,14], {N_TRAIN_USERS}训练/{N_EVAL_USERS}评估用户")
    print(f"通道: {CHANNEL_NAMES}\n")

    try:
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=610),
        )
        study.optimize(objective, n_trials=args.n, show_progress_bar=False)

        best = {ch: study.best_params[ch] for ch in CHANNEL_NAMES}
        print(f"\n{'='*60}")
        print(f"最佳权重 (MAP@12={study.best_value:.6f}):")
        print(f"  {best}")

        result_path = pathlib.Path(BASE) / "output/tune_channel_weights_best.json"
        result_path.parent.mkdir(parents=True, exist_ok=True)
        with open(result_path, "w") as f:
            json.dump({
                "map12_avg": float(study.best_value),
                "weights": best,
                "budgets": {ch: 300 for ch in CHANNEL_NAMES},
            }, f, indent=2)
        print(f"\n保存: {result_path}")

        # Top-5
        print("\nTop-5 trials:")
        for i, t in enumerate(sorted(study.trials, key=lambda x: x.value, reverse=True)[:5]):
            w = {ch: t.params[ch] for ch in CHANNEL_NAMES}
            print(f"  #{i+1} MAP@12={t.value:.6f}  w={w}")

        # 应用最佳权重
        _set_weights(best)
        print(f"\n最佳权重已写入 experiment.py")

        if args.validate:
            print(f"\n{'='*60}")
            print("完整 10 窗口验证")
            print(f"{'='*60}")
            # 重建所有融合缓存
            import subprocess
            for c in [70, 63, 56, 49, 42, 35, 28, 21, 14, 7, 0]:
                env = os.environ.copy()
                env["HM_CV_CUTOFF_DAYS"] = str(c)
                subprocess.run(
                    [sys.executable, "scripts/fusion.py", "-f"],
                    cwd=BASE, env=env,
                )
            subprocess.run(
                [sys.executable, "scripts/run_cv.py", "--skip-build", "--joint",
                 "--train-windows", "70,63,56,49,42,35,28,21,14,7",
                 "--eval-windows", "0",
                 "-n", "5000", "--max-train-users", "20000"],
                cwd=BASE,
            )

    finally:
        _restore_weights()
        os.environ.pop("HM_CV_CUTOFF_DAYS", None)


if __name__ == "__main__":
    main()
