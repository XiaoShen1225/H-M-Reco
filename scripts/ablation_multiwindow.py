"""
多窗口联合训练消融 — 公平时序跨窗口泛化评估

固定框架：
  窗口: W14=[max-21,max-14], W7=[max-14,max-7], W0=[max-7,max]
  训练只用过去数据，评估分训内(天花板)和跨窗口(公平未来)

用法:
    python scripts/ablation_multiwindow.py -n 3000 -r 3
    python scripts/ablation_multiwindow.py -n 5000 -r 5 --num-rounds 500
"""
import sys, os, time, argparse, pathlib, json, gc

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import numpy as np
import polars as pl
from datetime import timedelta

from hm_recommender.config import (
    get_cache_dirs, OUTPUT_DIR, RANDOM_SEED, TOP_K, VISUAL_BACKBONE,
    TRAIN_CHUNK_USERS, RECALL_CANDIDATE_LIMIT, LGB_PARAMS,
)
from hm_recommender.data import load_data, CustomerCleaner, ArticleCleaner, TransactionCleaner
from hm_recommender.data.loader import build_user_id_mapping, convert_customer_ids
from hm_recommender.features import FeatureBuilder
from hm_recommender.recall.user_index import UserIndex
from hm_recommender.recall.visual_sim import get_visual_service
from hm_recommender.models import TrainingSampleBuilder, LGBMRanker
from hm_recommender.evaluation import ground_truth_from_transactions, mapk
from hm_recommender.pipeline import _predict_loop, _cold_start_fill
from hm_recommender.evaluation.cv_utils import PerWindowFusion

# ═══════════════════════════════════════════════════════════════
# 固定评估方案
# ═══════════════════════════════════════════════════════════════
# (模型名, 训练窗口列表, [(评估窗口, 标签)])
# 标签: "训内"=训练数据包含, "跨窗口"=训练数据不包含(公平未来)
SPECS = [
    ("7 only",  [7],     [(7, "训内"),  (0, "跨窗口")]),
    ("14 only", [14],    [(14, "训内"), (7, "跨窗口")]),
    ("14+7",    [14, 7], [(7, "训内"),  (0, "跨窗口")]),
    ("0 only",  [0],     [(0, "训内")]),
    ("7+0",     [7, 0],  [(0, "训内(含eval)")]),
]


def _preload_feature_store(feat_builder, feat_store_dir):
    for name in ["user_feat", "user_price", "fav", "cust_profile", "user_season", "user_season_div"]:
        feat_builder._fs_paths.pop(name, None)
    uidt_path = os.path.join(feat_store_dir, "user_item_dates.parquet")
    if os.path.exists(uidt_path) and feat_builder._user_item_dates_df is None:
        feat_builder._user_item_dates_df = pl.read_parquet(uidt_path)
        feat_builder._fs_paths.pop("user_item_dates", None)
    if feat_builder._user_cat_flat_dir is not None:
        cat_dfs = []
        for cat in feat_builder._cat_cols:
            cat_path = os.path.join(feat_builder._user_cat_flat_dir, f"{cat}.parquet")
            if os.path.exists(cat_path):
                cat_dfs.append(pl.read_parquet(cat_path).with_columns(pl.lit(cat).alias("cat_col")))
        if cat_dfs:
            feat_builder._user_cat_flat_all = pl.concat(cat_dfs)
        feat_builder._user_cat_flat_dir = None
    else:
        feat_builder._user_cat_flat_all = None


def _build_eval_infra(cutoff_days, articles, customers, transactions, str_to_int):
    """为指定 cutoff 构建评估基础设施。返回 (fb, fusion, gt, gt_users, pop)。"""
    os.environ["HM_CV_CUTOFF_DAYS"] = str(cutoff_days)
    dirs = get_cache_dirs(full=False)

    trans = convert_customer_ids(transactions.clone(), str_to_int)
    max_date = trans["t_dat"].max()
    if cutoff_days > 0:
        max_date = max_date - timedelta(days=cutoff_days)
    valid_start = max_date - timedelta(days=7)

    hist = trans.filter(pl.col("t_dat") < valid_start)
    valid = trans.filter((pl.col("t_dat") >= valid_start) & (pl.col("t_dat") <= max_date))
    gt = ground_truth_from_transactions(valid)

    cust_int = convert_customer_ids(customers.clone(), str_to_int)
    cc = CustomerCleaner().fit(cust_int)
    ac = ArticleCleaner().fit(articles)
    tc = TransactionCleaner().fit(hist)
    h_clean = tc.transform(hist, filter_price=False)

    eval_cache_dir = str(pathlib.Path(OUTPUT_DIR) / "cache")
    vsvc = get_visual_service(eval_cache_dir, backbone=VISUAL_BACKBONE)
    ui = UserIndex(h_clean)
    fb = FeatureBuilder.from_cache(
        dirs["feat_store_dir"], ac.transform(articles),
        cc.transform(cust_int), h_clean,
        visual_sim_service=vsvc, user_index=ui)
    _preload_feature_store(fb, dirs["feat_store_dir"])
    fb._visual_sim = vsvc
    fb._user_index = ui
    fb._visual_feature_names = ["vis_sim_max", "vis_sim_top3_mean", "vis_sim_latest"]
    fb.feature_names_ = fb._build_feature_names()

    pop = h_clean["article_id"].value_counts().head(max(RECALL_CANDIDATE_LIMIT, 12))["article_id"].to_list()
    fusion = PerWindowFusion(dirs["recall_cache_dir"], item_pop=pop)

    return fb, fusion, gt, sorted(gt.keys()), pop


def _build_train_samples(cutoff_days, articles, customers, transactions, str_to_int, n_users):
    """为指定 cutoff 构建训练样本 (只构建一次, 跨轮复用)。"""
    os.environ["HM_CV_CUTOFF_DAYS"] = str(cutoff_days)
    dirs = get_cache_dirs(full=False)
    eval_cache_dir = str(pathlib.Path(OUTPUT_DIR) / "cache")

    cust = convert_customer_ids(customers.clone(), str_to_int)
    trans = convert_customer_ids(transactions.clone(), str_to_int)

    max_date = trans["t_dat"].max()
    if cutoff_days > 0:
        max_date = max_date - timedelta(days=cutoff_days)
    valid_start = max_date - timedelta(days=7)

    hist = trans.filter(pl.col("t_dat") < valid_start)
    valid = trans.filter((pl.col("t_dat") >= valid_start) & (pl.col("t_dat") <= max_date))

    cc = CustomerCleaner().fit(cust)
    ac = ArticleCleaner().fit(articles)
    tc = TransactionCleaner().fit(hist)
    c_clean = cc.transform(cust)
    a_clean = ac.transform(articles)
    h_clean = tc.transform(hist, filter_price=False)
    v_clean = tc.transform(valid, filter_price=False)

    gt = ground_truth_from_transactions(v_clean)
    gt_users = sorted(gt.keys())
    if n_users and n_users < len(gt_users):
        rng = np.random.RandomState(RANDOM_SEED)
        train_users = set(rng.choice(gt_users, size=n_users, replace=False).tolist())
        v_clean = v_clean.filter(pl.col("customer_id").is_in(train_users))

    visual_svc = get_visual_service(eval_cache_dir, backbone=VISUAL_BACKBONE)
    user_idx = UserIndex(h_clean)
    feat_builder = FeatureBuilder.from_cache(
        dirs["feat_store_dir"], a_clean, c_clean, h_clean,
        visual_sim_service=visual_svc, user_index=user_idx)
    _preload_feature_store(feat_builder, dirs["feat_store_dir"])
    feat_builder._visual_sim = visual_svc
    feat_builder._user_index = user_idx
    feat_builder._visual_feature_names = ["vis_sim_max", "vis_sim_top3_mean", "vis_sim_latest"]
    feat_builder.feature_names_ = feat_builder._build_feature_names()

    cands_path = os.path.join(dirs["recall_cache_dir"], "recall_cands.parquet")
    meta_path = os.path.join(dirs["recall_cache_dir"], "recall_meta.parquet")
    cands_lazy = pl.scan_parquet(cands_path)
    meta_lazy = pl.scan_parquet(meta_path) if pathlib.Path(meta_path).exists() else None

    sample_builder = TrainingSampleBuilder(None, feat_builder, v_clean)
    samples = sample_builder.build(
        chunk_users=TRAIN_CHUNK_USERS, cands_lazy=cands_lazy, meta_lazy=meta_lazy)

    del feat_builder, user_idx, visual_svc, h_clean, v_clean
    gc.collect()
    return samples


def _train_model(df, params, valid_split, seed):
    """训练一个 LGBMRanker。返回 (ranker, best_iter)。"""
    uids = df["customer_id"].unique().to_list()
    rng = np.random.RandomState(seed)
    rng.shuffle(uids)
    n_v = int(len(uids) * valid_split)
    v_set = set(uids[:n_v])
    t_set = set(uids[n_v:])
    rk = LGBMRanker(params=params)
    ei = rk.fit(
        df.filter(pl.col("customer_id").is_in(t_set)),
        df.filter(pl.col("customer_id").is_in(v_set)))
    return rk, ei.get("best_iteration", "?")


def _eval_model(ranker, eval_infra, customers, eval_ids):
    """评估一个模型，返回 MAP@12。"""
    fb, fusion, gt = eval_infra["fb"], eval_infra["fusion"], eval_infra["gt"]
    subs, _ = _predict_loop(fusion, fb, ranker, eval_ids, top_k=TOP_K)
    subs = _cold_start_fill(subs, customers, eval_infra["pop"], fusion,
                            top_k=TOP_K, target_users=set(eval_ids))
    preds = {s["customer_id"]: [int(a) for a in s["prediction"].split()] for s in subs}
    eg = {u: gt[u] for u in eval_ids if u in gt}
    ep = {u: p for u, p in preds.items() if u in eg}
    return round(mapk(eg, ep, k=12), 6)


def main():
    p = argparse.ArgumentParser(description="多窗口联合训练消融")
    p.add_argument("--users", "-n", type=int, default=5000, help="每窗口训练用户数")
    p.add_argument("--eval-users", type=int, default=5000, help="每窗口评估用户数")
    p.add_argument("--rounds", "-r", type=int, default=1, help="重复轮数 (不同train/valid切分)")
    p.add_argument("--num-rounds", type=int, default=500, help="LightGBM训练轮数")
    args = p.parse_args()

    t_total = time.time()
    os.environ.pop("HM_CV_CUTOFF_DAYS", None)

    # ══════════════════════════════════════════════════════
    # Phase 1: 加载共享数据
    # ══════════════════════════════════════════════════════
    articles, customers, transactions = load_data()
    int_to_str, str_to_int = build_user_id_mapping(customers)

    # ══════════════════════════════════════════════════════
    # Phase 2: 构建评估基础设施 (一次性)
    # ══════════════════════════════════════════════════════
    print("Phase 2: 构建评估基础设施 (W14, W7, W0) ...")
    eval_infra = {}
    for cutoff in [14, 7, 0]:
        t0 = time.time()
        fb, fusion, gt, gt_users, pop = _build_eval_infra(
            cutoff, articles, customers, transactions, str_to_int)
        eval_infra[cutoff] = dict(fb=fb, fusion=fusion, gt=gt, gt_users=gt_users, pop=pop)
        print(f"  W{cutoff}: {len(gt_users):,} GT users ({time.time()-t0:.0f}s)")
    os.environ.pop("HM_CV_CUTOFF_DAYS", None)

    # ══════════════════════════════════════════════════════
    # Phase 3: 构建训练样本 (一次性, 跨轮复用)
    # ══════════════════════════════════════════════════════
    print("\nPhase 3: 构建训练样本 (W14, W7, W0) ...")
    raw_samples = {}
    for cutoff in [14, 7, 0]:
        t0 = time.time()
        raw_samples[cutoff] = _build_train_samples(
            cutoff, articles, customers, transactions, str_to_int, args.users)
        s = raw_samples[cutoff]
        print(f"  W{cutoff}: {s.height:,} samples, pos={s['label'].sum()}, "
              f"users={s['customer_id'].n_unique():,} ({time.time()-t0:.0f}s)")
    os.environ.pop("HM_CV_CUTOFF_DAYS", None)

    # 三窗口列对齐 (取交集)
    common_cols = sorted(
        set(raw_samples[14].columns) &
        set(raw_samples[7].columns) &
        set(raw_samples[0].columns))
    print(f"\n  三窗口公共列: {len(common_cols)}")
    for c in [14, 7, 0]:
        raw_samples[c] = raw_samples[c].select(common_cols)
    # dtype 对齐
    for col in common_cols:
        ref_dtype = raw_samples[7][col].dtype
        for c in [14, 0]:
            if raw_samples[c][col].dtype != ref_dtype:
                raw_samples[c] = raw_samples[c].with_columns(
                    raw_samples[c][col].cast(ref_dtype))

    # 合并训练集
    train_dfs = {
        (7,):    raw_samples[7],
        (14,):   raw_samples[14],
        (14, 7): pl.concat([raw_samples[14], raw_samples[7]]),
        (0,):    raw_samples[0],
        (7, 0):  pl.concat([raw_samples[7], raw_samples[0]]),
    }

    # ══════════════════════════════════════════════════════
    # Phase 4: 多轮训练 + 评估
    # ══════════════════════════════════════════════════════
    train_params = LGB_PARAMS.copy()
    train_params["num_rounds"] = args.num_rounds

    print(f"\nPhase 4: 训练+评估 ({args.rounds} 轮, {args.num_rounds} iters/轮)")
    print(f"{'='*70}")

    all_scores = []

    for rd in range(args.rounds):
        if args.rounds > 1:
            print(f"\n--- Round {rd+1}/{args.rounds} ---")

        # 训练
        models = {}
        for name, cuts, _ in SPECS:
            t0 = time.time()
            rk, bi = _train_model(train_dfs[tuple(cuts)], train_params, 0.2, RANDOM_SEED + rd)
            models[name] = rk
            df = train_dfs[tuple(cuts)]
            print(f"  训练 {name:<10} best_iter={bi:<5} "
                  f"pos={df['label'].sum():,} users={df['customer_id'].n_unique():,} "
                  f"({time.time()-t0:.0f}s)")

        # 评估
        rng_e = np.random.RandomState(RANDOM_SEED + rd)
        round_scores = {}
        print(f"  {'模型':<10} {'评估':<8} {'类型':<14} {'MAP@12':>10}")
        print(f"  {'-'*42}")

        for name, _, evals in SPECS:
            for eval_cutoff, tag in evals:
                infra = eval_infra[eval_cutoff]
                n_eval = min(args.eval_users, len(infra["gt_users"]))
                eval_ids = sorted(rng_e.choice(infra["gt_users"], size=n_eval, replace=False).tolist())
                m = _eval_model(models[name], infra, customers, eval_ids)
                key = f"{name}|{eval_cutoff}|{tag}"
                round_scores[key] = m
                print(f"  {name:<10} W{eval_cutoff:<7} {tag:<14} {m:>10.6f}")

        all_scores.append(round_scores)
        del models
        gc.collect()

    # ══════════════════════════════════════════════════════
    # Phase 5: 汇总报告
    # ══════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("公平时序泛化汇总 (多轮均值)")
    print(f"{'模型':<10} {'训内 MAP':>10} {'跨窗口 MAP':>12} {'过拟合度':>10}   {'说明'}")
    print("-" * 60)

    for name, cuts, evals in SPECS:
        scores = {}
        for eval_cutoff, tag in evals:
            key = f"{name}|{eval_cutoff}|{tag}"
            scores[tag] = np.mean([s[key] for s in all_scores])

        in_win_key = [t for _, t in evals if "训内" in t][0]
        in_win = scores[in_win_key]
        cross = scores.get("跨窗口", None)
        if cross is not None:
            delta_pct = (in_win - cross) / max(in_win, 1e-6) * 100
            print(f"  {name:<10} {in_win:>10.6f} {cross:>12.6f} {delta_pct:>9.1f}%   "
                  f"训{cuts} → eval")
        else:
            print(f"  {name:<10} {in_win:>10.6f} {'—':>12} {'—':>10}   训{cuts}")

    print(f"\n总耗时: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    main()
