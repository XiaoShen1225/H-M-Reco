"""
完整 CV：每窗口独立构建召回通道 + Feature Store + 融合 + 训练 + 评估

时间隔离 CV，消除召回泄露。每窗口独立：
  1. 召回通道 (基于窗口截止日期之前的历史数据)
  2. 融合缓存 (RRF)
  3. Feature Store (时间敏感特征)
  4. LightGBM 训练
  5. MAP@12 评估

窗口 (cutoff 天数前移):
  cutoff=14 → 验证 [max_date-21, max_date-14] (Window A)
  cutoff=7  → 验证 [max_date-14, max_date-7]  (Window B)
  cutoff=0  → 验证 [max_date-7,  max_date]   (Window C, 当前 eval)

用法:
    python scripts/run_cv.py                    # 三窗口全量
    python scripts/run_cv.py -w 14,0            # 只测 Window A + C
    python scripts/run_cv.py -n 5000            # 每窗口 5000 用户评估
    python scripts/run_cv.py --skip-build       # 仅训练+评估 (复用已有缓存)
    python scripts/run_cv.py --skip-build -w 14 # 单窗口快速验证

前置条件: python scripts/run_recall.py --full  # 生产全量 channels（视觉嵌入共享）
"""
import sys, os, time, argparse, pathlib, subprocess, json, gc

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import numpy as np
import polars as pl
from datetime import timedelta

from hm_recommender.config import (
    get_cache_dirs, OUTPUT_DIR, RANDOM_SEED, TOP_K, VISUAL_BACKBONE,
    TRAIN_CHUNK_USERS, VALID_SPLIT_RATIO, RECALL_CANDIDATE_LIMIT, ensure_output_dir,
    LGB_PARAMS, CPU_NUM_THREADS,
)
import hm_recommender.models.ranker as ranker_mod
from hm_recommender.data import load_data, CustomerCleaner, ArticleCleaner, TransactionCleaner
from hm_recommender.data.loader import convert_customer_ids
from hm_recommender.features import FeatureBuilder
from hm_recommender.recall.user_index import UserIndex
from hm_recommender.recall.visual_sim import get_visual_service
from hm_recommender.models import TrainingSampleBuilder, LGBMRanker
from hm_recommender.evaluation import ground_truth_from_transactions, mapk
from hm_recommender.pipeline import _predict_loop, _cold_start_fill

DEFAULT_CUTOFFS = [42, 35, 28, 21, 14, 7, 0]


class PerWindowFusion:
    """从 per-window parquet 惰性读取融合缓存，接口兼容 _predict_loop。"""

    def __init__(self, rec_cache_dir, item_pop=None):
        self._cands_lazy = pl.scan_parquet(os.path.join(rec_cache_dir, "recall_cands.parquet"))
        meta_path = os.path.join(rec_cache_dir, "recall_meta.parquet")
        self._meta_lazy = pl.scan_parquet(meta_path) if pathlib.Path(meta_path).exists() else None
        self._item_pop = item_pop or []

    def recall_channels_separately(self, user_ids, parallel=False):
        return {}

    def fuse_channel_results(self, channel_results, user_ids):
        uid_min, uid_max = int(min(user_ids)), int(max(user_ids))
        filtered = self._cands_lazy.filter(
            (pl.col("customer_id") >= uid_min) & (pl.col("customer_id") <= uid_max)
        ).collect()
        chunk_set = set(int(u) for u in user_ids)
        result = {}
        for row in filtered.iter_rows(named=True):
            uid = int(row["customer_id"])
            if uid in chunk_set:
                result[uid] = [int(a) for a in row["article_ids"]]
        for uid in user_ids:
            uid_int = int(uid)
            if uid_int not in result:
                result[uid_int] = []
        return result

    def get_all_recall_meta(self, user_ids):
        if self._meta_lazy is None:
            return {}
        uid_min, uid_max = int(min(user_ids)), int(max(user_ids))
        filtered = self._meta_lazy.filter(
            (pl.col("customer_id") >= uid_min) & (pl.col("customer_id") <= uid_max)
        ).collect()
        chunk_set = set(int(u) for u in user_ids)
        result = {}
        for row in filtered.iter_rows(named=True):
            uid = int(row["customer_id"])
            if uid in chunk_set:
                aid = int(row["article_id"])
                result.setdefault(uid, {})[aid] = {
                    "channel": row["channel"], "rank": int(row["rank"]),
                }
        return result


def _preload_feature_store(feat_builder, feat_store_dir):
    """预加载 Feature Store 表到内存。"""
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


def build_window_caches(cutoff_days, force=False):
    """为单个 CV 窗口构建召回通道 + 重排 + 融合 + Feature Store。"""
    import shutil

    env = os.environ.copy()
    env["HM_CV_CUTOFF_DAYS"] = str(cutoff_days)

    t0 = time.time()
    print(f"\n{'='*60}")
    print(f"[构建] cutoff={cutoff_days}d → output/cache_cv/cutoff_{cutoff_days}d/")
    print(f"{'='*60}")

    # 1. 召回通道
    print(f"\n  [1/3] 召回通道 ...")
    t1 = time.time()
    ret = subprocess.run(
        [sys.executable, "scripts/run_recall.py", "--skip-recall-rate"],
        cwd=BASE, env=env,
    )
    if ret.returncode != 0:
        print(f"  错误: run_recall.py 返回 {ret.returncode}")
        return False
    print(f"  完成 ({time.time()-t1:.0f}s)")

    # 2. 原始 RRF 融合（无重排）
    print(f"\n  [2/3] RRF 融合 (原始, 无重排) ...")
    t3 = time.time()
    cmd = [sys.executable, "scripts/fusion.py"]
    if force:
        cmd.append("-f")
    ret = subprocess.run(cmd, cwd=BASE, env=env)
    if ret.returncode != 0:
        print(f"  错误: fusion.py 返回 {ret.returncode}")
        return False
    print(f"  完成 ({time.time()-t3:.0f}s)")

    # 3. Feature Store
    print(f"\n  [3/3] Feature Store ...")
    t4 = time.time()
    feat_store = cv_cache_base / "features" / "misc.json"
    if not force and feat_store.exists():
        print(f"  已存在，跳过")
    else:
        cmd = [sys.executable, "scripts/prepare_features.py"]
        if force:
            cmd.append("--force")
        ret = subprocess.run(cmd, cwd=BASE, env=env)
        if ret.returncode != 0:
            print(f"  错误: prepare_features.py 返回 {ret.returncode}")
            return False
        print(f"  完成 ({time.time()-t4:.0f}s)")

    print(f"\n  构建总耗时: {time.time()-t0:.0f}s")
    return True


def _build_samples(cutoff_days, max_train_users=None, build_samples=True):
    """为指定 cutoff 构建训练样本和评估基础设施。
    返回 (samples_df, feat_builder, global_trending, gt, gt_users, customers_int,
           valid_start, valid_end, rec_cache_dir)。

    max_train_users: 限制训练样本的用户数，控制内存峰值（联合训练多窗口时必需）。
    build_samples: 是否构建训练样本 (评估窗口可跳过以省内存, 默认 True)。
    """
    articles, customers, transactions = load_data()

    os.environ["HM_CV_CUTOFF_DAYS"] = str(cutoff_days)
    cache_dirs = get_cache_dirs(full=False)
    feat_store_dir = cache_dirs["feat_store_dir"]
    rec_cache_dir = cache_dirs["recall_cache_dir"]
    ch_cache_dir = cache_dirs["channel_cache_dir"]

    map_path = os.path.join(ch_cache_dir, "user_id_map.json")
    if not os.path.exists(map_path):
        map_path = os.path.join(feat_store_dir, "user_id_map.json")
    with open(map_path) as f:
        int_to_str = json.load(f)
    str_to_int = {v: int(k) for k, v in int_to_str.items()}
    customers = convert_customer_ids(customers, str_to_int)
    transactions = convert_customer_ids(transactions, str_to_int)

    max_date = transactions["t_dat"].max()
    if cutoff_days > 0:
        max_date = max_date - timedelta(days=cutoff_days)
    valid_start = max_date - timedelta(days=7)
    valid_end = max_date

    history = transactions.filter(pl.col("t_dat") < valid_start)
    valid = transactions.filter(
        (pl.col("t_dat") >= valid_start) & (pl.col("t_dat") <= valid_end))
    del transactions

    cc = CustomerCleaner().fit(customers)
    ac = ArticleCleaner().fit(articles)
    tc = TransactionCleaner().fit(history)
    c_clean = cc.transform(customers)
    a_clean = ac.transform(articles)
    h_clean = tc.transform(history, filter_price=False)
    v_clean = tc.transform(valid, filter_price=False)
    del history

    gt = ground_truth_from_transactions(v_clean)
    gt_users = sorted(gt.keys())

    # ── 用户采样 (控制训练样本内存峰值) ──
    if max_train_users is not None and max_train_users < len(gt_users):
        rng_sample = np.random.RandomState(RANDOM_SEED)
        sampled_users = set(rng_sample.choice(
            gt_users, size=max_train_users, replace=False).tolist())
        v_clean = v_clean.filter(pl.col("customer_id").is_in(sampled_users))
        gt = {u: gt[u] for u in sampled_users if u in gt}
        gt_users = sorted(gt.keys())

    global_trending = (
        h_clean["article_id"].value_counts().head(max(RECALL_CANDIDATE_LIMIT, 12))["article_id"].to_list()
    )

    eval_cache_dir = str(pathlib.Path(OUTPUT_DIR) / "cache")
    visual_svc = get_visual_service(eval_cache_dir, backbone=VISUAL_BACKBONE)
    user_idx = UserIndex(h_clean)
    feat_builder = FeatureBuilder.from_cache(
        feat_store_dir, a_clean, c_clean, h_clean,
        visual_sim_service=visual_svc, user_index=user_idx)
    _preload_feature_store(feat_builder, feat_store_dir)
    feat_builder._visual_sim = visual_svc
    feat_builder._user_index = user_idx
    feat_builder._visual_feature_names = ["vis_sim_max", "vis_sim_top3_mean", "vis_sim_latest"]
    feat_builder.feature_names_ = feat_builder._build_feature_names()

    cands_path = os.path.join(rec_cache_dir, "recall_cands.parquet")
    meta_path = os.path.join(rec_cache_dir, "recall_meta.parquet")
    cands_lazy = pl.scan_parquet(cands_path)
    meta_lazy = pl.scan_parquet(meta_path) if pathlib.Path(meta_path).exists() else None
    if build_samples:
        sample_builder = TrainingSampleBuilder(None, feat_builder, v_clean)
        samples = sample_builder.build(
            chunk_users=TRAIN_CHUNK_USERS, cands_lazy=cands_lazy, meta_lazy=meta_lazy)
    else:
        samples = pl.DataFrame()

    return (samples, feat_builder, global_trending, gt, gt_users, customers,
            valid_start, valid_end, rec_cache_dir)


def eval_window(cutoff_days, n_eval_users):
    """训练 + 评估单个 CV 窗口。返回 {cutoff, valid_dates, n_gt_users, n_eval_users, map12, ...}。"""
    (samples, feat_builder, global_trending, gt, gt_users, customers,
     valid_start, valid_end, rec_cache_dir) = _build_samples(cutoff_days)

    t0 = time.time()
    print(f"\n{'='*60}")
    print(f"[评估] cutoff={cutoff_days}d")
    print(f"  验证期: {valid_start} ~ {valid_end}")
    print(f"  验证期买家: {len(gt_users):,}")
    print(f"{'='*60}")

    # ── 用户级 train/valid split ──
    all_uids = samples["customer_id"].unique().to_list()
    rng = np.random.RandomState(RANDOM_SEED)
    rng.shuffle(all_uids)
    n_valid_split = int(len(all_uids) * VALID_SPLIT_RATIO) if VALID_SPLIT_RATIO > 0 else 0
    if n_valid_split > 0:
        valid_split_users = set(all_uids[:n_valid_split])
        train_split_users = set(all_uids[n_valid_split:])
    else:
        valid_split_users = set()
        train_split_users = set(all_uids)

    train_df = samples.filter(pl.col("customer_id").is_in(train_split_users))
    valid_df = samples.filter(pl.col("customer_id").is_in(valid_split_users)) if valid_split_users else None
    print(f"  训练 {len(train_split_users):,} 用户 ({train_df.height:,} 样本), "
          f"验证 {len(valid_split_users):,} 用户")

    # ── 训练 LightGBM ──
    t_train = time.time()
    ranker = LGBMRanker()
    eval_info = ranker.fit(train_df, valid_df) if valid_df is not None else ranker.fit(train_df)
    best_iter = eval_info.get("best_iteration", 0)
    print(f"  训练完成: best_iter={best_iter} ({time.time()-t_train:.0f}s)")

    cv_model_dir = pathlib.Path(OUTPUT_DIR) / f"cache_cv/cutoff_{cutoff_days}d" / "model"
    cv_model_dir.mkdir(parents=True, exist_ok=True)
    model_path = str(cv_model_dir / "lgb_model.txt")
    ranker.save(model_path)
    print(f"  模型保存: {model_path}")
    del train_df, valid_df, samples
    gc.collect()

    # ── 预测 + MAP@12 ──
    eval_ids = sorted(gt_users)
    if n_eval_users and n_eval_users < len(eval_ids):
        rng2 = np.random.RandomState(RANDOM_SEED)
        eval_ids = sorted(rng2.choice(eval_ids, size=n_eval_users, replace=False).tolist())

    fusion = PerWindowFusion(rec_cache_dir, item_pop=global_trending)
    submissions_list, total_pairs = _predict_loop(
        fusion, feat_builder, ranker, eval_ids, top_k=TOP_K)
    submissions_list = _cold_start_fill(
        submissions_list, customers, global_trending, fusion,
        top_k=TOP_K, target_users=set(eval_ids))

    preds = {}
    for s in submissions_list:
        preds[s["customer_id"]] = [int(a) for a in s["prediction"].split()]
    eval_gt = {u: gt[u] for u in eval_ids if u in gt}
    eval_preds = {u: p for u, p in preds.items() if u in eval_gt}
    map12 = round(mapk(eval_gt, eval_preds, k=12), 6)

    pop_preds = {u: global_trending[:12] for u in eval_gt}
    pop_map12 = round(mapk(eval_gt, pop_preds, k=12), 6)

    elapsed = time.time() - t0

    result = {
        "cutoff": cutoff_days,
        "valid_dates": f"{valid_start} ~ {valid_end}",
        "n_gt_users": len(gt_users),
        "n_eval_users": len(eval_ids),
        "map12": map12,
        "pop_map12": pop_map12,
        "best_iter": best_iter,
        "n_training_pairs": total_pairs,
        "time_s": round(elapsed, 0),
    }
    print(f"\n  MAP@12: {map12:.6f} (热门 baseline: {pop_map12:.6f})")
    print(f"  耗时: {elapsed:.0f}s")

    del feat_builder, fusion, ranker, gt, customers
    gc.collect()

    return result


def eval_joint(train_cutoffs, eval_cutoffs, n_eval_users, lgb_params_override=None,
               apply_week_group=True, max_train_users=3000):
    """多窗口联合训练：合并 train_cutoffs 样本，训练单模型，在所有 eval_cutoffs 上评估。

    apply_week_group=True 时给 customer_id 追加 _w{cutoff} 后缀，使同一用户
    在不同窗口成为独立 query group（与银牌方案 Key=customer_id+week_index 对齐）。
    max_train_users: 每训练窗口最大用户数 (控制内存, 评估窗口不受限)。
    返回 list of {cutoff, map12, pop_map12, best_iter, ...}。
    """
    # 构建各窗口训练样本
    print(f"\n{'='*60}")
    print(f"[联合训练] 训练窗口: {train_cutoffs} → 评估窗口: {eval_cutoffs}")
    if apply_week_group:
        print(f"  周级分组: 启用 (customer_id → customer_id_w{{cutoff}})")
    if lgb_params_override:
        print(f"  参数覆盖: {lgb_params_override}")
    print(f"{'='*60}")

    window_data = {}
    for cutoff in train_cutoffs + list(set(eval_cutoffs) - set(train_cutoffs)):
        if cutoff in window_data:
            continue
        print(f"\n  构建窗口 cutoff={cutoff}d 样本 ...")
        t0 = time.time()
        is_train = cutoff in train_cutoffs
        mt = max_train_users if is_train else None
        (samples, fb, trending, gt, gt_users, customers,
         valid_start, valid_end, rec_cache_dir) = _build_samples(
            cutoff, max_train_users=mt, build_samples=is_train)
        window_data[cutoff] = dict(
            samples=samples, fb=fb, trending=trending, gt=gt, gt_users=gt_users,
            customers=customers, rec_cache_dir=rec_cache_dir, valid_dates=f"{valid_start} ~ {valid_end}")
        print(f"    耗时: {time.time()-t0:.0f}s")

        # ── 训练窗口：立即释放 feat_builder + customers (节省 ~500MB+ 每窗口) ──
        if is_train:
            window_data[cutoff]["fb"] = None
            window_data[cutoff]["customers"] = None
            gc.collect()

    # ── 周级查询分组：customer_id 追加窗口后缀 ──
    if apply_week_group:
        for cutoff in train_cutoffs:
            week_tag = f"_w{cutoff}"
            window_data[cutoff]["samples"] = \
                window_data[cutoff]["samples"].with_columns(
                    (pl.col("customer_id").cast(pl.Utf8) + pl.lit(week_tag))
                    .alias("customer_id")
                )

    # ── 列对齐 + 合并训练集 ──
    train_dfs = [window_data[c]["samples"] for c in train_cutoffs]
    common_cols = sorted(set.intersection(*[set(df.columns) for df in train_dfs]))
    for i in range(len(train_dfs)):
        train_dfs[i] = train_dfs[i].select(common_cols)
    ref_dtype = train_dfs[0]
    for i in range(1, len(train_dfs)):
        for col in common_cols:
            if ref_dtype[col].dtype != train_dfs[i][col].dtype:
                train_dfs[i] = train_dfs[i].with_columns(train_dfs[i][col].cast(ref_dtype[col].dtype))

    merged = pl.concat(train_dfs)
    print(f"\n  合并训练集: {merged.height:,} samples, pos={merged['label'].sum()}, "
          f"users={merged['customer_id'].n_unique():,}")

    # ── 训练 ──
    all_uids = merged["customer_id"].unique().to_list()
    rng = np.random.RandomState(RANDOM_SEED)
    rng.shuffle(all_uids)
    n_valid_split = int(len(all_uids) * VALID_SPLIT_RATIO) if VALID_SPLIT_RATIO > 0 else 0
    v_set = set(all_uids[:n_valid_split]) if n_valid_split > 0 else set()
    t_set = set(all_uids[n_valid_split:]) if n_valid_split > 0 else set(all_uids)

    t_train = time.time()
    model_params = LGB_PARAMS.copy()
    if lgb_params_override:
        model_params.update(lgb_params_override)
    ranker = LGBMRanker(params=model_params)
    group_col = "customer_id"  # 周级分组已内嵌在 customer_id 后缀中
    ei = ranker.fit(
        merged.filter(pl.col("customer_id").is_in(t_set)),
        merged.filter(pl.col("customer_id").is_in(v_set)) if v_set else None,
        group_col=group_col)
    best_iter = ei.get("best_iteration", 0)
    print(f"  联合训练完成: best_iter={best_iter} ({time.time()-t_train:.0f}s)")

    # 保存模型
    model_dir = pathlib.Path(OUTPUT_DIR) / "cache_cv" / "joint_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    ranker.save(str(model_dir / "lgb_model.txt"))

    del train_dfs, merged
    for c in train_cutoffs:
        window_data[c]["samples"] = None
    gc.collect()

    # ── 评估 (在所有 eval_cutoffs 上) ──
    results = []
    for cutoff in eval_cutoffs:
        wd = window_data[cutoff]
        eval_ids = sorted(wd["gt_users"])
        if n_eval_users and n_eval_users < len(eval_ids):
            rng2 = np.random.RandomState(RANDOM_SEED)
            eval_ids = sorted(rng2.choice(eval_ids, size=n_eval_users, replace=False).tolist())

        fusion = PerWindowFusion(wd["rec_cache_dir"], item_pop=wd["trending"])
        fb2 = wd["fb"]
        # 确保 feature_names 已构建 (长期存储的 FB 可能未初始化)
        if not fb2.feature_names_:
            fb2.feature_names_ = fb2._build_feature_names()

        subs, total_pairs = _predict_loop(fusion, fb2, ranker, eval_ids, top_k=TOP_K)
        subs = _cold_start_fill(subs, wd["customers"], wd["trending"], fusion,
                                top_k=TOP_K, target_users=set(eval_ids))
        preds = {s["customer_id"]: [int(a) for a in s["prediction"].split()] for s in subs}
        eg = {u: wd["gt"][u] for u in eval_ids if u in wd["gt"]}
        ep = {u: p for u, p in preds.items() if u in eg}
        map12 = round(mapk(eg, ep, k=12), 6)
        pop_map12 = round(mapk(eg, {u: wd["trending"][:12] for u in eg}, k=12), 6)

        tag = "训内" if cutoff in train_cutoffs else "跨窗口"
        print(f"  cutoff={cutoff}d ({tag}): MAP@12={map12:.6f} (热门={pop_map12:.6f})")

        results.append({
            "cutoff": cutoff,
            "valid_dates": wd["valid_dates"],
            "n_gt_users": len(wd["gt_users"]),
            "n_eval_users": len(eval_ids),
            "map12": map12,
            "pop_map12": pop_map12,
            "best_iter": best_iter,
            "n_training_pairs": total_pairs,
            "tag": tag,
        })

    return results


def main():
    p = argparse.ArgumentParser(description="完整 CV：时间隔离召回+特征+训练+评估")
    p.add_argument("--windows", "-w", type=str, default=None,
                   help=f"逗号分隔的 cutoff 值 (default: {','.join(map(str,DEFAULT_CUTOFFS))})")
    p.add_argument("--users", "-n", type=int, default=None,
                   help="每窗口评估用户数 (default: 全量验证期买家)")
    p.add_argument("--skip-build", action="store_true",
                   help="跳过缓存构建 (仅训练+评估)")
    p.add_argument("--force", "-f", action="store_true",
                   help="强制重建缓存")
    p.add_argument("--joint", action="store_true",
                   help="多窗口联合训练 (N-1 窗口训练 → 窗口0 评估)")
    p.add_argument("--train-windows", type=str, default=None,
                   help="联合训练模式的训练窗口 (default: 42,35,28,21,14,7)")
    p.add_argument("--eval-windows", type=str, default=None,
                   help="联合训练模式的评估窗口 (default: 0)")
    p.add_argument("--no-week-group", action="store_true",
                   help="禁用周级查询分组 (回退到旧行为, 用于对比)")
    p.add_argument("--params", type=str, default=None,
                   help='LightGBM 参数覆盖 (JSON), 如 \'{"lambda_l1":1.0,"num_leaves":31}\'')
    p.add_argument("--num-rounds", type=int, default=None,
                   help="覆盖训练轮数 (默认 LGB_NUM_ROUNDS=1500)")
    p.add_argument("--max-train-users", type=int, default=3000,
                   help="联合训练时每训练窗口最大用户数 (默认 3000, 0=不限)")
    args = p.parse_args()

    if args.windows:
        cutoffs = [int(x.strip()) for x in args.windows.split(",")]
    else:
        cutoffs = DEFAULT_CUTOFFS

    ensure_output_dir()
    os.environ.pop("HM_CV_CUTOFF_DAYS", None)

    if args.joint:
        if args.train_windows:
            train_cutoffs = [int(x.strip()) for x in args.train_windows.split(",")]
        else:
            train_cutoffs = [42, 35, 28, 21, 14, 7]
        if args.eval_windows:
            eval_cutoffs = [int(x.strip()) for x in args.eval_windows.split(",")]
        else:
            eval_cutoffs = [0]
        cutoffs = sorted(set(train_cutoffs + eval_cutoffs))
        print(f"联合训练模式: {train_cutoffs} → 评估窗口: {eval_cutoffs}")
    else:
        print(f"独立窗口 CV: {len(cutoffs)} 窗口 → {cutoffs}")
    if args.skip_build:
        print("模式: 仅训练+评估 (--skip-build)")
    print()

    # ── 各窗口构建 ──
    if not args.skip_build:
        for cutoff in cutoffs:
            if not build_window_caches(cutoff, force=args.force):
                print(f"\n窗口 cutoff={cutoff}d 构建失败，跳过评估")
                cutoffs = [c for c in cutoffs if c != cutoff]

    # ── 参数覆盖 ──
    lgb_override = None
    if args.params:
        try:
            lgb_override = json.loads(args.params)
        except json.JSONDecodeError:
            print(f"错误: --params JSON 解析失败: {args.params}")
            return
    if args.num_rounds:
        if lgb_override is None:
            lgb_override = {}
        lgb_override["num_rounds"] = args.num_rounds

    # ── 训练+评估 ──
    if args.joint:
        try:
            mt_users = args.max_train_users if args.max_train_users > 0 else None
            results = eval_joint(train_cutoffs=train_cutoffs, eval_cutoffs=eval_cutoffs,
                                n_eval_users=args.users, lgb_params_override=lgb_override,
                                apply_week_group=not args.no_week_group,
                                max_train_users=mt_users)
        except Exception as e:
            print(f"\n联合训练失败: {e}")
            import traceback
            traceback.print_exc()
            return
        finally:
            os.environ.pop("HM_CV_CUTOFF_DAYS", None)

        # ── 联合训练汇总 ──
        print(f"\n{'='*70}")
        print("多窗口联合训练汇总")
        print(f"{'='*70}")
        print(f"{'评估窗口':<10} {'类型':<10} {'MAP@12':>10} {'热门基线':>10} {'best_iter':>10}")
        print("-" * 58)
        for r in results:
            print(f"  cutoff={r['cutoff']}d  {r.get('tag',''):<10} "
                  f"{r['map12']:>10.6f} {r['pop_map12']:>10.6f} {r['best_iter']:>10}")

        cross = [r for r in results if r.get("tag") == "跨窗口"]
        in_win = [r for r in results if r.get("tag") == "训内"]
        if cross and in_win:
            in_avg = np.mean([r["map12"] for r in in_win])
            cross_val = cross[0]["map12"]
            gap_pct = (in_avg - cross_val) / max(in_avg, 1e-6) * 100
            print(f"\n  训内 MAP 均值: {in_avg:.6f}")
            print(f"  跨窗口→W0:     {cross_val:.6f}")
            print(f"  过拟合度:      {gap_pct:.1f}%")
    else:
        results = []
        for cutoff in cutoffs:
            try:
                r = eval_window(cutoff, args.users)
                results.append(r)
            except Exception as e:
                print(f"\n窗口 cutoff={cutoff}d 评估失败: {e}")
                import traceback
                traceback.print_exc()
            finally:
                os.environ.pop("HM_CV_CUTOFF_DAYS", None)
                gc.collect()

        # ── 汇总报告 ──
        if not results:
            print("\n所有窗口失败")
            return

        print(f"\n{'='*70}")
        print("完整 CV 汇总报告")
        print(f"{'='*70}")
        print(f"{'窗口':<12} {'验证期':<26} {'GT用户':<10} {'MAP@12':<10} {'热门基线':<10} {'best_iter':<10}")
        print("-" * 78)
        for r in results:
            tag = f"cutoff={r['cutoff']}d"
            print(f"{tag:<12} {r['valid_dates']:<26} {r['n_gt_users']:<10,} "
                  f"{r['map12']:<10.6f} {r['pop_map12']:<10.6f} {r['best_iter']:<10}")

        map_scores = [r["map12"] for r in results]
        if len(map_scores) >= 2:
            best = max(map_scores)
            worst = min(map_scores)
            drop_pct = (best - worst) / max(best, 1e-6) * 100
            print(f"\n  MAP@12 范围: {worst:.6f} ~ {best:.6f}")
            print(f"  最佳→最差降幅: {drop_pct:.1f}%")
            if drop_pct > 15:
                print(f"  ⚠ 降幅 > 15%，模型存在显著时间过拟合")
            else:
                print(f"  ✓ 降幅 ≤ 15%，模型时间泛化能力良好")

        # ── Kaggle 对比 ──
        print(f"\n  当前 eval (cutoff=0) MAP@12: {results[-1]['map12']:.6f}" if results else "")
        print(f"  Kaggle 提交 MAP@12 近似: 0.014 (63% 下降)")
        print(f"  完整 CV 应揭示过拟合发生在哪个时间窗口")

    print(f"{'='*70}")


if __name__ == "__main__":
    main()
