"""
H&M 推荐系统全局配置
零硬编码路径：自动检测 Kaggle / 本地 / 环境变量
"""
import json
import datetime
import os
import pathlib

# ── 数据路径 ──────────────────────────────────────────
# 优先级: 环境变量 > Kaggle 默认路径 > 本地相对路径
DATA_DIR = os.getenv("DATA_DIR")

if DATA_DIR is None:
    kaggle_root = pathlib.Path("/kaggle/input/h-and-m-personalized-fashion-recommendations")
    if kaggle_root.exists():
        DATA_DIR = str(kaggle_root)  # Kaggle 平台
    else:
        project_root = pathlib.Path(__file__).parent.parent.parent
        # 优先 data/ 子目录，否则用项目根目录
        data_subdir = project_root / "data"
        DATA_DIR = str(data_subdir if data_subdir.exists() else project_root)

# ── 输出路径 ──────────────────────────────────────────
OUTPUT_DIR = str(pathlib.Path(__file__).parent.parent.parent / "output")

# ── 随机种子 ──────────────────────────────────────────
RANDOM_SEED = 610

# ── 推荐参数 ──────────────────────────────────────────
TOP_K = 12          # 最终推荐商品数
VALID_DAYS = 7      # 验证集天数

# ── 召回参数 ──────────────────────────────────────────
RECALL_CACHE_K = 300         # 每个通道缓存候选数（独立于候选池大小，给融合留空间）
RECALL_CANDIDATE_LIMIT = 500  # 每人最终候选数（融合后取 top N）
# 视觉召回 backbone: "resnet50" (2048-dim) 或 "vit_b16" (768-dim)
VISUAL_BACKBONE = "vit_b16"
# ── 负采样比例 ────────────────────────────────────────
# 实际负样本数受候选池大小隐式约束
NEG_SAMPLING_RATIO = 20   # 正:负 采样的目标乘数

# ── 硬件资源 ──────────────────────────────────────────
# CPU 线程数（None=自动检测，建议笔记本设 4~6 避免卡顿）
CPU_NUM_THREADS = int(os.getenv("CPU_NUM_THREADS", "0")) or None

# ── LightGBM 超参 ─────────────────────────────────────
LGB_PARAMS = {
    "objective": "lambdarank",
    "metric": ["ndcg", "map"],
    "boosting": "goss",
    "num_leaves": 127,
    "max_depth": 9,
    "learning_rate": 0.03,
    "feature_fraction": 0.7035,
    "top_rate": 0.2,
    "other_rate": 0.1,
    "min_data_in_leaf": 200,
    "lambda_l1": 1.0,
    "lambda_l2": 20.0,
    "min_sum_hessian_in_leaf": 0.01,
    "lambdarank_truncation_level": 25,
    "feature_pre_filter": False,
    "verbose": -1,
    "random_state": RANDOM_SEED,
    "eval_at": [12],
}
if CPU_NUM_THREADS:
    LGB_PARAMS["num_threads"] = CPU_NUM_THREADS

# ── SHAP 分析标记的伪特征（时间切分验证，|SHAP| < 0.0005）──
# 仅丢弃真正无区分度的特征，后续用时间切分验证集重新审计
# 注意：消融实验证实低 SHAP 特征仍有正则化作用，不可随意删除
DROPPED_FEATURES = {
    # SHAP 伪特征 (有值但 |SHAP|≈0, 模型未学到任何信号)
    "user_sales_14d", "club_member_status_code",
    # 死特征 (<1% 非零, 仅 32/5294 有复购数据)
    "is_repurchase", "days_since_last_purchase_norm",
    # user_bought_* 二元特征: 被 share 特征覆盖，SHAP=0
    "user_bought_product_type_name", "user_bought_colour_group_name",
    "user_bought_section_no", "user_bought_garment_group_no",
    "user_bought_product_group_name",
    "user_bought_department_no", "user_bought_graphical_appearance_name",
    "user_bought_index_group_name",
    # user_*_count: 被 share 特征覆盖
    "user_department_no_count", "user_product_type_name_count",
    "user_section_no_count", "user_product_group_name_count",
    "user_index_group_name_count", "user_graphical_appearance_name_count",
    "user_garment_group_no_count", "user_colour_group_name_count",
    # user_*_share: gain=0
    "user_section_no_share", "user_product_type_name_share",
    "user_index_group_name_share", "user_graphical_appearance_name_share",
    "user_garment_group_no_share", "user_department_no_share",
    "user_product_group_name_share",
    # fav_code: gain=0
    "product_type_name_fav_code", "section_no_fav_code",
    "colour_group_fav_code", "index_group_name_fav_code",
    # 时间敏感原始值: 已有对数/比值稳定化替代
    "item_sales_7d", "item_sales_14d", "item_sales_30d", "item_sales_60d", "item_sales_90d",
    "item_rank_7d", "item_rank_14d", "item_rank_30d",
    "user_sales_7d", "user_sales_14d", "user_sales_30d", "user_sales_60d", "user_sales_90d",
    "item_days_since_last", "user_days_since_last",
    "item_days_since_first_sale", "user_days_since_first",
    # 大刀阔斧 v1: 砍掉 log/ratio/trend/score/cross
    "log_item_sales_7d", "log_item_sales_30d",
    "log_user_sales_7d", "log_user_sales_30d", "log_user_sales_90d",
    "item_sales_trend_30d_90d", "user_sales_trend_30d_90d",
    "item_recency_score", "user_recency_score",
    "user_momentum", "user_activity_density",
    "user_item_affinity", "user_item_share",
    "item_popularity_ratio", "item_sales_temporal_decay", "item_lifetime_ratio",
    "user_basket_size_avg", "user_purchase_freq_trend",
}

# ── 分 tier 通道权重（Optuna 搜索，优化目标 R@500）───
# low: ≤3 次购买, mid: 4-15 次, high: 16+ 次
# 搜索命令: python scripts/tune_channel_weights.py --all-tiers -n 50
TIER_WEIGHTS = {
    "low":  {"trending": 12, "price_range": 7, "rule": 4, "cooccurrence": 3, "repurchase": 3, "profile": 1},
    "mid":  {"trending": 14, "repurchase": 11, "rule": 6, "cooccurrence": 5, "profile": 4, "price_range": 2},
    "high": {"trending": 12, "cooccurrence": 12, "rule": 9, "profile": 7, "repurchase": 4, "price_range": 3},
}

# ── 训练参数 ──────────────────────────────────────────
LGB_NUM_ROUNDS = 1500
LGB_EARLY_STOPPING = 15
TRAIN_CHUNK_USERS = 15000  # 训练阶段每块用户数 (30000 OOM, 5000 偏慢)
MODEL_PATH = str(pathlib.Path(OUTPUT_DIR) / "lgb_model.txt")

# ── 离线预处理中间产物 ──────────────────────────────────
# 缓存目录（与原始数据隔离，放在 output/ 下）

def get_cache_dirs(full: bool = False):
    """[弃用] 返回缓存路径字典。请改用 CacheLayout。

    full=True → output/cache_full/, full=False → output/cache/
    HM_CV_CUTOFF_DAYS 环境变量不为空时 → output/cache_cv/cutoff_{N}d/
    """
    from .cache import CacheLayout
    if os.environ.get("HM_CV_CUTOFF_DAYS"):
        layout = CacheLayout.from_env()
    elif full:
        layout = CacheLayout.submission()
    else:
        layout = CacheLayout.from_window(0)
    return {
        "cache_dir": layout.cache_dir,
        "feat_store_dir": layout.feat_store_dir,
        "recall_cache_dir": layout.recall_cache_dir,
        "channel_cache_dir": layout.channel_cache_dir,
        "sample_store_dir": layout.sample_store_dir,
        "channel_state_dir": str(pathlib.Path(layout.cache_dir) / "channels"),
    }

CACHE_DIR = str(pathlib.Path(OUTPUT_DIR) / "cache")

# FeatureBuilder 预计算统计量
FEAT_STORE_DIR = str(pathlib.Path(CACHE_DIR) / "features")
FEAT_ITEM_STATS    = str(pathlib.Path(FEAT_STORE_DIR) / "item_stats.parquet")
FEAT_USER_STATS    = str(pathlib.Path(FEAT_STORE_DIR) / "user_stats.parquet")
FEAT_FAV_MAP       = str(pathlib.Path(FEAT_STORE_DIR) / "fav_map.parquet")
FEAT_PRICE_MAP     = str(pathlib.Path(FEAT_STORE_DIR) / "price_map.parquet")
FEAT_TYPE_CODES    = str(pathlib.Path(FEAT_STORE_DIR) / "type_codes.pkl")
FEAT_GLOBAL_STATS  = str(pathlib.Path(FEAT_STORE_DIR) / "global_stats.json")

# 召回缓存
RECALL_CACHE_DIR = str(pathlib.Path(CACHE_DIR) / "recall")
# 逐通道召回缓存（每通道独立 parquet，用于 budget 调优）
CHANNEL_CACHE_DIR = str(pathlib.Path(CACHE_DIR) / "recall_channels")

# 训练样本
SAMPLE_STORE_DIR = str(pathlib.Path(CACHE_DIR) / "samples")
TRAIN_SAMPLES     = str(pathlib.Path(SAMPLE_STORE_DIR) / "train_samples.parquet")
VALID_SAMPLES     = str(pathlib.Path(SAMPLE_STORE_DIR) / "valid_samples.parquet")

# 版本元数据
VERSION_META_PATH = str(pathlib.Path(CACHE_DIR) / "version_meta.json")
PIPELINE_VERSION = "2.1.0"

# ── TF-IDF 参数 ───────────────────────────────────────
TFIDF_MAX_FEATURES = 50

# ── 长尾合并阈值 ──────────────────────────────────────
RARE_CATEGORY_THRESHOLD = 0.001

# ── 实验跟踪 ──────────────────────────────────────────
EXPERIMENT_DIR = os.path.join(OUTPUT_DIR, "experiments")


def ensure_output_dir():
    """确保输出和缓存目录存在（eval + full 两套路径）"""
    from .cache import CacheLayout
    pathlib.Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    for layout in [CacheLayout.from_window(0), CacheLayout.submission()]:
        layout.ensure_dirs()
        pathlib.Path(layout.cache_dir, "channels").mkdir(parents=True, exist_ok=True)


def save_version_meta(extra=None, full=False, cache_layout=None):
    """保存版本元数据到缓存目录。优先使用 cache_layout。"""
    from .cache import CacheLayout
    if cache_layout is None:
        cache_layout = CacheLayout.submission() if full else CacheLayout.from_window(0)
    path = str(pathlib.Path(cache_layout.cache_dir) / "version_meta.json")
    meta = {
        "pipeline_version": PIPELINE_VERSION,
        "created_at": datetime.datetime.now().isoformat(),
        "data_dir": DATA_DIR,
    }
    if extra:
        meta.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def load_version_meta(full=False, cache_layout=None):
    """加载版本元数据，缓存失效时返回 None。优先使用 cache_layout。"""
    from .cache import CacheLayout
    if cache_layout is None:
        cache_layout = CacheLayout.submission() if full else CacheLayout.from_window(0)
    path = str(pathlib.Path(cache_layout.cache_dir) / "version_meta.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def is_cache_stale(sample_frac=None):
    """检查缓存是否过期（数据文件比缓存新 或 采样范围不匹配时返回 True）"""
    meta = load_version_meta()
    if meta is None:
        return True
    # 检查数据范围是否匹配
    cached_sample = meta.get("sample")
    if cached_sample != sample_frac:
        return True
    # 检查数据文件是否有更新
    tx_path = pathlib.Path(DATA_DIR) / "transactions_train.csv"
    if tx_path.exists():
        cache_time = datetime.datetime.fromisoformat(meta["created_at"])
        data_mtime = datetime.datetime.fromtimestamp(tx_path.stat().st_mtime)
        if data_mtime > cache_time:
            return True
    return False
