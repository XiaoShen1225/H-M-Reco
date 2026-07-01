"""
工业化实验框架：通道注册 + 特征分组 + 实验追踪 + 配置聚合

零外部依赖，纯 stdlib + polars/numpy。
"""
import copy
import json
import os
import pathlib
import sys
import time
import datetime
from dataclasses import dataclass, field
from uuid import uuid4

import numpy as np
from .utils import get_logger

logger = get_logger(__name__)
import polars as pl


# ═══════════════════════════════════════════════════════════════
# ChannelRegistry — 通道唯一定义、构建、启用/禁用
# ═══════════════════════════════════════════════════════════════

class ChannelRegistry:
    """召回通道注册表：60+ 处硬编码的单一事实来源。

    使用方式:
        registry = ChannelRegistry()
        registry.disable(["content", "visual"])
        channels = registry.build_all(articles, history, user_idx, customers)
        fusion = registry.build_fusion(channels, history)

    _CHANNEL_DEFS 是类级模板（只读），__init__ 做 deep copy 到实例级 _defs，
    确保 enable/disable 不污染其他实例（tests / 并发实验安全）。
    """

    # 通道规范定义（唯一的定义位置）
    # 键 = 通道短名，值 = {cls_path, kwargs, budget, weight, enabled}
    _CHANNEL_DEFS = {
        "rule": {
            "module": "hm_recommender.recall.rule",
            "class": "CandidateGenerator",
            "args": ["articles", "history"],
            "kwargs": {"user_index": None},
            "budget": 300, "weight": 2, "enabled": True,
        },
        "price_range": {
            "module": "hm_recommender.recall.price_range",
            "class": "PriceRangeRecall",
            "args": ["history"],
            "kwargs": {"user_index": None},
            "budget": 300, "weight": 1, "enabled": True,
        },
        "global_hot": {
            "module": "hm_recommender.recall.global_hot",
            "class": "GlobalHotRecall",
            "args": ["history"],
            "kwargs": {"user_index": None},
            "budget": 5, "weight": 3, "enabled": False,
        },
        "profile": {
            "module": "hm_recommender.recall.profile",
            "class": "UserProfileRecall",
            "args": ["customers", "history"],
            "kwargs": {"user_index": None},
            "budget": 300, "weight": 2, "enabled": True,
        },
        "repurchase": {
            "module": "hm_recommender.recall.repurchase",
            "class": "RepurchaseRecall",
            "args": ["history"],
            "kwargs": {"user_index": None},
            "budget": 300, "weight": 2, "enabled": True,
        },
        "cooccurrence": {
            "module": "hm_recommender.recall.cooccurrence",
            "class": "CooccurrenceRecall",
            "args": ["articles", "history"],
            "kwargs": {"user_index": None},
            "budget": 300, "weight": 3, "enabled": True,
        },
        "item2vec": {
            "module": "hm_recommender.recall.item2vec",
            "class": "Item2VecRecall",
            "args": ["articles", "history"],
            "kwargs": {"user_index": None},
            "budget": 300, "weight": 4, "enabled": False,
        },
        "item_attribute": {
            "module": "hm_recommender.recall.item_attribute",
            "class": "ItemAttributeRecall",
            "args": ["articles", "history"],
            "kwargs": {"user_index": None},
            "budget": 8, "weight": 3, "enabled": False,
        },
        "trending": {
            "module": "hm_recommender.recall.trending",
            "class": "TrendingRecall",
            "args": ["articles", "history"],
            "kwargs": {"user_index": None},
            "budget": 300, "weight": 10, "enabled": True,
        },
        "complement": {
            "module": "hm_recommender.recall.complement",
            "class": "ComplementRecall",
            "args": ["articles", "history"],
            "kwargs": {"user_index": None},
            "budget": 300, "weight": 4, "enabled": False,
        },
        "als": {
            "module": "hm_recommender.recall.als",
            "class": "ALSRecall",
            "args": ["articles", "history"],
            "kwargs": {"user_index": None},
            "budget": 300, "weight": 5, "enabled": False,
        },
        "bpr": {
            "module": "hm_recommender.recall.bpr",
            "class": "BPRRecall",
            "args": ["articles", "history"],
            "kwargs": {"user_index": None},
            "budget": 300, "weight": 1, "enabled": False,
        },
        "two_tower": {
            "module": "hm_recommender.recall.two_tower",
            "class": "TwoTowerRecall",
            "args": ["articles", "history"],
            "kwargs": {"user_index": None},
            "budget": 300, "weight": 8, "enabled": False,
        },
        "content": {
            "module": "hm_recommender.recall.content",
            "class": "ContentBasedRecall",
            "args": ["articles", "history"],
            "kwargs": {"user_index": None},
            "budget": 300, "weight": 5, "enabled": False,
        },
        "geo": {
            "module": "hm_recommender.recall.geo",
            "class": "GeoBasedRecall",
            "args": ["articles", "history", "customers"],
            "kwargs": {"user_index": None},
            "budget": 300, "weight": 5, "enabled": False,
        },
        "visual": {
            "module": "hm_recommender.recall.visual",
            "class": "VisualRecall",
            "args": ["articles", "history"],
            "kwargs": {"user_index": None},
            "budget": 300, "weight": 6, "enabled": False,
        },
    }

    # ── 查询接口 ──

    @classmethod
    def channel_names(cls):
        """所有已注册通道名（用于 recall_channel_* 特征列表，始终读类模板）"""
        return list(cls._CHANNEL_DEFS.keys())

    def enabled_names(self):
        """当前启用的通道名"""
        return [k for k, v in self._defs.items() if v.get("enabled", True)]

    def get_budgets(self):
        """返回 {channel_name: budget} 用于 MultiRecallFusion"""
        return {k: v["budget"] for k, v in self._defs.items()
                if v.get("enabled", True)}

    def get_weights(self):
        """返回 {channel_name: weight} 用于 MultiRecallFusion"""
        return {k: v["weight"] for k, v in self._defs.items()
                if v.get("enabled", True)}

    # ── 启用/禁用 ──

    def enable(self, names):
        for n in names:
            if n in self._defs:
                self._defs[n]["enabled"] = True

    def disable(self, names):
        for n in names:
            if n in self._defs:
                self._defs[n]["enabled"] = False

    def set_active(self, names):
        """仅启用指定通道，其余禁用"""
        for n in self._defs:
            self._defs[n]["enabled"] = (n in names)

    # ── 批量构建 ──

    def __init__(self):
        self._defs = copy.deepcopy(self._CHANNEL_DEFS)
        self._instances = {}

    def build_all(self, articles=None, history=None, user_index=None,
                  customers=None):
        """构建所有启用的通道。返回 {name: instance} dict。

        参数名映射: 通道定义的 'args'/'kwargs' 中的字符串键按以下规则查找实际对象:
          'articles'   → articles 参数
          'history'    → history 参数
          'customers'  → customers 参数
          'user_index' → user_index 参数（注入到 kwargs）
        """
        # 延迟导入，避免循环依赖
        from .recall.rule import CandidateGenerator
        from .recall.price_range import PriceRangeRecall
        from .recall.global_hot import GlobalHotRecall
        from .recall.profile import UserProfileRecall
        from .recall.repurchase import RepurchaseRecall
        try:
            from .recall.cooccurrence import CooccurrenceRecall
        except ImportError:
            CooccurrenceRecall = None
        from .recall.item_attribute import ItemAttributeRecall
        from .recall.trending import TrendingRecall
        from .recall.als import ALSRecall
        from .recall.bpr import BPRRecall
        from .recall.two_tower import TwoTowerRecall
        from .recall.content import ContentBasedRecall
        from .recall.geo import GeoBasedRecall
        try:
            from .recall.visual import VisualRecall
        except ImportError:
            VisualRecall = None

        _CLASS_MAP = {
            "CandidateGenerator": CandidateGenerator,
            "PriceRangeRecall": PriceRangeRecall,
            "GlobalHotRecall": GlobalHotRecall,
            "UserProfileRecall": UserProfileRecall,
            "RepurchaseRecall": RepurchaseRecall,
            "CooccurrenceRecall": CooccurrenceRecall,
            "ItemAttributeRecall": ItemAttributeRecall,
            "TrendingRecall": TrendingRecall,
            "ALSRecall": ALSRecall,
            "BPRRecall": BPRRecall,
            "TwoTowerRecall": TwoTowerRecall,
            "ContentBasedRecall": ContentBasedRecall,
            "GeoBasedRecall": GeoBasedRecall,
            "VisualRecall": VisualRecall,
        }

        _ARG_MAP = {
            "articles": articles, "history": history,
            "customers": customers, "user_index": user_index,
        }

        for name, spec in self._defs.items():
            if not spec.get("enabled", True):
                continue

            cls = _CLASS_MAP[spec["class"]]
            if cls is None:
                sys.stderr.write(f"  [WARN] 通道 {name} 跳过 (依赖不可用)\n")
                continue

            # 解析位置参数
            pos_args = [_ARG_MAP[a] for a in spec.get("args", [])]

            # 解析关键字参数（注入 user_index 到 kwargs）
            kw = dict(spec.get("kwargs", {}))
            kw["user_index"] = user_index  # 注入共享 UserIndex

            self._instances[name] = cls(*pos_args, **kw)

        return self._instances

    def build_fusion(self, channels=None, history=None, articles=None,
                       fusion_strategy="weighted_rrf"):
        if channels is None:
            channels = self._instances

        from .recall.fusion import MultiRecallFusion

        budgets = {k: v["budget"] for k, v in self._defs.items() if k in channels}
        weights = {k: v["weight"] for k, v in self._defs.items() if k in channels}

        return MultiRecallFusion(
            channels=channels,
            history=history,
            articles=articles,
            budgets=budgets,
            weights=weights,
            fusion_strategy=fusion_strategy,
        )


# ═══════════════════════════════════════════════════════════════
# FeatureGroupConfig — 特征分组开关
# ═══════════════════════════════════════════════════════════════

FEATURE_GROUPS = {
    "recall_channel": {
        "label": "召回通道来源",
        "patterns": ["recall_channel_"],
    },
    "item_stats": {
        "label": "商品热度统计",
        "patterns": ["item_sales_", "item_unique_customers",
                     "item_active_span", "item_days_since_last", "item_rank_"],
    },
    "user_stats": {
        "label": "用户活跃统计",
        "patterns": ["user_item_count", "user_days_", "user_sales_",
                     "user_avg_interval"],
    },
    "price": {
        "label": "价格交叉特征",
        "patterns": ["price_diff_", "price_ratio_", "price_tier_match",
                     "price_log_deviation"],
    },
    "user_profile": {
        "label": "用户画像编码",
        "patterns": ["user_age", "user_FN", "user_Active",
                     "club_member_status_code", "fashion_news_frequency_",
                     "postal_region_clean_code"],
    },
    "item_attrs": {
        "label": "商品属性编码",
        "patterns": ["_code"],  # product_type_name_code, etc.
    },
    "fav_matching": {
        "label": "用户偏好-商品匹配",
        "patterns": ["_fav_code"],
    },
    "cross_features": {
        "label": "用户-商品交叉特征",
        "patterns": ["item_popularity_ratio", "user_item_affinity",
                     "user_recency_score", "item_sales_trend",
                     "user_activity_density", "item_lifetime_ratio",
                     "user_item_share"],
    },
    "repurchase": {
        "label": "复购特征",
        "patterns": ["is_repurchase", "days_since_last_purchase_norm"],
    },
    "seasonal": {
        "label": "季节特征",
        "patterns": ["item_season_match", "user_season_match",
                     "user_season_diversity"],
    },
    "user_cat": {
        "label": "用户-品类交互",
        "patterns": ["user_bought_", "user_product_type_name_",
                     "user_department_no_", "user_index_group_name_",
                     "user_colour_group_name_", "user_garment_group_no_",
                     "user_section_no_", "user_graphical_appearance_name_",
                     "user_product_group_name_"],
    },
    "temporal_decay": {
        "label": "时序衰减",
        "patterns": ["item_sales_temporal_decay"],
    },
}


class FeatureGroupConfig:
    """特征分组开关：按组名启用/禁用特征列。

    使用方式:
        fgc = FeatureGroupConfig()
        fgc.disable(["repurchase", "seasonal"])
        active = fgc.filter_feature_names(all_names)
    """

    def __init__(self, overrides=None):
        self._enabled = {g: True for g in FEATURE_GROUPS}
        if overrides:
            for g, v in overrides.items():
                if g in self._enabled:
                    self._enabled[g] = bool(v)

    def enable(self, groups):
        for g in groups:
            if g in self._enabled:
                self._enabled[g] = True

    def disable(self, groups):
        for g in groups:
            if g in self._enabled:
                self._enabled[g] = False

    def is_enabled(self, group):
        return self._enabled.get(group, True)

    def filter_feature_names(self, all_names):
        """返回当前启用的特征列名子集"""
        allowed = set()
        for group, enabled in self._enabled.items():
            if enabled and group in FEATURE_GROUPS:
                patterns = FEATURE_GROUPS[group]["patterns"]
                for name in all_names:
                    if any(name.startswith(p) or p in name for p in patterns):
                        allowed.add(name)
        return [n for n in all_names if n in allowed]

    def active_groups(self):
        return [g for g, e in self._enabled.items() if e]


# ═══════════════════════════════════════════════════════════════
# ExperimentTracker — JSON 实验日志
# ═══════════════════════════════════════════════════════════════

class ExperimentTracker:
    """JSON 实验日志：记录配置、指标、SHAP、死特征。

    输出结构:
        output/experiments/<run_id>/
          ├── config.json     # 完整配置快照
          ├── metrics.json    # 各阶段指标
          ├── shap.json       # SHAP 重要性排序列表
          └── summary.json    # 单文件摘要（用于 compare）

    使用方式:
        tracker = ExperimentTracker("baseline_6ch")
        tracker.log_config({...})
        tracker.log_metric("training", {"ndcg@12": 0.45})
        tracker.save()
    """

    def __init__(self, run_name=None, base_dir=None):
        from .config import OUTPUT_DIR
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        uid = uuid4().hex[:6]
        self.run_id = f"{ts}_{uid}"
        self.run_name = run_name or self.run_id
        self.base_dir = pathlib.Path(base_dir or os.path.join(OUTPUT_DIR, "experiments"))
        self.run_dir = self.base_dir / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self._config = {}
        self._metrics = {}
        self._shap = []
        self._dead_features = []
        self._created_at = datetime.datetime.now().isoformat()

    def log_config(self, config_dict):
        self._config.update(config_dict)

    def log_metric(self, phase, metrics):
        self._metrics[phase] = metrics

    def log_shap(self, shap_importance):
        """shap_importance: [(feature_name, mean_abs_shap, mean_shap), ...]"""
        self._shap = [(f[0], float(f[1]), float(f[2]) if len(f) > 2 else 0.0)
                      for f in shap_importance]

    def log_dead_features(self, dead_list):
        """dead_list: [(feature_name, non_zero_count, total_count), ...]"""
        self._dead_features = [(d[0], d[1], d[2]) for d in dead_list]

    def log_timing(self, phase, seconds):
        if "__timing__" not in self._metrics:
            self._metrics["__timing__"] = {}
        self._metrics["__timing__"][phase] = float(seconds)

    def save(self):
        """写入所有 JSON 文件"""
        # config.json
        with open(self.run_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(self._config, f, ensure_ascii=False, indent=2)

        # metrics.json
        with open(self.run_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(self._metrics, f, ensure_ascii=False, indent=2)

        # shap.json
        if self._shap:
            with open(self.run_dir / "shap.json", "w", encoding="utf-8") as f:
                json.dump(self._shap, f, ensure_ascii=False, indent=2)

        # dead_features.txt
        if self._dead_features:
            with open(self.run_dir / "dead_features.json", "w", encoding="utf-8") as f:
                json.dump(self._dead_features, f, ensure_ascii=False, indent=2)

        # summary.json — 扁平摘要
        summary = {
            "run_id": self.run_id,
            "run_name": self.run_name,
            "created_at": self._created_at,
            "config_keys": sorted(self._config.keys()),
            "phases": sorted(self._metrics.keys()),
        }
        # 提取关键指标到摘要
        for phase, metrics in self._metrics.items():
            if isinstance(metrics, dict):
                for k, v in metrics.items():
                    if isinstance(v, (int, float, bool, str)):
                        summary[f"{phase}.{k}"] = v
        with open(self.run_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        logger.info(f"\n实验已保存: {self.run_dir}", flush=True)
        return self.run_dir

    @staticmethod
    def compare(run_id_a, run_id_b, base_dir=None):
        """对比两次实验的 delta"""
        from .config import OUTPUT_DIR
        base = pathlib.Path(base_dir or os.path.join(OUTPUT_DIR, "experiments"))
        a_dir = base / run_id_a / "summary.json"
        b_dir = base / run_id_b / "summary.json"

        if not a_dir.exists() or not b_dir.exists():
            missing = [p for p, e in [(run_id_a, a_dir.exists()), (run_id_b, b_dir.exists())] if not e]
            return {"error": f"实验未找到: {missing}"}

        with open(a_dir) as f:
            a = json.load(f)
        with open(b_dir) as f:
            b = json.load(f)

        delta = {}
        all_keys = set(a.keys()) | set(b.keys())
        for k in sorted(all_keys):
            va, vb = a.get(k), b.get(k)
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                delta[k] = {"a": va, "b": vb, "delta": vb - va}
            elif va != vb:
                delta[k] = {"a": va, "b": vb}
        return delta

    @staticmethod
    def list_runs(base_dir=None, n=10):
        """列出最近 n 个实验"""
        from .config import OUTPUT_DIR
        base = pathlib.Path(base_dir or os.path.join(OUTPUT_DIR, "experiments"))
        if not base.exists():
            return []

        runs = sorted(base.glob("*"), key=os.path.getmtime, reverse=True)
        result = []
        for r in runs[:n]:
            summary_path = r / "summary.json"
            if summary_path.exists():
                with open(summary_path) as f:
                    s = json.load(f)
                result.append({
                    "run_id": r.name,
                    "run_name": s.get("run_name", r.name),
                    "created_at": s.get("created_at", ""),
                })
            else:
                result.append({"run_id": r.name})
        return result


# ═══════════════════════════════════════════════════════════════
# PipelineConfig — 聚合配置 (dataclass)
# ═══════════════════════════════════════════════════════════════

@dataclass
class PipelineConfig:
    """管道运行的聚合配置，支持 CLI 覆盖"""
    sample_frac: float = None          # None=全量, 0.05=5% 快速验证
    channel_registry: ChannelRegistry = field(default_factory=ChannelRegistry)
    feature_groups: FeatureGroupConfig = field(default_factory=FeatureGroupConfig)
    lgb_params: dict = None
    run_shap: bool = True
    run_coverage: bool = True
    run_dead_features: bool = True
    use_cache: bool = True
    experiment_name: str = None
    tracker: ExperimentTracker = None

    def __post_init__(self):
        if self.lgb_params is None:
            from .config import LGB_PARAMS
            self.lgb_params = LGB_PARAMS.copy()

    @classmethod
    def from_cli(cls, argv=None):
        """从命令行参数解析配置覆盖。

        支持的参数:
          --sample, -s FLOAT    采样比例 (default: None=全量)
          --full                全量数据 (--sample None)
          --disable, -d STR     禁用通道 (逗号分隔)
          --disable-group STR   禁用特征组 (逗号分隔)
          --no-shap             跳过 SHAP
          --no-coverage         跳过通道覆盖率
          --name, -n STR        实验名称
          --compare ID_A ID_B   对比两次实验
          --list                列出最近实验
        """
        import sys
        args = list(argv) if argv else sys.argv[1:]

        config = cls()

        i = 0
        while i < len(args):
            a = args[i]
            if a in ("--sample", "-s") and i + 1 < len(args):
                val = args[i + 1]
                config.sample_frac = None if val.lower() == "none" else float(val)
                i += 2
            elif a == "--full":
                config.sample_frac = None
                i += 1
            elif a in ("--disable", "-d") and i + 1 < len(args):
                names = [n.strip() for n in args[i + 1].split(",")]
                config.channel_registry.disable(names)
                i += 2
            elif a == "--disable-group" and i + 1 < len(args):
                names = [n.strip() for n in args[i + 1].split(",")]
                config.feature_groups.disable(names)
                i += 2
            elif a == "--no-shap":
                config.run_shap = False
                i += 1
            elif a == "--no-coverage":
                config.run_coverage = False
                i += 1
            elif a in ("--name", "-n") and i + 1 < len(args):
                config.experiment_name = args[i + 1]
                i += 2
            elif a == "--compare" and i + 2 < len(args):
                return ("compare", args[i + 1], args[i + 2])
            elif a == "--list":
                return ("list",)
            else:
                i += 1

        return config
