"""召回层: 多通道召回 + 融合

重型依赖（torch/gensim/implicit/sentence-transformers）仅在对应通道被使用时才需要。
导入失败不影响 predict.py 等只用预计算缓存的脚本。
"""
import importlib, sys

from .base import AbstractRecallChannel
from .user_index import UserIndex
from .rule import CandidateGenerator
from .price_range import PriceRangeRecall
from .global_hot import GlobalHotRecall
from .profile import UserProfileRecall
from .repurchase import RepurchaseRecall
from .item_attribute import ItemAttributeRecall
from .trending import TrendingRecall
from .complement import ComplementRecall
from .geo import GeoBasedRecall
from .fusion import MultiRecallFusion, CachedChannel, get_popular_items

__all__ = [
    "AbstractRecallChannel", "UserIndex", "CandidateGenerator",
    "PriceRangeRecall", "GlobalHotRecall", "UserProfileRecall",
    "RepurchaseRecall", "ItemAttributeRecall", "TrendingRecall",
    "ComplementRecall", "GeoBasedRecall",
    "MultiRecallFusion", "CachedChannel", "get_popular_items",
]

# 以下通道依赖重型第三方库，导入失败时仅警告，不阻止模块加载
_heavy = {
    "cooccurrence": ("CooccurrenceRecall", "numba"),
    "item2vec": ("Item2VecRecall", "gensim"),
    "als": ("ALSRecall", "implicit"),
    "two_tower": ("TwoTowerRecall", "torch"),
    "content": ("ContentBasedRecall", "sentence_transformers"),
    "visual": ("VisualRecall", "torch torchvision"),
}

for _mod, (_name, _deps) in _heavy.items():
    try:
        _m = importlib.import_module(f".{_mod}", __package__)
        globals()[_name] = getattr(_m, _name)
        __all__.append(_name)
    except Exception as _e:
        sys.stderr.write(f"  [WARN] 召回通道 {_mod} 不可用 (缺少 {_deps})：{_e!r}\n")
