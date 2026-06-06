"""召回层: 多通道召回 + 融合"""
from .base import AbstractRecallChannel
from .user_index import UserIndex
from .rule import CandidateGenerator
from .price_range import PriceRangeRecall
from .global_hot import GlobalHotRecall
from .profile import UserProfileRecall
from .repurchase import RepurchaseRecall
from .cooccurrence import CooccurrenceRecall
from .item2vec import Item2VecRecall
from .item_attribute import ItemAttributeRecall
from .trending import TrendingRecall
from .complement import ComplementRecall
from .als import ALSRecall
from .two_tower import TwoTowerRecall
from .content import ContentBasedRecall
from .geo import GeoBasedRecall
from .visual import VisualRecall
from .fusion import MultiRecallFusion, CachedChannel, get_popular_items

__all__ = [
    "AbstractRecallChannel",
    "UserIndex",
    "CandidateGenerator",
    "PriceRangeRecall",
    "GlobalHotRecall",
    "UserProfileRecall",
    "RepurchaseRecall",
    "CooccurrenceRecall",
    "Item2VecRecall",
    "ItemAttributeRecall",
    "TrendingRecall",
    "ComplementRecall",
    "ALSRecall",
    "TwoTowerRecall",
    "ContentBasedRecall",
    "GeoBasedRecall",
    "VisualRecall",
    "MultiRecallFusion",
    "CachedChannel",
    "get_popular_items",
]
