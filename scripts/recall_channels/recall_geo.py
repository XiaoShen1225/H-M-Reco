"""Geo-Based 区域热度召回通道缓存"""
import sys, os, time, gc

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _base import prepare_data, save_channel_cache_streaming, channel_cache_exists, common_args
from hm_recommender.recall.geo import GeoBasedRecall
from hm_recommender.config import RECALL_CACHE_K

CHANNEL = "geo"

if __name__ == "__main__":
    args = common_args().parse_args()

    if channel_cache_exists(CHANNEL, full=args.full) and not args.force:
        print(f"[{CHANNEL}] 缓存已存在 (--force 强制重建)")
        sys.exit(0)

    t0 = time.time()
    print("加载数据 ...")
    articles, customers, history_clean, user_idx, test_users = prepare_data(
        args.sample, args.users, full=args.full)

    print("构建 GeoBasedRecall (区域热度) ...")
    ch = GeoBasedRecall(articles, history_clean, customers=customers, user_index=user_idx)
    del articles, customers, history_clean, user_idx; gc.collect()

    print(f"生成召回候选 ({len(test_users):,} 用户)...")
    path = save_channel_cache_streaming(CHANNEL, ch, test_users, k=RECALL_CACHE_K,
                                        full=args.full, chunk_size=50000)
    print(f"[{CHANNEL}] 结果 → {path} ({time.time()-t0:.0f}s)")
