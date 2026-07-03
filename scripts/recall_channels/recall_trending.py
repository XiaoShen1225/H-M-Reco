"""时间衰减流行度召回通道缓存"""
import sys, os, time, gc
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hm_recommender.recall.trending import TrendingRecall
from _base import prepare_data, save_channel_cache_streaming, channel_cache_exists, common_args
from hm_recommender.config import RECALL_CACHE_K

CHANNEL = "trending"

if __name__ == "__main__":
    args = common_args().parse_args()

    if channel_cache_exists(CHANNEL, submit=args.submit, cutoff=args.cutoff) and not args.force:
        print(f"[{CHANNEL}] 缓存已存在 (--force 强制重建)")
        sys.exit(0)

    t0 = time.time()
    articles, customers, history_clean, user_idx, test_users = prepare_data(
        args.sample, args.users, submit=args.submit, cutoff=args.cutoff)
    ch = TrendingRecall(articles, history_clean, user_index=user_idx)
    del articles, history_clean, user_idx; gc.collect()
    path = save_channel_cache_streaming(CHANNEL, ch, test_users, k=RECALL_CACHE_K,
                                        submit=args.submit, cutoff=args.cutoff, chunk_size=50000)
    print(f"[{CHANNEL}] 结果 → {path} ({time.time()-t0:.1f}s)")
