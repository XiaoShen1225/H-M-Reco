"""复购召回通道: 用户历史高频/近期购买过的商品"""
import sys, os, time
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hm_recommender.recall.repurchase import RepurchaseRecall
from _base import prepare_data, save_channel_cache_streaming, channel_cache_exists, common_args
from hm_recommender.config import RECALL_CACHE_K

CHANNEL = "repurchase"

if __name__ == "__main__":
    args = common_args().parse_args()

    if channel_cache_exists(CHANNEL, submit=args.submit, cutoff=args.cutoff) and not args.force:
        print(f"[{CHANNEL}] 缓存已存在 (--force 强制重建)")
        sys.exit(0)

    t0 = time.time()
    articles, customers, history_clean, user_idx, test_users = prepare_data(args.sample, args.users, submit=args.submit, cutoff=args.cutoff)
    ch = RepurchaseRecall(history_clean, user_index=user_idx)
    del articles, customers, history_clean, user_idx; import gc; gc.collect()
    path = save_channel_cache_streaming(CHANNEL, ch, test_users, k=RECALL_CACHE_K, submit=args.submit, cutoff=args.cutoff, chunk_size=50000)
    print(f"[{CHANNEL}] 结果 → {path} ({time.time()-t0:.1f}s)")
