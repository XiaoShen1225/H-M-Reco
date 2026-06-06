"""SVD 矩阵分解召回通道: 128维隐因子相似度召回"""
import sys, os, time
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hm_recommender.recall.svd_recall import SVDRecall
from _base import (
    prepare_data, save_channel_cache_streaming, channel_cache_exists,
    channel_state_dir, channel_state_exists, common_args,
)
from hm_recommender.config import RECALL_CANDIDATE_LIMIT

CHANNEL = "svd"

if __name__ == "__main__":
    args = common_args().parse_args()

    if channel_cache_exists(CHANNEL, full=args.full) and not args.force:
        print(f"[{CHANNEL}] 召回缓存已存在 (--force 强制重建)")
        sys.exit(0)

    t0 = time.time()
    articles, customers, history_clean, user_idx, test_users = prepare_data(args.sample, args.users, full=args.full)

    state_dir = channel_state_dir(CHANNEL, full=args.full)
    if not args.force and channel_state_exists(CHANNEL, full=args.full):
        print(f"[{CHANNEL}] 加载通道状态缓存: {state_dir}")
        ch = SVDRecall.from_cache(state_dir, articles=articles, user_index=user_idx)
    else:
        ch = SVDRecall(articles, history_clean, user_index=user_idx)
        ch.save(state_dir)
        print(f"[{CHANNEL}] 通道状态已缓存: {state_dir}")

    del articles, customers, history_clean, user_idx; import gc; gc.collect()
    path = save_channel_cache_streaming(CHANNEL, ch, test_users, k=RECALL_CANDIDATE_LIMIT, full=args.full, chunk_size=50000)
    print(f"[{CHANNEL}] 结果 → {path} ({time.time()-t0:.1f}s)")
