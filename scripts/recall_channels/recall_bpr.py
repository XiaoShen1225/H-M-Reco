"""BPR 矩阵分解召回: Bayesian Personalized Ranking — 隐语义协同过滤"""
import sys, os, time
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hm_recommender.recall.bpr import BPRRecall
from _base import (
    prepare_data, save_channel_cache_streaming, channel_cache_exists,
    channel_state_dir, channel_state_exists, common_args,
)
from hm_recommender.config import RECALL_CACHE_K

CHANNEL = "bpr"

if __name__ == "__main__":
    args = common_args().parse_args()

    if channel_cache_exists(CHANNEL, submit=args.submit, cutoff=args.cutoff) and not args.force:
        print(f"[{CHANNEL}] 召回缓存已存在 (--force 强制重建)")
        sys.exit(0)

    t0 = time.time()
    articles, customers, history_clean, user_idx, test_users = prepare_data(
        args.sample, args.users, submit=args.submit, cutoff=args.cutoff)

    state_dir = channel_state_dir(CHANNEL, submit=args.submit, cutoff=args.cutoff)

    if not args.force and channel_state_exists(CHANNEL, submit=args.submit, cutoff=args.cutoff):
        print(f"[{CHANNEL}] 加载通道状态缓存: {state_dir}")
        ch = BPRRecall.from_cache(state_dir, user_index=user_idx)
    else:
        ch = BPRRecall(articles, history_clean, user_index=user_idx,
                       factors=256, learning_rate=0.05,
                       regularization=0.01, iterations=100, top_k=300)
        ch.save(state_dir)
        print(f"[{CHANNEL}] 通道状态已缓存: {state_dir}")

    del articles, customers, history_clean, user_idx; import gc; gc.collect()
    path = save_channel_cache_streaming(
        CHANNEL, ch, test_users, k=RECALL_CACHE_K,
        submit=args.submit, cutoff=args.cutoff, chunk_size=50000)
    print(f"[{CHANNEL}] 结果 → {path} ({time.time()-t0:.1f}s)")
