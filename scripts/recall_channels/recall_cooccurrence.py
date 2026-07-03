"""共现召回通道: Item-based CF (时间加权 Jaccard + numba + 视觉补充) — 支持 λ 网格搜索"""
import sys, os, time
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hm_recommender.recall.cooccurrence import CooccurrenceRecall
from hm_recommender.recall.visual_sim import get_visual_service
from _base import (
    prepare_data, save_channel_cache_streaming, channel_cache_exists,
    channel_state_dir, channel_state_exists, common_args,
)
from hm_recommender.config import RECALL_CACHE_K, VISUAL_BACKBONE

CHANNEL = "cooccurrence"

if __name__ == "__main__":
    p = common_args()
    p.add_argument("--lam", type=float, default=0.02, help="时间衰减 λ (half-life = ln2/λ days)")
    args = p.parse_args()

    if channel_cache_exists(CHANNEL, submit=args.submit, cutoff=args.cutoff) and not args.force:
        print(f"[{CHANNEL}] 召回缓存已存在 (--force 强制重建)")
        sys.exit(0)

    t0 = time.time()
    articles, customers, history_clean, user_idx, test_users = prepare_data(args.sample, args.users, submit=args.submit, cutoff=args.cutoff)

    state_dir = channel_state_dir(CHANNEL, submit=args.submit, cutoff=args.cutoff)
    lam = args.lam

    if not args.force and channel_state_exists(CHANNEL, submit=args.submit, cutoff=args.cutoff):
        print(f"[{CHANNEL}] 加载通道状态缓存: {state_dir}")
        ch = CooccurrenceRecall.from_cache(state_dir, user_index=user_idx)
    else:
        from hm_recommender.config import OUTPUT_DIR
        import pathlib
        visual_svc = get_visual_service(
            str(pathlib.Path(OUTPUT_DIR) / "cache"), backbone=VISUAL_BACKBONE)
        ch = CooccurrenceRecall(articles, history_clean, user_index=user_idx,
                                visual_sim_service=visual_svc,
                                time_weight_lambda=lam)
        ch.save(state_dir)
        print(f"[{CHANNEL}] 通道状态已缓存: {state_dir} (λ={lam})")

    del articles, customers, history_clean, user_idx; import gc; gc.collect()
    path = save_channel_cache_streaming(CHANNEL, ch, test_users, k=RECALL_CACHE_K, submit=args.submit, cutoff=args.cutoff, chunk_size=50000)
    print(f"[{CHANNEL}] 结果 → {path} ({time.time()-t0:.1f}s)")
