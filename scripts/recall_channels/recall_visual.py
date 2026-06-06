"""视觉召回通道: ResNet50/ViT-B/16 + FAISS 相似度检索 — 支持内部缓存自动隔离"""
import sys, os, time
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.recall.visual import VisualRecall
from hm_recommender.config import RECALL_CACHE_K, VISUAL_BACKBONE, get_cache_dirs
from _base import (
    prepare_data, save_channel_cache_streaming, channel_cache_exists,
    common_args,
)

CHANNEL = "visual"

if __name__ == "__main__":
    args = common_args().parse_args()

    if channel_cache_exists(CHANNEL, full=args.full) and not args.force:
        print(f"[{CHANNEL}] 召回缓存已存在 (--force 强制重建)")
        sys.exit(0)

    t0 = time.time()
    articles, customers, history_clean, user_idx, test_users = prepare_data(
        args.sample, args.users, full=args.full)

    # VisualRecall 内部缓存: output/cache{_full}/visual_{backbone}/
    # 首次构建耗时 ~52 min (GPU embedding extraction)，后续秒级加载
    internal_cache_dir = get_cache_dirs(full=args.full)["cache_dir"]
    ch = VisualRecall(
        articles=articles, history=history_clean,
        user_index=user_idx,
        backbone=VISUAL_BACKBONE, strategy="mean_pool",
        cache_dir=internal_cache_dir,
    )

    del articles, customers, history_clean, user_idx; import gc; gc.collect()

    path = save_channel_cache_streaming(
        CHANNEL, ch, test_users, k=RECALL_CACHE_K, full=args.full, chunk_size=50000)
    print(f"[{CHANNEL}] 结果 → {path} ({time.time()-t0:.1f}s)")
