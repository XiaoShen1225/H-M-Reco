"""Two-Tower 双塔召回通道 — 训练 + 缓存"""
import sys, os, time, gc, random
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _base import prepare_data, save_channel_cache_streaming, channel_cache_exists, common_args
from hm_recommender.config import RECALL_CACHE_K, RANDOM_SEED, get_cache_dirs
from hm_recommender.recall.two_tower import TwoTowerRecall
import polars as pl

CHANNEL = "two_tower"

if __name__ == "__main__":
    args = common_args().parse_args()

    if channel_cache_exists(CHANNEL, full=args.full) and not args.force:
        print(f"[{CHANNEL}] 缓存已存在 (--force 强制重建)")
        sys.exit(0)

    t0 = time.time()

    # ── 1. 加载数据 ──
    print("加载数据 + Feature Store...")
    articles, customers, history_clean, user_idx, test_users = prepare_data(
        args.sample, args.users, full=args.full)

    # 加载 Feature Store（需先用 prepare_features.py 构建）
    feat_dir = get_cache_dirs(full=args.full)["feat_store_dir"]
    user_feat = pl.read_parquet(os.path.join(feat_dir, "user_feat.parquet"))
    article_feat = pl.read_parquet(os.path.join(feat_dir, "article_feat.parquet"))
    print(f"  user_feat: {len(user_feat):,}, article_feat: {len(article_feat):,}")

    # ── 2. 构建训练样本 ──
    # 从 history_clean 中采样用户，构建正样本对
    random.seed(RANDOM_SEED)
    hist_users = history_clean["customer_id"].unique().to_list()
    n_train_users = min(500_000, len(hist_users))
    train_users = sorted(random.sample(hist_users, n_train_users))
    train_set = set(train_users)
    print(f"  训练用户: {n_train_users:,}")

    # is_in 一次性过滤，group_by head 限制每用户最多 20 条
    user_txns = (history_clean
        .filter(pl.col("customer_id").is_in(train_set))
        .select(["customer_id", "article_id"]))
    # shuffle 后取每用户最多 20 条
    pairs_df = (user_txns
        .with_columns(pl.arange(0, len(user_txns)).shuffle(seed=RANDOM_SEED).alias("rnd"))
        .sort("rnd")
        .group_by("customer_id", maintain_order=False)
        .head(20)
        .select(["customer_id", "article_id"])
        .with_columns(pl.col("article_id").cast(pl.Int32)))
    print(f"  训练样本: {len(pairs_df):,} pairs")

    # ── 3. 训练 ──
    state_dir = os.path.join(get_cache_dirs(full=args.full)["channel_state_dir"], CHANNEL)
    model_path = os.path.join(state_dir, "two_tower_model.pt")

    if os.path.exists(model_path) and not args.force:
        print(f"模型已存在，跳过训练 ({model_path})")
        ch = TwoTowerRecall.from_cache(state_dir, user_index=user_idx)
    else:
        print("训练 Two-Tower...")
        ch = TwoTowerRecall(
            articles=articles, history=history_clean,
            user_feat_df=user_feat, article_feat_df=article_feat,
            emb_dim=128, hidden=256, batch_size=4096, epochs=5,
            lr=1e-3, temperature=0.07, top_k=300,
            user_index=user_idx,
        )
        ch.fit(pairs_df)
        # 立即保存，不依赖后续代码
        ch.save(state_dir)
        print(f"模型已保存 → {state_dir}")
    print(f"生成召回候选 ({len(test_users):,} 用户)...")
    path = save_channel_cache_streaming(CHANNEL, ch, test_users, k=RECALL_CACHE_K,
                                        full=args.full, chunk_size=50000)
    print(f"[{CHANNEL}] 结果 → {path} ({time.time()-t0:.0f}s)")
