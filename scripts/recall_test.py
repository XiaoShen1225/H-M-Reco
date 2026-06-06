"""
召回系统独立评估脚本 — 仅测试召回阶段，不涉及排序训练。

用法:
    python recall_test.py                       # 默认 2000 用户
    python recall_test.py -n 5000               # 5000 用户
    python recall_test.py --channel rule,trend   # 仅测试指定通道
    python recall_test.py --disable cf           # 禁用指定通道
"""
import sys, os, time, gc, argparse, json

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import polars as pl
import numpy as np
from datetime import timedelta

from hm_recommender.data.loader import load_data
from hm_recommender.experiment import ChannelRegistry
from hm_recommender.recall.user_index import UserIndex
from hm_recommender.config import RECALL_CANDIDATE_LIMIT


def parse_args():
    p = argparse.ArgumentParser(description="召回系统独立评估")
    p.add_argument("-n", "--users", type=int, default=2000,
                   help="评估用户数 (default: 2000)")
    p.add_argument("--channel", type=str, default=None,
                   help="仅测试指定通道 (逗号分隔, 如 rule,trend)")
    p.add_argument("--disable", type=str, default="",
                   help="禁用通道 (逗号分隔)")
    p.add_argument("--output", type=str, default=None,
                   help="输出 JSON 结果到文件")
    return p.parse_args()


def _evaluate_channel(gen, ch_name, test_users, test_gt, k):
    """评估单通道召回率并打印结果"""
    t1 = time.time()
    ch_hit = 0
    ch_gt = 0
    ch_zero = 0
    for uid in test_users:
        g = test_gt.get(uid, set())
        if not g:
            continue
        ch_gt += len(g)
        cands = gen.recall_one(uid, k=k)
        hits = g & set(cands)
        ch_hit += len(hits)
        if not hits:
            ch_zero += 1
    recall_time = time.time() - t1

    ch_recall = ch_hit / ch_gt if ch_gt > 0 else 0
    zero_pct = ch_zero / len(test_users) * 100
    print(f"\n{'='*55}")
    print(f"  {ch_name} Recall@{k}")
    print(f"{'='*55}")
    print(f"  Recall:       {ch_recall:.4f} ({ch_hit}/{ch_gt})")
    print(f"  Zero-recall:  {ch_zero}/{len(test_users)} ({zero_pct:.1f}%)")
    print(f"  Recall time:  {recall_time:.1f}s")

    result = {
        "recall": round(ch_recall, 4),
        "hits": ch_hit,
        "total_gt": ch_gt,
        "zero_recall_pct": round(zero_pct, 1),
        "recall_time_s": round(recall_time, 1),
    }
    return result


def main():
    args = parse_args()
    t0 = time.time()
    gc.collect()

    # ── 加载数据 ──
    articles, customers, transactions = load_data()

    max_date = transactions["t_dat"].max()
    valid_start = max_date - timedelta(days=7)
    history = transactions.filter(pl.col("t_dat") < valid_start)
    valid_tx = transactions.filter(pl.col("t_dat") >= valid_start)

    # ── 构建通道 ──
    registry = ChannelRegistry()

    # 如果指定了 --channel, 只启用指定通道 (跳过构建不必要的通道)
    test_channels = None
    single_channel_mode = False
    if args.channel:
        test_channels = [n.strip() for n in args.channel.split(",") if n.strip()]
        registry.set_active(test_channels)
        # 单通道模式: 直接调用 generator, 跳过 fusion
        if len(test_channels) == 1:
            single_channel_mode = test_channels[0]
    if args.disable:
        registry.disable([n.strip() for n in args.disable.split(",") if n.strip()])

    user_idx = UserIndex(history)
    channels = registry.build_all(articles=articles, history=history,
                                  user_index=user_idx, customers=customers)

    # ── Ground truth (提前准备, 单通道也需用) ──
    gt = (valid_tx.group_by("customer_id")
          .agg(pl.col("article_id").unique().alias("gt_items")))
    gt_users = [str(u) for u in gt["customer_id"].to_list()]
    gt_items = {str(u): set(int(a) for a in items)
                for u, items in zip(gt["customer_id"].to_list(),
                                    gt["gt_items"].to_list())}

    import random
    random.seed(610)
    n_test = min(args.users, len(gt_users))
    test_users = random.sample(gt_users, n_test)
    test_gt = {u: gt_items[u] for u in test_users if gt_items.get(u)}

    print(f"加载: {len(transactions):,} 交易 | {len(articles):,} 商品 | "
          f"{len(customers):,} 用户", flush=True)
    print(f"切分: history={len(history):,}, valid={len(valid_tx):,}", flush=True)
    print(f"通道: {list(channels.keys())}", flush=True)
    print(f"测试: {len(test_users):,} 用户, {sum(len(v) for v in test_gt.values()):,} GT 商品",
          flush=True)
    build_time = time.time() - t0

    # 单通道模式: 直接测试, 不跑 fusion
    if single_channel_mode:
        gen = channels.get(single_channel_mode)
        if gen is None:
            print(f"通道 {single_channel_mode} 未构建")
            return
        print(f"单通道模式: {single_channel_mode} (直接测试, 跳过 fusion)")
        result = _evaluate_channel(gen, single_channel_mode, test_users, test_gt, RECALL_CANDIDATE_LIMIT)
        total_time = time.time() - t0
        result["build_time_s"] = round(build_time, 0)
        result["total_time_s"] = round(total_time, 0)
        print(f"\n  构建: {build_time:.0f}s | 召回: {result['recall_time_s']:.1f}s | 总计: {total_time:.0f}s")
        if args.output:
            with open(args.output, "w") as f:
                json.dump(result, f, indent=2)
            print(f"\n  结果已保存: {args.output}")
        return

    fusion = registry.build_fusion(channels, history=history)

    # ── Union Recall ──
    t1 = time.time()
    all_cands = fusion.recall_many(test_users, limit=RECALL_CANDIDATE_LIMIT)
    recall_time = time.time() - t1

    total_gt = 0
    total_hit = 0
    zero_recall = 0
    cand_counts = []
    for uid in test_users:
        g = test_gt.get(uid, set())
        if not g:
            continue
        total_gt += len(g)
        c = set(all_cands.get(uid, []))
        hits = g & c
        total_hit += len(hits)
        cand_counts.append(len(c))
        if not hits:
            zero_recall += 1

    union_recall = total_hit / total_gt if total_gt > 0 else 0
    zero_pct = zero_recall / len(test_users) * 100
    avg_cands = np.mean(cand_counts) if cand_counts else 0

    print(f"\n{'='*55}")
    print(f"  Union Recall@{RECALL_CANDIDATE_LIMIT}")
    print(f"{'='*55}")
    print(f"  Recall:       {union_recall:.4f} ({total_hit}/{total_gt})")
    print(f"  Zero-recall:  {zero_recall}/{len(test_users)} ({zero_pct:.1f}%)")
    print(f"  Avg cands:    {avg_cands:.0f}")

    # ── 单通道拆解 ──
    print(f"\n{'='*55}")
    print(f"  Per-Channel Recall@{RECALL_CANDIDATE_LIMIT}")
    print(f"{'='*55}")
    ch_results = {}
    for ch_name, gen in channels.items():
        if not hasattr(gen, "recall_one"):
            continue
        ch_hit = 0
        ch_gt = 0
        ch_zero = 0
        for uid in test_users:
            g = test_gt.get(uid, set())
            if not g:
                continue
            ch_gt += len(g)
            cands = gen.recall_one(uid, k=RECALL_CANDIDATE_LIMIT)
            hits = g & set(cands)
            ch_hit += len(hits)
            if not hits:
                ch_zero += 1
        ch_recall = ch_hit / ch_gt if ch_gt > 0 else 0
        ch_results[ch_name] = {
            "recall": round(ch_recall, 4),
            "hits": ch_hit,
            "total_gt": ch_gt,
            "zero_recall": f"{ch_zero}/{len(test_users)} ({ch_zero/len(test_users)*100:.1f}%)",
        }
        print(f"  {ch_name:>12}: {ch_recall:.4f} ({ch_hit}/{ch_gt})  "
              f"zero={ch_zero/len(test_users)*100:.1f}%")

    # ── Union vs 最佳单通道对比 ──
    best_ch = max(ch_results, key=lambda k: ch_results[k]["recall"])
    lift = (union_recall - ch_results[best_ch]["recall"]) / ch_results[best_ch]["recall"] * 100
    print(f"\n{'='*55}")
    print(f"  Union lift vs {best_ch}: {lift:+.1f}%")
    total_time = time.time() - t0
    print(f"\n  构建: {build_time:.0f}s | 召回: {recall_time:.1f}s | 总计: {total_time:.0f}s")

    # ── JSON 输出 ──
    result = {
        "n_users": len(test_users),
        "n_gt_items": total_gt,
        "union_recall": union_recall,
        "union_hits": total_hit,
        "zero_recall_pct": round(zero_pct, 1),
        "avg_candidates": round(avg_cands, 0),
        "channels": ch_results,
        "best_channel": best_ch,
        "union_lift_pct": round(lift, 1),
        "build_time_s": round(build_time, 0),
        "recall_time_s": round(recall_time, 1),
        "total_time_s": round(total_time, 0),
    }

    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
        if args.output:
            print(f"\n  结果已保存: {args.output}")

    return result


if __name__ == "__main__":
    main()
