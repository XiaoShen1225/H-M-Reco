"""逐通道 Recall@100 基准测试 + Union 组合测试"""
import sys, os, time, gc, random
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import polars as pl
from datetime import timedelta
from hm_recommender.data.loader import load_data
from hm_recommender.experiment import ChannelRegistry

random.seed(610)
articles, customers, transactions = load_data()
max_date = transactions["t_dat"].max()
valid_start = max_date - timedelta(days=7)
history = transactions.filter(pl.col("t_dat") < valid_start)
valid_tx = transactions.filter(pl.col("t_dat") >= valid_start)

gt = (valid_tx.group_by("customer_id")
      .agg(pl.col("article_id").unique().alias("gt_items")))
gt_users = [str(u) for u in gt["customer_id"].to_list()]
gt_items = {str(u): set(int(a) for a in items)
            for u, items in zip(gt["customer_id"].to_list(), gt["gt_items"].to_list())}

n_test = 2000
pool = [u for u in gt_users if gt_items.get(u)]
test_users = random.sample(pool, min(n_test, len(pool)))
test_gt = {u: gt_items[u] for u in test_users}
n_gt = sum(len(v) for v in test_gt.values())
print(f"Users: {len(test_users)}, GT items: {n_gt}")

# Build ALL channels (temporarily enable all)
registry = ChannelRegistry()
for ch in registry._defs:
    registry._defs[ch]["enabled"] = True

t0 = time.time()
channels = registry.build_all(articles=articles, history=history, customers=customers)
print(f"Built {len(channels)} channels in {time.time()-t0:.0f}s\n")
gc.collect()

# Per-channel Recall@100
print(f"{'Channel':>18}  {'Recall@100':>10}  {'Hits':>6}  {'Zero%':>8}  {'Time':>6}")
print("-" * 55)
results = {}
for name, ch in sorted(channels.items()):
    t1 = time.time()
    if hasattr(ch, "recall_many_batch"):
        cands = ch.recall_many_batch(test_users, k=100)
    elif hasattr(ch, "recall_many"):
        cands = ch.recall_many(test_users, k=100)
    else:
        cands = {}
        for u in test_users:
            c = ch.recall_one(u, k=100)
            if c:
                cands[str(u)] = c
    elapsed = time.time() - t1

    hits = 0
    zero = 0
    for u in test_users:
        g = test_gt.get(u, set())
        if not g:
            continue
        c = set(cands.get(str(u), [])[:100])
        h = len(g & c)
        hits += h
        if h == 0:
            zero += 1

    recall = hits / n_gt
    print(f"{name:>18}  {recall:>10.4f}  {hits:>6}  {zero}/{len(test_users):>3}  {elapsed:>5.1f}s")
    results[name] = {"recall": recall, "hits": hits, "zero": zero}
    del cands
    gc.collect()

# Union tests
print(f"\n--- Union tests (pool=100, rule=105 + other=84) ---")
print(f"{'Combination':>25}  {'Recall@100':>10}  {'Hits':>6}  {'Delta':>8}")
print("-" * 54)

rule_cands = channels["rule"].recall_many(test_users, k=105)
for name, ch in channels.items():
    if name == "rule":
        continue
    if hasattr(ch, "recall_many_batch"):
        ch_cands = ch.recall_many_batch(test_users, k=84)
    elif hasattr(ch, "recall_many"):
        ch_cands = ch.recall_many(test_users, k=84)
    else:
        ch_cands = {}
        for u in test_users:
            c = ch.recall_one(u, k=84)
            if c:
                ch_cands[str(u)] = c

    hits = 0
    for u in test_users:
        g = test_gt.get(u, set())
        if not g:
            continue
        used = set()
        merged = []
        for aid in rule_cands.get(str(u), []):
            if aid not in used:
                merged.append(aid)
                used.add(aid)
                if len(merged) >= 100:
                    break
        for aid in ch_cands.get(str(u), []):
            if aid not in used:
                merged.append(aid)
                used.add(aid)
                if len(merged) >= 100:
                    break
        hits += len(g & set(merged))

    recall = hits / n_gt
    delta = recall - results["rule"]["recall"]
    marker = " ***" if delta > 0.003 else ""
    print(f"rule + {name:>17}  {recall:>10.4f}  {hits:>6}  {delta:+.4f}{marker}")

print(f"\nBaseline rule-only Recall@100: {results['rule']['recall']:.4f}")
