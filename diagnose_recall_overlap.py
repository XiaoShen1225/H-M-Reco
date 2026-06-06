# Recall channel overlap diagnostic (v2)
# Analyzes the 6 eval channels for 5000 sampled users.
import sys, os, time
sys.path.insert(0, "src")
import numpy as np
import polars as pl
from collections import defaultdict, Counter
from datetime import timedelta
from hm_recommender.config import get_cache_dirs, RANDOM_SEED, RECALL_CACHE_K
from hm_recommender.recall.fusion import CachedChannel, MultiRecallFusion
from hm_recommender.evaluation import ground_truth_from_transactions, recall_at_k
from hm_recommender.data.loader import load_data
from hm_recommender.data import TransactionCleaner
CHANNEL_NAMES = ["rule", "price_range", "profile",
                 "repurchase", "cooccurrence", "item2vec"]

t0 = time.time()
_, _, transactions = load_data()
max_date = transactions["t_dat"].max()
valid_start = max_date - timedelta(days=7)
history = transactions.filter(pl.col("t_dat") < valid_start)
valid_tx = transactions.filter(pl.col("t_dat") >= valid_start)
tc = TransactionCleaner()
tc.fit(history)
gt = ground_truth_from_transactions(tc.transform(valid_tx, filter_price=False))

print(f"History: {len(history):,} txns, Valid: {len(valid_tx):,} txns")
print(f"Valid period: {valid_start} to {max_date}")
print(f"GT users: {len(gt):,}")

rng = np.random.default_rng(RANDOM_SEED)
all_gt_uids = sorted(gt.keys())
sample_uids = sorted(rng.choice(all_gt_uids, size=min(5000, len(all_gt_uids)), replace=False))
print(f"Sampled {len(sample_uids)} users")

dirs = get_cache_dirs(full=False)
ch_dir = dirs["channel_cache_dir"]
print(f"Channel cache dir: {ch_dir}")

cached_channels = {}
channel_data = {}
for ch in CHANNEL_NAMES:
    path = os.path.join(ch_dir, f"{ch}.parquet")
    ch_df = pl.scan_parquet(path).collect()
    channel_data[ch] = ch_df
    cached_channels[ch] = CachedChannel(ch, path)
    n_users = ch_df["user_id"].n_unique()
    print(f'  "{ch}": {len(ch_df):,} rows, {n_users:,} users')

K = RECALL_CACHE_K
channel_cands = {}
for ch in CHANNEL_NAMES:
    ch_df = channel_data[ch]
    filtered = ch_df.filter(pl.col("user_id").is_in(sample_uids))
    uids_data = defaultdict(set)
    for row in filtered.iter_rows(named=True):
        uid, aid, rank = row["user_id"], row["article_id"], row["rank"]
        if rank < K:
            uids_data[uid].add(aid)
    channel_cands[ch] = dict(uids_data)
    print(f'  Loaded "{ch}" top-{K} for {len(uids_data)} users')

fusion = MultiRecallFusion(channels=cached_channels, track_meta=False)
fusion_cands_100 = fusion.recall_many(sample_uids, limit=100)
fusion_cands_300 = fusion.recall_many(sample_uids, limit=300)
print(f"Fusion (100): {len(fusion_cands_100)} users")
print(f"Fusion (300): {len(fusion_cands_300)} users")
print("=" * 70)
print(f"PER-CHANNEL CANDIDATE UNIQUENESS (top-{K}, mean across users)")
print("=" * 70)
for ch in CHANNEL_NAMES:
    scores = []
    for uid in sample_uids:
        my = channel_cands[ch].get(uid, set())
        if not my: continue
        shared_count = Counter()
        for other in CHANNEL_NAMES:
            if other == ch: continue
            for aid in (channel_cands[other].get(uid, set()) & my):
                shared_count[aid] += 1
        n_unique = sum(1 for a in my if shared_count.get(a, 0) == 0)
        scores.append(n_unique / len(my))
    mu = np.mean(scores) if scores else 0.0
    p50 = np.median(scores) if scores else 0.0
    print(f"  {ch:>12s}: unique={mu:.1%}  median={p50:.1%}  ({len(scores)} users)")
print()
print("=" * 70)
print("GT HIT UNIQUENESS (fraction of GT hits that are ONLY in this channel)")
print("=" * 70)
channel_discovery = {ch: 0 for ch in CHANNEL_NAMES}
for uid in sample_uids:
    gt_set = gt.get(uid, set())
    if not gt_set: continue
    ch_sets = {ch: channel_cands[ch].get(uid, set()) for ch in CHANNEL_NAMES}
    for aid in gt_set:
        present_in = [ch for ch in CHANNEL_NAMES if aid in ch_sets[ch]]
        if len(present_in) == 1:
            channel_discovery[present_in[0]] += 1
for ch in CHANNEL_NAMES:
    scores = []
    for uid in sample_uids:
        gt_set = gt.get(uid, set())
        if not gt_set: continue
        my = channel_cands[ch].get(uid, set())
        gt_hit = gt_set & my
        if not gt_hit: continue
        in_others = set()
        for other in CHANNEL_NAMES:
            if other != ch:
                in_others |= (gt_hit & channel_cands[other].get(uid, set()))
        frac = len(gt_hit - in_others) / len(gt_hit) if gt_hit else 0.0
        scores.append(frac)
    mu = np.mean(scores) if scores else 0.0
    print(f"  {ch:>12s}: GT-unique={mu:.1%}  ({len(scores)} users with hits)")
    print(f"             sole-discoverer={channel_discovery[ch]} GT items")
print()
print("=" * 70)
print("CONSENSUS DISTRIBUTION: Among GT-hit items, how many channels?")
print("=" * 70)
consensus_counts = []
rule_only_items = []
for uid in sample_uids:
    gt_set = gt.get(uid, set())
    if not gt_set: continue
    ch_sets = {ch: channel_cands[ch].get(uid, set()) for ch in CHANNEL_NAMES}
    for aid in gt_set:
        n_ch = sum(1 for ch in CHANNEL_NAMES if aid in ch_sets[ch])
        consensus_counts.append(n_ch)
        if n_ch == 1 and aid in ch_sets.get("rule", set()):
            rule_only_items.append((uid, aid))
ca = np.array(consensus_counts)
total_items = len(ca)
print(f"  Total GT items across {len(sample_uids)} users: {total_items:,}")
for n in range(1, len(CHANNEL_NAMES) + 1):
    cnt = int((ca == n).sum())
    pct = 100.0 * cnt / total_items if total_items else 0.0
    accum = 100.0 * (ca >= n).sum() / total_items
    tag = "  <-- RULE SOLE-SOURCE" if n == 1 else ""
    print(f"  {n}/6 channels: {cnt:>6,} hit ({pct:5.2f}%)  {accum:5.2f}% reach {n}+ channels{tag}")
print()
print("=" * 70)
print("RULE-ONLY GT ITEMS: fate in fusion result")
print("=" * 70)
ranked_100 = []; pushed_100 = 0
ranked_300 = []; pushed_300 = 0
for uid, aid in rule_only_items:
    f100 = fusion_cands_100.get(uid, [])
    f300 = fusion_cands_300.get(uid, [])
    if aid in f100: ranked_100.append(f100.index(aid))
    else: pushed_100 += 1
    if aid in f300: ranked_300.append(f300.index(aid))
    else: pushed_300 += 1
n_rule = len(rule_only_items)
print(f"  Rule-only GT items: {n_rule}")
if ranked_100:
    print(f"  Fusion@100: found={len(ranked_100)} ({100*len(ranked_100)/n_rule:.1f}%),")
    print(f"             pushed out={pushed_100} ({100*pushed_100/n_rule:.1f}%)")
    print(f"             ranks: mean={np.mean(ranked_100):.1f}, median={np.median(ranked_100):.1f}")
else:
    print(f"  Fusion@100: ALL {n_rule} pushed out")
if ranked_300:
    print(f"  Fusion@300: found={len(ranked_300)} ({100*len(ranked_300)/n_rule:.1f}%),")
    print(f"             pushed out={pushed_300} ({100*pushed_300/n_rule:.1f}%)")
    print(f"             ranks: mean={np.mean(ranked_300):.1f}, median={np.median(ranked_300):.1f}")
print()
print("=" * 70)
print("CONSENSUS vs RECALL TRADEOFF")
print("  At each consensus level, recall@100 of fusion for these items")
print("=" * 70)
for cl in range(1, len(CHANNEL_NAMES) + 1):
    urecs = []
    for uid in sample_uids:
        gt_set = gt.get(uid, set())
        if not gt_set: continue
        ch_sets = {ch: channel_cands[ch].get(uid, set()) for ch in CHANNEL_NAMES}
        gt_cl = {a for a in gt_set if sum(1 for ch in CHANNEL_NAMES if a in ch_sets[ch]) == cl}
        if not gt_cl: continue
        fset = set(fusion_cands_100.get(uid, []))
        urecs.append(len(gt_cl & fset) / len(gt_cl))
    if urecs:
        print(f"  Consensus={cl}/6: fusion@100 recall={np.mean(urecs):.2%}  (users={len(urecs)})")
    else:
        print(f"  Consensus={cl}/6: no data")
print()
print("=" * 70)
print("REFERENCE RECALL (sampled users only, correct denominator)")
print("=" * 70)
gt_sample = {u: gt[u] for u in sample_uids if u in gt}
print(f"  GT entries in sample: {len(gt_sample)}")
for ch in CHANNEL_NAMES:
    preds = {}
    for uid in sample_uids:
        cset = channel_cands[ch].get(uid, set())
        preds[uid] = list(cset)[:K] if cset else []
    r300 = recall_at_k(gt_sample, preds, k=K)
    r100 = recall_at_k(gt_sample, preds, k=100)
    print(f"  {ch:>12s}: R@300={r300:.4%}  R@100={r100:.4%}")
fp100 = {uid: fusion_cands_100.get(uid, []) for uid in sample_uids}
fp300 = {uid: fusion_cands_300.get(uid, []) for uid in sample_uids}
fr100 = recall_at_k(gt_sample, fp100, k=100)
fr300 = recall_at_k(gt_sample, fp300, k=300)
print(f"  {"fusion":>12s}: R@300={fr300:.4%}  R@100={fr100:.4%}")
print()
print(f"Done in {time.time()-t0:.1f}s")
