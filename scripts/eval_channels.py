"""逐通道 Recall@100/300 评估 — 使用 EvalHarness 统一框架

用法:
  python scripts/eval_channels.py                 # 所有通道
  python scripts/eval_channels.py -c rule         # 单通道
  python scripts/eval_channels.py -c rule --full  # 生产缓存
"""
import sys, os, argparse
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.evaluation.harness import EvalHarness

parser = argparse.ArgumentParser()
parser.add_argument("--channel", "-c", default=None, help="单通道名（默认: 所有已启用通道）")
parser.add_argument("--full", action="store_true", help="使用 cache_full/ 生产缓存")
parser.add_argument("--fusion", action="store_true", help="同时评估融合召回（单通道模式下默认不跑）")
parser.add_argument("--fusion-only", "-fo", action="store_true", help="仅评估融合召回，跳过逐通道")
args = parser.parse_args()

h = EvalHarness(full=args.full, valid_days=7)

# ── 通道评估 ──
if not args.fusion_only:
    channels = [args.channel] if args.channel else h.registry.enabled_names()
    for ch, r in h.evaluate_channels(channels=channels).items():
        print(f"\n[{ch}]")
        for k in [100, 300]:
            print(f"  R@{k}={r[f'R@{k}']:.4f}", end="")
        print(f"  avg={r['avg_cands']:.0f}/user  n_users={r['n_users']:,}")

# ── 融合评估（--fusion-only / 全通道默认跑 / 单通道需显式 --fusion）──
run_fusion = args.fusion_only or (args.channel is None) or args.fusion
if run_fusion:
    print(f"\n{'='*50}")
    print("融合召回评估 (MultiRecallFusion)")
    r = h.evaluate_fusion()
    for k in [100, 300]:
        print(f"  R@{k}={r[f'R@{k}']:.4f}", end="")
    print(f"  avg={r['avg_cands']:.0f}/user  n_users={r['n_users']:,}")
