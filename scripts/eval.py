"""统一评估入口: 通道召回 + 融合召回 + 消融 + 跨窗口泛化

替代 scripts/eval_channels.py + scripts/ablate_channels.py + scripts/cross_window_eval.py + scripts/validate.py

用法:
    python scripts/eval.py                         # 全部通道 + 融合
    python scripts/eval.py --channels-only         # 仅逐通道
    python scripts/eval.py --fusion-only           # 仅融合
    python scripts/eval.py --ablate                # 消融实验
    python scripts/eval.py --cross-window -n 5000  # 跨窗口泛化
"""
import sys, os, argparse, time, gc
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import numpy as np
import polars as pl

from hm_recommender.cache import CacheLayout
from hm_recommender.data import DataContext
from hm_recommender.evaluation.harness import EvalHarness
from hm_recommender.config import OUTPUT_DIR, ensure_output_dir


def _do_cross_window(n_eval=5000, model_cutoff=70, eval_cutoffs=(14, 7)):
    """跨窗口泛化评估: 用 cutoff=model_cutoff 训练的模型预测其他窗口。"""
    from hm_recommender.models import LGBMRanker
    from hm_recommender.pipeline import _predict_loop, _cold_start_fill
    from hm_recommender.evaluation import ground_truth_from_transactions, mapk
    from hm_recommender.evaluation.cv_utils import PerWindowFusion, load_feature_builder

    model_path = os.path.join(
        BASE, "output", "cache_cv", f"cutoff_{model_cutoff}d", "model", "lgb_model.txt")
    print(f"\n加载模型: {model_path}")
    ranker = LGBMRanker().load(model_path)

    results = []
    for cutoff in eval_cutoffs:
        t0 = time.time()
        layout = CacheLayout.from_window(cutoff)
        w_ctx = DataContext(cache_layout=layout)
        print(f"\n--- cutoff={cutoff}d, 验证买家={len(w_ctx.gt_users):,} ---")

        feat_builder = load_feature_builder(
            layout.feat_store_dir, w_ctx.articles_clean,
            w_ctx.customers_clean, w_ctx.history_clean)

        trending = (
            w_ctx.history_clean["article_id"].value_counts()
            .head(12)["article_id"].to_list())
        fusion = PerWindowFusion(layout.recall_cache_dir, item_pop=trending)

        rng = np.random.RandomState(610)
        gt_users = sorted(w_ctx.gt.keys())
        eval_ids = sorted(rng.choice(
            gt_users, size=min(n_eval, len(gt_users)), replace=False).tolist())

        submissions_list, _ = _predict_loop(
            fusion, feat_builder, ranker, eval_ids, top_k=12)
        submissions_list = _cold_start_fill(
            submissions_list, w_ctx.customers_clean, trending, fusion,
            top_k=12, target_users=set(eval_ids))

        preds = {}
        for s in submissions_list:
            preds[s["customer_id"]] = [int(a) for a in s["prediction"].split()]
        eval_gt = {u: w_ctx.gt[u] for u in eval_ids if u in w_ctx.gt}
        eval_preds = {u: p for u, p in preds.items() if u in eval_gt}
        map12 = round(mapk(eval_gt, eval_preds, k=12), 6)

        pop_preds = {u: trending[:12] for u in eval_gt}
        pop_map12 = round(mapk(eval_gt, pop_preds, k=12), 6)
        print(f"  MAP@12: {map12:.6f} (热门: {pop_map12:.6f}) | {time.time()-t0:.0f}s")
        results.append({"cutoff": cutoff, "map12": map12, "pop_map12": pop_map12})

        del feat_builder, fusion, w_ctx; gc.collect()

    print(f"\n{'='*50}")
    print(f"跨窗口泛化汇总 (模型 cutoff={model_cutoff}d)")
    for r in results:
        print(f"  cutoff={r['cutoff']:>3}d: MAP@12={r['map12']:.6f}")

    if len(results) > 1:
        decay = results[0]["map12"] - results[-1]["map12"]
        print(f"  衰减: {results[0]['map12']:.6f} → {results[-1]['map12']:.6f} (-{decay:.6f})")


def main():
    p = argparse.ArgumentParser(description="统一评估")
    p.add_argument("--channels-only", action="store_true", help="仅逐通道")
    p.add_argument("--fusion-only", action="store_true", help="仅融合")
    p.add_argument("--ablate", action="store_true", help="消融实验")
    p.add_argument("--cutoff", "-c", type=int, default=0, help="窗口天数")
    p.add_argument("--cross-window", action="store_true", help="跨窗口泛化")
    p.add_argument("--eval-users", "-n", type=int, default=5000)
    args = p.parse_args()

    ensure_output_dir()

    if args.cross_window:
        _do_cross_window(n_eval=args.eval_users)
        return

    layout = CacheLayout.from_window(args.cutoff)
    h = EvalHarness(ctx=DataContext(cache_layout=layout))

    if args.ablate:
        all_ch = h.registry.enabled_names()
        print(f"{'='*55}")
        print(f"{'配置':<30} {'R@100':>8} {'R@300':>8} {'ΔR@100':>8} {'ΔR@300':>8}")
        print(f"{'-'*55}")

        base = h.evaluate_fusion()
        base_r100, base_r300 = base["R@100"], base["R@300"]
        print(f"{'全部 8 通道':<30} {base_r100:>8.4f} {base_r300:>8.4f} {'—':>8} {'—':>8}")

        results = []
        for drop_ch in all_ch:
            ablated = [c for c in all_ch if c != drop_ch]
            tmp_registry = type(h.registry)()
            tmp_registry.set_active(ablated)
            r = h.evaluate_fusion(
                budgets=tmp_registry.get_budgets(),
                weights=tmp_registry.get_weights())
            d100 = r["R@100"] - base_r100
            d300 = r["R@300"] - base_r300
            print(f"{'去掉 ' + drop_ch:<30} {r['R@100']:>8.4f} {r['R@300']:>8.4f} {d100:>+8.4f} {d300:>+8.4f}")
            results.append((drop_ch, r["R@100"], r["R@300"], d100, d300))

        results.sort(key=lambda x: x[3])
        print(f"\n贡献排序 (按 R@300 下降):")
        for i, (ch, _, _, _, d300) in enumerate(results):
            print(f"  {i+1}. {ch:<20} ΔR@300={d300:+.4f}")
        return

    # 默认: 通道 + 融合
    if not args.fusion_only:
        for ch, r in h.evaluate_channels().items():
            print(f"\n[{ch}]")
            for k in [100, 300]:
                print(f"  R@{k}={r[f'R@{k}']:.4f}", end="")
            print(f"  avg={r['avg_cands']:.0f}/user  n_users={r['n_users']:,}")

    if not args.channels_only:
        r = h.evaluate_fusion()
        print(f"\n{'='*50}")
        print("融合召回")
        for k in [100, 300]:
            print(f"  R@{k}={r[f'R@{k}']:.4f}", end="")
        print(f"  avg={r['avg_cands']:.0f}/user  n_users={r['n_users']:,}")


if __name__ == "__main__":
    main()
