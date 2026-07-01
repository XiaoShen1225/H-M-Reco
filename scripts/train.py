"""模型训练入口: 时序隔离训练 + 验证 + 多窗口联合训练

用法:
    python scripts/train.py                          # 默认窗口 0 单窗口训练
    python scripts/train.py --cutoff 7               # cutoff=7 天
    python scripts/train.py -s 0.05                  # 5% 采样快速验证
    python scripts/train.py --submit                 # 提交模式 (cache_full/)
    python scripts/train.py --joint                  # 10 窗口联合训练 (70d→7d)
    python scripts/train.py --joint -w 70,63,56,49,42,35,28,21,14,7,0
    python scripts/train.py --cv                     # 五折交叉验证

最小窗口自动做验证集（如 -w 70,...,0 则 0d 验证）。
"""
import sys, os, argparse
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.cache import CacheLayout
from hm_recommender.config import ensure_output_dir
from hm_recommender.data import DataContext
from hm_recommender.pipeline import Pipeline, run_cross_validation


def _parse_cutoffs(value: str) -> list[int]:
    """解析逗号分隔的窗口列表: "70,63,56,49,42,35,28,21,14,7,0" """
    return [int(x.strip()) for x in value.split(",")]


def main():
    p = argparse.ArgumentParser(description="模型训练")
    p.add_argument("--cutoff", "-c", type=int, default=None,
                   help="窗口天数 (eval 模式，默认 0)")
    p.add_argument("--sample", "-s", type=float, default=None, help="采样比例")
    p.add_argument("--cv", action="store_true", help="五折交叉验证")
    p.add_argument("--submit", action="store_true", help="提交模式 (cache_full/)")
    p.add_argument("--joint", action="store_true", help="多窗口联合训练")
    p.add_argument("--windows", "-w", type=str, default=None,
                   help="联合训练窗口列表 (默认 70,63,...,7)")
    args = p.parse_args()

    ensure_output_dir()

    if args.joint:
        train_cutoffs = _parse_cutoffs(args.windows) if args.windows else None
        ctx = DataContext(sample_frac=args.sample, cache_layout=CacheLayout.from_window(0))
        pl = Pipeline(ctx)
        pl.train_joint(train_cutoffs=train_cutoffs, sample_frac=args.sample)
        return

    if args.submit:
        layout = CacheLayout.submission()
    elif args.cutoff is not None:
        layout = CacheLayout.from_window(args.cutoff)
    else:
        layout = CacheLayout.from_window(0)

    if args.cv:
        ctx = DataContext(sample_frac=args.sample, cache_layout=layout)
        result = run_cross_validation(sample_frac=args.sample, ctx=ctx)
        print(f"\nCV: NDCG={result['mean_ndcg']:.4f} MAP@12={result['mean_map12']:.4f}")
    else:
        ctx = DataContext(sample_frac=args.sample, cache_layout=layout)
        pl = Pipeline(ctx)
        pl.train(sample_frac=args.sample)


if __name__ == "__main__":
    main()
