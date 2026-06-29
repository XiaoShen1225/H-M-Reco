"""模型训练入口: 时序隔离训练 + 验证

用法:
    python scripts/train.py                    # 时序切分训练
    python scripts/train.py -s 0.05           # 5% 采样快速验证
    python scripts/train.py --cv              # 五折交叉验证
"""
import sys, os, argparse
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.config import ensure_output_dir
from hm_recommender.data import DataContext
from hm_recommender.pipeline import Pipeline, run_cross_validation


def main():
    p = argparse.ArgumentParser(description="模型训练")
    p.add_argument("--sample", "-s", type=float, default=None, help="采样比例")
    p.add_argument("--cv", action="store_true", help="五折交叉验证")
    args = p.parse_args()

    ensure_output_dir()

    if args.cv:
        ctx = DataContext(sample_frac=args.sample)
        result = run_cross_validation(sample_frac=args.sample, ctx=ctx)
        print(f"\nCV: NDCG={result['mean_ndcg']:.4f} MAP@12={result['mean_map12']:.4f}")
    else:
        ctx = DataContext(sample_frac=args.sample)
        pl = Pipeline(ctx)
        pl.train(sample_frac=args.sample)


if __name__ == "__main__":
    main()
