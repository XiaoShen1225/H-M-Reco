"""一键构建召回 + 特征缓存

替代 scripts/run_recall.py + scripts/fusion.py + scripts/prepare_features.py 三步走。

用法:
    python scripts/prepare.py                  # eval 模式 (cache/)
    python scripts/prepare.py --submit         # 提交模式 (cache_full/)
    python scripts/prepare.py --force          # 强制重建
    python scripts/prepare.py --recall-only    # 仅召回
    python scripts/prepare.py --features-only  # 仅特征
"""
import sys, os, argparse, time
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.config import ensure_output_dir
from hm_recommender.data import DataContext
from hm_recommender.pipeline import Pipeline


def main():
    p = argparse.ArgumentParser(description="构建召回+特征缓存")
    p.add_argument("--submit", action="store_true", help="提交模式 (cache_full/)")
    p.add_argument("--force", action="store_true", help="强制重建已有缓存")
    p.add_argument("--recall-only", action="store_true", help="仅召回")
    p.add_argument("--features-only", action="store_true", help="仅特征")
    args = p.parse_args()

    ensure_output_dir()
    t0 = time.time()

    ctx = DataContext(submission=args.submit)
    pl = Pipeline(ctx)

    if not args.features_only:
        pl.build_recall(force=args.force)
    if not args.recall_only:
        pl.build_features(force=args.force)

    print(f"总耗时: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
