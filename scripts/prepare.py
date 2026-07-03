"""一键构建召回 + 特征缓存

替代 scripts/run_recall.py + scripts/fusion.py + scripts/prepare_features.py 三步走。

用法:
    python scripts/prepare.py                          # eval 模式，默认 cutoff=0
    python scripts/prepare.py --cutoff 0,7,14          # 多窗口
    python scripts/prepare.py --cutoff 0-70            # 范围 (按 7 天步长)
    python scripts/prepare.py --submit                 # 提交模式 (cache_full/)
    python scripts/prepare.py --force                  # 强制重建
    python scripts/prepare.py --recall-only            # 仅召回 (通道+融合)
    python scripts/prepare.py --features-only          # 仅特征
    python scripts/prepare.py --channels-only          # 仅通道召回 (不融合)
    python scripts/prepare.py --fusion-only            # 仅融合 (需已有通道 parquet)
"""
import sys, os, argparse, time
os.environ.setdefault("POLARS_MAX_THREADS", "4")  # 必须在 polars 导入之前
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.config import ensure_output_dir
from hm_recommender.cache import CacheLayout
from hm_recommender.data import DataContext
from hm_recommender.pipeline import Pipeline


def parse_cutoffs(value: str) -> list[int]:
    """解析 cutoff 参数: "0" / "0,7,14" / "0-70" (步长 7)"""
    cutoffs = []
    for part in value.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            for d in range(int(lo), int(hi) + 1, 7):
                cutoffs.append(d)
        else:
            cutoffs.append(int(part))
    return sorted(set(cutoffs))


def main():
    p = argparse.ArgumentParser(description="构建召回+特征缓存")
    p.add_argument("--cutoff", "-c", type=str, default="0",
                   help="窗口天数: 0 / 0,7,14 / 0-70 (步长 7)，默认 0")
    p.add_argument("--submit", action="store_true", help="提交模式 (cache_full/)")
    p.add_argument("--force", action="store_true", help="强制重建已有缓存")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--recall-only", action="store_true", help="仅召回 (通道+融合)")
    g.add_argument("--features-only", action="store_true", help="仅特征")
    g.add_argument("--channels-only", action="store_true", help="仅通道召回 (不融合)")
    g.add_argument("--fusion-only", action="store_true", help="仅融合 (需已有通道 parquet)")
    args = p.parse_args()

    ensure_output_dir()

    if args.submit:
        layouts = [("submit", CacheLayout.submission())]
    else:
        cutoffs = parse_cutoffs(args.cutoff)
        layouts = [(f"cutoff_{c}d", CacheLayout.from_window(c)) for c in cutoffs]

    t_total = time.time()
    for label, layout in layouts:
        t0 = time.time()
        print(f"\n{'='*50}")
        print(f"[{label}] 开始构建...")

        ctx = DataContext(cache_layout=layout)
        pl = Pipeline(ctx)

        if args.channels_only:
            pl.build_recall_channels(force=args.force)
        elif args.fusion_only:
            pl.build_recall_fusion(force=args.force)
        elif args.features_only:
            pl.build_features(force=args.force)
        elif args.recall_only:
            pl.build_recall(force=args.force)
        else:
            pl.build_recall(force=args.force)
            pl.build_features(force=args.force)

        print(f"[{label}] 完成 ({time.time()-t0:.0f}s)")

    print(f"\n总耗时: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    main()
