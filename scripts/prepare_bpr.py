"""逐窗口 BPR 因子缓存 — 为 bpr_score 特征提供预训练隐语义向量

用法:
    python scripts/prepare_bpr.py                          # cutoff=0 单窗口
    python scripts/prepare_bpr.py --windows 7,14,21        # 多窗口
    python scripts/prepare_bpr.py --windows 0-70           # 范围 (步长 7)
    python scripts/prepare_bpr.py --submit                 # 提交模式 (cache_full/)
    python scripts/prepare_bpr.py --force                  # 强制重建

缓存路径: output/cache_cv/cutoff_{N}d/features/bpr/ 或 output/cache_full/features/bpr/
"""
import sys, os, argparse, time, json, pathlib
os.environ.setdefault("POLARS_MAX_THREADS", "4")
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

import numpy as np

from hm_recommender.config import ensure_output_dir
from hm_recommender.cache import CacheLayout
from hm_recommender.data import DataContext
from hm_recommender.recall.bpr import BPRRecall


def parse_windows(value: str) -> list[int]:
    """解析窗口参数: "0" / "7,14,21" / "0-70" (步长 7)"""
    windows = []
    for part in value.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            for d in range(int(lo), int(hi) + 1, 7):
                windows.append(d)
        else:
            windows.append(int(part))
    return sorted(set(windows))


def main():
    p = argparse.ArgumentParser(description="逐窗口构建 BPR 因子缓存")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--cutoff", "-c", type=int, default=0,
                   help="单窗口天数 (默认 0)")
    g.add_argument("--windows", "-w", type=str, default=None,
                   help="多窗口: 7,14,21 或 0-70 (步长 7)")
    p.add_argument("--submit", action="store_true", help="提交模式 (cache_full/)")
    p.add_argument("--force", action="store_true", help="强制重建已有缓存")
    args = p.parse_args()

    ensure_output_dir()

    if args.submit:
        layouts = [("submit", CacheLayout.submission())]
    elif args.windows:
        layouts = [(f"cutoff_{c}d", CacheLayout.from_window(c)) for c in parse_windows(args.windows)]
    else:
        layouts = [(f"cutoff_{args.cutoff}d", CacheLayout.from_window(args.cutoff))]

    t_total = time.time()
    for label, layout in layouts:
        t0 = time.time()
        cache_dir = pathlib.Path(layout.feat_store_dir, "bpr")
        npz_path = cache_dir / "bpr_factors.npz"
        map_path = cache_dir / "bpr_mappings.json"

        if npz_path.exists() and map_path.exists() and not args.force:
            try:
                data = np.load(npz_path)
                uf, inf = data["user_factors"].shape, data["item_factors"].shape
                print(f"[{label}] 缓存已存在 (user={uf[0]:,}, item={inf[0]:,})")
                continue
            except Exception:
                print(f"[{label}] 缓存损坏，重建...")

        print(f"[{label}] 训练 BPR ...")
        ctx = DataContext(cache_layout=layout)

        bpr = BPRRecall(
            ctx.articles_clean, ctx.history_clean,
            factors=128, learning_rate=0.02,
            regularization=0.01, iterations=80, top_k=300)

        cache_dir.mkdir(parents=True, exist_ok=True)
        bpr.save(str(cache_dir))
        print(f"[{label}] 完成 → {cache_dir} ({time.time()-t0:.0f}s)")

    print(f"\n总耗时: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    main()
