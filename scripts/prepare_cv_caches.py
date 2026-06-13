"""
CV 滑动窗口离线缓存预建
为 3 个历史窗口 (7d/14d/21d) 预建召回通道 + Feature Store + 融合缓存

原理:
  每个窗口将 max_date 前移 cutoff 天，模拟"在那个时间点做预测"。
  cutoff=7d  → 验证 [max_date-14, max_date-7]
  cutoff=14d → 验证 [max_date-21, max_date-14]
  cutoff=21d → 验证 [max_date-28, max_date-21]

  cutoff=0 (当前 eval) 直接用 output/cache/，不需要重建。

用法:
  python scripts/prepare_cv_caches.py              # 建所有 3 个窗口
  python scripts/prepare_cv_caches.py -w 7,14       # 只建指定窗口
  python scripts/prepare_cv_caches.py --force       # 强制覆盖已有缓存

产出:
  output/cache_cv/cutoff_7d/   ← recall_channels/ + features/ + recall/
  output/cache_cv/cutoff_14d/
  output/cache_cv/cutoff_21d/
"""
import sys, os, subprocess, argparse, pathlib, time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

DEFAULT_CUTOFFS = [7, 14, 21]  # 距 max_date 的天数


def cache_ready(cutoff: int) -> bool:
    """检查该窗口的融合缓存是否已存在"""
    from hm_recommender.config import OUTPUT_DIR
    root = pathlib.Path(OUTPUT_DIR) / f"cache_cv/cutoff_{cutoff}d"
    return (root / "recall" / "recall_cands.parquet").exists()


def build_window(cutoff: int, force: bool = False) -> bool:
    """为一个 CV 窗口构建所有缓存。返回是否成功。"""
    env = os.environ.copy()
    env["HM_CV_CUTOFF_DAYS"] = str(cutoff)

    t0 = time.time()
    print(f"\n{'='*60}")
    print(f"CV 窗口 cutoff={cutoff}d: 验证期 [max_date-{cutoff+7}, max_date-{cutoff}]")
    print(f"缓存目录: output/cache_cv/cutoff_{cutoff}d/")
    print(f"{'='*60}")

    # Step 1: 通道召回
    t1 = time.time()
    cmd = [sys.executable, "scripts/run_recall.py"]
    if force:
        cmd.append("--force")
    print(f"\n[1/3] 通道召回 (8 通道)...")
    ret = subprocess.run(cmd, cwd=BASE, env=env)
    if ret.returncode != 0:
        print(f"  错误: run_recall.py 返回 {ret.returncode}")
        return False
    print(f"  完成 ({time.time()-t1:.0f}s)")

    # Step 2: Feature Store
    t2 = time.time()
    cmd = [sys.executable, "scripts/prepare_features.py"]
    if force:
        cmd.append("--force")
    print(f"\n[2/3] Feature Store...")
    ret = subprocess.run(cmd, cwd=BASE, env=env)
    if ret.returncode != 0:
        print(f"  错误: prepare_features.py 返回 {ret.returncode}")
        return False
    print(f"  完成 ({time.time()-t2:.0f}s)")

    # Step 3: 融合缓存
    t3 = time.time()
    cmd = [sys.executable, "scripts/fusion.py"]
    print(f"\n[3/3] 融合缓存 (RRF)...")
    ret = subprocess.run(cmd, cwd=BASE, env=env)
    if ret.returncode != 0:
        print(f"  错误: fusion.py 返回 {ret.returncode}")
        return False
    print(f"  完成 ({time.time()-t3:.0f}s)")

    print(f"\n  窗口 cutoff={cutoff}d 总耗时: {time.time()-t0:.0f}s")
    return True


def main():
    p = argparse.ArgumentParser(description="CV 滑动窗口离线缓存预建")
    p.add_argument("--windows", "-w", type=str, default=None,
                   help="逗号分隔的 cutoff 天数值 (default: 7,14,21)")
    p.add_argument("--force", "-f", action="store_true",
                   help="强制覆盖已有缓存")
    args = p.parse_args()

    if args.windows:
        cutoffs = [int(x.strip()) for x in args.windows.split(",")]
    else:
        cutoffs = DEFAULT_CUTOFFS

    print(f"CV 离线缓存预建: {len(cutoffs)} 窗口 → {cutoffs}")

    ok, skip, fail = 0, 0, 0
    for cutoff in cutoffs:
        if not args.force and cache_ready(cutoff):
            print(f"\n  窗口 cutoff={cutoff}d: 缓存已存在，跳过 (--force 覆盖)")
            skip += 1
            continue
        if build_window(cutoff, force=args.force):
            ok += 1
        else:
            fail += 1

    print(f"\n{'='*60}")
    print(f"完成: {ok} 成功, {skip} 跳过, {fail} 失败")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
