"""统一评估入口: 全量数据训练 → MAP@12 评估 (默认 10000 用户)

用法:
    python evaluate.py                  # 默认 10000 用户
    python evaluate.py -n 5000          # 5000 用户
    python evaluate.py --full           # 全量提交模式 (生成 Submission.csv)
    python evaluate.py -d content,svd   # 禁用指定通道
"""
import sys, os, time, gc, argparse

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.data.loader import load_data
from hm_recommender.pipeline import generate_submission


def parse_args():
    p = argparse.ArgumentParser(description="H&M 推荐系统评估")
    p.add_argument("-n", "--eval-users", type=int, default=10000,
                   help="评估用户数 (default: 10000)")
    p.add_argument("--full", action="store_true",
                   help="全量提交模式 (生成 Submission.csv)")
    p.add_argument("-d", "--disable", type=str, default="",
                   help="禁用通道 (逗号分隔, 如 content,svd)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    disabled = [n.strip() for n in args.disable.split(",") if n.strip()] if args.disable else None

    t0 = time.time()
    gc.collect()

    articles, customers, transactions = load_data()
    print(f"Data loaded: {len(transactions):,} transactions in {time.time()-t0:.1f}s\n", flush=True)

    if args.full:
        result = generate_submission(articles, customers, transactions,
                                     disabled_channels=disabled)
        print(f"\nDone! {len(result)} users | {time.time()-t0:.0f}s")
    else:
        result = generate_submission(articles, customers, transactions,
                                     eval_users=args.eval_users,
                                     disabled_channels=disabled)
        print(f"\n{'='*50}")
        print(f"MAP@12: {result['map_at_12']:.6f}")
        print(f"评估用户: {result['n_eval_users']:,}")
        print(f"test.csv: {result['test_csv']}")
        print(f"总耗时: {time.time()-t0:.0f}s")
