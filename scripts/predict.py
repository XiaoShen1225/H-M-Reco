"""预测入口: 评估 MAP@12 / Kaggle Submission

前置条件:
    1. python scripts/prepare.py          (召回 + 特征缓存)
    2. python scripts/train.py            (模型训练)

用法:
    python scripts/predict.py                    # 全量验证期买家 MAP@12
    python scripts/predict.py -n 5000 -r 5       # 5000 用户, 5 轮
    python scripts/predict.py --submit           # Kaggle Submission
    python scripts/predict.py --submit --resume-from output/Submission.parquet
"""
import sys, os, argparse
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.config import ensure_output_dir
from hm_recommender.data import DataContext
from hm_recommender.pipeline import Pipeline


def main():
    p = argparse.ArgumentParser(description="预测")
    p.add_argument("--eval-users", "-n", type=int, default=None, help="评估用户数 (默认: 全量)")
    p.add_argument("--rounds", "-r", type=int, default=1, help="评估轮数")
    p.add_argument("--submit", action="store_true", help="Kaggle 提交模式")
    p.add_argument("--resume-from", type=str, default=None, help="从 parquet 恢复提交")
    args = p.parse_args()

    ensure_output_dir()

    if args.submit:
        ctx = DataContext(submission=True)
    else:
        ctx = DataContext()

    pl = Pipeline(ctx)
    pl.predict(n_users=args.eval_users, n_rounds=args.rounds,
               resume_from=args.resume_from)


if __name__ == "__main__":
    main()
