"""预测入口: 评估 MAP@12 / Kaggle Submission

前置条件:
    1. python scripts/prepare.py --cutoff 0    (召回 + 特征缓存)
    2. python scripts/train.py --cutoff 0       (模型训练)

用法:
    python scripts/predict.py                         # 默认窗口 0
    python scripts/predict.py --cutoff 0 -n 5000 -r 5 # 5000 用户, 5 轮
    python scripts/predict.py --cutoff 7 -n 5000      # cutoff=7 天
    python scripts/predict.py --submit                # Kaggle Submission
    python scripts/predict.py --submit --resume-from output/Submission.parquet
"""
import sys, os, argparse
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from hm_recommender.cache import CacheLayout
from hm_recommender.config import ensure_output_dir, MODEL_PATH
from hm_recommender.data import DataContext
from hm_recommender.pipeline import Pipeline


def main():
    p = argparse.ArgumentParser(description="预测")
    p.add_argument("--cutoff", "-c", type=int, default=None,
                   help="窗口天数 (eval 模式，默认 0)")
    p.add_argument("--eval-users", "-n", type=int, default=None, help="评估用户数 (默认: 全量)")
    p.add_argument("--rounds", "-r", type=int, default=1, help="评估轮数")
    p.add_argument("--model", "-m", type=str, default=None, help="模型路径 (默认: output/lgb_model.txt)")
    p.add_argument("--submit", action="store_true", help="Kaggle 提交模式")
    p.add_argument("--resume-from", type=str, default=None, help="从 parquet 恢复提交")
    args = p.parse_args()

    ensure_output_dir()
    model_path = args.model or MODEL_PATH

    if args.submit:
        layout = CacheLayout.submission()
    elif args.cutoff is not None:
        layout = CacheLayout.from_window(args.cutoff)
    else:
        layout = CacheLayout.from_window(0)

    ctx = DataContext(cache_layout=layout)
    pl = Pipeline(ctx)
    pl.predict(n_users=args.eval_users, n_rounds=args.rounds,
               resume_from=args.resume_from, model_path=model_path)


if __name__ == "__main__":
    main()
