"""
推荐系统评估指标：MAP@K, Recall@K, Ground Truth 构建（Polars 兼容）
来源: hm_recommender_analysis.ipynb cell-8, cell-11, cell-16
"""
import numpy as np
from collections import defaultdict


def ground_truth_from_transactions(transactions):
    """从交易记录构建 Ground Truth（Polars 向量化）

    Parameters
    ----------
    transactions : pl.DataFrame or pd.DataFrame
        包含 customer_id, article_id 列

    Returns
    -------
    dict: {user_id: set(article_ids)}
    """
    import polars as pl
    if isinstance(transactions, pl.DataFrame):
        result = (
            transactions.group_by("customer_id")
            .agg(pl.col("article_id").unique())
        )
        return {
            row[0]: set(int(a) for a in row[1])
            for row in result.iter_rows()
        }
    # Pandas fallback
    gt = defaultdict(set)
    for cid, aid in zip(transactions["customer_id"], transactions["article_id"]):
        gt[str(cid)].add(int(aid))
    return dict(gt)


def apk(actual, predicted, k=12):
    """Average Precision @ K (单个用户)"""
    if not actual or not predicted:
        return 0.0
    if len(predicted) > k:
        predicted = predicted[:k]
    score = 0.0
    num_hits = 0.0
    for i, p in enumerate(predicted):
        if p in actual:
            num_hits += 1.0
            score += num_hits / (i + 1.0)
    return score / min(len(actual), k)


def mapk(actual, predicted, k=12):
    """Mean Average Precision @ K — 所有 actual 用户参与评估

    predicted 中缺失的用户得 AP=0（召回未覆盖 → 得分为 0）。
    比赛评估逻辑：recall 覆盖不到的用户拉低整体 MAP。
    """
    if not actual:
        return 0.0
    scores = []
    missing = 0
    for uid in actual:
        if uid in predicted:
            scores.append(apk(actual[uid], predicted[uid], k))
        else:
            scores.append(0.0)
            missing += 1
    if missing:
        import sys
        print(f"  [MAP] {missing}/{len(actual)} 用户无预测 (AP=0), "
              f"预测覆盖率 {100*(1-missing/len(actual)):.1f}%",
              file=sys.stderr, flush=True)
    return np.mean(scores) if scores else 0.0


def system_ceiling_analysis(recall_at_k_val, ndcg_estimate, map_score, k=12):
    """系统上限分析：诊断瓶颈在召回端还是排序端"""
    result = {
        "map_score": map_score,
        "recall_at_k": recall_at_k_val,
        "map_theoretical_ceiling": recall_at_k_val,
        "remaining_headroom": round(recall_at_k_val - map_score, 6),
    }
    if ndcg_estimate > 0.85:
        result.update({
            "bottleneck": "recall_stage",
            "diagnosis": "排序接近完美(NDCG>0.85)，但召回覆盖不足",
            "action": "停止排序特征开发，优先改进召回策略：增加协同过滤/向量召回通道",
        })
    elif ndcg_estimate < 0.70:
        result.update({
            "bottleneck": "ranking_stage",
            "diagnosis": "排序效果差，特征或模型能力不足",
            "action": "启动特征开发流程：引入新特征、调优LightGBM超参",
        })
    else:
        result.update({
            "bottleneck": "both_stages",
            "diagnosis": "召回和排序都有改进空间",
            "action": "两侧同时推进：增加召回通道 + 优化排序特征",
        })
    return result


def baseline_popular_mapk(transactions, valid_gt, k=12):
    """计算全站热门商品 Baseline 的 MAP@K（Polars）"""
    top_k_items = (
        transactions["article_id"].value_counts().head(k)["article_id"].to_list()
    )
    preds = {uid: top_k_items for uid in valid_gt}
    return mapk(valid_gt, preds, k=k)


def cv_significance_test(fold_scores, baseline_scores=None, alpha=0.05):
    """交叉验证统计显著性检验

    Parameters
    ----------
    fold_scores : list[float] — 当前模型各折 AUC/MAP
    baseline_scores : list[float] or None — Baseline 各折得分。None 则做单样本 t-test (H0: mean=0.5)
    alpha : float — 显著性水平

    Returns
    -------
    dict with keys: test_type, p_value, significant, mean_diff, ci_95
    """
    from scipy import stats

    scores = np.array(fold_scores)
    n = len(scores)
    mean_val = scores.mean()
    std_val = scores.std(ddof=1)

    if baseline_scores is not None:
        baseline = np.array(baseline_scores)
        diff = scores - baseline
        mean_diff = diff.mean()
        # 配对 t-test
        t_stat, p_value = stats.ttest_rel(scores, baseline)
        test_type = "paired_t_test"
    else:
        # 单样本 t-test: H0: mean = 0.5
        mean_diff = mean_val - 0.5
        t_stat, p_value = stats.ttest_1samp(scores, 0.5)
        test_type = "one_sample_t_test"

    significant = p_value < alpha
    # 95% 置信区间
    ci = stats.t.interval(0.95, df=n-1, loc=mean_val, scale=std_val / np.sqrt(n))

    return {
        "test_type": test_type,
        "p_value": round(p_value, 6),
        "significant": significant,
        "mean": round(mean_val, 6),
        "std": round(std_val, 6),
        "mean_diff": round(mean_diff, 6),
        "ci_95": (round(ci[0], 6), round(ci[1], 6)),
        "n_folds": n,
    }


def recall_at_k(actual, predicted, k=100):
    """Recall @ K — 所有 actual 用户参与评估，缺失预测得 0

    predicted: dict {uid: [aid]} 或 pl.DataFrame [customer_id, article_ids(list)]
    """
    if not actual:
        return 0.0

    # Polars DataFrame 路径：不构建全量中间 dict，逐行流式构建仅 GT 用户的轻量 lookup
    if type(predicted).__module__ == 'polars':
        pred_lookup = {}
        for row in predicted.iter_rows():
            uid = row[0]
            if uid in actual:
                pred_lookup[uid] = row[1]  # list[Int32]，免去 named=True + list() 双重拷贝
    else:
        pred_lookup = predicted

    recalls = []
    for uid in actual:
        actual_items = actual[uid]
        if len(actual_items) == 0:
            continue
        pred_items = pred_lookup.get(uid)
        if pred_items is None:
            recalls.append(0.0)
        else:
            recalls.append(len(set(pred_items[:k]) & actual_items) / len(actual_items))
    return np.mean(recalls) if recalls else 0.0
