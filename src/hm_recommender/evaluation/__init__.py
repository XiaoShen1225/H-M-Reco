"""评估层: 指标 + 统一评估框架"""
from .metrics import (
    ground_truth_from_transactions,
    mapk,
    apk,
    recall_at_k,
    cv_significance_test,
    system_ceiling_analysis,
    baseline_popular_mapk,
)
from .harness import EvalHarness
