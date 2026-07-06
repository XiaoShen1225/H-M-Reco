# H&M 个性化推荐系统

H&M 商品推荐系统 — 多通道召回 + LightGBM LambdaRank 排序，Kaggle 竞赛级别，MAP@12 > 0.03。

## 快速开始

```bash
pip install -r requirements.txt

# 数据准备（一站式召回 + 特征缓存）
python scripts/prepare.py

# 训练（10 窗口联合训练，7d 早停）
python scripts/train.py --joint

# 评估（5K 用户 × 5 轮采样）
python scripts/predict.py -n 5000 -r 5

# Kaggle 提交
python scripts/prepare.py --submit
python scripts/train.py --joint -w 70,63,56,49,42,35,28,21,14,7,0
python scripts/predict.py --submit
```

## 核心流水线

| 阶段 | 命令 | 功能 |
|------|------|------|
| P1 | `python scripts/prepare.py` | 一站式召回 + 特征缓存 |
| P1 | `python scripts/prepare.py --submit` | 提交模式 (cache_full/) |
| P2 | `python scripts/train.py --joint` | 多窗口联合训练 → `lgb_model.txt` |
| P3 | `python scripts/predict.py -n 5000 -r 5` | 采样评估 MAP@12 |
| P3 | `python scripts/predict.py --submit` | Kaggle Submission |

## 项目结构

```
src/hm_recommender/
├── data/              # 数据加载、清洗、时间切分
│   ├── loader.py      #    CSV → Polars 加载 + schema 校验
│   └── cleaner.py     #    用户/商品/交易清洗
├── recall/            # 多通道召回
│   ├── base.py            # 抽象基类
│   ├── rule.py            # 规则召回（兜底）
│   ├── trending.py        # 热门趋势
│   ├── profile.py         # 用户画像匹配
│   ├── repurchase.py      # 复购预测
│   ├── price_range.py     # 价格区间
│   ├── cooccurrence.py    # 共现召回（时间加权）
│   ├── bpr.py             # BPR 矩阵分解召回
│   └── fusion.py          # 多路召回融合（RRF + 分 tier 权重）
├── models/            # 排序模型
│   ├── ranker.py      #    LightGBM LambdaRank
│   └── training.py    #    训练样本构建（时序切分 + 负采样）
├── evaluation/        # 评估指标
│   └── metrics.py     #    MAP@K, Recall@K, NDCG@K
├── utils/             # 工具模块
│   ├── logging_config.py
│   └── memory.py
├── features.py        # 特征构建（81 维 + Feature Store 缓存）
├── experiment.py      # 实验框架（ChannelRegistry / 特征组）
├── config.py          # 全局配置（LGB 参数等）
└── pipeline.py        # 核心管线（训练 + 联合训练 + CV）

scripts/
├── prepare.py         # 数据准备（召回 + 特征构建）
├── train.py           # 训练入口
├── predict.py         # 预测 + 评估 + Submission
├── eval.py            # 逐通道 + 融合 Recall 评估
├── tune.py            # 超参调优
├── tune_channel_weights.py  # 分 tier 通道权重搜索
└── permutation_importance.py # 特征重要性审计
```

## 架构

```
                    ┌──────────────┐
                    │   CSV 数据    │
                    └──────┬───────┘
                           ▼
                   ┌───────────────┐
                   │   DataLoader  │
                   │  + Cleaner    │
                   └───────┬───────┘
                           ▼
     ┌─────────────────────────────────┐
     │         召回阶段 (Recall)         │
     │  rule trending repurchase       │
     │  profile price_range cooccur    │
     │         RRF Fusion              │
     └──────────────┬──────────────────┘
                    ▼
           ┌──────────────────┐
           │  FeatureBuilder  │ ← 81 维特征
           └──────┬───────────┘
                    ▼
           ┌──────────────────┐
           │ LGBM LambdaRank  │ ← 排序 (GOSS)
           └──────┬───────────┘
                    ▼
           ┌──────────────────┐
           │ Submission.csv   │
           └──────────────────┘
```

## 关键指标

| 指标 | 值 | 说明 |
|------|------|------|
| MAP@12 本地最佳 | ~0.0372 | Phase 1 freq_tier + Phase 2 分 tier 权重 |
| LB 最佳 | 0.03105 | Kaggle Leaderboard |
| Recall@300 | ~21.7% | 6 通道 RRF 融合 |
| 特征数 | 81 | 含 BPR 隐语义 + 窗口感知特征 |
| 训练窗口 | 10 (70d~7d) | 联合训练，最小窗口验证+早停 |

## 评估与诊断

```bash
# 逐通道 + 融合 Recall
python scripts/eval.py
python scripts/eval.py --fusion-only
python scripts/eval.py --ablate

# 跨窗口泛化评估
python scripts/eval.py --cross-window -n 5000

# 特征重要性审计
python scripts/permutation_importance.py -n 3000

# 五折交叉验证
python scripts/train.py --cv
```

## 缓存系统

| 缓存 | 路径 | 说明 |
|------|------|------|
| Feature Store | `output/cache_cv/cutoff_{N}d/features/` | per-window 特征预计算 |
| 召回通道 | `output/cache_cv/cutoff_{N}d/recall_channels/` | 通道候选集 parquet |
| BPR Cache | `output/cache_cv/cutoff_{N}d/bpr/` | BPR 因子 + embedding |
| 全量提交 | `output/cache_full/` | `--submit` 模式专用 |

## 开发

```bash
# 规范自检
python -c "from hm_recommender.recall import *; from hm_recommender.experiment import ChannelRegistry; r = ChannelRegistry(); assert sorted(r.enabled_names()) == ['cooccurrence','price_range','profile','repurchase','rule','trending']; print('OK')"

# 运行测试
pytest tests/
```

## 依赖

- Python ≥ 3.10
- Polars — 数据处理后端
- LightGBM — LambdaRank 排序模型
- Optuna — 超参优化
- Pydantic — 配置校验
