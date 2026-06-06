# H&M 个性化推荐系统

H&M 商品推荐系统 — 基于多通道召回 + LightGBM LambdaRank 排序，支持五折交叉验证和 Kaggle Submission 生成。

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 评估模式（默认 10000 用户评估 MAP@12）
python evaluate.py

# 全量 submission 模式
python evaluate.py --full

# 指定评估用户数
python evaluate.py -n 5000

# 禁用指定召回通道
python evaluate.py -d content,svd
```

## 项目结构

```
src/hm_recommender/
├── data/              # 数据加载、清洗、时间切分
│   ├── loader.py      #    CSV → Polars 加载 + schema 校验
│   └── cleaner.py     #    用户/商品/交易清洗
├── recall/            # 多通道召回（10 通道）
│   ├── base.py            # 抽象基类
│   ├── user_index.py      # 共享 UserIndex
│   ├── rule.py            # 规则召回（兜底）
│   ├── itemcf.py          # ItemCF 协同过滤（支持 Swing + CSR 稀疏矩阵）
│   ├── trending.py        # 热门趋势
│   ├── profile.py         # 用户画像匹配
│   ├── repurchase.py      # 复购预测
│   ├── price_range.py     # 价格区间
│   ├── content_recall.py  # 基于内容的召回（SVD 降维属性向量）
│   ├── svd_recall.py      # SVD 矩阵分解
│   ├── product_code.py    # 同款商品变体
│   ├── ubcf.py            # UBCF（FAISS + TF-IDF + SVD，Kaggle 冠军方案）
│   └── fusion.py          # 多路召回融合（Union + dedup）
├── models/            # 排序模型
│   ├── ranker.py      #    LightGBM LambdaRank（支持 ONNX 导入/导出）
│   └── training.py    #    训练样本构建（正负采样）
├── evaluation/        # 评估指标
│   └── metrics.py     #    MAP@K, Recall@K, 显著性检验, 系统上限分析
├── utils/             # 工具模块
│   ├── logging_config.py  # 结构化日志（structlog + Rich）
│   ├── memory.py          # 内存管理
│   └── lru_cache.py       # LRU 缓存
├── features.py        # 特征构建（88+ 维特征 + Feature Store 磁盘缓存）
├── experiment.py      # 实验框架（ChannelRegistry/FeatureGroupConfig/ExperimentTracker）
├── config.py          # 全局配置
├── config_models.py   # Pydantic 配置模型（类型安全）
└── pipeline.py        # 核心管线（交叉验证 + Submission 生成）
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
    │  ┌────┐ ┌────┐ ┌────┐ ... ┌───┐ │
    │  │rule│ │ cf │ │trend│     │svd│ │
    │  └────┘ └────┘ └────┘     └───┘ │
    │         MultiRecallFusion        │
    └──────────────┬──────────────────┘
                   ▼
          ┌──────────────────┐
          │  FeatureBuilder  │ ← 50+ 维特征
          └──────┬───────────┘
                   ▼
          ┌──────────────────┐
          │ LGBM LambdaRank  │ ← 排序
          └──────┬───────────┘
                   ▼
          ┌──────────────────┐
          │ Submission.csv   │
          └──────────────────┘
```

## 评估指标

| 指标 | 说明 |
|------|------|
| MAP@12 | 主评估指标，Kaggle 官方标准 |
| Recall@500 | 召回覆盖率 |
| NDCG@12 | 排序质量（LightGBM 训练目标） |
| 五折交叉验证 | 时间维度切分，防数据泄露 |

```bash
# 五折交叉验证
python -c "from hm_recommender.pipeline import run_cross_validation; run_cross_validation()"
```

## 配置

项目支持三种配置方式（优先级递增）：

1. **默认配置** — `config_models.py` 中的 Pydantic 模型默认值
2. **配置文件** — 在项目根目录创建 `config.json`
3. **环境变量** — 前缀 `HM__`（如 `HM__SYSTEM__RANDOM_SEED=42`）

参考 `config.example.json` 查看配置格式。

## 缓存系统

Pipeline 自动缓存以下中间结果以加速重复运行：

| 缓存 | 路径 | 说明 |
|------|------|------|
| Feature Store | `output/cache/features/` | 商品/用户预计算统计量 |
| ItemCF 矩阵 | `output/cache/itemcf/` | 商品相似度矩阵 |
| CV 检查点 | `output/cache/cv_checkpoint.json` | 五折断点续跑 |

## 开发

```bash
# 语法检查
python -m py_compile src/hm_recommender/pipeline.py

# 运行测试（需要 polars 正常工作）
pytest tests/
```

## 依赖

- Python ≥ 3.10
- Polars — 数据处理后端
- LightGBM — LambdaRank 排序模型
- Optuna — 超参优化
- SHAP — 特征重要性分析
- Pydantic — 配置校验
