# H&M 推荐系统架构文档

## 1. 项目概览

两阶段推荐系统：**多路召回 → LightGBM 排序**。

- 数据规模：105K 商品、1.37M 用户、31.8M 交易记录
- 技术栈：Polars（数据处理）、LightGBM（排序+重排）、Optuna（调参）、Gensim（嵌入）、PyTorch（双塔/内容）、SentenceTransformers

---

## 2. 目录结构

```
H&M/
├── CLAUDE.md                              # AI 协作规则（本文件也需遵守）
├── data/                                  # 原始 CSV（不纳入版本控制）
├── docs/
│   └── architecture.md                    # 本文档
├── output/
│   ├── cache/                             # eval 模式缓存（train/valid 切分）
│   │   ├── channels/                      # 通道状态缓存（sim_matrix, 模型权重等）
│   │   │   └── reranker/                   # 通道内重排模型 (*_reranker_v2.pkl)
│   │   ├── features/                      # Feature Store parquet
│   │   ├── recall/                        # 融合召回结果缓存
│   │   └── recall_channels/              # 各通道逐用户候选 parquet
│   ├── cache_full/                        # 生产模式缓存（全量数据，无切分）
│   │   └── ...（目录结构同 cache/）
│   ├── experiments/                       # 实验日志（config + metrics + SHAP）
│   ├── lgb_model.txt                      # 训练好的 LightGBM 模型
│   └── submission.csv                     # Kaggle 提交文件
├── scripts/
│   ├── run_recall.py                      # 融合召回入口（支持 --full）
│   ├── fusion.py                          # 独立融合脚本（RRF + 缓存写入）
│   ├── rerank_fuse.py                     # 重排融合一体化（推荐生产路径）
│   ├── prepare_features.py                # 特征构建入口
│   ├── train.py                           # 模型训练入口（支持 5 折 CV）
│   ├── predict.py                         # 预测 / 提交生成

│   ├── eval_channels.py                   # 逐通道 Recall 评估
│   ├── tune_recall.py                     # Optuna 调参（budget + weight）
│   ├── sort_channels.py                   # 对原始通道 parquet 按 user_id 排序
│   └── sort_reranked.py                   # 对 _reranked.parquet 按 user_id 排序
│   └── recall_channels/                   # 逐通道缓存生成脚本
│       ├── _base.py                       # 共享基类（prepare_data, save）
│       ├── recall_rule.py
│       ├── recall_price_range.py
│       ├── recall_global_hot.py
│       ├── recall_profile.py
│       ├── recall_repurchase.py
│       ├── recall_cooccurrence.py
│       ├── recall_item2vec.py
│       ├── recall_item_attribute.py
│       ├── recall_trending.py
│       ├── recall_complement.py
│       ├── recall_als.py
│       ├── recall_two_tower.py
│       ├── recall_content.py
│       ├── recall_geo.py
│       ├── recall_svd.py
│       └── rerank_eval.py                   # 通道内重排评估+训练
└── src/hm_recommender/
    ├── config.py                          # 所有全局常量
    ├── experiment.py                      # ChannelRegistry + FeatureGroupConfig
    ├── features.py                        # FeatureBuilder (~1400 行)
    ├── pipeline.py                        # CV + 提交生成编排
    ├── data/
    │   ├── loader.py                      # CSV 加载 + 内存优化
    │   └── cleaner.py                     # Customer/Article/Transaction 清洗器
    ├── recall/
    │   ├── base.py                        # AbstractRecallChannel
    │   ├── user_index.py                  # 共享 UserIndex (str→int 映射 + 购买历史)
    │   ├── fusion.py                      # MultiRecallFusion + CachedChannel
    │   ├── rule.py                        # 通道：规则（品类热门）
    │   ├── price_range.py                 # 通道：价格区间热门
    │   ├── global_hot.py                  # 通道：全局热门 [已禁用]
    │   ├── profile.py                     # 通道：用户画像
    │   ├── repurchase.py                  # 通道：复购
    │   ├── cooccurrence.py                # 通道：Item-based CF (Jaccard)
    │   ├── item2vec.py                    # 通道：Word2Vec 序列嵌入
    │   └── item_attribute.py              # 通道：物品属性匹配 [已禁用]
│   │   ├── trending.py                    # 通道：时间衰减流行度
│   │   ├── complement.py                  # 通道：同交易互补 (Lift)
│   │   ├── als.py                         # 通道：ALS 矩阵分解 [已弃用]
│   │   ├── two_tower.py                   # 通道：双塔模型 [待优化]
│   │   ├── content.py                     # 通道：文本语义 [已弃用]
│   │   ├── geo.py                         # 通道：区域热度 [已弃用]
│   │   └── svd.py                         # 通道：SVD [已弃用]
    ├── models/
    │   ├── ranker.py                      # LightGBM LambdaRank
    │   └── training.py                    # TrainingSampleBuilder（正负采样）
    ├── evaluation/
    │   └── metrics.py                     # MAP@K, Recall@K, AP@K
    └── utils/
        ├── logging_config.py              # 结构化日志
        ├── lru_cache.py                   # LRU 缓存
        └── memory.py                      # 内存追踪
```

---

## 3. 核心架构：双缓存模式

### 3.1 概念

| 维度 | eval 模式（`full=False`） | 生产模式（`full=True`） |
|------|--------------------------|------------------------|
| **数据切分** | 历史 = 最后 7 天之前，验证 = 最后 7 天 | 全量数据（无切分） |
| **目标用户** | 验证周有购买的用户 | 全部 1.37M 用户 |
| **缓存目录** | `output/cache/` | `output/cache_full/` |
| **用途** | 评估、调参、实验 | 生成 Kaggle 提交 |
| **关键函数** | `get_cache_dirs(full=False)` | `get_cache_dirs(full=True)` |

### 3.2 硬性规则

```
┌─────────────────────────────────────────────────────────────────┐
│  eval 脚本（评估/调参）        →  只能读 output/cache/         │
│  production 脚本（提交/全量）  →  只能读 output/cache_full/     │
│  两者永远不能交叉！                                              │
└─────────────────────────────────────────────────────────────────┘
```

- `eval_channels.py`、`tune_recall.py` → **必须** `full=False`
- `predict.py --full`、`run_recall.py --full` → `full=True`
- 修改通道代码后 → 要先重建 **eval** 缓存再评估，不要用 full 缓存凑合

### 3.3 为什么会数据泄漏

eval 模式要求 **UserIndex 不包含验证周数据**，否则：

- `repurchase`: 直接把验证周商品作为"历史复购"返回 → 虚高
- `item2vec`: 验证周商品参与 embedding 平均 → 虚高
- `cooccurrence`: 验证周商品被标记为 seed 后排除 → 反向压低
- `rule/profile/price_range`: 用户画像/偏好被验证周数据污染 → 虚高

**结论：评估时使用 full 模式缓存 = 全部指标无效。**

---

## 4. 数据流

```
articles.csv  customers.csv  transactions.csv
     │              │              │
     └──────────────┴──────────────┘
                    │
            [load_data()]  ← 列裁剪 + dtype 压缩
                    │
            [Cleaner.transform()]  ← 缺失值填充 + 异常价格 + TF-IDF
                    │
         ┌──────────┴──────────┐
         │  eval: 时间切分     │  full: 全量作为历史
         │  历史=最后7天前     │
         │  验证=最后7天       │
         └──────────┴──────────┘
                    │
            [UserIndex]  ← 所有通道共享（str→int uid + 购买列表）
                    │
     ┌──────────────┼──────────────┐
     │              │              │
   规则          复购          Item2Vec  ... （8 个通道并行召回）
     │              │              │
     └──────────────┼──────────────┘
                    │
         [Channel Re-ranker]  ← LightGBM 二分类器，每个通道独立
           → 重排通道内 top-300 候选
                    │
        [MultiRecallFusion.recall_many()]
          → RRF 共识排序 → 去重 → cap at RECALL_CANDIDATE_LIMIT
                    │
        [FeatureBuilder.build_pair_features()]
          → 商品特征 + 用户特征 + 交叉特征 + 召回元数据 + 复购
                    │
        [TrainingSampleBuilder]
          → 正样本（GT ∩ 候选） + 负样本 1:100
                    │
        [LGBMRanker.fit()]  ← LambdaRank
                    │
        [predict → top K → Submission]
```

---

## 5. 召回通道

### 5.1 活跃通道（8 个）

| 通道 | 类 | R@100 | R@300 | 特点 |
|------|-----|-------|-------|------|
| `trending` | `TrendingRecall` | 9.82% | 19.81% | 时间衰减流行度 + 品类过滤，最强单通道 |
| `profile` | `UserProfileRecall` | 9.80% | 12.99% | 年龄/会员/时尚度分组热门 |
| `rule` | `CandidateGenerator` | 8.14% | 16.67% | 用户历史品类 → 热门商品 |
| `price_range` | `PriceRangeRecall` | 6.49% | 14.33% | 25 分位数桶，价格偏好匹配 |
| `repurchase` | `RepurchaseRecall` | 4.82% | 4.92% | 历史购买按频次×时间衰减排序 |
| `cooccurrence` | `CooccurrenceRecall` | 3.71% | 6.69% | Item-Jaccard 共现矩阵 |
| `item2vec` | `Item2VecRecall` | 3.70% | 6.08% | Word2Vec 序列嵌入 + 余弦相似 |
| `complement` | `ComplementRecall` | 3.47% | 7.23% | 同交易互补 (Lift) |

### 5.2 已弃用通道

| 通道 | R@300 | 弃用原因 |
|------|-------|----------|
| ALS | 5.44% | 纯矩阵分解，无特征侧信息 |
| Two-Tower v1 | 2.32% | 双塔神经网络，特征信号不足 |
| Content | 2.15% | detail_desc 重复严重，语义区分弱 |
| SVD | 2.04% | 太弱 |
| Geo | 0.34% | 区域时尚差异极小 |
| item_attribute | 1.63% | 几乎无用 |
| global_hot | 0.44% | 全员相同，无个性化 |

### 5.3 通道内重排序

每个活跃通道训练独立 LightGBM 二分类器，对通道 top-300 候选内部重排：

```
召回通道 top-300 → [重排器] → 重排 top-300 → 融合
                        ↑
              (user, item) 特征 + GT 标签
```

| 通道 | R@50 提升 | 模型路径 |
|------|----------|----------|
| cooccurrence | +93.3% | channels/reranker/cooccurrence_reranker_v2.pkl |
| complement | +69.9% | channels/reranker/complement_reranker_v2.pkl |
| price_range | +25.1% | channels/reranker/price_range_reranker_v2.pkl |
| item2vec | +43.2% | channels/reranker/item2vec_reranker_v2.pkl |
| rule | +20.1% | channels/reranker/rule_reranker_v2.pkl |
| trending | +13.8% | channels/reranker/trending_reranker_v2.pkl |
| repurchase | +3.0% | channels/reranker/repurchase_reranker_v2.pkl |
| profile | -9.1% | 未缓存（退化） |

通道注册在 `experiment.py` → `ChannelRegistry._CHANNEL_DEFS`，包含 budget、weight、enabled 三个关键字段。

缓存层级：
1. **State cache**（`cache/channels/{name}/`）：通道训练结果（共现矩阵、Word2Vec 模型等），构建代价高
2. **Recall cache**（`cache/recall_channels/{name}.parquet`）：逐用户候选列表（user_id, article_id, rank）
3. **Re-ranker cache**（`cache/channels/reranker/{name}_reranker_v2.pkl`）：LightGBM 重排模型

---

## 6. 融合机制

`MultiRecallFusion` 使用 **Weighted RRF (Reciprocal Rank Fusion)** 进行跨通道候选融合：

```
score(article) = Σ weight_channel / (K + 1 + rank_channel)
其中 K=60, rank 从 0 开始
```

融合流程：
1. 各通道按 budget 召回候选（当前全部 budget=300）
2. 每个候选计算 `rrf_score = weight / (K + 1 + rank)`
3. 按 `(user_id, article_id)` group_by → 聚合 `rrf_score.sum()` + 记录最佳来源通道 (`best_ch`/`best_ch_rank`)
4. 按 `rrf_score` 降序排列，截断至 `RECALL_CANDIDATE_LIMIT`
5. 生成 `recall_meta.parquet`：每个 (user, article) 的来源通道和排名

### 全量模式优化 (R115-R117)

`fusion.py --full` 和 `rerank_fuse.py` 使用 3 层性能优化：

```
1. 范围过滤 (R115-R116): filter (user_id >= min) & (user_id <= max)
   → 利用 parquet row group min/max 统计跳过 96%+ row group
   → 1-2s/channel vs is_in() 的 30-50s

2. 4 分区 group_by (R117): 每个 50K chunk 内按 user_id 分 4 区
   → 各区 ~25M 行 group_by (秒级完成)
   → 避免单次 group_by 100M+ 行卡死 (5+ 分钟)

3. Polars 原生处理: 零 Python dict/for 循环，全流程 Polars DataFrames
   → 避免 Python 对象开销 + GC 压力
```

### 重排融合一体化 (`rerank_fuse.py`)

推荐生产路径，将通道内重排和跨通道融合在同一个流程中完成：

```
Phase 1: 加载 LightGBM 重排器 → 对 8 通道 _reranked.parquet 打分 → 写入 per-chunk 临时 parquet
Phase 2: 分 chunk 读取所有通道重排分片 → RRF 融合 (范围过滤 + 4 分区 group_by) + meta 追踪
Phase 3: 合并所有临时 per-chunk 分片 → 写入 recall_cands.parquet + recall_meta.parquet
```

优势：避免 `apply_reranker.py --all` (8 次独立运行) + `fusion.py --full` (独立运行) 的重复扫描。

问题：共识排序压制单通道的独特推荐（如 item2vec 独到的候选因"共识数=1"被排到末尾）。**RRF 权重和已替代旧的共识排序机制。**

---

## 7. 关键配置常量 (`config.py`)

| 常量 | 值 | 说明 |
|------|-----|------|
| `TOP_K` | 12 | 最终推荐数量 |
| `VALID_DAYS` | 7 | 验证窗口天数 |
| `RECALL_CACHE_K` | 300 | 每个通道缓存候选数 |
| `RECALL_CANDIDATE_LIMIT` | 100 | 融合后候选池上限 |
| `RANDOM_SEED` | 610 | 全局随机种子 |
| `NEG_SAMPLING_RATIO` | 100 | 负正样本比 |
| `LGB_NUM_ROUNDS` | 1000 | LightGBM 最大迭代 |
| `LGB_EARLY_STOPPING` | 30 | 早停轮次 |

---

## 8. 脚本速查

| 脚本 | 用途 | 模式要求 |
|------|------|----------|
| `run_recall.py` | 批量构建 8 通道召回 + 融合缓存 | `--full` 开关控制 |
| `fusion.py` | 从通道 parquet RRF 融合 (独立) | `--full` 开启范围过滤+分区 |
| `rerank_fuse.py` | 重排+融合一体化（推荐） | 支持 `--full` 和采样 |
| `prepare_features.py` | 预计算特征 → Feature Store | `--full` 开关控制 |
| `train.py` | 时序隔离训练 LGBMRanker | eval 缓存（禁止 full） |
| `predict.py` | 生成预测 | `--full` 切换提交/评估 |
| `eval_channels.py` | 逐通道 Recall@K | eval 模式（禁止 full） |
| `tune_recall.py` | Optuna 调参 recall budget+weight | eval 模式（禁止 full） |
| `tune_lgb.py` | Optuna 调参 LightGBM 超参 | eval 模式 |
| `validate.py` | 采样/全量 MAP@12 验证 | eval 模式 |
| `run_cv.py` | 完整 CV (单窗口 或 --joint 多窗口联合训练) | eval 模式 |
| `prepare_cv_caches.py` | 预建 7 窗口 CV Feature Store | eval 模式 |
| `eval_cv.py` | CV 窗口评估 (GT 偏移) | eval 模式 |
| `eval_cross_window.py` | 跨窗口泛化评估 | eval 模式 |
| `sort_channels.py` | 对原始通道 parquet 按 user_id 排序 | `--full` 开关控制 |
| `sort_reranked.py` | 对 _reranked.parquet 按 user_id 排序 | eval 缓存 |
| `recall_channels/recall_*.py` | 生成单通道缓存 | `--full` 开关控制 |

---

## 9. 工作流

完整工作流规范见 `SPECIFICATION.md` §3。以下为架构视角的摘要。

### 日常实验流程

```bash
# 1. 构建/更新 eval 模式通道缓存 (或用 run_recall.py 批量构建)
python scripts/run_recall.py

# 2. 训练通道内重排器 + 应用
python scripts/recall_channels/rerank_eval.py -c rule
python scripts/recall_channels/rerank_eval.py -c trending
# ... 逐通道训练（profile 除外，共 7 个）

# 3. 重排 + RRF 融合一体化
python scripts/rerank_fuse.py

# 4. 评估融合召回
python scripts/eval_channels.py --fusion-only

# 5. 构建特征 + 训练 + 评估
python scripts/prepare_features.py
python scripts/train.py
python scripts/predict.py -n 5000 -r 5

# 6. 留档
# 编辑 docs/RESULTS.md
```

### 生产提交流程

```bash
# 1. 构建 full 模式通道缓存
python scripts/run_recall.py --full

# 1a. 排序优化
python scripts/sort_channels.py --full

# 2. 通道内重排 + RRF 融合一体化
python scripts/rerank_fuse.py --full

# 3. 构建特征
python scripts/prepare_features.py --full

# 4. 训练模型 (时序隔离，仅用 eval 缓存)
python scripts/train.py

# 5. 生成提交
python scripts/predict.py --full
```

### 多窗口联合训练 (新增)

```bash
# 预建 7 窗口 Feature Store
python scripts/prepare_cv_caches.py

# 6 窗口联合训练 → 窗口 0 评估 (周级分组)
python scripts/run_cv.py --joint -n 5000

# 自定义训练/评估窗口
python scripts/run_cv.py --joint --train-windows 42,35,28,21,14,7 --eval-windows 0 -n 5000
```

周级分组：训练窗口的 `customer_id` 追加 `_w{cutoff}` 后缀，同一用户跨周进入独立 LambdaRank query group。
