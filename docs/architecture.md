# H&M 推荐系统架构文档

## 1. 项目概览

两阶段推荐系统：**多路召回 → LightGBM 排序**。

- 数据规模：105K 商品、1.37M 用户、31.8M 交易记录
- 技术栈：Polars（数据处理）、LightGBM（排序）、Optuna（调参）
- 目标：MAP@12 > 0.03（当前最佳 ~0.0380）

---

## 2. 核心流水线 (4 阶段)

```mermaid
flowchart TD
    RAW[("data/<br>articles.csv<br>customers.csv<br>transactions_train.csv")]

    subgraph P1["P1: prepare.py"]
        direction LR
        DC["DataContext<br>加载→ID映射→清洗→切分"]
        BR["Pipeline.build_recall()<br>8通道召回 → RRF融合"]
        BF["Pipeline.build_features()<br>Feature Store"]
        DC --> BR --> BF
    end

    subgraph P2["P2: train.py"]
        TL["时序标签切分 (前75%/后25%)"]
        TS["TrainingSampleBuilder<br>正负样本构建"]
        LM["LGBMRanker.fit()<br>5-model ensemble"]
        TL --> TS --> LM
    end

    subgraph P3["P3: predict.py"]
        PF["PerWindowFusion<br>惰性parquet召回"]
        LP["_predict_loop()<br>分块→精排→top-12"]
        PF --> LP
    end

    RAW --> P1
    P1 -->|"recall_cands.parquet<br>recall_meta.parquet<br>Feature Store"| P2
    P2 -->|"lgb_model.txt"| P3
    P3 -->|"MAP@12<br>test.csv"| EVAL["评估"]
    P3 -->|"Submission.csv"| KAGGLE["Kaggle"]
```

## 3. 系统架构

```mermaid
flowchart TB
    subgraph SCRIPTS["scripts/ (9 个入口)"]
        prepare["prepare.py"]
        train["train.py"]
        predict["predict.py"]
        eval["eval.py"]
        tune["tune.py"]
        tune_lgb["tune_lgb.py"]
        tune_cw["tune_channel_weights.py"]
        perm["permutation_importance.py"]
        sort_ch["sort_channels.py"]
    end

    subgraph CORE["src/hm_recommender/ 核心模块"]
        DataContext["DataContext<br>一站式数据上下文"]
        CacheLayout["CacheLayout<br>窗口化缓存布局"]
        Pipeline["Pipeline<br>4阶段编排器"]
        FeatureBuilder["FeatureBuilder<br>~1400行特征工程"]
        LGBMRanker["LGBMRanker<br>LightGBM LambdaRank"]
    end

    subgraph RECALL["recall/ 8召回通道"]
        rule["rule"] & trending["trending"] & price_range["price_range"]
        profile["profile"] & repurchase["repurchase"] & cooccurrence["cooccurrence"]
    end

    subgraph FUSION["recall/fusion.py (模块)"]
        MRF["MultiRecallFusion<br>RRF加权融合"]
        PWF["PerWindowFusion<br>惰性parquet扫描"]
    end

    subgraph CACHE["output/ 缓存"]
        CH["{ch}.parquet ×8"]
        RC["recall_cands.parquet"]
        RM["recall_meta.parquet"]
        FS["Feature Store/"]
    end

    SCRIPTS --> DataContext --> CacheLayout
    SCRIPTS --> Pipeline
    Pipeline --> FeatureBuilder --> LGBMRanker
    Pipeline --> RECALL --> FUSION --> CACHE
```

## 4. DataContext 数据流

```mermaid
flowchart TD
    L["load_data()<br>3 CSV → Polars"] --> M["build_user_id_mapping()<br>Utf8 → Int32"]
    M --> C["CustomerCleaner<br>+ ArticleCleaner<br>(静态清洗，全窗口复用)"]
    C --> S["_do_temporal_split()<br>max_date − cutoff − 7d"]
    S --> T["TransactionCleaner<br>(交易清洗+价格过滤)"]
    T --> U["UserIndex<br>(共享用户索引)"]
    U --> G["GT / gt_users<br>(验证期买家GT)"]

    C --> TX["transactions_raw<br>(保留原始交易，CV复用)"]
```

## 5. CacheLayout 窗口机制

```mermaid
flowchart LR
    subgraph "cutoff_days"
        E["0 → cache/"] --> CV0["cache_cv/cutoff_0d/"]
        C7["7 → cache_cv/cutoff_7d/"]
        C14["14 → cache_cv/cutoff_14d/"]
        N["None → cache_full/"]
    end
```

- `cutoff_days=0`：eval 模式，验证期 = 数据最后 7 天
- `cutoff_days=7`：CV 窗口，max_date 前移 7 天，验证期 = 前移后最后 7 天
- `cutoff_days=None`：submission 模式，无验证集，全量数据作历史

## 6. Pipeline 4阶段详解

```mermaid
flowchart TD
    ctx["ctx = DataContext()<br>pl = Pipeline(ctx)"]

    ctx --> PH1["Phase 1: build_recall()"]
    PH1 --> PH1a["1a: 逐通道 recall_many()<br>→ {ch}.parquet ×8<br>大用户量时 20K/块 写入"]
    PH1a --> PH1b["1b: RRF 融合<br>submission: 分块向量化<br>eval: 内存直接融合<br>→ recall_cands.parquet<br>→ recall_meta.parquet"]

    PH1b --> PH2["Phase 2: build_features()"]
    PH2 --> PH2a["FeatureBuilder.save_precomputed()<br>→ Feature Store/"]
    PH2a --> PH2b["含: user_stats, user_feat,<br>user_price, fav, cust_profile,<br>user_season, user_item_dates..."]

    PH2b --> PH3["Phase 3: train()"]
    PH3 --> PH3a["_temporal_label_split()<br>valid前75%→train, 后25%→val"]
    PH3a --> PH3b["TrainingSampleBuilder<br>正: GT∩候选, 负: 1:100"]
    PH3b --> PH3c["LGBMRanker.fit()<br>LambdaRank, 5-model"]

    PH3c --> PH4["Phase 4: predict()"]
    PH4 --> PH4a{"is_submission?"}
    PH4a -->|eval| PH4b["_predict_eval_impl()<br>采样→分块预测→MAP@12<br>→ test.csv"]
    PH4a -->|submit| PH4c["_predict_submit_impl()<br>1.37M用户分块预测<br>→ Submission.csv<br>→ Submission.parquet (断点续跑)"]
```

## 7. _predict_loop 分块预测

```mermaid
flowchart TD
    CHUNK["分块用户 (~6000/块)"]
    CHUNK --> P1["Phase 1: recall_channels_separately()<br>逐通道并行召回"]
    P1 --> P2["Phase 2: _rerank_channels_batched()<br>可选: 通道内重排"]
    P2 --> P3["Phase 3: fuse_channel_results()<br>RRF 融合 + recall_meta"]
    P3 --> P4["Phase 4: build_pair_features()<br>+ ranker.predict_proba()<br>+ rank→top-12→group_by"]
    P4 --> WRITE["写临时 parquet"]
    WRITE --> ADAPT["自适应块大小调整<br>(基于 pairs/user 平均值)"]
    ADAPT --> CHUNK
    P4 --> FINAL["最后: concat 所有临时parquet<br>→ to_dicts() → submissions"]
```

## 8. 预测模式对比

| 维度 | eval 模式 | submission 模式 |
|------|----------|----------------|
| DataContext | `DataContext()` | `DataContext(submission=True)` |
| CacheLayout | `cutoff_days=0` | `cutoff_days=None` |
| 用户量 | ~75K 验证期买家 | ~1.37M 全部用户 |
| 输出 | MAP@12 + test.csv | Submission.csv + .parquet |
| 断点续跑 | 不支持 | `--resume-from Submission.parquet` |
| 耗时 | ~40min (75K) | ~4.3h (1.37M) |

## 9. 评估链路

```mermaid
flowchart TD
    EVAL["python scripts/eval.py"]
    EVAL --> CH["--channels-only<br>逐通道Recall@100/300"]
    EVAL --> FU["--fusion-only<br>8通道融合Recall@100/300"]
    EVAL --> AB["--ablate<br>消融实验: 逐一去掉通道"]
    EVAL --> CW["--cross-window<br>跨窗口泛化评估"]

    CH --> HR["EvalHarness<br>evaluate_channels()"]
    FU --> HR2["EvalHarness<br>evaluate_fusion()"]
    AB --> HR3["EvalHarness<br>逐通道消融+贡献排序"]
    CW --> CW2["_do_cross_window()<br>同一模型→多窗口MAP@12"]
```

## 10. 调优链路

```mermaid
flowchart TD
    TUNE_R["tune.py --mode recall<br>召回权重调优"]
    TUNE_CW["tune_channel_weights.py<br>通道权重调优 (MAP@12)"]
    TUNE_LGB["tune_lgb.py<br>LightGBM 超参调优"]

    TUNE_R --> R1["Optuna → 三窗口(70/35/0d)<br>平均Recall@500最大化"]
    TUNE_CW --> CW1["Optuna → 三窗口(0/7/14d)<br>平均MAP@12最大化"]
    TUNE_LGB --> LGB1["Optuna → LambdaRank<br>valid MAP@12最大化"]

    R1 --> R2["→ output/tune_recall_best.json"]
    CW1 --> CW2["→ output/tune_channel_weights_best.json<br>→ 写入 experiment.py"]
```

## 11. 8 召回通道

| 通道 | 类 | 策略 | budget | 权重 |
|------|-----|------|--------|------|
| `trending` | TrendingRecall | 时间衰减流行度 | 200 | 1 |
| `profile` | UserProfileRecall | 用户画像分组热门 | 300 | 6 |
| `rule` | CandidateGenerator | 历史品类→热门 | 100 | 1 |
| `price_range` | PriceRangeRecall | 价格分桶匹配 | 100 | 3 |
| `repurchase` | RepurchaseRecall | 复购周期预测 | 200 | 3 |
| `cooccurrence` | CooccurrenceRecall | Item-Jaccard共现 | 300 | 6 |

*注: visual/content 通道因依赖缺失(pytorch)已禁用*

## 12. RRF 加权融合

```
score(article) = Σ weight_ch / (K + 1 + rank_ch)
K = 60, rank 从 0 开始
```

- 按 `(user_id, article_id)` group_by → `rrf_score.sum()`
- 记录最佳来源 `best_ch` / `best_ch_rank` → `recall_meta.parquet`
- 截断至 `RECALL_CANDIDATE_LIMIT=500`

## 13. 关键常量

| 常量 | 值 | 位置 |
|------|-----|------|
| TOP_K | 12 | config.py |
| RECALL_CANDIDATE_LIMIT | 500 | config.py |
| RANDOM_SEED | 610 | config.py |
| TRAIN_CHUNK_USERS | 15000 | config.py |
| LGB_ENSEMBLE_MODELS | 5 | config.py |
| 峰值内存上限 | ≤12GB | R101 |

## 14. 类关系

```mermaid
classDiagram
    class CacheLayout {
        +cutoff_days: int | None
        +cache_dir: str
        +feat_store_dir: str
        +recall_cache_dir: str
        +channel_cache_dir: str
        +from_window(cutoff_days) CacheLayout
        +submission() CacheLayout
        +from_env() CacheLayout
        +is_submission: bool
    }

    class DataContext {
        +cache_layout: CacheLayout
        +articles_clean: DataFrame
        +customers_clean: DataFrame
        +history_clean: DataFrame
        +valid_clean: DataFrame | None
        +transactions_raw: DataFrame
        +user_index: UserIndex
        +str_to_int: dict
        +int_to_str: dict
        +gt: dict | None
        +gt_users: list | None
        +all_customer_ids: list
    }

    class Pipeline {
        +ctx: DataContext
        +cache: CacheLayout
        +build_recall(force, n_users) Pipeline
        +build_features(force) Pipeline
        +train(sample_frac, n_models) dict
        +predict(n_users, n_rounds, resume_from) dict|DataFrame
        +eval_channels(ablate, k_values) dict
    }

    DataContext --> CacheLayout
    Pipeline --> DataContext
```

## 15. 工作流速查

```bash
# 日常实验
python scripts/prepare.py                     # 1. 召回+特征
python scripts/train.py                       # 2. 训练
python scripts/predict.py -n 5000 -r 5        # 3. MAP@12 评估

# 提交
python scripts/prepare.py --submit            # 1. 全量缓存
python scripts/train.py                       # 2. 训练
python scripts/predict.py --submit            # 3. Submission.csv

# CV
python scripts/train.py --cv                  # 五折交叉验证

# 评估
python scripts/eval.py                        # 通道+融合Recall
python scripts/eval.py --ablate               # 消融实验
python scripts/eval.py --cross-window         # 跨窗口泛化

# 调优
python scripts/tune.py -t 50                  # 召回权重
python scripts/tune_channel_weights.py -n 50  # 通道权重
python scripts/tune_lgb.py -t 50              # LGB超参
```
