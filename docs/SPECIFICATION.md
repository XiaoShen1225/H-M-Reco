# H&M 推荐系统 — 架构与基线规范

**Version**: 3.1 | **Last Updated**: 2026-06-09 | **Audience**: AI agent + 开发者

---

## 1. 核心概念与边界 (Concepts & Boundaries)

### 1.1 数据集定义

| 概念 | 数量 | 定义 | 来源 |
|------|------|------|------|
| **全部客户** | ~1,371,980 | `customers` 表中所有 `customer_id` | `customers.csv` |
| **验证期买家 (Validation Buyers)** | ~75,481 | 数据最后 7 天有过至少一笔购买的用户 | `ground_truth_from_transactions(valid)` 的 key |
| **验证期交易** | 最后 7 天数据 | `t_dat >= max_date - 7 days` | `split_train_valid()` |
| **历史交易 (History)** | 前 N-7 天数据 | `t_dat < max_date - 7 days` | `split_train_valid()` |
| **GT (Ground Truth)** | per-user sets | `{customer_id: set(article_ids)}` — 验证期内用户实际购买的商品集合 | `ground_truth_from_transactions(valid)` |

**关键边界**：
- 验证期买家 ≠ 全部客户。验证期买家仅占全部客户的 ~5.5%。
- 对非验证期买家**无法计算真实 MAP@12**（没有 GT），只能做冷启动填充。
- 所有 eval 模式指标**仅基于验证期买家计算**，不是基于全部客户。

### 1.2 时间切分 (Train/Valid Split)

```
数据最后一天 (max_date)
    ↑
    |  ← 最后 7 天 = 验证期 (valid)
    |  这 7 天的交易用于：
    |    - 构造 GT
    |    - 计算 Recall@K（候选池命中 GT 的比例）
    |    - 计算 MAP@12（重排序后的精确命中）
    |
[max_date - 7 days]
    ↑
    |  ← 之前的所有天 = 历史期 (history)
    |  这些交易用于：
    |    - 特征预计算 (_precompute)
    |    - 通道召回逻辑（共现矩阵、Item2Vec 模型等）
    |    - LightGBM 训练样本的正样本来源
```

**为什么用 7 天**：模拟 Kaggle 竞赛评估。`config.VALID_DAYS = 7`。

### 1.3 eval vs full 双缓存模式

| 模式 | 缓存目录 | history 数据 | valid 数据 | 用途 |
|------|----------|-------------|-----------|------|
| **eval** | `output/cache/` | max_date-7d 之前 | max_date-7d 之后 (7天) | 评估、调参、实验 |
| **full** | `output/cache_full/` | 全部数据 | 无 | Kaggle 提交生成 |

**数据完整性规则**：详见 `docs/rules/data-integrity.md`（R001-R004）。

---

## 2. 指标定义 (Metrics)

### 2.1 AP@K — 单用户平均精度

**文件**: `src/hm_recommender/evaluation/metrics.py:38-50`

```
AP@K(u) = (1 / min(|GT_u|, K)) × Σ(i=1..K) [ P@i × rel_i(u) ]

其中:
  - predicted 截断到前 K 个
  - P@i = num_hits / i  (截止位置 i 的精度)
  - rel_i(u) = 1 如果 predicted[i] ∈ GT_u, 否则 0
  - |GT_u| = 用户 u 的全部真实购买数（不是候选池中的 GT 数）
```

**分母**: `min(|GT_u|, K)` — 用户的**全部**真实购买数（上限 K=12）。
**重要**: 分母不是"候选池中的 GT 数"，是用户**实际购买总数**。

### 2.2 MAP@K — 所有 GT 用户的平均 AP

**文件**: `src/hm_recommender/evaluation/metrics.py:53-74`

```
MAP@K = (1 / |GT_users|) × Σ(u in GT_users) AP@K(u)

其中:
  - GT_users = ground_truth_from_transactions(valid) 的所有 key（全体验证期买家）
  - 若用户无预测 → AP = 0.0（拉低整体 MAP）
  - 若用户有预测但无命中 → AP = 0.0
```

**计算范围**: 传入 `mapk()` 的 `actual` 字典中的**所有用户**。不是有 GT 命中或候选覆盖的用户。
**当前最佳基线**: MAP@12 ≈ 0.0367（v8 权重 + 共现时间加权 + 组内打乱修复, best_iteration=706）。

### 2.3 Recall@K — 召回覆盖率

**文件**: `src/hm_recommender/evaluation/metrics.py:164-178`

```
Recall@K = (1 / |GT_users_with_items|) × Σ(u) |predicted_u[:K] ∩ GT_u| / |GT_u|

其中:
  - 对每个验证期买家 u，计算 top-K 候选中命中的 GT 商品占比
  - 无候选的 GT 用户 → 召回 = 0.0
  - 对所有有 GT 用户取平均
```

**计算范围**: `ground_truth_from_transactions(valid)` 中的**全体验证期买家**（~75,481 人）。
**当前融合 Recall@300**: ~28%（8 通道加权融合后）。

### 2.4 指标适用范围对比

| 指标 | 在哪些用户上算 | 分母 | 缺失用户处理 | 使用场景 |
|------|-------------|------|-------------|---------|
| `apk()` | 单用户 | `min(\|GT\|, K)` | 返回 0.0 | 底层函数 |
| `mapk()` | `actual` 字典的所有 key | `\|actual_users\|` | AP=0 拉低均值 | 排序质量评估 |
| `recall_at_k()` | `actual` 字典的所有 key | `\|GT\|` per user | 召回=0 拉低均值 | 召回覆盖率评估 |
| `eval_channels.py` R@300 | 全体验证期买家 (~75K) | `\|GT\|` per user | 无候选→0 | 逐通道召回对比 |
| `tune_recall.py` R@300 | 抽样 15K 验证期买家 | `\|GT\|` per user | 都有候选 | Optuna 调参 |
| `validate.py` MAP@12 | 抽样 N 验证期买家 | `\|GT\|` per user | 无预测→0 | 反复采样验证 |
| `ab_sample.py` MAP@12 | 抽样 5K 验证期买家 | `\|GT\|` per user | 无预测→0 | A/B 快速对比 |

### 2.5 MAP@12 vs Recall@300 的关系

```
MAP@12 ≤ Recall@300（理论上限）

因为: 若 GT 商品不在 300 候选池中 → 必不在 top-12 → AP=0
     若所有 GT 都在候选池但排序随机 → MAP@12 ≈ Recall@300 × (12/300) ≈ 0.28 × 0.04 ≈ 0.011
     若排序完美                     → MAP@12 ≈ Recall@300（理想上限）
     
实际 MAP@12 ≈ 0.0367，说明:
  - 排序器从 300 候选中有效地把 GT 商品提到了前 12
  - 瓶颈在召回端: 28% 的 GT 被覆盖，但其中只有 ~13% 能排到 top-12
  - 改善方向: 提高 Recall@300 → 更多 GT 进候选池 → MAP 自然提升
```

---

## 3. 脚本依赖链 (Execution Order)

### 3.1 eval 模式完整流程

```
Step 1: 构建通道 parquet (首次或通道代码变更后)
  各通道 recall_{name}.py → output/cache/recall_channels/{name}.parquet
  注: 此时 parquet 中 user_id 为 Utf8 字符串

Step 2: 训练通道内重排器
  rerank_eval.py → output/cache/channels/reranker/{name}_reranker_v2.pkl

Step 3: user_id 类型转换 (新增)
  convert_user_id.py --all → user_id Utf8→Int32, 保存映射到 user_id_map.parquet
  覆盖原 parquet, user_id 列变为 Int32

Step 4: 应用重排器（8 通道并行）
  apply_reranker.py --all → 加载 Int32 parquet, 重排后写回
  apply_reranker.py -c <name> → 单通道重排

Step 5: 评估各通道 Recall (可选)
  eval_channels.py → 终端 R@100 / R@300

Step 6: Optuna 调参
  tune_recall.py → output/tune_recall_best.json

Step 7: 更新 experiment.py
  编辑 _CHANNEL_DEFS 的 budget/weight

Step 8: 构建 Feature Store
  prepare_features.py → output/cache/features/

Step 9: 构建融合召回缓存
  fusion.py → output/cache/recall/
  fusion.py --full → output/cache_full/recall/

Step 10: 训练 LightGBM
  train.py → output/lgb_model.txt

Step 11: 验证 MAP@12
  validate.py → 采样验证
  validate.py --full → 全体验证买家评估
```

### 3.2 增量变更后的最小重跑

| 变更内容 | 需重跑的步骤 |
|----------|-------------|
| 修改某通道召回逻辑 | Step 1 (该通道) → Step 5 → Step 8 → Step 9 → Step 11 |
| 仅修改 experiment.py 权重 | `fusion.py --full` → Step 11 |
| 仅修改 LightGBM 特征/训练参数 | Step 8 → Step 10 → Step 11 |
| 仅修改重排器 | Step 2 → Step 4 → Step 8 → Step 9 → Step 11 |
| 首次运行或通道 parquet 重建后 | Step 3 (convert_user_id) → Step 4 (apply_reranker) |

### 3.3 脚本分类（缓存隔离）

| 脚本 | 模式 | 缓存目录 | 原因 |
|------|------|----------|------|
| `eval_channels.py` | **eval** | `cache/` | 逐通道评估 |
| `tune_recall.py` | **eval** | `cache/` | 调参必须隔离 |
| `rerank_eval.py` | **eval** | `cache/` | 重排器训练 |
| `validate.py` | **eval** | `cache/` | MAP@12 采样验证 |
| `ab_sample.py` | **eval** | `cache/` | A/B 快速对比 |
| `feat_shap_audit.py` | **eval** | `cache/` | SHAP 特征审计 |
| `apply_reranker.py --all` | **both** | `cache/` 或 `cache_full/` | 通道内重排 (支持 --full) |
| `convert_user_id.py --all` | **both** | `cache/` 或 `cache_full/` | user_id Utf8→Int32 (支持 --full) |
| `fusion.py` | **both** | `cache/` 或 `cache_full/` | 融合召回缓存 (独立) |
| `predict.py -n N` | **eval** | `cache/` | 评估模式预测 |
| `predict.py --full` | **full** | `cache_full/` | Kaggle 提交 |
| `run_recall.py --full` | **full** | `cache_full/` | 全量召回缓存 |
| `train.py --full` | **full** | `cache_full/` | 全量模型训练 |
| `prepare_features.py --full` | **full** | `cache_full/` | 全量 Feature Store |

**完整数据完整性规则**：详见 `docs/rules/data-integrity.md`（R001-R004）。

---

## 4. 通道管理规范

### 4.1 活跃通道 (8 个)

`experiment.py` → `ChannelRegistry._CHANNEL_DEFS` 是**唯一权威来源**（规则 R201, 详见 `docs/rules/code-patterns.md`）。

| 通道 | R@300 | 重排器 | 说明 |
|------|-------|--------|------|
| trending | 19.81% | Y | 时间衰减流行度，最强单通道 |
| rule | 16.67% | Y | 用户历史品类 → 热门商品 |
| price_range | 14.33% | Y | 价格分桶匹配 |
| profile | 12.99% | **N** (退化) | 用户画像分组热门 |
| repurchase | — | Y | 用户历史复购 |
| complement | 7.23% | Y | 同交易互补 |
| cooccurrence | 12.25% | Y | 时间加权 Jaccard (λ=0.02, 半衰期~35天) + numba + 视觉补充 (4.99M 视觉边) |
| item2vec | 6.08% | Y | Word2Vec 序列嵌入 |

### 4.2 视觉相似度基础设施 (`VisualSimilarityService`)

ViT-B/16 (768-dim) + FAISS IndexFlatIP 已部署为**共享单例服务**，覆盖 105,100 商品 (99.6%)。
不作为独立召回通道（R@300 仅 1.63%），而是注入到：

| 注入点 | 方式 | 效果 |
|--------|------|------|
| **CooccurrenceRecall** | 视觉边填补 Jaccard 稀疏对 (占 88% 边) | R@300: 6.69% → 12.25% (+83%) |
| **FeatureBuilder (排序)** | 3 个视觉相似度特征 (`vis_sim_max`, `vis_sim_top3_mean`, `vis_sim_latest`) | 待评估 |
| **RepurchaseRecall** | 视觉扩展复购 (待实现) | — |

### 4.3 共现时间加权

`CooccurrenceRecall._build()` 使用指数时间衰减: `weight = exp(-λ × days_ago)`

| λ | 半衰期 | R@300 | vs 二值 |
|---|--------|-------|---------|
| 0 (二值) | ∞ | 0.0671 | baseline |
| 0.005 | ~139天 | 0.0974 | +45% |
| 0.010 | ~69天 | 0.1088 | +62% |
| **0.020** | **~35天** | **0.1224** | **+82%** |

numba `@njit` 加速 Jaccard 边提取 (~4s vs ~20s Python)，总构建时间 ~140s/trial。

### 4.4 已弃用通道 (`enabled: False`)

| 通道 | 弃用原因 |
|------|----------|
| ALS, Two-Tower, Content, Visual, item_attribute, global_hot, Geo | R@300 过低或无效 |

### 4.5 添加/移除通道流程

1. 修改 `experiment.py` `_CHANNEL_DEFS`（enabled, budget, weight）
2. 修改 `src/hm_recommender/recall/__init__.py`
3. 修改 `experiment.py` 的 `_CLASS_MAP` 和 `build_all()`
4. 创建通道脚本和召回类
5. 运行完整 eval 流程 §3.1

---

## 5. 模型训练规范

### 5.1 训练样本构造

```
TrainingSampleBuilder.build():
  1. GT = ground_truth_from_transactions(valid)
  2. 对每个验证期买家 u:
     - 正样本: GT_u ∩ candidates_u → label=1
     - 负样本: candidates_u ∖ GT_u → label=0, 最多 max(100, |pos|×100)
     - 若正样本=0: 保底机制 → 随机从 GT_u 选一个未召回商品加入 (safeguard)
  3. 组内随机打乱 (shuffle=True, 防止 LambdaRank 数据序躺平)
  4. _simple_holdout_split: 按验证期中后 20% 天的用户做 holdout
  5. 分块 (chunk_users=15000) 构造特征 + 写临时 parquet
```

### 5.2 LightGBM 参数

| 参数 | 值 | 说明 |
|------|-----|------|
| `objective` | `lambdarank` | 排序损失 |
| `num_leaves` | 16 | Optuna v2 调参结果 |
| `learning_rate` | 0.011252 | 当前最佳学习率 (best_iteration=706) |
| `lambdarank_truncation_level` | 25 | 截断级别 |
| `early_stopping` | 30 | 早停轮次 |
| `eval_at` | [12] | 按 MAP@12 早停 |
| `num_threads` | 环境变量 `CPU_NUM_THREADS` 控制 |

### 5.3 `_simple_holdout_split` 逻辑

```
1. 从 valid 交易获取全部日期，排序
2. split_day = 前 80% 天数的最后一天
3. holdout_users = valid 中 t_dat > split_day 的用户
4. train_df = samples 中不在 holdout_users 中的行
5. valid_df = samples 中在 holdout_users 中的行
```

若 holdout_users < 100，回退为随机 90/10 切分。

---

## 6. 性能约束 (Memory Budget)

### 6.1 硬性限制

- 系统总内存：**16 GB**
- 峰值内存 MUST 控制在 **12 GB** 以内
- `chunk_users=15000` — 当前最优值（30000 OOM，5000 偏慢）

### 6.2 禁止模式 & 确定性约束

**完整规则**：详见 `docs/rules/performance.md`（R101-R109）。

| # | 禁止 | 正确 |
|---|------|------|
| 1 | 大列 (>100K) 全量 `to_list()` | categorical + `to_physical()` |
| 2 | Polars 对字符串列排序 | numpy `lexsort` + int uid |
| 3 | 大表全量 join 后分批 | lazy scan + slice + batch collect |
| 4 | Python dict 存 137万用户 | Polars DF + join |
| 5 | list-of-tuples 构建 DataFrame | numpy columnar |
| 6 | 累积 chunk 结果到 list | 写临时 parquet |
| 7 | 字符串列 `to_list()` 后传给 Polars | categorical encoding |
| 8 | 热路径 `collect(streaming=True)` | `collect()` |

---

## 7. 融合机制 (Fusion)

- **策略**: `weighted_rrf` — 共识数 DESC → 权重和 DESC → 最优排名 ASC
- **候选数**: `RECALL_CACHE_K=300`（每通道）× 融合 → `RECALL_CANDIDATE_LIMIT=300`（每人最终候选）
- **权重/budget**: 存储在 `experiment.py` `_CHANNEL_DEFS`（唯一权威来源）
- **逐通道重排**: 召回后、融合前执行。19 廉价特征 + 每通道 LightGBM 二分类器 → 重排通道内排序 → 融合时 consensus 看到高质量 best_rank。`apply_reranker.py` 离线并行写入 parquet，`_predict_loop` 在线并行执行。

---

## 8. 特征工程规范

### 8.1 特征分类

| 类别 | 来源 | 示例 |
|------|------|------|
| 商品特征 | `item_stats` | `item_sales_count`, `item_active_span` |
| 用户特征 | `user_stats` | `user_item_count`, `user_days_active` |
| 交互特征 | `build_pair_features` 动态计算 | `user_item_share`, `price_tier_match` |
| 召回特征 | `build_pair_features` 从 meta_df 计算 | `recall_channel_{ch}`, `recall_channel_rank_norm` |
| 交叉特征 | `build_pair_features` 组合计算 | `item_sales_temporal_decay`, `price_log_deviation` |

### 8.2 Feature Store

预计算缓存 (`output/cache/features/`)：
- `item_stats.parquet` — 所有商品级统计量
- `user_stats.parquet` — 所有用户级统计量
- `article_feat.parquet` — 商品特征宽表 (34 列)
- `item_season.parquet` — 季节特征
- `article_price.parquet` — 价格特征
- `global_stats.json`, `type_codes.pkl`, `fav_map.parquet` 等

### 8.3 DROPPED_FEATURES

`config.py` `DROPPED_FEATURES` 中的特征在训练/预测时被排除。当前列表：
- SHAP 伪特征：`user_sales_14d`, `club_member_status_code`
- 死特征：`is_repurchase`, `days_since_last_purchase_norm`
- 被 share 覆盖的二元特征：`user_bought_*`, `user_*_count`

**特征同步规则**：详见 `docs/rules/code-patterns.md`（R202）。

---

## 9. 验证检查清单

```bash
# 1. 缓存完整性
ls output/cache/recall_channels/{rule,trending,price_range,profile,repurchase,cooccurrence,item2vec,complement}.parquet

# 2. 通道导入
python -c "from hm_recommender.recall import *"

# 3. 仅启用 8 个活跃通道
python -c "
from hm_recommender.experiment import ChannelRegistry
r = ChannelRegistry()
assert sorted(r.enabled_names()) == ['complement','cooccurrence','item2vec','price_range','profile','repurchase','rule','trending']
print('OK')
"

# 4. 缓存隔离检查
grep -rn "cache_full" scripts/eval_channels.py scripts/tune_recall.py scripts/validate.py scripts/ab_sample.py scripts/feat_shap_audit.py scripts/recall_channels/rerank_eval.py
# 必须返回空

# 5. eval 脚本 full=True 检查
grep -rn "full=True\|full = True" scripts/eval_channels.py scripts/tune_recall.py scripts/validate.py scripts/ab_sample.py
# 必须返回空

# 6. 逐通道 Recall
python scripts/eval_channels.py

# 7. 采样验证 MAP@12
python scripts/validate.py -n 5000 -r 10

# 8. 全量验证买家 MAP@12
python scripts/validate.py --full
```

---

## 10. 规范体系说明

本项目采用分层规范，避免单文件臃肿：

| 层 | 文件 | 用途 |
|----|------|------|
| **L0 必读** | `CLAUDE.md` | 命令 + 骨架摘要 + P0 规则 + 域规范触发表 |
| **L1 按需** | `docs/rules/` | 域规范（按 domain 分文件，增量积累） |
| **L2 权威** | `docs/SPECIFICATION.md` | 本文档：完整骨架权威来源（概念、架构、管线、基线） |

`docs/rules/` 结构：
- `INDEX.md` — 域→文件映射速查
- `data-integrity.md` — 双缓存隔离、泄漏机制 (R001-R004)
- `performance.md` — 16GB 内存、chunk=15000、禁止模式 (R101-R109)
- `code-patterns.md` — 通道权威来源、特征同步、实验结果留档 (R201-R205)

---

## Appendix A: 目录结构

```
output/
├── cache/                              # eval 模式
│   ├── features/                       # Feature Store
│   ├── recall/                         # 融合召回缓存
│   ├── recall_channels/                # 单通道候选 parquet
│   ├── channels/reranker/              # 重排器模型
│   └── samples/                        # 训练样本临时 parquet
├── cache_full/                         # full 模式 (结构同 cache/)
├── lgb_model.txt                       # 训练好的 LightGBM 模型
└── lgb_model_meta.json                 # 模型元数据

src/hm_recommender/
├── config.py                           # 全局配置
├── experiment.py                       # 通道定义权威来源
├── features.py                         # FeatureBuilder
├── data/                               # 数据加载+清洗
├── recall/                             # 召回通道实现
├── models/                             # TrainingSampleBuilder + LGBMRanker
├── evaluation/                         # 指标 (mapk, recall_at_k, ...)
└── pipeline.py                         # _predict_loop, run_cross_validation

docs/
├── SPECIFICATION.md                    # 本文档：完整骨架
├── RESULTS.md                          # 实验结果留档
└── rules/
    ├── INDEX.md                        # 规范索引
    ├── data-integrity.md               # 数据完整性规则
    ├── performance.md                  # 性能约束
    └── code-patterns.md                # 编码模式规则
```

## Appendix B: experiment.py 通道定义

`ChannelRegistry._CHANNEL_DEFS` 是**唯一权威来源**。修改 enabled/budget/weight 时 MUST 只修改此处。调参完成后 MUST 将结果同步到此文件。

## Appendix C: 变更日志

| 日期 | 版本 | 变更 | 来源 |
|------|------|------|------|
| 2026-06-09 | 3.1 | user_id Utf8→Int32 全管线迁移：新增 convert_user_id.py + apply_reranker.py memmap 重排 + 下游 int32 适配 | 性能优化 |
| 2026-06-09 | 3.0 | 三层规范体系重构：规则抽取到 docs/rules/，CLAUDE.md 改为 Mature 摘要模式 | spec-harness-starter |
| 2026-06-07 | 2.1 | 共现时间加权 + 视觉增强体系 + 通道重排器 | 开发迭代 |
| 2026-06-06 | 2.0 | 确定性修复 + 双缓存隔离 + 指标定义 | 基线修复 |
