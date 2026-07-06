# H&M 推荐系统 — 架构与基线规范

**Version**: 3.8 | **Last Updated**: 2026-07-06 | **Audience**: AI agent + 开发者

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

### 1.3 CacheLayout 窗口化缓存

替代旧的 `get_cache_dirs(full=bool)` 布尔二分法。

| cutoff_days | 缓存目录 | 用途 |
|-------------|----------|------|
| `None` | `output/cache_full/` | Kaggle 提交（全量数据作历史） |
| `0` | `output/cache_cv/cutoff_0d/` | eval 模式（最后 7 天为验证期） |
| `7`, `14`, `21`, ... | `output/cache_cv/cutoff_Nd/` | CV 窗口（max_date 前移 N 天） |

**数据完整性规则**：详见 `docs/rules/data-integrity.md`（R001-R005）。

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
**当前融合 Recall@300**: ~21.7%（6 通道加权 RRF 融合后）。

### 2.4 指标适用范围对比

| 指标 | 在哪些用户上算 | 分母 | 缺失用户处理 | 使用场景 |
|------|-------------|------|-------------|---------|
| `apk()` | 单用户 | `min(\|GT\|, K)` | 返回 0.0 | 底层函数 |
| `mapk()` | `actual` 字典的所有 key | `\|actual_users\|` | AP=0 拉低均值 | 排序质量评估 |
| `recall_at_k()` | `actual` 字典的所有 key | `\|GT\|` per user | 召回=0 拉低均值 | 召回覆盖率评估 |
| `eval.py` R@300 | 全体验证期买家 (~75K) | `\|GT\|` per user | 无候选→0 | 逐通道召回对比 |
| `tune.py --mode recall` R@300 | 抽样 N 验证期买家 | `\|GT\|` per user | 都有候选 | Optuna 调参 |
| `predict.py -n N -r R` MAP@12 | 抽样 N 验证期买家 | `\|GT\|` per user | 无预测→0 | 反复采样验证 |

### 2.5 MAP@12 vs Recall@300 的关系

```
MAP@12 ≤ Recall@300（理论上限）

因为: 若 GT 商品不在 300 候选池中 → 必不在 top-12 → AP=0
     若所有 GT 都在候选池但排序随机 → MAP@12 ≈ Recall@300 × (12/300) ≈ 0.217 × 0.04 ≈ 0.009
     若排序完美                     → MAP@12 ≈ Recall@300（理想上限）
     
实际 MAP@12 ≈ 0.032，说明:
  - 排序器从 300 候选中有效地把 GT 商品提到了前 12
  - 瓶颈在召回端: 21.7% 的 GT 被覆盖，但其中只有 ~15% 能排到 top-12
  - 改善方向: 提高 Recall@300 → 更多 GT 进候选池 → MAP 自然提升
```

---

## 3. 工作流规范 (Workflows)

以下 7 个场景覆盖所有日常操作。每个场景列出**可复制的命令序列**和**依赖关系**。

### 3.0 命令速查

| 命令 | 功能 | 模式 |
|------|------|------|
| `python scripts/prepare.py` | 多通道召回 + RRF 融合 + Feature Store | eval |
| `python scripts/prepare.py --submit` | 同上，全量用户 | submission |
| `python scripts/train.py` | 时序隔离训练 LightGBM → `lgb_model.txt` | eval |
| `python scripts/train.py --cv` | 五折交叉验证 | eval |
| `python scripts/predict.py -n 5000 -r 5` | 采样评估 MAP@12 (5K×5 轮) | eval |
| `python scripts/predict.py` | 全量 75K MAP@12 评估 | eval |
| `python scripts/predict.py --submit` | Kaggle 提交 → `Submission.csv` | submission |
| `python scripts/eval.py` | 逐通道 Recall@100/300 + 融合 Recall | eval |
| `python scripts/eval.py --fusion-only` | 仅融合 Recall | eval |
| `python scripts/eval.py --ablate` | 通道消融实验 | eval |
| `python scripts/eval.py --cross-window` | 跨窗口泛化评估 | eval |
| `python scripts/tune.py -t 50` | Optuna 调召回通道权重 (R@500) | eval |
| `python scripts/tune.py --mode channel-weights -n 50` | Optuna 调通道权重 (MAP@12) | eval |
| `python scripts/tune.py --mode lgb -s 0.1 -t 50` | Optuna 调 LightGBM 超参 | eval |
| `python scripts/permutation_importance.py -n 3000` | Permutation Importance 特征审计 | eval |
| `python scripts/sort_channels.py --full` | 通道 parquet 按 user_id 排序 | submission |

### 3.1 场景一：首次运行 (First Run)

**前置条件**：`data/` 目录下有 `articles.csv`, `customers.csv`, `transactions_train.csv`。

```
Phase 1 — 构建召回缓存 + 融合 + 特征 (约 30-60 分钟)
─────────────────────────────────────────
python scripts/prepare.py
  → output/cache/recall_channels/{通道}.parquet  (channel_registry 已启用的通道)
  → output/cache/recall/recall_cands.parquet     (RRF 融合后候选)
  → output/cache/recall/recall_meta.parquet      (通道来源追踪)
  → output/cache/features/                       (Feature Store)

Phase 2 — 训练 + 评估
─────────────────────────────────────────
python scripts/train.py                    # → output/lgb_model.txt
python scripts/predict.py -n 5000 -r 5     # → 终端 MAP@12
```

**验证**：运行验证门禁 §9 确认一切就绪。

### 3.2 场景二：日常实验 (Daily Experiment)

**核心循环**：调参 → 重建融合 → 训练 → 评估。

```
# 1. (可选) 调 recall 权重
python scripts/tune.py -t 50
  → 更新 experiment.py _CHANNEL_DEFS 的 budget/weight

# 2. 重新 prepare (新权重生效)
python scripts/prepare.py

# 3. 重新训练
python scripts/train.py

# 4. 评估
python scripts/predict.py -n 5000 -r 5

# 5. 留档
# 编辑 docs/RESULTS.md 记录实验参数和 MAP@12
```

### 3.3 场景三：通道变更 (Channel Change)

修改了某个通道的召回逻辑（如 `src/hm_recommender/recall/cooccurrence.py`）。

```
# 1. 重建所有缓存 (通道变更后 MUST 重建)
python scripts/prepare.py

# 2. 评估逐通道 Recall (可选)
python scripts/eval.py

# 3. 重新训练 + 评估
python scripts/train.py
python scripts/predict.py -n 5000 -r 5
```

### 3.4 场景四：特征/训练变更 (Feature/Training Change)

修改了 `features.py`、`DROPPED_FEATURES`、或训练参数。

```
# 1. 重建 Feature Store
python scripts/prepare.py

# 2. 重新训练
python scripts/train.py

# 3. 评估
python scripts/predict.py -n 5000 -r 5
```

### 3.5 场景五：交叉验证 (Cross-Validation)

```
# 五折交叉验证 (自动构建多窗口缓存 + 训练 + 评估)
python scripts/train.py --cv
  → 5 折时序 CV，自动管理 cache_cv/cutoff_Nd/ 缓存
  → 每折: prepare (该窗口) → train → eval
```

### 3.6 场景六：全量提交 (Full Submission)

```
# 1. 构建全量缓存
python scripts/prepare.py --submit
python scripts/sort_channels.py --full       # 排序优化性能

# 2. 时序隔离训练 (仅用 eval 缓存)
python scripts/train.py

# 3. 生成提交
python scripts/predict.py --submit
  → output/Submission.csv
  → output/Submission.parquet (断点续跑)
```

**注意**：Step 2 训练 MUST 使用 eval 缓存 (`cache/`)，不得用 `cache_full/`。
提交预测量 1.37M 用户 × 12 = ~16.4M 商品。

### 3.7 场景七：快速验证门禁 (Quick Gate)

提交前或 CI 门禁用：

```bash
# 缓存完整性
ls output/cache/recall_channels/{rule,trending,price_range,profile,repurchase,cooccurrence}.parquet

# 通道导入 + 仅 6 个活跃通道
python -c "from hm_recommender.recall import *; from hm_recommender.experiment import ChannelRegistry; r = ChannelRegistry(); assert sorted(r.enabled_names()) == ['cooccurrence','price_range','profile','repurchase','rule','trending']; print('OK')"

# 缓存隔离 (eval 脚本不得引用 cache_full)
grep -rn "cache_full" scripts/eval.py scripts/prepare.py
# 必须返回空

# eval 脚本 submission=True 检查
grep -rn "submission=True" scripts/eval.py scripts/prepare.py
# 必须返回空

# 采样评估 (快速)
python scripts/predict.py -n 5000 -r 5
```

### 3.8 脚本模式分类

| 脚本 | 模式 | 缓存目录 | 说明 |
|------|------|----------|------|
| `prepare.py` | eval | `cache/` | 一站式召回+融合+Feature Store |
| `prepare.py --submit` | submission | `cache_full/` | 全量提交缓存 |
| `train.py` | eval | `cache/` | 时序隔离训练（仅 eval） |
| `train.py --cv` | eval | `cache_cv/` | 五折交叉验证 |
| `predict.py` | eval | `cache/` | 采样/全量 MAP@12 评估 |
| `predict.py --submit` | submission | `cache_full/` | Kaggle 提交 |
| `eval.py` | eval | `cache/` | 通道+融合+消融+跨窗口评估 |
| `tune.py` | eval | `cache/` | 统一调优 (recall/channel-weights/lgb) |
| `permutation_importance.py` | eval | `cache/` | 特征重要性审计 |
| `sort_channels.py --full` | submission | `cache_full/` | Parquet 排序优化 |

**完整数据完整性规则**：详见 `docs/rules/data-integrity.md`。

---

## 4. 通道管理规范

### 4.1 活跃通道 (6 个)

`experiment.py` → `ChannelRegistry._CHANNEL_DEFS` 是**唯一权威来源**（规则 R201, 详见 `docs/rules/code-patterns.md`）。

| 通道 | R@300 | Weight | 说明 |
|------|-------|--------|------|
| trending | 19.81% | 10 | 时间衰减流行度，最强单通道 |
| rule | 16.67% | 7 | 用户历史品类 → 热门商品 |
| price_range | 14.33% | 6 | 价格分桶匹配 |
| profile | 12.99% | 4 | 用户画像分组热门 |
| repurchase | 4.89% | 6 | 历史复购（融合贡献独特信号，不可替代） |
| cooccurrence | 12.25% | 9 | 时间加权 Jaccard (λ=0.02) + numba + 视觉边 |

**已移除**：item2vec (边际贡献 ~0)，complement (边际贡献 <1%)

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
| complement | 融合边际贡献 <1%，消融确认可移除 |
| item2vec | 融合边际贡献 ~0，消融确认可移除 |
| ALS, Two-Tower, Content, Visual, item_attribute, global_hot, Geo | R@300 过低或无效 |

### 4.5 添加/移除通道流程

1. 修改 `experiment.py` `_CHANNEL_DEFS`（enabled, budget, weight）
2. 修改 `src/hm_recommender/recall/__init__.py` 导出
3. 修改 `experiment.py` 的 `_CLASS_MAP` 和 `build_all()`
4. 运行完整 eval 流程 §3.1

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
  4. 分块 (chunk_users=15000) 构造特征 + 写临时 parquet

时序隔离训练 (train.py):
  验证周 7 天按时序切分为:
    - 训练标签: 前 75% 天数 (约 5 天) 的购买 → valid_train
    - 验证标签: 后 25% 天数 (约 2 天) 的购买 → valid_val
  分别构造样本 → train_df, valid_df 时序隔离, 无标签重叠
```

### 5.2 LightGBM 参数

| 参数 | 值 | 说明 |
|------|-----|------|
| `objective` | `lambdarank` | 排序损失 |
| `num_leaves` | 127 | 深树（原 31，20K 用户+深树验证有效） |
| `max_depth` | 9 | 树深度限制（原 7） |
| `learning_rate` | 0.03 | 学习率 |
| `min_data_in_leaf` | 200 | 最小叶子样本 |
| `lambda_l1` | 1.0 | L1 正则化 |
| `lambda_l2` | 20.0 | L2 正则化（强约束防过拟合） |
| `lambdarank_truncation_level` | 25 | 截断级别 |
| `early_stopping` | 15 | 早停轮次 |
| `eval_at` | [12] | 按 MAP@12 早停 |
| `num_threads` | 环境变量 `CPU_NUM_THREADS` 控制 |

### 5.3 训练配置

| 参数 | 值 | 说明 |
|------|-----|------|
| `num_boost_round` | 1500 | 最大训练轮次（上限），实际由 early_stopping=15 决定最佳轮次 |
| 训练集 | 验证周前 5 天买家 | 历史数据为特征源，验证周前 5 天为标签源 |
| 验证集 | 验证周后 2 天买家 | 用于 early stopping，时序隔离无标签重叠 |
| 内部 holdout | 时序切分 | 验证周前 75% 天数 → 训练标签，后 25% → 验证标签 |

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

- **策略**: `weighted_rrf`（K=60），`score = Σ weight_channel / (K + 1 + rank_channel)`
- **候选数**: 每通道 `budget` 个候选 × 6 通道融合 → `RECALL_CANDIDATE_LIMIT=500`（每人最终候选）
- **权重/budget**: 存储在 `experiment.py` `_CHANNEL_DEFS`（唯一权威来源）
- **实现**: `src/hm_recommender/recall/fusion.py` — `MultiRecallFusion` 类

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
ls output/cache/recall_channels/{rule,trending,price_range,profile,repurchase,cooccurrence}.parquet

# 2. 通道导入 + 仅 6 个活跃通道
python -c "
from hm_recommender.recall import *
from hm_recommender.experiment import ChannelRegistry
r = ChannelRegistry()
assert sorted(r.enabled_names()) == ['cooccurrence','price_range','profile','repurchase','rule','trending']
print('OK')
"

# 3. 缓存隔离检查
grep -rn "cache_full" scripts/eval.py scripts/prepare.py
# 必须返回空

# 4. 逐通道 Recall + 融合
python scripts/eval.py

# 5. 采样验证 MAP@12
python scripts/predict.py -n 5000 -r 5
```

---

## 10. 评估迭代协议 (Evaluation Protocol)

### 10.1 核心原则

```
单窗口提升 ≠ 多窗口泛化。必须在两级协议中验证：
  Tier 1 (快速迭代): 过滤无效改动，允许假阳性
  Tier 2 (可信验证): 确认真实提升，杜绝假阳性
```

**铁律**：Tier 1 ↑ 但 Tier 2 ↓ → **丢弃改动**，不计入 RESULTS.md。

### 10.2 Tier 1 — 快速迭代（每次改动后）

```bash
python scripts/train.py
python scripts/predict.py -n 5000 -r 5
```

- 用时：~20 min
- 输出：`MAP@12 = mean ± std`（5K 用户 × 5 轮）
- 判定：`delta > 1 × std` → 进入 Tier 2，否则丢弃
- 运行 `train.py` 前需确保 `output/cache/` 是最新的（通道缓存 + 融合 + Feature Store）

### 10.3 Tier 2 — 可信验证（声称提升前）

```bash
# 五折交叉验证
python scripts/train.py --cv
```

- 用时 ~2-4h，5 折时序 CV
- 判定：`delta > 0` 且 Tier 1 方向一致 → **确认提升，写入 RESULTS.md**

### 10.4 Baseline 建立（首次 / 重大变更后）

建立基线，写入 `docs/RESULTS.md`：

```bash
# L1: 单窗口基线 (最快，~20min)
python scripts/train.py
python scripts/predict.py -n 5000 -r 5

# L2: 交叉验证 (泛化能力，~2-4h)
python scripts/train.py --cv
```

记录格式：

```
Baseline vN | 日期: YYYY-MM-DD | 触发: 描述
  Tier1 single_window:  MAP@12 = 0.xxxx ± 0.000x
  Tier2 joint_6w:       MAP@12 = 0.xxxx
  通道: 8 个活跃 (rule/trending/price_range/profile/repurchase/cooccurrence/item2vec/complement)
  LGBM: nl=31, md=7, lr=0.03, ff=0.7035, bf=0.81732, l1=1.0, l2=20.0, es=15
  特征: 12 组全部启用, DROPPED_FEATURES={N} 项
  候选: 融合后 RECALL_CANDIDATE_LIMIT=500
```

### 10.5 迭代决策树

```
改动特征/通道/参数
    │
    ▼
Tier 1: predict.py -n 5000 -r 5
    │
    ├── MAP ↓ 或 Δ < 1σ  → 丢弃
    │
    └── MAP ↑ ≥ 1σ
            │
            ▼
        Tier 2: train.py --cv
            │
            ├── MAP ↓      → 过拟合，丢弃
            │
            └── MAP ↑      → 确认提升
                    │
                    ▼
              写入 docs/RESULTS.md
              记录 delta + 关键参数
```

### 10.6 实验留档规范

每次确认的提升写入 `docs/RESULTS.md`：

```markdown
## [YYYY-MM-DD] 实验名称

- **变更**: 描述做了什么
- **Tier 1**: MAP@12 = 0.xxxx → 0.yyyy (Δ = +0.00zz)
- **Tier 2**: joint_6w MAP@12 = 0.xxxx → 0.yyyy (Δ = +0.00zz)
- **备注**: 关键参数变更 / 发现
```

---

## 11. Baseline 定义 (v1)

以下为当前最新 baseline 的快照。每次 baseline 更新后，本节同步修改。

### 11.1 通道配置

**6 个活跃通道**（来源：`experiment.py:41-111`）：

| 通道 | budget | weight | 说明 |
|------|--------|--------|------|
| `trending` | 300 | 10 | 时间衰减流行度 + 品类过滤 |
| `cooccurrence` | 300 | 9 | 时间加权 Jaccard (λ=0.02) + 视觉边 |
| `rule` | 300 | 7 | 用户历史品类 → 热门商品 |
| `price_range` | 300 | 6 | 25 分位数桶，价格偏好匹配 |
| `repurchase` | 300 | 6 | 历史购买按频次×时间衰减排序 |
| `profile` | 300 | 4 | 年龄/会员/时尚度分组热门 |

**已移除**：`complement` (边际贡献 <1%), `item2vec` (边际贡献 ~0)
**禁用通道**：`global_hot`, `item_attribute`, `als`, `two_tower`, `content`, `geo`, `visual`

### 11.2 融合参数

| 参数 | 值 |
|------|-----|
| 策略 | Weighted RRF |
| K | 60 |
| 每通道候选 | 300 (RECALL_CACHE_K) |
| 融合后上限 | 500 (RECALL_CANDIDATE_LIMIT) |

### 11.3 LightGBM 超参

| 参数 | 值 | 参数 | 值 |
|------|-----|------|-----|
| `objective` | `lambdarank` | `boosting` | `goss` |
| `num_leaves` | 127 | `max_depth` | 9 |
| `learning_rate` | 0.03 | `feature_fraction` | 0.7035 |
| `top_rate` | 0.2 | `other_rate` | 0.1 |
| `min_data_in_leaf` | 200 | `lambda_l1` | 1.0 |
| `lambda_l2` | 20.0 | `min_sum_hessian_in_leaf` | 0.01 |
| `lambdarank_truncation_level` | 25 | `num_boost_round` | 1500 |
| `early_stopping` | 15 | `eval_at` | [12] |
| `random_state` | 610 | **Ensemble** | **5 models** |

### 11.4 特征配置

**12 个特征组全部启用**（来源：`experiment.py:287-349`）：

| 组名 | 内容 | 状态 |
|------|------|------|
| `recall_channel` | 召回通道来源 + rank_norm | 启用 |
| `item_stats` | 商品热度/排名/寿命 | 启用 |
| `user_stats` | 用户活跃/购买频次 | 启用 |
| `price` | 价格交叉特征 | 启用 |
| `user_profile` | 用户画像编码 | 启用 |
| `item_attrs` | 商品属性编码 | 启用 |
| `fav_matching` | 用户偏好-商品匹配 | 启用 |
| `cross_features` | 用户-商品交叉特征 | 启用 |
| `repurchase` | 复购标记特征 | 启用 |
| `seasonal` | 季节匹配特征 | 启用 |
| `user_cat` | 用户-品类交互 | 启用 |
| `temporal_decay` | 时序衰减特征 | 启用 |

**DROPPED_FEATURES**（`config.py:76-115`）：~60 项被排除，包含 SHAP 伪特征、死特征、被 share 覆盖的统计特征、时间敏感原始值、log/ratio/trend 类特征。

### 11.5 训练配置

| 参数 | 值 |
|------|-----|
| 训练集 | 验证周前 75% 天数 (约 5 天) 有购买的用户 |
| 验证集 | 验证周后 25% 天数 (约 2 天) 有购买的用户 |
| 负正比 | 30:1 (NEG_SAMPLING_RATIO=30) |
| 最少负样本 | 30 per user (NEG_MIN_PER_USER) |
| 分块大小 | 15,000 用户 (TRAIN_CHUNK_USERS) |
| 验证集切分 | 0.2 (VALID_SPLIT_RATIO) |

### 11.6 性能约束

| 约束 | 值 |
|------|-----|
| 峰值内存 | ≤12 GB |
| 全链路 dtype | Int32/Float32 |
| Parquet 排序 | 按 user_id (R115) |
| 融合范围过滤 | predicate pushdown (R116) |
| RRF group_by | 4 分区 (R117) |

### 11.7 评估指标

| Tier | 评估方式 | MAP@12 | 用户 | 说明 |
|------|---------|--------|------|------|
| **Tier 1** | 单窗口 (w0 train→eval) | **0.03211** ± 0.00059 | 5K×5 轮 | 快速迭代基线 |
| Tier 2 | 多窗口联合 (w42-7→w0) | 待测 | 全量 | 最强泛化 |

所有指标在**验证期买家**（~75K）上计算，非验证期买家无法评估 MAP。

---

## 12. 规范体系说明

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
├── cache/                              # eval 模式 (cutoff_days=0)
│   ├── features/                       # Feature Store
│   ├── recall/                         # 融合召回缓存 (recall_cands.parquet, recall_meta.parquet)
│   ├── recall_channels/                # 单通道候选 parquet
│   └── samples/                        # 训练样本临时 parquet
├── cache_cv/                           # CV 窗口缓存
│   └── cutoff_Nd/                      # cutoff_days=N 的缓存 (结构同 cache/)
├── cache_full/                         # submission 模式 (cutoff_days=None)
├── lgb_model.txt                       # 训练好的 LightGBM 模型
└── lgb_model_meta.json                 # 模型元数据

src/hm_recommender/
├── config.py                           # 全局配置
├── cache.py                            # CacheLayout 窗口化缓存
├── experiment.py                       # 通道定义权威来源
├── features.py                         # FeatureBuilder
├── data/                               # DataContext + 数据加载+清洗
├── recall/                             # 召回通道实现 + fusion.py
├── models/                             # TrainingSampleBuilder + LGBMRanker
├── evaluation/                         # 指标 (mapk, recall_at_k, ...)
└── pipeline.py                         # Pipeline 编排器 + _predict_loop

scripts/
├── prepare.py                          # P1: 一站式召回+融合+Feature Store
├── train.py                            # P2: 训练 (含 --cv 交叉验证)
├── predict.py                          # P3: 预测 (含 --eval / --submit)
├── eval.py                             # 评估 (含 --channels / --ablate / --cross-window)
├── tune.py                             # 调优 (含 --mode recall/channel-weights/lgb)
├── permutation_importance.py           # 特征重要性审计
└── sort_channels.py                    # Parquet 排序

docs/
├── SPECIFICATION.md                    # 本文档：完整骨架
├── architecture.md                     # Mermaid 架构图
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
| 2026-06-28 | 5.0 | 架构大改造: 新增 CacheLayout/DataContext/Pipeline 三大核心抽象；脚本精简 16→7 (prepare/eval/tune 统一入口)；删除 10 个旧脚本 (run_recall/fusion/prepare_features/validate/eval_channels/ablate_channels/cross_window_eval/cross_window_oldcfg/run_cv/tune_recall)；所有调优合并到 tune.py；subprocess 调用改为直接函数调用 | 架构重构 |
| 2026-06-25 | 4.0 | 参数调优: num_leaves 31→127, max_depth 7→9 (20K用户+深树验证, MAP@12 +4.5%)；eval_joint 共享数据优化 (消除 7 次冗余加载)；训练用户扩展 3000→20000/窗口 | 参数调优 + 性能优化 |
| 2026-06-24 | 3.7 | 脚本大扫除: 删除 18 个垃圾脚本 (4 弃用重排器 + 8 禁用通道 + 5 一次性实验 + 1 不完整半成品) + 8 个 `_reranked.parquet` 残留；建立 4 阶段核心流水线；SPEC 参数同步到 config.py 实际值 (nl=31, md=7, l1=1.0, l2=20.0)；Tier 2 协议简化为 `run_cv.py --joint` | 流程规范化 |
| 2026-06-24 | 3.6 | 参数统一强化正则化 (num_leaves 63→31, lambda_l2 1.0→20.0, 新增 max_depth=7)；移除已弃用 reranker 文档引用；抽取公共模块 (cv_utils.py)；SPEC 命令表/工作流/范围表去重排器引用 | 参数收敛+代码规范化 |
| 2026-06-21 | 3.5 | 新增 §10 评估迭代协议 (Tier1/Tier2) + §11 Baseline 定义 (通道/参数/特征/训练配置快照)；老 §10→§12 重编号 | 评估规范化 |
| 2026-06-20 | 3.4 | §3 重写为 7 场景工作流：首次运行/日常实验/通道变更/特征训练变更/多窗口联合/全量提交/快速门禁；命令速查表对齐实际脚本；新增 tune_lgb.py 文档 | 工作流规范化 |
| 2026-06-11 | 3.3 | Spec 审计：修复 CLAUDE.md MAP@12 0.225→0.0367、best_iteration 1000→706；§5.3 early_stopping 矛盾修正；CLAUDE.md 对齐 Mature 模板 | spec-harness-starter 审计 |
| 2026-06-10 | 3.2 | user_id 转换前置到数据加载层：build_user_id_mapping() + convert_customer_ids() 替代 convert_user_id.py，移除独立转换步骤 | 架构优化 |
| 2026-06-09 | 3.1 | user_id Utf8→Int32 全管线迁移 | 性能优化 |
| 2026-06-09 | 3.0 | 三层规范体系重构：规则抽取到 docs/rules/，CLAUDE.md 改为 Mature 摘要模式 | spec-harness-starter |
| 2026-06-07 | 2.1 | 共现时间加权 + 视觉增强体系 + 通道重排器 | 开发迭代 |
| 2026-06-06 | 2.0 | 确定性修复 + 双缓存隔离 + 指标定义 | 基线修复 |
