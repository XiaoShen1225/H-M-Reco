# H&M 推荐系统 — 架构与基线规范

**Version**: 3.5 | **Last Updated**: 2026-06-21 | **Audience**: AI agent + 开发者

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

## 3. 工作流规范 (Workflows)

以下 7 个场景覆盖所有日常操作。每个场景列出**可复制的命令序列**和**依赖关系**。

### 3.0 命令速查

| 命令 | 功能 | 缓存模式 |
|------|------|----------|
| `run_recall.py` | 批量运行 8 个启用通道 → `recall_channels/*.parquet` + 融合 | eval |
| `run_recall.py --full` | 同上，全量用户 | full |
| `rerank_eval.py -c <ch>` | 训练单通道 LightGBM 重排器 | eval |
| `apply_reranker.py -c <ch>` | 应用单通道重排器 → `_reranked.parquet` | eval |
| `apply_reranker.py --all` | 应用全部 8 通道重排器 | eval |
| `rerank_fuse.py` | 重排+融合一体化 (Phase 1: 重排 8 通道, Phase 2: RRF 融合) | eval |
| `rerank_fuse.py --full` | 同上，全量用户 (范围过滤+4分区) | full |
| `fusion.py` | 独立 RRF 融合 (不重排，直接读已有 parquet) | eval |
| `fusion.py --full` | 同上，全量用户 | full |
| `prepare_features.py` | 重建 Feature Store → `features/` | eval/full |
| `prepare_features.py --full` | 同上，全量用户 | full |
| `train.py` | 时序隔离训练 LightGBM → `lgb_model.txt` | eval |
| `train.py --cv` | 五折时间交叉验证 | eval |
| `predict.py -n 5000 -r 5` | 采样评估 MAP@12 (5K×5 轮) | eval |
| `predict.py` | 全量 75K 评估 MAP@12 | eval |
| `predict.py --full` | Kaggle 提交 → `submission.csv` | full |
| `eval_channels.py` | 逐通道 Recall@100/300 | eval |
| `eval_channels.py --fusion-only` | 仅融合 Recall@300 | eval |
| `tune_recall.py` | Optuna 调 recall budget/weight | eval |
| `tune_lgb.py -s 0.1 -t 50` | Optuna 调 LightGBM 超参 | eval |
| `validate.py -n 5000 -r 10` | 快速采样验证 MAP@12 | eval |
| `validate.py --full` | 全量 75K 验证 MAP@12 | eval |
| `run_cv.py` | 单窗口完整 CV (recall→fusion→features→train→eval) | eval |
| `run_cv.py --joint` | 多窗口联合训练 (6 窗口训练 → 窗口 0 评估) | eval |
| `prepare_cv_caches.py` | 预建 CV 窗口 Feature Store (并行) | eval |
| `eval_cv.py -w 14 -n 5000` | CV 窗口评估 (GT 偏移) | eval |
| `eval_cross_window.py -m 7 -e 0 -n 5000` | 跨窗口泛化评估 | eval |
| `permutation_importance.py -n 3000` | Permutation Importance 特征审计 | eval |

### 3.1 场景一：首次运行 (First Run)

**前置条件**：`data/` 目录下有 `articles.csv`, `customers.csv`, `transactions_train.csv`。

```
Phase 1 — 构建召回缓存 (约 30-60 分钟)
─────────────────────────────────────────
python scripts/run_recall.py
  → output/cache/recall_channels/{8个通道}.parquet
  → output/cache/recall/recall_cands.parquet  (融合后候选)
  → output/cache/recall/recall_meta.parquet   (通道来源追踪)


Phase 2 — 训练通道内重排器 (约 20 分钟)
─────────────────────────────────────────
python scripts/recall_channels/rerank_eval.py -c rule
python scripts/recall_channels/rerank_eval.py -c trending
python scripts/recall_channels/rerank_eval.py -c price_range
python scripts/recall_channels/rerank_eval.py -c repurchase
python scripts/recall_channels/rerank_eval.py -c cooccurrence
python scripts/recall_channels/rerank_eval.py -c item2vec
python scripts/recall_channels/rerank_eval.py -c complement
# 注: profile 通道重排器退化，跳过
  → output/cache/channels/reranker/{ch}_reranker_v2.pkl × 7


Phase 3 — 应用重排器 + 重新融合 (推荐用一体化脚本)
─────────────────────────────────────────
python scripts/rerank_fuse.py
  → 重排 8 通道 → RRF 融合 → output/cache/recall/recall_cands.parquet


Phase 4 — 构建特征 + 训练 + 评估
─────────────────────────────────────────
python scripts/prepare_features.py         # → output/cache/features/
python scripts/train.py                    # → output/lgb_model.txt
python scripts/predict.py -n 5000 -r 5     # → 终端 MAP@12
```

**验证**：运行验证门禁 §9 确认一切就绪。

### 3.2 场景二：日常实验 (Daily Experiment)

**核心循环**：调参 → 重建融合 → 训练 → 评估。不重建通道缓存和重排器。

```
# 1. (可选) 调 recall 权重
python scripts/tune_recall.py
  → 更新 experiment.py _CHANNEL_DEFS 的 budget/weight

# 2. 重新融合 (新权重生效)
python scripts/rerank_fuse.py

# 3. 重新训练
python scripts/train.py

# 4. 评估
python scripts/predict.py -n 5000 -r 5

# 5. 留档
# 编辑 docs/RESULTS.md 记录实验参数和 MAP@12
```

**也可用 run_cv.py 一键完成**：
```
python scripts/run_cv.py -w 0 --skip-build
  → 跳过通道构建，仅 fusion → features → train → eval
```

### 3.3 场景三：通道变更 (Channel Change)

修改了某个通道的召回逻辑（如 `cooccurrence.py` 或 `recall_cooccurrence.py`）。

```
# 1. 重建该通道缓存
python scripts/recall_channels/recall_cooccurrence.py
  → output/cache/recall_channels/cooccurrence.parquet

# 2. 评估该通道 Recall (可选)
python scripts/eval_channels.py -c cooccurrence

# 3. 重训该通道重排器 + 应用重排 + 重新融合
python scripts/recall_channels/rerank_eval.py -c cooccurrence
python scripts/recall_channels/apply_reranker.py -c cooccurrence
python scripts/rerank_fuse.py

# 4. 重新训练 + 评估
python scripts/train.py
python scripts/predict.py -n 5000 -r 5
```

### 3.4 场景四：特征/训练变更 (Feature/Training Change)

修改了 `features.py`、`DROPPED_FEATURES`、或训练参数。

```
# 1. 重建 Feature Store (must --force 覆盖已有)
python scripts/prepare_features.py --force

# 2. 重新训练
python scripts/train.py

# 3. 评估
python scripts/predict.py -n 5000 -r 5
```

### 3.5 场景五：多窗口联合训练 (Multi-Window Joint Training)

训练集覆盖 6 个滑动窗口，测试模型在窗口 0 (当前 eval 周) 的泛化能力。
使用**周级查询分组** (`customer_id` + `_w{cutoff}`)，确保 LambdaRank 正确处理跨周数据。

```
# 1. 预建所有窗口的 Feature Store (可选并行)
python scripts/prepare_cv_caches.py
  → output/cache_cv/cutoff_{42,35,28,21,14,7,0}d/features/

# 2. 联合训练 (6 窗口训练 → 窗口 0 评估)
python scripts/run_cv.py --joint -n 5000
  → train_cutoffs = [42, 35, 28, 21, 14, 7]
  → eval_cutoffs  = [0]
  → 每个窗口独立构建 recall→fusion→features→samples
  → 合并前 customer_id 追加 _w{cutoff} 后缀
  → 单次 lgb.fit(group_col="customer_id") 训练
  → 窗口 0 评估 (separate eval on customer_id without suffix)

# 3. 自定义训练/评估窗口
python scripts/run_cv.py --joint --train-windows 35,28,21,14,7 --eval-windows 0,7 -n 3000

# 4. 消融：禁用周级分组 (回退旧行为对比)
python scripts/run_cv.py --joint --no-week-group -n 3000
```

**关键设计**：
- 训练窗口**不包含**窗口 0 (避免信息泄露，测试跨时间泛化)
- 周级分组确保同一用户在不同窗口进入不同 LambdaRank query group
- 评估时使用原始 `customer_id` (不加后缀)，GT 窗口自动偏移

### 3.6 场景六：全量提交 (Full Submission)

```
# 1. 构建全量通道缓存
python scripts/run_recall.py --full
python scripts/sort_channels.py --full       # 排序优化性能

# 2. 重排 + 融合一体化 (生产模式)
python scripts/rerank_fuse.py --full

# 3. 构建全量 Feature Store
python scripts/prepare_features.py --full

# 4. 时序隔离训练 (仅用 eval 缓存，禁止 full)
python scripts/train.py

# 5. 生成提交
python scripts/predict.py --full
  → output/submission.csv
```

**注意**：Step 4 训练 MUST 使用 eval 缓存 (`cache/`)，不得用 `cache_full/`。
提交预测量 1.37M 用户 × 12 = ~16.4M 商品。

### 3.7 场景七：快速验证门禁 (Quick Gate)

提交前或 CI 门禁用：

```bash
# 缓存完整性
ls output/cache/recall_channels/{rule,trending,price_range,profile,repurchase,cooccurrence,item2vec,complement}.parquet

# 通道导入 + 仅 8 个活跃通道
python -c "from hm_recommender.recall import *; from hm_recommender.experiment import ChannelRegistry; r = ChannelRegistry(); assert sorted(r.enabled_names()) == ['complement','cooccurrence','item2vec','price_range','profile','repurchase','rule','trending']; print('OK')"

# 缓存隔离 (eval 脚本不得引用 cache_full)
grep -rn "cache_full" scripts/eval_channels.py scripts/tune_recall.py scripts/validate.py scripts/ab_sample.py scripts/feat_shap_audit.py scripts/recall_channels/rerank_eval.py
# 必须返回空

# eval 脚本 full=True 检查
grep -rn "full=True\|full = True" scripts/eval_channels.py scripts/tune_recall.py scripts/validate.py scripts/ab_sample.py
# 必须返回空

# 采样评估 (快速)
python scripts/validate.py -n 5000 -r 10

# 全量评估 (慢, 约 40min)
python scripts/validate.py --full
```

### 3.8 脚本模式分类

| 脚本 | 模式 | 缓存目录 | 说明 |
|------|------|----------|------|
| `eval_channels.py` | eval | `cache/` | 逐通道/融合 Recall |
| `tune_recall.py` | eval | `cache/` | Optuna recall 调参 |
| `tune_lgb.py` | eval | `cache/` | Optuna LightGBM 调参 |
| `rerank_eval.py` | eval | `cache/` | 重排器训练 |
| `train.py` | eval | `cache/` | 时序隔离训练（仅 eval） |
| `validate.py` | eval | `cache/` | 采样/全量 MAP@12 |
| `ab_sample.py` | eval | `cache/` | A/B 快速对比 |
| `feat_shap_audit.py` | eval | `cache/` | SHAP 特征审计 |
| `run_cv.py` | eval | `cache_cv/` | CV 窗口隔离 |
| `eval_cv.py` | eval | `cache_cv/` | CV 窗口评估 |
| `eval_cross_window.py` | eval | `cache_cv/` | 跨窗口泛化 |
| `permutation_importance.py` | eval | `cache/` | 特征重要性审计 |
| `predict.py -n N` | eval | `cache/` | 采样评估预测 |
| `run_recall.py` | both | `cache/` 或 `cache_full/` | 通道召回 |
| `rerank_fuse.py` | both | `cache/` 或 `cache_full/` | 重排+融合一体化 |
| `fusion.py` | both | `cache/` 或 `cache_full/` | 独立融合 |
| `apply_reranker.py` | both | `cache/` 或 `cache_full/` | 通道内重排 |
| `prepare_features.py` | both | `cache/` 或 `cache_full/` | Feature Store |
| `predict.py --full` | full | `cache_full/` | Kaggle 提交 |

**完整数据完整性规则**：详见 `docs/rules/data-integrity.md`。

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
| `num_leaves` | 63 | 降低过拟合（原 127） |
| `learning_rate` | 0.03 | 降低学习率（原 0.05） |
| `min_data_in_leaf` | 200 | 增大最小叶子样本（原 100） |
| `lambda_l1` | 0.3 | 加强 L1 正则化（原 0.1） |
| `lambda_l2` | 1.0 | 加强 L2 正则化（原 0.5） |
| `lambdarank_truncation_level` | 25 | 截断级别 |
| `early_stopping` | 15 | 早停轮次（原 30, 时序验证下更保守） |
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
# 跨窗口泛化（推荐，较快）
python scripts/eval_cross_window.py -m 7 -e 0 -n 5000 -r 3

# 完整多窗口联合训练（最可信，较慢）
python scripts/run_cv.py --joint -n 5000
```

- eval_cross_window：用时 ~15 min，用窗口 7 模型评估窗口 0
- run_cv --joint：用时 ~2-4h，6 窗口训练 → 窗口 0 评估
- 判定：`delta > 0` 且 Tier 1 方向一致 → **确认提升，写入 RESULTS.md**

### 10.4 Baseline 建立（首次 / 重大变更后）

建立三层基线，写入 `docs/RESULTS.md`：

```bash
# L1: 单窗口基线 (最快，~20min)
python scripts/train.py
python scripts/predict.py -n 5000 -r 5

# L2: 跨窗口偏移 (诊断过拟合，~15min)
python scripts/eval_cross_window.py -m 7 -e 0 -n 5000 -r 3

# L3: 多窗口联合 (泛化能力，~2-4h，可选)
python scripts/prepare_cv_caches.py -w 42,35,28,21,14,7,0
python scripts/run_cv.py --joint -n 5000
```

记录格式：

```
Baseline vN | 日期: YYYY-MM-DD | 触发: 描述
  Tier1 single_window:  MAP@12 = 0.xxxx ± 0.000x
  Tier2 cross_window:   MAP@12 = 0.xxxx ± 0.000x  (train_w7 → eval_w0)
  Tier2 joint_6w:       MAP@12 = 0.xxxx  (可选)
  通道: 8 个活跃 (rule/trending/price_range/profile/repurchase/cooccurrence/item2vec/complement)
  LGBM: nl=63, lr=0.03, ff=0.7035, bf=0.81732, l1=0.3, l2=1.0, es=15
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
        Tier 2: eval_cross_window.py -m 7 -e 0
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
- **Tier 2**: cross_window MAP@12 = 0.xxxx → 0.yyyy (Δ = +0.00zz)
- **备注**: 关键参数变更 / 发现
```

---

## 11. Baseline 定义 (v1)

以下为当前最新 baseline 的快照。每次 baseline 更新后，本节同步修改。

### 11.1 通道配置

**8 个活跃通道**（来源：`experiment.py:41-111`）：

| 通道 | budget | weight | 说明 |
|------|--------|--------|------|
| `trending` | 300 | 10 | 时间衰减流行度 + 品类过滤 |
| `cooccurrence` | 300 | 9 | 时间加权 Jaccard (λ=0.02) + 视觉边 |
| `rule` | 300 | 7 | 用户历史品类 → 热门商品 |
| `price_range` | 300 | 6 | 25 分位数桶，价格偏好匹配 |
| `repurchase` | 300 | 6 | 历史购买按频次×时间衰减排序 |
| `profile` | 300 | 4 | 年龄/会员/时尚度分组热门 |
| `item2vec` | 300 | 4 | Word2Vec 序列嵌入 + 余弦相似 |
| `complement` | 300 | 4 | 同交易互补 (Lift) |

**6 个禁用通道**：`global_hot`, `item_attribute`, `als`, `two_tower`, `content`, `geo`, `visual`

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
| `objective` | `lambdarank` | `num_leaves` | 63 |
| `learning_rate` | 0.03 | `feature_fraction` | 0.7035 |
| `bagging_fraction` | 0.81732 | `bagging_freq` | 7 |
| `min_data_in_leaf` | 200 | `lambda_l1` | 0.3 |
| `lambda_l2` | 1.0 | `lambdarank_truncation_level` | 25 |
| `num_boost_round` | 1500 | `early_stopping` | 15 |
| `eval_at` | [12] | `random_state` | 610 |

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
| **Tier 1** | 单窗口 (w0 train→eval) | **0.03103** ± 0.00048 | 5K×5 轮 | 快速迭代基线 |
| Tier 2 | 跨窗口 (w7 train→w0 eval) | 待测 | 5K×3 轮 | 泛化验证 |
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
| 2026-06-21 | 3.5 | 新增 §10 评估迭代协议 (Tier1/Tier2) + §11 Baseline 定义 (通道/参数/特征/训练配置快照)；老 §10→§12 重编号 | 评估规范化 |
| 2026-06-20 | 3.4 | §3 重写为 7 场景工作流：首次运行/日常实验/通道变更/特征训练变更/多窗口联合/全量提交/快速门禁；命令速查表对齐实际脚本；新增 tune_lgb.py 文档 | 工作流规范化 |
| 2026-06-11 | 3.3 | Spec 审计：修复 CLAUDE.md MAP@12 0.225→0.0367、best_iteration 1000→706；§5.3 early_stopping 矛盾修正；CLAUDE.md 对齐 Mature 模板 | spec-harness-starter 审计 |
| 2026-06-09 | 3.1 | user_id Utf8→Int32 全管线迁移：apply_reranker.py memmap 重排 + 下游 int32 适配 | 性能优化 |
| 2026-06-10 | 3.2 | user_id 转换前置到数据加载层：build_user_id_mapping() + convert_customer_ids() 替代 convert_user_id.py，移除独立转换步骤 | 架构优化 |
| 2026-06-09 | 3.0 | 三层规范体系重构：规则抽取到 docs/rules/，CLAUDE.md 改为 Mature 摘要模式 | spec-harness-starter |
| 2026-06-07 | 2.1 | 共现时间加权 + 视觉增强体系 + 通道重排器 | 开发迭代 |
| 2026-06-06 | 2.0 | 确定性修复 + 双缓存隔离 + 指标定义 | 基线修复 |
