# H&M 推荐系统 — 行为规范文档 (Specification)

**Version**: 1.0 | **Last Updated**: 2026-06-05 | **Audience**: AI agent + 开发者

---

## 1. 术语定义 (Glossary)

| 术语 | 定义 |
|------|------|
| **eval 模式** | 时间切分：最后 7 天 = validation，之前 = history。评估/调参专用 |
| **full 模式** | 全量数据作为 history，无切分。仅用于 Kaggle 提交 |
| **通道 (Channel)** | 单个召回策略 (rule, trending, cooccurrence 等) |
| **融合 (Fusion)** | 多通道候选通过 RRF/weighted_rrf 合并为统一候选池 |
| **CachedChannel** | 从预建 parquet 读取候选的只读通道包装器，不执行召回逻辑 |
| **重排器 (Re-ranker)** | 通道内 LightGBM 二分类器，对 top-300 重新排序 |
| **Feature Store** | 预计算的 user/item/cross 特征缓存 (parquet) |
| **Recall Cache** | 融合后的候选池缓存 (recall_cands.parquet + recall_meta.parquet) |
| **State Cache** | 通道训练产物 (共现矩阵、Word2Vec 模型、重排器模型) |
| **GT** | Ground Truth — 验证周内用户实际购买的商品 |

---

## 2. 最高优先级规则：双缓存隔离

### 2.1 规则

> **eval 脚本 MUST 只读 `output/cache/`。full 脚本 MUST 只读 `output/cache_full/`。两者永远不可交叉。**

违反此规则导致全部评估指标无效（数据泄漏）。

### 2.2 脚本分类

| 脚本 | 模式 | 缓存目录 | 原因 |
|------|------|----------|------|
| `eval_channels.py` | **eval** | `cache/` | 逐通道评估 |
| `tune_recall.py` | **eval** | `cache/` | 调参必须隔离 |
| `rerank_eval.py` | **eval** | `cache/` | 重排器训练 |
| `evaluate.py` (非 --full) | **eval** | `cache/` | MAP@12 评估 |
| `predict.py -n N` | **eval** | `cache/` | 评估模式预测 |
| `predict.py --full` | **full** | `cache_full/` | Kaggle 提交 |
| `run_recall.py --full` | **full** | `cache_full/` | 全量召回缓存 |
| `train.py --full` | **full** | `cache_full/` | 全量模型训练 |

### 2.3 泄漏机制 (Why This Matters)

当 eval 评估误用 full 缓存时：
- **repurchase**: UserIndex 包含验证周商品 → GT 商品被当作"复购"返回 → Recall 虚高 ~99%
- **item2vec**: 验证周商品参与 embedding 平均 → 向量被污染
- **cooccurrence**: 验证周共现被标记为 seed 后排除 → 反向压低
- **rule/profile/price_range**: 用户偏好被验证周数据污染

### 2.4 安全校验

任何时候调用 `get_cache_dirs(full=...)` 时，参数 MUST 与调用场景匹配。不确定时，查 2.2 表格。

---

## 3. 脚本依赖链 (Execution Order)

### 3.1 eval 模式完整流程

```
Step 1: 构建通道 State Cache (首次或通道代码变更后)
  python scripts/recall_channels/recall_rule.py
  python scripts/recall_channels/recall_trending.py
  python scripts/recall_channels/recall_price_range.py
  python scripts/recall_channels/recall_repurchase.py
  python scripts/recall_channels/recall_cooccurrence.py
  python scripts/recall_channels/recall_item2vec.py
  python scripts/recall_channels/recall_complement.py
  → 输出: output/cache/recall_channels/{name}.parquet

Step 2: 训练通道内重排器
  python scripts/recall_channels/rerank_eval.py --channel rule
  python scripts/recall_channels/rerank_eval.py --channel trending
  ... (逐通道，profile 除外)
  → 输出: output/cache/channels/reranker/{name}_reranker_v2.pkl

Step 3: 应用重排器到通道 parquet
  python scripts/recall_channels/apply_reranker.py --all
  → 输出: 覆盖 output/cache/recall_channels/{name}.parquet
  → 备份: {name}_orig.parquet

Step 4: 评估各通道 Recall (可选，验证重排效果)
  python scripts/eval_channels.py
  → 输出: 终端打印 R@100 / R@300

Step 5: Optuna 调参
  python scripts/tune_recall.py
  → 输出: output/tune_recall_best.json

Step 6: 更新 experiment.py 中的 budget/weight
  → 编辑 src/hm_recommender/experiment.py 的 _CHANNEL_DEFS

Step 7: 构建 Feature Store
  python scripts/prepare_features.py
  → 输出: output/cache/features/

Step 8: 构建融合召回缓存
  python scripts/run_recall.py
  → 输出: output/cache/recall/

Step 9: 训练 LightGBM
  python scripts/train.py
  → 输出: output/lgb_model.txt

Step 10: 评估 MAP@12
  python scripts/predict.py -n 10000
  → 输出: MAP@12 指标
```

### 3.2 full 模式完整流程

```
Step 1: 构建全量通道 parquet
  python scripts/recall_channels/recall_rule.py --full
  ... (全部 8 个通道)

Step 2: 应用重排器
  python scripts/recall_channels/apply_reranker.py --all  [需适配 full 路径]

Step 3: 构建 Feature Store
  python scripts/prepare_features.py --full

Step 4: 构建融合召回缓存
  python scripts/run_recall.py --full

Step 5: 训练模型
  python scripts/train.py --full

Step 6: 生成提交
  python scripts/predict.py --full
  → 输出: output/Submission.csv
```

### 3.3 增量变更后的最小重跑

| 变更内容 | 需重跑的步骤 |
|----------|-------------|
| 修改某通道召回逻辑 | Step 1 (该通道) → Step 3 → Step 7 → Step 8 → Step 10 |
| 仅修改 experiment.py 权重 | Step 8 → Step 10 |
| 仅修改重排器 | Step 2 → Step 3 → Step 7 → Step 8 → Step 10 |
| 仅修改 LightGBM 特征 | Step 7 → Step 9 → Step 10 |

---

## 4. 脚本用途与约束

### 4.1 `eval_channels.py` — 逐通道 Recall 评估

- **用途**: 评估单个通道的 R@K 指标（不经过融合）
- **模式**: eval ONLY（禁止 --full）
- **构建方式**: 构建真实通道实例 + 调用 `recall_many()`
- **不可替代为**: 直接读 parquet（因为需要评估真实召回逻辑）
- **依赖**: Step 1（通道 State Cache）

### 4.2 `tune_recall.py` — Optuna 调参

- **用途**: 搜索最优 budget/weight 组合，最大化 R@300
- **模式**: eval ONLY
- **构建方式**: CachedChannel 读 parquet
- **修改后必须**: 手动更新 `experiment.py` 的 `_CHANNEL_DEFS`
- **依赖**: Step 3（重排后 parquet）

### 4.3 `rerank_eval.py` — 重排器训练

- **用途**: 训练单通道 LightGBM 二分类重排器
- **模式**: eval ONLY
- **依赖**: Step 1（通道 parquet）
- **副产物**: `channels/reranker/{name}_reranker_v2.pkl`

### 4.4 `apply_reranker.py` — 应用重排器

- **用途**: 加载已训练的 7 个重排器，对通道 parquet 重新排序
- **依赖**: Step 2（重排器模型）+ Step 1（通道 parquet）
- **备份策略**: 首次运行自动备份原文件为 `_orig.parquet`

### 4.5 `evaluate.py` — 端到端 MAP@12 评估

- **用途**: 从零构建通道 + 训练 LightGBM + 评估 MAP@12
- **WARNING**: 从零构建全部通道（含 Cooccurrence ~11min + Item2Vec ~22min），耗时 40+ 分钟
- **替代方案**: 使用 `predict.py -n 10000`（前提：Step 7-9 已完成）

### 4.6 `predict.py` — 预测/评估

- **用途**: 从缓存加载所有组件 + 推理
- **eval 模式** (`-n N`): 评估 N 个用户 MAP@12
- **full 模式** (`--full`): 全量 137 万用户 → Submission.csv
- **构建方式**: `MultiRecallFusion.from_channel_caches()` — 读 parquet
- **依赖**: Step 7 (Feature Store) + Step 8 (Recall Cache) + Step 9 (模型)

### 4.7 `train.py` — 模型训练

- **用途**: 训练 LightGBM LambdaRank 排序模型
- **依赖**: Step 7 (Feature Store) + Step 8 (Recall Cache)

---

## 5. 通道管理规范

### 5.1 活跃通道 (7 个，必须保持 enabled)

`experiment.py` → `ChannelRegistry._CHANNEL_DEFS`

| 通道 | R@300 | 重排器 | 说明 |
|------|-------|--------|------|
| trending | 19.81% | Y | 时间衰减流行度，最强单通道 |
| rule | 16.67% | Y | 用户历史品类 → 热门商品 |
| price_range | 14.33% | Y | 价格分桶匹配 |
| profile | 12.99% | **N** (退化 -9.1%) | 用户画像分组热门 |
| complement | 7.23% | Y | 同交易互补 (Lift) |
| cooccurrence | 6.69% | Y | Item-Jaccard 共现 |
| item2vec | 6.08% | Y | Word2Vec 序列嵌入 |

### 5.2 已弃用通道 (MUST 保持 `enabled: False`)

| 通道 | R@300 | 弃用原因 |
|------|-------|----------|
| ALS | 5.44% | 纯矩阵分解，无侧信息 |
| Two-Tower | 2.32% | 特征信号不足 |
| Content | 2.15% | detail_desc 区分度弱 |
| SVD | 2.04% | 太弱 |
| item_attribute | 1.63% | 几乎无效 |
| global_hot | 0.44% | 无个性化 |
| Geo | 0.34% | 区域差异极小 |

### 5.3 添加/移除通道流程

1. 修改 `experiment.py` `_CHANNEL_DEFS`（enabled, budget, weight）
2. 修改 `src/hm_recommender/recall/__init__.py`（import + `__all__`）
3. 修改 `experiment.py` 的 `_CLASS_MAP` 和 `build_all()` import
4. 创建 `scripts/recall_channels/recall_{name}.py`
5. 创建对应召回类 `src/hm_recommender/recall/{name}.py`
6. 运行完整 eval 流程 (3.1 Step 1→10)

---

## 6. 性能约束 (Memory Budget)

### 6.1 硬性限制

- 系统总内存：**16 GB**
- 峰值内存 MUST 控制在 **12 GB** 以内（留 4GB 给系统）
- 任何单次分配超过 **4 GB** 的操作 MUST 使用流式/分批处理

### 6.2 禁止模式 (详见 `.claude/skills/hm-performance-rules/`)

| # | 禁止模式 | 后果 | 正确做法 |
|---|---------|------|---------|
| 1 | 全量 `to_list()` 在大列 (>100K 行) | 20M 字符串 = 2.3GB | categorical + `to_physical()` |
| 2 | Polars 对字符串列排序 | 20M 行 = 峰值 ~6GB | numpy `lexsort` + int uid |
| 3 | 大表全量 join 后分批 | 20M×18 列 = 3-5GB | lazy scan + slice + batch collect |
| 4 | Python dict 存 137万用户 | ~10GB | Polars DF + join |
| 5 | list-of-tuples 构建 DataFrame | 15M tuples = 1.2GB | numpy columnar |
| 6 | 累积 chunk 结果到 list | 46 chunks = 80GB 峰值 | 写临时 parquet |
| 7 | 字符串列 `to_list()` 后传给 Polars | 再加 2-5GB | categorical encoding |

### 6.3 内存预算参考

| 数据 | 约大小 |
|------|--------|
| transactions DF (31.8M) | ~860 MB |
| Python list of 20M strings | ~2.3 GB |
| numpy int32[20M] | ~80 MB |
| Join result 20M×18 cols | ~3-5 GB |
| Polars LazyFrame (未 collect) | ~0 B |

### 6.4 Polars Streaming 非确定性 (CRITICAL)

> **Polars 1.41.2 的 `collect(engine="streaming")` 哈希 join 每次返回不同结果，即使在唯一 join key 上。**

这导致 `build_pair_features()` 每次调用返回不同特征值，训练时标签与特征错配，预测时分数不可复现。

**规则**：**热路径上禁止 `collect(streaming=True)` / `collect(engine="streaming")`**。改为 `collect()`（in-memory engine）。

**适用范围**：
- `features.py:1116` `build_pair_features()` — 已修复（唯一热路径）
- `_precompute()` 及缓存构建脚本中的 streaming — 不受影响（结果写入 parquet，单次执行）
- 若将来升级 Polars 版本，需重新验证 streaming join 确定性后再恢复

**验证方法**：对同一输入连续两次调用 `build_pair_features()`，numpy 比较输出。若 `max_diff > 0`，说明仍存在非确定性。

---

## 7. 融合机制 (Fusion)

### 7.1 策略

当前使用 `weighted_rrf` 策略：
```
共识排序：共识数 DESC → 权重和 DESC → 最优排名 ASC
```

### 7.2 配置

- `RECALL_CACHE_K = 300`：每通道返回 300 候选
- `RECALL_CANDIDATE_LIMIT = 100`：融合后候选池上限
- budget/weight 通过 Optuna 调参确定，存储在 `experiment.py`

---

## 8. 重排器规范 (Channel Re-ranker)

### 8.1 模型规格

- 类型: LightGBM LGBMClassifier (binary)
- 特征数: 19（rank_norm, rank_inv, log_global_pop, log_recent_pop, trend_ratio, item_age_days, item_recency_days, log_user_buy_count, log_user_unique_items, user_active_days, type_match, type_rank, type_affinity, idxgrp_match, colour_match, price_match, log_user_avg_price, item_type_rank_inv, trend_x_type_match）
- 训练参数: n_estimators=200, num_leaves=63, max_depth=8, early_stopping=50
- 负采样: 1:50 (pos:neg)
- 评估指标: MRR + R@{10,20,50,100,200,300} 用户级分布

### 8.2 应用约束

- Model path: `output/cache/channels/reranker/{channel}_reranker_v2.pkl`
- Profile 通道无重排器（R@50 退化 -9.1%）
- 应用时 MUST 遵循性能规范 #9/#10/#11

---

## 9. 关键配置常量 (`config.py`)

| 常量 | 值 | 说明 |
|------|-----|------|
| `TOP_K` | 12 | 最终推荐数量 |
| `VALID_DAYS` | 7 | 验证窗口天数 |
| `RECALL_CACHE_K` | 300 | 通道候选缓存数 |
| `RECALL_CANDIDATE_LIMIT` | 100 | 融合后候选池上限 |
| `RANDOM_SEED` | 610 | 全局种子 |
| `NEG_SAMPLING_RATIO` | 100 | 负正样本比 |
| `LGB_NUM_ROUNDS` | 1000 | LightGBM 最大迭代 |
| `LGB_EARLY_STOPPING` | 30 | 早停轮次 |

---

## 10. 验证检查清单

执行以下命令验证系统完整性：

```bash
# 1. 缓存完整性
ls output/cache/recall_channels/{rule,trending,price_range,repurchase,cooccurrence,item2vec,complement}.parquet
ls output/cache/channels/reranker/*_reranker_v2.pkl

# 2. 通道导入
python -c "from hm_recommender.recall import *"

# 3. 仅启用 8 个活跃通道
python -c "
from hm_recommender.experiment import ChannelRegistry
r = ChannelRegistry()
assert r.enabled_names() == ['rule','price_range','profile','repurchase','cooccurrence','item2vec','trending','complement']
print('OK')
"

# 4. 逐通道 Recall (快速验证)
python scripts/eval_channels.py

# 5. 调参
python scripts/tune_recall.py

# 6. 端到端评估
python scripts/predict.py -n 10000
```

---

## Appendix A: 目录结构速查

```
output/cache/                         # eval 模式
├── channels/                         # State Cache
│   └── reranker/                     # 重排器模型
│       └── {name}_reranker_v2.pkl
├── features/                         # Feature Store
├── recall/                           # 融合召回缓存
│   ├── recall_cands.parquet
│   └── recall_meta.parquet
└── recall_channels/                  # 单通道候选 parquet
    └── {name}.parquet

output/cache_full/                    # full 模式 (结构同 cache/)
```

## Appendix B: experiment.py 通道定义权威来源

`ChannelRegistry._CHANNEL_DEFS` 是通道启用/权重/budget 的**唯一权威来源**。修改这些参数时 MUST 只修改此处。调参完成后 MUST 将结果同步到此文件。
