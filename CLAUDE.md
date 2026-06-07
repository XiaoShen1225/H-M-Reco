## 项目架构

权威规范文档：`docs/SPECIFICATION.md` — 所有概念、指标、脚本、通道、性能规则的唯一权威来源。以下是最关键的规则摘要，完整版见 spec。

## 核心概念速查

| 概念 | 数量/值 | 定义 |
|------|---------|------|
| 全部客户 | ~1,371,980 | customers 表所有用户 |
| 验证期买家 | ~75,481 | 数据最后 7 天有购买的用户 |
| 验证期 | 最后 7 天 | `t_dat >= max_date - 7 days` |
| GT | per-user set | 验证期内用户实际购买的商品集合 |
| MAP@12 基线 | ~0.0286 | 5 seed × 5000 验证期买家采样均值 |
| Recall@300 | ~28% | 8 通道融合在全体验证期买家上的召回 (cooccurrence 已提升至 12.25%) |
| best_iteration | 626 | lr=0.011252, 共识 rank, 15000 chunk |

**关键边界**：MAP@12 只在验证期买家上计算（有 GT）。非验证期买家**无法评估 MAP**，只能做冷启动填充。

详见 spec §1-2。

## 双缓存模式（最高优先级）

| 模式 | 目录 | 数据 | 用途 |
|------|------|------|------|
| eval | `output/cache/` | history=最后7天之前, valid=最后7天 | 评估、调参、实验 |
| production | `output/cache_full/` | 全量数据（无切分） | Kaggle 提交 |

### 硬性规则

1. **eval 脚本 MUST 只读 `cache/`，full 脚本 MUST 只读 `cache_full/`**。交叉→数据泄漏→全部指标无效。
2. `eval_channels.py`、`tune_recall.py`、`validate.py`、`ab_sample.py`、`feat_shap_audit.py` 禁止使用 `full=True`
3. `cache_full/` 仅用于：`predict.py --full`、`run_recall.py --full`、`train.py --full`
4. 修改通道代码后，必须先重建 eval 缓存再评估

详见 spec §3 了解每种泄漏机制。

## 通道管理

活跃通道（8 个）：rule, price_range, profile, repurchase, cooccurrence, item2vec, trending, complement

视觉基础设施：ViT-B/16 + FAISS 已部署为 VisualSimilarityService 共享单例，注入 cooccurrence (视觉边填补, +83% R@300) 和 FeatureBuilder (3 个视觉相似度排序特征)

已弃用（`enabled: False`）：ALS, Two-Tower, Content, Geo, SVD, item_attribute, global_hot

**`experiment.py` → `ChannelRegistry._CHANNEL_DEFS` 是通道启用/权重/budget 的唯一权威来源。**

`MultiRecallFusion.from_channel_caches()` 会加载目录下**所有** `.parquet` 文件。必须传入 `budgets`/`weights` 参数来过滤。

详见 spec §5。

## 指标定义速查

| 指标 | 在哪些用户上 | 分母 | 缺失处理 |
|------|-------------|------|---------|
| `mapk()` | actual 字典的**所有** key | `|actual_users|`，单人分母 `min(|GT|, 12)` | AP=0 拉低均值 |
| `recall_at_k()` | actual 字典的**所有** key | 单人 `|GT_u|` | 召回=0 拉低均值 |
| `eval_channels.py` R@300 | 全体验证期买家 (~75K) | 单人 `|GT_u|` | 无候选→0 |
| `validate.py` MAP@12 | 抽样验证期买家 | 单人 `min(|GT|, 12)` | 无预测→0 |

关键：MAP 和 Recall 的**分母是用户的全部真实购买**，不是候选池中的 GT 数。

详见 spec §2。

## 内存性能约束

系统总内存 16GB，峰值 MUST ≤ 12GB。`chunk_users=15000`（30000 OOM，5000 偏慢）。

禁止模式（详见 spec §7）：
1. 大列 (>100K) 全量 `to_list()`
2. Polars 对字符串列排序
3. 大表全量 join 后分批
4. Python dict 存 137万用户
5. list-of-tuples 构建 DataFrame
6. 累积 chunk 结果到 list
7. 字符串列 `to_list()` 后传给 Polars

## Polars 确定性约束

**`collect(streaming=True)` 哈希 join 非确定性** — 热路径上禁止 streaming。`features.py:1116` 已修复。缓存构建脚本中的 streaming 不受影响。

详见 spec §7.3。

## 特征工程规范

Feature Store 重建步骤：`prepare_features.py → output/cache/features/`

添加/删除特征时 MUST：
1. 修改 `_precompute()` 或 `build_pair_features()`
2. 同步更新 `_build_feature_names()` 中的特征名列表
3. 同步更新 `config.py` `DROPPED_FEATURES`（如需排除）
4. 重建 Feature Store
5. 重新训练模型

详见 spec §9。

## 共现通道

时间加权 Jaccard (`CooccurrenceRecall`, λ=0.02, 半衰期 ~35 天), numba 加速。
视觉相似度边仅填充 Jaccard 不足的槽位，权重 0.005（远低于 Jaccard 正常值）。

## 项目开发规则

- 不要创建 README/md 文档除非明确要求
- **发现新规则/约束/bug 后，MUST 同步更新 `docs/SPECIFICATION.md`（权威）和 `CLAUDE.md`（摘要）**，不得仅记录在 memory 中
- 所有指标/概念有疑问时，MUST 先查 `docs/SPECIFICATION.md`
