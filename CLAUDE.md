## 项目架构

权威规范文档：`docs/SPECIFICATION.md` — 所有脚本、通道、性能规则的唯一权威来源。以下是最关键的规则摘要，完整版见 spec。

## 双缓存模式（最高优先级）

项目有 **两套完全隔离的缓存目录**，混淆会导致数据泄漏：

| 模式 | 目录 | 数据 | 用途 |
|------|------|------|------|
| eval | `output/cache/` | train/valid 时间切分（最后7天=验证） | 评估、调参、实验 |
| production | `output/cache_full/` | 全量数据（无切分） | Kaggle 提交 |

### 硬性规则

1. **eval 脚本 MUST 只读 `cache/`，full 脚本 MUST 只读 `cache_full/`**。两者永远不可交叉。违反此规则导致全部评估指标无效（数据泄漏）。
2. `eval_channels.py`、`tune_recall.py`、`evaluate.py` 禁止使用 `full=True`
3. `cache_full/` 仅用于最终提交：`predict.py --full`、`run_recall.py --full`
4. 修改通道代码后，必须先重建 eval 缓存再评估
5. 逐通道评估不能直接读 parquet — 应在 eval 模式下直接调用 `recall_many()`

详见 spec §2 了解每种泄漏机制。

## 通道管理

活跃通道（8 个）：rule, price_range, profile, repurchase, cooccurrence, item2vec, trending, complement

已弃用（`enabled: False`）：ALS, Two-Tower, Content, Geo, SVD, item_attribute, global_hot

**`experiment.py` → `ChannelRegistry._CHANNEL_DEFS` 是通道启用/权重/budget 的唯一权威来源。**

### `from_channel_caches` 加载规则

`MultiRecallFusion.from_channel_caches()` 会加载目录下**所有** `.parquet` 文件。必须传入 `budgets`/`weights` 参数来过滤，否则已弃用通道的旧 parquet 也会参与融合。

添加/移除通道流程见 spec §5.3。

## 内存性能约束

系统总内存 16GB，峰值 MUST ≤ 12GB。核心规则（详见 skill `hm-performance-rules`）：

| # | 禁止 | 正确 |
|---|------|------|
| 1 | 全量 `to_list()` 大列 (>100K) | categorical + `to_physical()` |
| 2 | Polars 对字符串列排序 | numpy `lexsort` + int uid |
| 3 | 大表全量 join 后分批 | lazy scan + slice + batch collect |
| 4 | Python dict 存 137万用户 | Polars DF + join |
| 5 | list-of-tuples 构建 DataFrame | numpy columnar |
| 6 | 累积 chunk 结果到 list | 写临时 parquet |
| 7 | 字符串列 `to_list()` 后传给 Polars | categorical encoding |

原因：Python int 28B vs numpy int32 4B（7x），Python str 50B vs categorical int 4B（12x）。

## Polars 确定性约束

**Polars 1.41.2 的 `collect(streaming=True)` 哈希 join 非确定性** — 每次返回不同行值。**热路径上禁止 streaming**。

唯一受影响的热路径 `features.py:1116` 已修复。缓存构建脚本中的 streaming 不受影响（单次执行写入 parquet）。

详见 spec §6.4。

## 项目开发规则

- 优先使用 WebSearch 获取最新技术/框架/API 信息
- 禁止不搜索就猜测答案
- 不要创建 README/md 文档除非明确要求
- **发现新规则/约束/bug 后，MUST 同步更新 `docs/SPECIFICATION.md`（权威）和 `CLAUDE.md`（摘要）**，不得仅记录在 memory 中
