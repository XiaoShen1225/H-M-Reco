## 语言规范

所有沟通、文档、注释使用中文。代码标识符使用英文。

## 通用原则

- **规范自检**：完成工作后 MUST 先对照 `docs/SPECIFICATION.md` 和 `docs/rules/` 自检规复合规性，然后 `git commit` 提交
- **先检后交**：未通过规范检查的变更不得提交
- **不创建非必要文档**：不创建 README/md 文档除非用户明确要求

## 项目架构

权威规范文档：`docs/SPECIFICATION.md` — 所有概念、指标、脚本、通道、性能规则的唯一权威来源。

| 层 | 权威来源 | 说明 |
|----|---------|------|
| 核心概念/基线 | `docs/SPECIFICATION.md` | 术语、架构、管线、指标的完整定义 |
| 域规则 | `docs/rules/` | 按域组织的规则和模式（data-integrity / performance / code-patterns） |
| 本文件 | `CLAUDE.md` | 命令 + 摘要 + P0 规则 + 触发表 |

## 核心概念速查

| 概念 | 数量/值 | 定义 |
|------|---------|------|
| 全部客户 | ~1,371,980 | customers 表所有用户 |
| 验证期买家 | ~75,481 | 数据最后 7 天有购买的用户 |
| 验证期 | 最后 7 天 | `t_dat >= max_date - 7 days` |
| GT | per-user set | 验证期内用户实际购买的商品集合 |
| MAP@12 基线 | ~0.0286 | 5 seed × 5000 验证期买家采样均值（旧基线）|
| MAP@12 当前最佳 | ~0.0367 | v8 权重 + 共现时间加权 + 组内打乱修复, best_iteration=706 |
| Recall@300 | ~28% | 8 通道融合在全体验证期买家上的召回 (cooccurrence 已提升至 12.25%) |
| best_iteration | 706 | lr=0.011252, 共识 rank, 15000 chunk |

**关键边界**：MAP@12 只在验证期买家上计算（有 GT）。非验证期买家**无法评估 MAP**，只能做冷启动填充。

详见 `docs/SPECIFICATION.md` §1-2。

## 命令

| 命令 | 功能 |
|------|------|
| `python scripts/run_recall.py` | 运行所有通道召回脚本 (逐通道) |
| `python scripts/recall_channels/apply_reranker.py` | 通道内 LightGBM 重排 |
| `python scripts/fusion.py` | 融合召回缓存构建 (独立) |
| `python scripts/prepare_features.py` | 重建 Feature Store |
| `python scripts/train.py` | 训练 LightGBM 排序模型 |
| `python scripts/predict.py -n 5000` | 评估模式预测 |
| `python scripts/predict.py --full` | Kaggle Submission 生成 |
| `python scripts/eval_channels.py` | 逐通道 Recall@100/300 评估 |
| `python scripts/validate.py -n 5000 -r 10` | MAP@12 采样验证 |
| `python scripts/validate.py --full` | 全体验证期买家 MAP@12 |

## 域规范触发表

| 你在做什么 | MUST 先读 |
|-----------|----------|
| 修改数据/缓存/存储/评估脚本 | `docs/rules/data-integrity.md` |
| 修改热路径/数据处理循环/特征构建 | `docs/rules/performance.md` |
| 修改通道/特征/训练/融合/实验 | `docs/rules/code-patterns.md` |
| 概念/指标/基线有疑问 | `docs/SPECIFICATION.md` |
| 规范全貌 | `docs/rules/INDEX.md` |

## P0 规则（最高优先级 — 违反导致不可逆损害）

### 数据完整性

> **R001 — 双缓存隔离**：eval 脚本 MUST 只读 `output/cache/`，full 脚本 MUST 只读 `output/cache_full/`。两者永不可交叉。交叉 → 数据泄漏 → 全部指标无效。
> → 详见 `docs/rules/data-integrity.md`

> **R002-R004**：eval 脚本禁止 `full=True`、cache_full 仅白名单脚本可用（含 apply_reranker / prepare_features）、通道变更后 MUST 重建缓存。
> → 详见 `docs/rules/data-integrity.md`

### 性能

> **R101 — 峰值内存 ≤ 12GB**：系统 16GB，`chunk_users=15000`。30000 OOM，5000 偏慢。
> → 详见 `docs/rules/performance.md`

> **R102-R114 — 10 条禁止模式 + 3 条推荐模式**：大列 to_list()、int32 user_id 统一、memmap+argsort 大数组排序、全量 join 后分批、dict 存 137 万用户、list-of-tuples 构建 DF、累积 chunk 结果、字符串列 to_list() 传 Polars、Feature Store 文件名一致性、list 列 iter_rows 禁转 dict、list.eval 禁 cast。
> → 详见 `docs/rules/performance.md`

> **R109 — 全局禁止 streaming=True**：Polars 1.41.2 `collect(streaming=True)` 产生非确定性且可能错误的聚合结果（实测：customer_id 被重复 154,387 次，导致 4600 万行 join 爆炸 → segfault）。零例外，含 `_precompute()`。
> → 详见 `docs/rules/performance.md`

### 编码模式

> **R201 — 通道定义唯一来源**：`experiment.py` → `_CHANNEL_DEFS` 是通道启用/权重/budget 的**唯一权威来源**。
> → 详见 `docs/rules/code-patterns.md`

> **R205 — 实验结果 MUST 留档**：每次产出实验结果 MUST 追加到 `docs/RESULTS.md`，按时间倒序，含命令、指标、结论。不丢失任何实验记录。
> → 详见 `docs/rules/code-patterns.md`

## 验证门禁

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

# 4. 缓存隔离检查 (eval 脚本不得引用 cache_full; 白名单: predict/fusion/run_recall/train/prepare_features/apply_reranker)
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

详见 `docs/SPECIFICATION.md` §10。

## Agent 角色指南

| 角色 | 用途 | 触发 |
|------|------|------|
| Claude Code（默认） | 全权开发 | 直接指令 |
| `manager` | 方案/分析，不写代码 | 需求分析、技术决策 |
| `lead-dev` | 核心逻辑实现 | 复杂业务逻辑 |
| `Explore` | 代码库探索 | 跨文件搜索 |

## 自进化机制

**Spec 是活体文档。CLAUDE.md 是摘要，SPECIFICATION.md 是骨架权威，rules/ 是规范积累。**

Agent 遇到以下情况时，MUST 主动提出 spec 更新：

| 触发条件 | 目标文件 |
|---------|---------|
| 新约束/规则 | `docs/rules/<domain>.md` |
| 新概念/基线/指标 | `docs/SPECIFICATION.md` |
| P0 级别风险 | 以上两者 + 同步 `CLAUDE.md` 摘要 |

**提出格式**：
```
📋 Spec 更新建议
域：[data-integrity / performance / code-patterns]
发现：[具体发现]
建议写入：docs/rules/<domain>.md（或 docs/SPECIFICATION.md 如果是骨架层变更）
内容：[具体的修改文本]
原因：[为什么重要]
是否采纳？
```

**流程**：Agent 提出 → 用户确认 → Agent 写入对应文件 → 必要时同步 CLAUDE.md。
**原则**：不默默修改 spec；新增规则必须归属到域；用户拒绝则接受，不坚持。
