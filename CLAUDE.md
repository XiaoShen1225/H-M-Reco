## 语言规范

所有沟通、文档、注释使用中文。代码标识符使用英文。

## 通用原则

- **规范自检**：完成工作后 MUST 先对照 `docs/SPECIFICATION.md` 和 `docs/rules/` 自检规复合规性，然后 `git commit` 提交
- **先检后交**：未通过规范检查的变更不得提交
- **不创建非必要文档**：不创建 README/md 文档除非用户明确要求

## 项目一句话

H&M 时尚推荐系统，Kaggle 竞赛级别，目标 MAP@12 > 0.03（当前最佳 ~0.0380）。

## 命令

### 核心流水线

| 命令 | 功能 |
|------|------|
| `python scripts/run_recall.py` | 运行所有通道召回 |
| `python scripts/fusion.py` | 融合召回缓存构建（8 通道 RRF） |
| `python scripts/fusion.py --full` | 生产全量融合（范围过滤 + 4 分区 group_by） |
| `python scripts/rerank_fuse.py` | 重排融合一体化（推荐，替代 apply_reranker + fusion） |
| `python scripts/prepare_features.py` | 重建 Feature Store |
| `python scripts/train.py` | 时序隔离训练（验证周前 5 天→训练，后 2 天→验证） |
| `python scripts/train.py --cv` | 五折时间交叉验证 |
| `python scripts/predict.py` | 全量 75K MAP@12 评估 |
| `python scripts/predict.py -n 5000 -r 5` | 5K×5 轮采样评估 |
| `python scripts/predict.py --full` | Kaggle Submission |

### CV 实验

| 命令 | 功能 |
|------|------|
| `python scripts/run_cv.py` | 完整 CV：召回+特征+训练+评估 (7 窗口) |
| `python scripts/run_cv.py -w 0 -n 5000` | 单窗口快速评估 |
| `python scripts/run_cv.py --joint -n 5000` | 6→1 多窗口联合训练 + 周级分组 |
| `python scripts/run_cv.py --joint --train-windows 14,7 --eval-windows 0 -n 5000` | 2 窗口联合训练 |
| `python scripts/run_cv.py --skip-build -w 0 -n 5000` | 仅训练+评估 (复用已有缓存) |
| `python scripts/run_cv.py --skip-build --joint -n 5000` | 联合训练+评估 (复用已有缓存) |
| `python scripts/prepare_cv_caches.py` | 预建 7 窗口 CV 缓存 |

### 评估与诊断

| 命令 | 功能 |
|------|------|
| `python scripts/eval_channels.py` | 逐通道 Recall@100/300 |
| `python scripts/eval_channels.py --fusion-only` | 仅融合 Recall@300 |
| `python scripts/validate.py -n 5000 -r 10` | 采样 MAP@12 (10 轮) |
| `python scripts/validate.py --full` | 全量 MAP@12 |
| `python scripts/permutation_importance.py -n 3000` | Permutation Importance 特征审计 |

### 通道与调优

| 命令 | 功能 |
|------|------|
| `python scripts/sort_channels.py --full` | 8 通道 parquet 按 user_id 排序 |
| `python scripts/sort_reranked.py` | _reranked.parquet 按 user_id 排序 |
| `python scripts/ablate_channels.py` | 通道消融实验 |
| `python scripts/tune_lgb.py -s 0.1 -t 50` | Optuna LightGBM 超参调优 |
| `python scripts/tune_recall.py` | 召回通道参数调优 |

## 规范路由（★）

Agent 不需要记住每条规则，必须知道何时去哪里查：

| 你在做什么 | MUST 先读 |
|-----------|----------|
| 修改数据/缓存/存储/评估脚本 | `docs/rules/data-integrity.md` |
| 修改热路径/数据处理循环/特征构建 | `docs/rules/performance.md` |
| 修改通道/特征/训练/融合/实验 | `docs/rules/code-patterns.md` |
| 评估迭代/对比实验 | `docs/SPECIFICATION.md` §10 |
| 概念/指标/基线有疑问 | `docs/SPECIFICATION.md` |
| 规范全貌 | `docs/rules/INDEX.md` |

三层加载：`CLAUDE.md`（L0 必读）→ `docs/rules/`（L1 按需）→ `docs/SPECIFICATION.md`（L2 权威）

## 核心概念速查

| 概念 | 数量/值 | 定义 |
|------|---------|------|
| 全部客户 | ~1,371,980 | customers 表所有用户 |
| 验证期买家 | ~75,481 | 数据最后 7 天有购买的用户 |
| GT | per-user set | 验证期内用户实际购买的商品集合 |
| MAP@12 当前最佳 | ~0.0380 | 旧参数 (nl=127, lr=0.05, 随机验证切分, 已过拟合) |
| Recall@300 | ~28% | 8 通道融合在全体验证期买家上的召回 |

**关键边界**：MAP@12 只在验证期买家上计算。非验证期买家**无法评估 MAP**。

## P0 规则摘要

- **R001-R005 (数据完整性)**：双缓存隔离，eval 禁 full=True，cache_full 白名单，通道变更后 MUST 重建缓存，recall_meta.parquet MUST 含真实通道来源 → `docs/rules/data-integrity.md`
- **R101-R117 (性能)**：峰值 ≤12GB, chunk_users=15000, 全链路 Int32, 禁止 streaming=True/大列 to_list/全量 join 后分批/dict 存 137 万用户/list-of-tuples 构建 DF/累积 chunk/iter_rows 转全量 dict/list.eval cast, Parquet MUST 按查询键排序 (R115), 融合范围过滤替代 is_in (R116), RRF 禁止单次 group_by 100M+ 行 (R117) → `docs/rules/performance.md`
- **R201, R205-R208 (编码模式)**：通道定义唯一来源 `experiment.py`, 实验结果 MUST 留档 `docs/RESULTS.md`, user_id 全管线 Int32, 训练验证 MUST 时序切分（禁止随机切分，验证周前 5 天→训练，后 2 天→验证）, predict/train MUST 偏移 GT 窗口兼容 CV 缓存 → `docs/rules/code-patterns.md`

## 验证门禁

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

# 逐通道 Recall → 采样 MAP@12 → 全量 MAP@12
python scripts/eval_channels.py
python scripts/validate.py -n 5000 -r 10
python scripts/validate.py --full
```

## 自进化机制

Agent 发现新约束/规则/bug 后 MUST 主动提出 spec 更新建议（格式见 `docs/rules/code-patterns.md` R204），经用户确认后写入对应域文件。P0 级别需同步本文件摘要。不默默修改 spec。
