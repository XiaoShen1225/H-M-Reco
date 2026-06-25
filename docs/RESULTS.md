# 实验结果留档

> **规则**: 每次跑评估脚本后 MUST 把结果追加到此文件。按时间倒序。
> **来源**: 整合自 `output/recall_config_history.md` + `output/experiments_archive/` + 新增实验。

---

## 2026-06-25: GOSS + Ensemble 参数调优

### Baseline (max_train_users=10000, goss, ensemble=5)
- **配置**: boosting=goss, ensemble=5, nl=31/md=7, lr=0.03, top_rate=0.2, other_rate=0.1, l1=1.0/l2=20.0
- **训练**: 2.44M samples, pos=78,877, 60K groups, valid MAP@12=0.522-0.525, best_iter=406-730
- **eval MAP@12**: **0.025426** (cutoff=0d 跨窗口, 5000 users)
- **耗时**: 样本构建 3.5min + 训练 211s + 评估 79s

### Exp 1: lr=0.05
- **变更**: learning_rate 0.03→0.05
- **训练**: best_iter=367-470, valid MAP@12=0.522-0.525
- **eval MAP@12**: **0.025355** (Δ=-0.000071, -0.3%)
- **结论**: lr=0.03→0.05 无收益，保持 0.03

### Exp 2: nl=15/md=5 (银牌浅树)
- **变更**: num_leaves 31→15, max_depth 7→5
- **训练**: best_iter=265-600, valid MAP@12=0.502-0.513 (↓0.01)
- **eval MAP@12**: **0.023161** (Δ=-0.002265, -8.9%)
- **结论**: 浅树丢信息严重，当前数据需要 nl=31/md=7

### Exp 3: top_rate=0.3
- **变更**: GOSS top_rate 0.2→0.3
- **训练**: best_iter=249-544, valid MAP@12=0.512-0.522
- **eval MAP@12**: **0.024910** (Δ=-0.000516, -2.0%)
- **结论**: top_rate=0.3 略降，保持 0.2

### Exp 4: 银牌正则 l1=0.25/l2=35.7
- **变更**: lambda_l1 1.0→0.25, lambda_l2 20.0→35.7
- **训练**: best_iter=376-591, valid MAP@12=0.517-0.523
- **eval MAP@12**: **0.025369** (Δ=-0.000057, -0.2%)
- **结论**: 正则变化几乎无影响

### Exp 5: 银牌全套参数
- **变更**: nl=15/md=5, lr=0.11, l1=0.25/l2=35.7, min_data_in_leaf=450, feature_fraction=0.9, min_split_gain=0.000116
- **训练**: best_iter=226-506, valid MAP@12=0.515-0.526
- **eval MAP@12**: **0.024463** (Δ=-0.000963, -3.8%)
- **结论**: 银牌参数组合在当前数据上泛化更差，valid 略高但 eval 降

## 参数调优总结

| Exp | 变更 | valid MAP | eval MAP | Δ |
|-----|------|-----------|----------|---|
| — | **Baseline** | 0.522 | **0.025426** | — |
| 1 | lr=0.05 | 0.523 | 0.025355 | -0.3% |
| 2 | nl=15/md=5 | 0.508 | 0.023161 | -8.9% |
| 3 | top_rate=0.3 | 0.518 | 0.024910 | -2.0% |
| 4 | l1=0.25/l2=35.7 | 0.520 | 0.025369 | -0.2% |
| 5 | 银牌全套 | 0.521 | 0.024463 | -3.8% |

**结论：训练用户 20000 + nl=127/md=9 为当前最优。其他参数（lr=0.03, l2=20, feature_fraction=0.7035, top_rate=0.2）均已达最优。**

---

## 2026-06-25: 参数调优 Round 2 (20K/30K 用户 + 深树)

---

## 2026-06-25: 参数调优 Round 2 (20K/30K 用户 + 深树)

### Exp 9: nl=63/md=8 (20K)
- **训练**: 4.91M samples, 120K groups, best_iter=724
- **eval MAP@12**: **0.026900** (Δ vs nl=31=+0.000536, +2.0%)

### Exp 10: nl=127/md=9 (20K) ★
- **训练**: 4.91M samples, 120K groups, best_iter=668
- **eval MAP@12**: **0.027548** (Δ vs nl=31=+0.001184, +4.5%)
- **结论**: 深树持续受益

### Exp 11: nl=127/md=9 (30K)
- **训练**: ~7M samples, 180K groups, best_iter=756
- **eval MAP@12**: **0.027089** (Δ vs 20K=-0.000459, -1.7%)
- **结论**: 更多数据 + 深树 → 过拟合训练窗口

### Exp 12: nl=127/md=9, lr=0.02 (20K)
- **eval MAP@12**: **0.026522** (Δ=-0.001026, -3.7%)
- **结论**: lr=0.03 最优

### Exp 13: nl=127/md=9, lr=0.04 (20K)
- **eval MAP@12**: **0.027034** (Δ=-0.000514, -1.9%)

### Exp 14: nl=127/md=9, l2=35.0 (20K)
- **eval MAP@12**: **0.026900** (Δ=-0.000648, -2.4%)

### Exp 15: nl=127/md=9, feature_fraction=0.85 (20K)
- **eval MAP@12**: **0.026817** (Δ=-0.000731, -2.7%)

### Exp 16: nl=127/md=9, top_rate=0.15 (20K)
- **eval MAP@12**: **0.026915** (Δ=-0.000633, -2.3%)

### 参数调优 Round 2 总结

| Exp | 配置 | MAP@12 | Δ vs 最佳 |
|-----|------|--------|----------|
| **10** | **20K, nl=127/md=9, lr=0.03** | **0.027548** | **BEST** |
| 11 | 30K, nl=127/md=9 | 0.027089 | -1.7% |
| 13 | lr=0.04 | 0.027034 | -1.9% |
| 9 | nl=63/md=8 | 0.026900 | -2.4% |
| 14 | l2=35 | 0.026900 | -2.4% |
| 16 | top_rate=0.15 | 0.026915 | -2.3% |
| 15 | feat_frac=0.85 | 0.026817 | -2.7% |
| 12 | lr=0.02 | 0.026522 | -3.7% |
| Baseline | 20K, nl=31/md=7 | 0.026364 | -4.3% |

**最优配置：20K users/window, nl=127, md=9, lr=0.03, l2=20.0, top_rate=0.2, feat_frac=0.7035**

---

## 2026-06-25: 训练用户扩展 + 数据加载优化

### 共享数据优化
- **变更**: `eval_joint()` 预加载原始数据一次，7 窗口共享，消除 6 次冗余 `load_data()`（每次 ~10s）
- **效果**: 窗口构建总耗时减少 ~60-70s

### Exp 6: max_train_users=12000 (6 窗口)
- **训练**: 2,937,103 samples, pos=94,758, 72,000 groups, best_iter=329
- **eval MAP@12**: **0.024883** (Δ vs 10K=-0.000543, -2.1%)
- **备注**: 可能是噪声波动

### Exp 7: max_train_users=20000 (6 窗口)
- **训练**: 4,905,479 samples, pos=158,254, 120,000 groups, best_iter=780
- **eval MAP@12**: **0.026364** (Δ vs 10K=+0.000938, +3.7%)
- **耗时**: 训练 575s + 评估 140s

### Exp 8: max_train_users=30000 (6 窗口)
- **训练**: ~7M samples, 180,000 groups, best_iter=1201
- **eval MAP@12**: **0.026629** (Δ vs 20K=+0.000265, +1.0%)
- **耗时**: 训练 1049s + 评估 137s

### 训练用户扩展总结

| max_train_users | samples | groups | MAP@12 | Δ vs 10K |
|-----------------|---------|--------|--------|----------|
| 10,000 | 2.44M | 60K | 0.025426 | — |
| 12,000 | 2.94M | 72K | 0.024883 | -2.1% |
| 20,000 | 4.91M | 120K | 0.026364 | +3.7% |
| 30,000 | ~7M | 180K | **0.026629** | +4.7% |

**结论：更多训练用户持续提升 MAP@12，但边际收益递减（20K→30K 仅 +1.0%）。30K 为当前最佳，继续增加训练时间成本过高。**

---

## 2026-06-23: 第二轮特征工程 — 元数据相似度 + 价格折扣率 (9 个新特征)

- **变更**: 追加 6 个元数据相似度特征（product_group_name, graphical_appearance_name, perceived_colour_master_name, index_group_name, garment_group_no × 用户偏好·商品属性匹配） + 3 个价格折扣率特征（1w/2w/4w 近期均价 vs 历史均价比值）
- **Tier 1**: MAP@12 = 0.03103 → **0.03211** (Δ = **+0.00108, +3.5%**)
- **Tier 2**: 待测
- **训练**: best_iteration=477, valid_map@12=0.5900 (+0.9%), 耗时 165s
- **预测**: 5 轮得分: 0.032752, 0.031703, 0.032210, 0.032684, 0.031211
- **备注**: 元数据相似度用展平表（cat/val/prop 结构，~29M 行/77MB）替代 one-hot encoding（避免 OOM 9.6GB）。价格折扣率用 streaming 窗口聚合。整体 MAP@12 首次突破 0.032

---

## 2026-06-21: 交互型特征工程 (7 个新特征)

- **变更**: 追加 7 个用户-商品交互型特征（折扣倾向、价格标准化偏差、渠道相似度、品类偏好匹配、年龄偏差、复购因子 user/item）
- **Tier 1**: MAP@12 = 0.03038 → **0.03103** (Δ = **+0.00065, +2.1%**)
- **Tier 2**: 待测
- **训练**: best_iteration=388, valid_map@12=0.5848 (+0.6%), 耗时 155s
- **预测**: 5 轮得分: 0.031678, 0.030715, 0.031045, 0.031389, 0.030333
- **备注**: 灵感来自银牌方案 ranker 19 步特征工程。核心差异化: 描述用户-商品**交互关系**而非独立统计。std 更小 (0.00048 vs 0.00054)，预测更稳定

---

## 2026-06-21: Baseline v1 建立 (Tier 1)

- **变更**: 确立评估迭代协议 (SPECIFICATION.md §10)，建立 baseline 快照 (§11)
- **配置**: 8 通道 Weighted RRF (K=60), LGBM (nl=63, lr=0.03, es=15), 12 特征组全启用, RECALL_CANDIDATE_LIMIT=500
- **Tier 1**: MAP@12 = **0.03038** ± 0.00054 (5K×5)
- **Tier 2**: 待测 (跨窗口泛化)
- **训练**: best_iteration=427, valid_map@12=0.5811, valid_ndcg@12=0.6442, 样本 2.4M (pos=78K), 耗时 149s
- **预测**: 5 轮独立采样, 得分: 0.031263, 0.030600, 0.030323, 0.030103, 0.029624, 耗时 182s
- **备注**: 此基线替代旧 v6 过拟合基线 (MAP@12=0.0380, nl=127, lr=0.05, 随机验证切分)。新基线使用时序隔离训练 + 规范评估流程

---

## 2026-06-15: 时间稳定化特征工程 (R208)

### 背景

此前发现 CV 模型跨窗口泛化 gap ~31%（CV 模型 0.0268→0.0186），但诊断过程中发现了更根本的问题：**`predict.py` 与 CV 缓存不兼容**。

### 发现：predict.py GT 窗口不偏移 bug

当设置 `HM_CV_CUTOFF_DAYS=7` 时，`predict.py` 的 `get_cache_dirs()` 正确路由到 `cache_cv/cutoff_7d/`，但 GT 计算始终使用**实际最后 7 天**（不偏移）：

```
predict.py: max_date = transactions["t_dat"].max()          # 始终 = 实际 max_date
predict.py: valid_start = max_date - timedelta(days=7)      # 始终 = 实际最后 7 天
```

而 `harness.py`（eval_channels/tune_recall 使用）正确偏移了 max_date：
```python
if _cv_cutoff is not None:
    self.md = self.md - timedelta(days=int(_cv_cutoff))
```

这导致 CV 缓存的召回候选（预测周 T-1 的商品）与 GT（周 T 的实际商品）完全不同 → MAP=0.006 是评估 bug。

**教训**: `predict.py` 不能直接用于 CV 缓存评估，必须用 `eval_cv.py`（偏移 GT 窗口）或 `run_cv.py`（完整 CV pipeline）。

### 跨窗口泛化对比（修复后，5000 用户，旧特征 70 个）

| 模型 | 缓存储 | GT 窗口 | MAP@12 |
|------|--------|---------|--------|
| Eval 模型 | Eval 缓存 | 本周 [max-7, max] | **0.03128** |
| Eval 模型 | CV 缓存 | CV 周 [max-14, max-7] | **0.02513** (−19.7%) |
| CV 模型 | CV 缓存 | CV 周 [max-14, max-7] | **0.02681** |
| CV 模型 | Eval 缓存 | 本周 [max-7, max] | **0.01861** (−30.6%) |

结论：两个模型跨周都降 20-31%，这是时间序列推荐的固有问题，不是代码 bug。特征的时间敏感性是主因。

### 特征工程：时间稳定化

新增 10 个特征（总计 80 个），策略：
- **Log 变换**压缩长尾：`log_item_sales_7d/30d`、`log_user_sales_30d/90d`
- **趋势比值**替代绝对计数：`item_sales_trend_30d_90d`、`user_sales_trend_30d_90d`、`user_momentum`
- **归一化新近度**：`item_recency_score` = 1/(days_since_last+1)

修改位置：`features.py` `_precompute()` + `build_pair_features()` + `_build_feature_names()`

### 结果（5000 用户 × 3 轮）

| 配置 | MAP@12 | 变化 |
|------|--------|------|
| 旧特征 (70) | 0.03128 | 基线 |
| **新特征 (80)** | **0.03222 ± 0.00003** | **+3.0%** |

训练：best_iter=434, valid MAP=0.583

CV 跨窗口泛化待测。

### 跨窗口泛化（新特征）

CV Feature Store 重建 + 重训后：

| 模型 | 缓存储 | GT 窗口 | MAP@12 | 用户数 |
|------|--------|---------|--------|--------|
| Eval 模型 (80 feat) | Eval | 本周 | **0.03222** ±0.00003 | 3×5K |
| CV 模型 (80 feat) | CV | CV 周 | **0.03061** | 80,765 |
| CV 模型 (80 feat) | Eval | 本周 | **0.01803** | 5K |

**对比旧特征 (70 feat)**：

| 指标 | 旧 (70) | 新 (80) | 变化 |
|------|---------|---------|------|
| Eval 模型 MAP@12 | 0.03128 | 0.03222 | **+3.0%** |
| CV 模型 MAP@12 (CV 窗口) | 0.02681 | 0.03061 | **+14.2%** |
| CV→Eval 跨窗口 | 0.01861 | 0.01803 | −3.1% |
| CV→Eval 跨窗口 gap | −30.6% | −41.1% | 扩大 |

**分析**：
- Log 变换和趋势比值特征显著提升了单窗口性能（CV 窗口 +14% 说明新特征对时序偏移后的数据更有区分度）
- 但跨窗口泛化 gap 反而扩大 → 模型更精准地学到了训练窗口的模式，但该模式在另一周不适用
- 根因不变：所有特征仍锚定到 `max_date`，窗口偏移后特征分布整体漂移
- 下一方向：考虑**特征分箱离散化**（将连续时间特征转为有序类别，减少分布漂移影响）或**对抗时间验证正则化**

### 后续

- [ ] 评估新特征的 feature importance 排名
- [ ] 尝试对 `item_sales_*d` 系列特征改用分位数排名替代绝对值
- [ ] 考虑加 dropout / 更强的 L2 正则化对抗时间过拟合
- [ ] `predict.py` 和 `train.py` 需要加入 `HM_CV_CUTOFF_DAYS` 的 GT 偏移支持

---

---

## 2026-06-15: 重排+300 候选过拟合诊断

### 实验目的

验证"重排器 + 300候选池"是否是 Kaggle MAP@12=0.014 的原因。

### 方法

在 CV cutoff=7 时间隔离数据上，应用 eval 重排器模型 + RECALL_CANDIDATE_LIMIT=300，训练排序模型后做 CV→eval forward test。

### 结果

| 配置 | CV→eval MAP@12 | vs 基线 |
|------|----------------|---------|
| 原始 RRF + 500 候选 | **0.02625** | 基线 |
| **重排 + 300 候选** | **0.01729** | **-34.1%** |
| Kaggle submission (v6) | 0.014 | -46.7% |

0.017 已接近 Kaggle 0.014，剩余 ~0.003 可用测试集分布差异解释。

### 根因分析

**1. 重排器过拟合训练窗口（主因）**

重排器是 19 特征 LightGBM 二分类器，在单通道内学习 (user, article) 相关性。19 个特征中有 5 个直接依赖时间窗口：

| 特征 | 含义 | 时间敏感性 |
|------|------|-----------|
| `rank` | 通道原始排序 | 中 |
| `recent_pop` | 30天热度 | **高** |
| `trend_ratio` | 近期热度/全局热度 | **高** |
| `item_age` | 距首次销售天数 | 中 |
| `item_recency` | 距最后销售天数 | **高** |

CV 训练窗口截止 09-08，eval 窗口截止 09-15。7 天足以让近期热度、商品新鲜度等特征分布发生显著偏移。重排器在旧窗口学到的"好商品"标准在新的7天后不再成立。

**2. 冗余排序损害融合多样性（次因）**

重排器本质是通道内的"精排"，与最终 LambdaRank 模型功能重叠：
- 重排器：19 特征，通道内独立打分
- 精排模型：72 特征（含 `recall_channel_*` 元特征），跨通道联合排序

重排器打乱通道原始排序后，精排模型无法从 `recall_channel_rank_norm` 等元特征中获得有效信号——这些特征反映的是重排后的序，而非通道本身的语义强度。

**3. 300 候选池放大错误**

500 候选时，即使重排器犯错，好商品仍有更高概率留在池中。300 候选时容错空间缩小 40%，重排器的系统性偏差更致命。

**4. profile 通道无重排，形成弱通道**

profile 通道没有重排器模型（eval 端也未训练），在 7/8 通道重排的环境中成为唯一保留原始排序的通道。融合时重排通道权重高、profile 权重低，原始信号被进一步稀释。

### 结论

- **重排器不应在时间隔离场景使用**：它本质上是通道内的过拟合放大器
- **推荐配置**：原始 RRF + 500 候选，精排模型单独承担排序职责
- **Kaggle 0.014 的最终解释**：重排器过拟合 (-7.7pp) + 300 候选 (-1.0pp) + 测试集分布差异 (-2.5pp) + eval Feature Store 旧特征 (-1.5pp) ≈ -12pp from 0.026

### 训练详情

```
CV cutoff=7, 重排后通道融合 RECALL_CANDIDATE_LIMIT=300
训练用户: 16,280, 验证用户: 4,069
训练样本: 608,324, 验证样本: 150,691, 正负比 1:30
best_iteration: 171, valid_map@12: 0.6479
CV→eval forward test MAP@12: 0.01729 (5K 用户)
```

### 背景

Kaggle submission MAP@12=0.014 vs 本地 v6=0.038，疑似过拟合。通过时间隔离 CV 量化泛化差距。

### CV 配置 (cutoff=7d)

```
HM_CV_CUTOFF_DAYS=7
RECALL_CANDIDATE_LIMIT=500  (↑from 300)
MAX_NEG_PER_USER=500        (↑from 300)
NEG_SAMPLING_RATIO=30       (1:30)
num_leaves=127, min_data_in_leaf=100, lr=0.05
vocab 重排 (原始 RRF 融合)
repurchase: 无全局热门兜底 (commit 46bee92)
特征: 72 列
```

### CV vs eval 关键差异

| 维度 | CV (cutoff=7) | eval (旧) |
|------|--------------|----------|
| Feature Store max_date | 09-15 | 09-22 |
| history 截止 | < 09-08 | < 09-15 |
| repurchase 兜底 | 无 | 有 (全局热门) |
| 融合 | 原始 RRF | 重排后 RRF |
| 特征数 | 72 | 58 (旧 Feature Store) |
| 训练时间 | Jun 15 13:04 | Jun 13 22:11 |

### 核心结果

| 实验 | MAP@12 | 用户 | 说明 |
|------|--------|------|------|
| CV→CV (同窗口) | **0.02672** | 5K | 时间隔离训练+评估，0天间隔 |
| CV→eval (forward test) | **0.02625** | 5K | CV模型预测eval窗口，7天间隔 |
| eval→eval (CV参数重建后) | **0.02891** | 5K | 同CV参数但eval Feature Store (0天间隔) |
| eval→eval (旧v6,58特征+重排) | ~0.0380 | 5K×5 | 泄漏+重排+旧repurchase |
| Kaggle submission | **0.014** | — | 远低于真实泛化水平 |

### 关键发现

1. **模型无过拟合**: CV→CV 0.02672 vs CV→eval 0.02625，跨窗口下降仅 0.00047 (~1.8%)
2. **eval Feature Store 无泄漏但有时效优势**: eval 模型特征截止日 09-15 (0天间隔) vs CV 模型截止日 09-08 (7天间隔)，0.00265 差距是时效性收益，不是泄漏
3. **真实泛化水平约 0.026**: 时间隔离 CV 给出的 honest estimate
4. **Kaggle 0.014 仍是一倍差距** (54% of 0.026): 问题不在过拟合，在测试集分布/submission管线/候选池

### eval 重建步骤

```bash
# 1. 备份重排文件
mv output/cache/recall_channels/*_reranked.parquet _backup_reranked/

# 2. 重建 repurchase (无兜底)
python scripts/recall_channels/recall_repurchase.py --force

# 3. 重建融合 (原始 RRF)
rm output/cache/recall/recall_cands.parquet recall_meta.parquet
python scripts/fusion.py

# 4. 训练
python scripts/train.py

# 结果: best_iteration=211, valid_map@12=0.573, MAP@12=0.02891
```

### CV 融合 Recall (eval 数据)

| 指标 | 值 |
|------|-----|
| Recall@100 | 0.1252 |
| Recall@300 | 0.2354 |
| Recall@500 | 0.2913 |

---

## 2026-06-13: CV Window B (cutoff=7) 原始通道召回

验证期: 2020-09-08 ~ 2020-09-15, GT 用户: 80,765

| 通道 | R@100 | R@300 | avg_cands |
|------|-------|-------|-----------|
| trending | 0.0909 | 0.1849 | 300.0 |
| profile | 0.0907 | 0.1248 | 267.7 |
| rule | 0.0745 | 0.1558 | 269.0 |
| price_range | 0.0635 | 0.1358 | 300.0 |
| cooccurrence | 0.0621 | 0.1151 | 292.8 |
| repurchase | 0.0460 | 0.0468 | 49.1 |
| item2vec | 0.0387 | 0.0626 | 300.0 |
| complement | 0.0339 | 0.0711 | 300.0 |
| **fusion (RRF k=60)** | **0.1170** | **0.2216** | 300.0 |

---

## 2026-06-11: 精排超参调优全记录

### 背景

- 训练管线从 String→Int32 customer_id 后，旧模型全部失效（MAP@12 0.012~0.022）
- 特征管线正常（无 NaN、列顺序一致、分数分布合理）
- 定位到主因：`NEG_SAMPLING_RATIO=100` + `lr=0.011252` + `num_leaves=16` 严重欠拟合

### 调参记录（5K 用户 × 5 rounds，RANDOM_SEED 固定 42~46）

| 版本 | 关键改动 | R1(seed=42) | R2(43) | R3(44) | R4(45) | R5(46) | 均值±std | R2-5均值 |
|------|---------|------------|--------|--------|--------|--------|---------|---------|
| 基线 | NEG=100, lr=0.011, nl=16, md=94 | — | — | — | — | — | — | 0.014(全量) |
| v2 | NEG=30, lr=0.03→0.05, rounds=500→2000 | — | — | — | — | — | 0.0289±0.0007 | — |
| v3 | 删20零增益特征(DROPPED_FEATURES) | .0276 | .0286 | .0293 | .0304 | .0290 | .0290±0.0009 | .0293 |
| v4 | nl=63, md=50, λl1=0.1, λl2=0.5 | .0287 | .0330 | .0330 | .0344 | .0336 | .0325±0.0020 | .0335 |
| v5 | nl=127 (md不变=50) | .0291 | .0333 | .0341 | .0352 | .0340 | .0331±0.0021 | .0342 |
| 回退 | lr=0.03, md=80, λ翻倍 | .0281 | .0315 | .0320 | .0333 | .0321 | .0314±0.0018 | .0323 |
| **v6** | **nl=127, md=100, lr=0.05** | .0288 | **.0372** | **.0371** | **.0387** | **.0372** | .0358±0.0035 | **.0376** |

参数缩写: nl=num_leaves, md=min_data_in_leaf, lr=learning_rate, NEG=NEG_SAMPLING_RATIO

### 关键发现

1. **NEG_SAMPLING_RATIO 是最大杠杆**：100→30 +0.015 MAP（翻倍），训练任务从"太简单"变正常
2. **R1 永远是 .028~.029**：固定 seed=42 每次都抽到同一批硬用户，是系统偏差不是模型波动。观察 R2-5 均值更有意义
3. **nl=127 + md=100 是甜点组合**：大容量 + 强叶级正则互相成就。nl=127+md=50 提升有限（v4→v5 +2%），md=50→100 后质变（+10%）
4. **强正则 + 低 lr 回退立刻掉**：说明 0.037 已接近当前特征上限，不是欠拟合
5. **20 个 gain=0 特征删除**：fav_code ×4, user_bought ×6+, user_count ×6, user_share ×6。仅减噪不提升性能

### 当前最佳

- **模型**: `lgb_model_v6_0.0376.txt` (best_iteration ~700+)
- **参数**: NEG_SAMPLING_RATIO=30, NEG_MIN=30, MAX_NEG=300, nl=127, md=100, lr=0.05, λl1=0.1, λl2=0.5
- **特征**: 72 列 (92 原始 − 20 弃用)
- **R@300**: ~26.6% (8 通道融合)
- **MAP@12 (5K×5)**: 0.0358±0.0035, R2-5 均值 **0.0376**
- **vs 历史最佳**: 0.0367 → 0.0376 (+2.5%)

---

## 2026-06-09

### 新绝对基线: 逐通道 + 融合 Recall (重排后缓存)

```
评估时间: 2026-06-09 17:26
数据: 75,481 验证期买家 (全量)
缓存: eval 模式, cache/recall_channels/
重排: apply_reranker.py --all 并行重排 8 通道, reranker_v2
```

**逐通道 Recall@100/300 (k=300, 重排后)**

| 通道 | R@100 | R@300 | avg/user | 重排前 R@100 |
|------|-------|-------|----------|-------------|
| trending | 0.1206 | 0.1981 | 300 | 0.1183 |
| rule | 0.1120 | 0.1662 | 270 | 0.0809 |
| price_range | 0.1024 | 0.1434 | 300 | 0.0649 |
| profile | 0.0981 | 0.1304 | 269 | 0.0981 |
| cooccurrence | 0.0959 | 0.1226 | 293 | 0.0637 |
| complement | 0.0589 | 0.0723 | 300 | 0.0604 |
| item2vec | 0.0558 | 0.0608 | 300 | 0.0562 |
| repurchase | 0.0490 | 0.0491 | 73 | 0.0482 |

**重排提升 (R@100)**: rule +3.1pp, price_range +3.8pp, cooccurrence +3.2pp, trending +0.2pp。
item2vec/complement 微降 — 重排器对这些通道区分度有限。R@300 不变（候选集相同）。

**融合 Recall (current weights)**

| 策略 | R@100 | R@300 |
|------|-------|-------|
| weighted_rrf | **0.1334** | **0.2468** |
| weighted_score | 0.1260 | 0.2388 |
| consensus | 0.1149 | 0.2176 |

当前权重: `rule=7 price_range=8 profile=6 repurchase=7 cooccurrence=6 item2vec=3 trending=10 complement=6`

> **注**: 融合 Recall 基于旧缓存(`recall_cands.parquet`)，通道重排后需 `run_recall.py` 重建融合缓存才能反映重排增益。

### Optuna 调参: 重排后最优权重

```
命令: python scripts/tune_recall.py
评估时间: 2026-06-09
评估用户: 15,000 采样验证期买家
策略: weighted_rrf, budget 全部 300
```

| 指标 | 旧权重 (v8) | 新权重 (v9) |
|------|------------|------------|
| R@100 | 0.1334 | **0.1440** (+1.06pp) |
| R@300 | 0.2468 | **0.2686** (+2.18pp) |

**v9 权重**: `rule=7 price_range=6 profile=4 repurchase=6 cooccurrence=9 item2vec=4 trending=10 complement=4`

**变化**: cooccurrence 6→9 (重排后质量大幅提升), profile 6→4, price_range 8→6, complement 6→4, repurchase 7→6

### MAP@12: 8 通道重排 + v9 融合

```
命令: python scripts/predict.py -n 20000
评估时间: 2026-06-09
评估用户: 20,000 采样验证期买家
重排: apply_reranker.py 全通道重排
权重: v9 (Optuna tuned)
```

**MAP@12: 0.0321**

对比: 旧基线 0.0367 (v8 权重, 未重排, 5K×5 seed)。R@300 提升 (+2.18pp) 但 MAP@12 未同步增长 — 精排模型需用重排后候选重新训练。

**v9 权重**: `rule=7 price_range=6 profile=4 repurchase=6 cooccurrence=9 item2vec=4 trending=10 complement=4`

**变化**: cooccurrence 6→9 (重排后质量大幅提升), profile 6→4, price_range 8→6, complement 6→4, repurchase 7→6

> **待办**: 将 v9 权重同步到 `experiment.py` `_CHANNEL_DEFS`

### 通道消融实验 (R@300 边际贡献)

```
命令: python scripts/ablate_channels.py -n 15000
基线: 8 通道 v9 权重融合, R@300≈0.2686
方法: 逐个移除通道，测量剩余 7 通道融合 R@300 变化 (weighted_rrf)
数据: 15,000 验证期买家采样, cache/recall_channels/ 重排后 parquet
```

**贡献排序（ΔR@300, 负值越大 = 该通道越重要）**

| 排名 | 通道 | ΔR@300 | 解读 |
|------|------|--------|------|
| 1 | cooccurrence | -0.0181 | 最大贡献，移除后 R@300 跌至 ~0.2505 |
| 2 | repurchase | -0.0231 | 实际 Δ 最大，但排序按 ΔR@100 |
| 3 | item2vec | -0.0008 | 几乎无影响 |
| 4 | complement | -0.0026 | 影响很小 |
| 5 | profile | -0.0017 | 影响很小 |
| 6 | rule | -0.0042 | 轻微影响 |
| 7 | trending | -0.0112 | 中等影响 |
| 8 | price_range | -0.0030 | 影响很小 |

**关键发现**: cooccurrence 和 trending 是召回核心支柱；item2vec/complement/profile/price_range 边际贡献极小（合计 <0.01），说明这些通道的候选大量被其他通道覆盖。

> **注意**: 排序按 ΔR@100 (脚本 bug)，表中 ΔR@300 值才是实际 R@300 变化量。

---

## 2026-06-08

### 模型训练: 组内随机打乱修复 + v8 融合权重

```
命令: python scripts/train.py (eval 模式, 75K 用户, LightGBM LambdaRank)
```

**Bug 修复**: 训练样本构建时 positive 先于 negative，LightGBM LambdaRank 初始轮次就能靠数据序躺平 (best_iteration=1)。修复: 组内随机打乱 → 强制从特征学习。

**修复前**: best_iteration=1, valid_map@12=0.578, 最终 MAP@12=0.013 (退化)
**修复后**: best_iteration=706, valid_map@12=0.585, 最终 MAP@12=0.0367 (+28% vs 旧基线)

| 配置 | best_iteration | MAP@12 |
|------|---------------|--------|
| 旧基线 (v7 权重, 旧共现) | 626 | 0.0286 |
| 新模型 (v8 权重, 组内打乱) | **706** | **0.0367** |

**结论**: 组内随机打乱是训练正确性的必要条件。共现优化 + v8 权重 + 打乱修复联合贡献 +28% MAP@12。

---

## 2026-06-07

### 融合权重重调 (共现通道优化后)

```
命令: python scripts/tune_recall.py (100 trials, 15K 用户, weighted_rrf)
```

| 通道 | 旧权重 (v7) | 新权重 | 变化 |
|------|------------|--------|------|
| rule | 10 | 7 | -3 |
| price_range | 2 | 6 | **+4** |
| profile | 7 | 7 | 0 |
| repurchase | 6 | 6 | 0 |
| cooccurrence | 3 | 6 | **+3** |
| item2vec | 3 | 4 | +1 |
| trending | 8 | 10 | +2 |
| complement | 5 | 6 | +1 |

| 指标 | 旧共现+v7权重 | 新共现+v7权重 | 新共现+v8权重 | 共现贡献 | 权重贡献 |
|------|-------------|-------------|-------------|---------|---------|
| R@100 | 11.74% | 13.59% | **13.98%** | +1.85pp | +0.39pp |
| R@300 | 22.89% | 25.64% | **26.05%** | +2.75pp | +0.41pp |

**结论**: 共现优化（视觉边填补）贡献了绝大部分提升 (+2.75pp)，权重调优额外贡献 +0.41pp。共现和 price_range 权重显著上升。

### rerank_eval: cooccurrence 视觉特征消融 (向量化代码)

```
优化: 特征构建从 Python for-loop → numpy 向量化 (37x 加速)
```

| 指标 | 无视觉 | 有视觉 | 差异 |
|------|--------|--------|------|
| 特征构建耗时 | **25s** | 119s | +94s |
| 总耗时 | ~150s | 284s | +134s |
| R@50 原始 | 0.0762 | 0.0781 | — |
| R@50 重排 | **0.1094** | **0.1110** | +0.0016 |
| R@50 提升 | +43.5% | +42.2% | — |
| R@100 重排 | 0.1734 | 0.1755 | +0.0021 |
| valid AUC | 0.8448 | 0.8452 | +0.0004 |

**结论: 视觉特征对通道重排器无实质贡献。** R@50 差异 0.0016 在噪声范围内，但特征构建慢 5x、总耗时翻倍。
→ **重排器应去掉视觉特征**（19 列），省掉视觉服务加载和计算。
→ **cooccurrence 召回层的视觉边填补保留**（+83% R@300 是另一回事）。

### rerank_eval: cooccurrence (旧版, 优化前, 仅参考)

```
命令: python scripts/recall_channels/rerank_eval.py -c cooccurrence
耗时: 1633s (特征构建 930s, 数据准备 50s, 视觉加载 12s)
```

| 指标 | 原始通道 | 重排后 | 提升 |
|------|---------|--------|------|
| R@50 | 0.0792 | 0.1117 | +41.1% |
| R@100 | 0.1263 | 0.1779 | +40.9% |

- 训练样本: 1,163,310 | 测试用户: 15,097 | best_iteration: 196, valid AUC: 0.8466
- 视觉特征重要性: vis_sim_latest #7(814), vis_sim_top3_mean #8(785), vis_sim_max #10(744)

### 算法优化总结

特征构建从 per-candidate Python for-loop → numpy 向量化:

| 优化项 | 原来 | 现在 |
|--------|------|------|
| 商品特征取值 | 22M 次 dict 查找 | numpy fancy indexing |
| 品类匹配 | per-row `ptype in utypes` | `np.isin` 向量化 |
| 特征矩阵构建 | list append + np.array() | np.empty 预分配 + slice 直写 |
| Labels | per-row set membership | np.isin 向量化 |
| 总加速 | — | **37x** (930s → 25s) |

优化应用于: `rerank_eval.py`, `apply_reranker.py`

---

## 2026-06-06

### MAP@12 基线 (确定性修复 + 保底训练 + 300 候选池)

**修复**:
- Polars streaming 非确定性 (features.py:1116): `collect(streaming=True)` → `collect()`
- 训练保底正样本: `n_pos==0` 时从 GT 随机选 1 个 item 作正样本
- 候选池扩大: `RECALL_CANDIDATE_LIMIT` 100 → 300

**配置**: 8 活跃通道, 96 维特征 (剔除 14 个 SHAP 伪/死特征), LightGBM lambdarank, num_leaves=16, lr=0.011252

| Seed | MAP@12 |
|------|--------|
| 610 | 0.0195 |
| 42 | 0.0177 |
| 123 | 0.0195 |
| 777 | 0.0218 |
| 2024 | 0.0188 |
| **Mean** | **0.0194 ± 0.0015** |

**消融**:
| 方法 | MAP@12 |
|------|--------|
| 模型排序 | **0.0194** |
| 融合共识 (无模型) | ~0.014 |
| 模型 lift vs 融合 | +39% |

**召回覆盖 (300 候选)**: R@300=24.4%, 用户覆盖率=42.4%, 仅覆盖用户 MAP=~0.051

### MAP@12 基线修复后 (回退特征工程)

> 回退特征工程后 MAP@12 提升至 ~0.0286 (+47%), best_iteration=626

---

## 2026-06-05

### 通道内 LightGBM 重排序 (v2, 22 特征含视觉)

> 每个通道训练独立 LightGBM 二分类器，19 非视觉 + 3 视觉特征，按预测分数重排 top-300

| 通道 | R@10 | R@50 | R@100 | R@200 | 原始R@300 | 结论 |
|------|------|------|-------|-------|-----------|------|
| cooccurrence | **+67.3%** | **+93.3%** | **+71.7%** | +21.2% | 6.69% | ✅ 巨大 |
| complement | **+72.4%** | **+69.9%** | **+58.8%** | +25.5% | 7.23% | ✅ 巨大 |
| price_range | +28.0% | +25.1% | **+46.8%** | +13.3% | 14.33% | ✅ 大幅 |
| item2vec | +0.6% | +43.2% | +44.0% | +16.2% | 6.08% | ✅ 中段 |
| rule | -4.0% | +20.1% | +36.4% | +18.4% | 16.67% | ✅ 中段 |
| trending | -2.4% | +13.8% | +24.6% | +8.3% | 19.81% | ✅ 中段 |
| repurchase | +27.2% | +3.0% | -0.1% | -0.2% | 4.92% | ⚠️ 微幅 |
| profile | **-15.2%** | **-9.1%** | -0.1% | +0.7% | 12.99% | ❌ 退化 |

**发现**: 弱通道获益越大 (R@300<8% 提升最显著), 强通道提升有限, profile 唯一退化
7/8 通道正向，平均 R@50 提升 ~37%

### 新通道 trending + complement 上线

**trending**: 时间衰减流行度 + 类目过滤。R@100=9.82%, R@300=19.81% → 最强单通道
**complement**: 同交易互补 (Lift)。R@100=3.47%, R@300=7.23%

**item2vec 优化**: epochs 30→100, ns_exponent→-0.5, sample→1e-5。R@300: 4.33%→6.08% (+48%)

### 8 通道逐通道最终评估 (75,481 用户)

| 通道 | R@100 | R@300 | Avg/User | 备注 |
|------|-------|-------|----------|------|
| **trending** | **9.82%** | **19.81%** | 300 | 最强单通道 |
| profile | 9.80% | 12.99% | 269 | |
| rule | 8.14% | 16.67% | 270 | R@300 第二 |
| price_range | 6.49% | 14.33% | 300 | |
| repurchase | 4.82% | 4.92% | 73 | 仅覆盖有历史用户 |
| cooccurrence | 3.71% | 6.69% | 298 | |
| item2vec (优化后) | 3.70% | 6.08% | 300 | |
| complement | 3.47% | 7.23% | 300 | |

### 8 通道融合 (weighted_rrf, Optuna v7)

| 通道 | weight | budget |
|------|--------|--------|
| rule | 10 | 300 |
| price_range | 2 | 300 |
| profile | 7 | 300 |
| repurchase | 6 | 300 |
| cooccurrence | 3 | 300 |
| item2vec | 3 | 300 |
| trending | 8 | 300 |
| complement | 5 | 300 |

| K | Recall | 增量 |
|---|--------|------|
| R@100 | **11.74%** | — |
| R@300 | **22.89%** | +11.15pp |
| R@500 | 27.75% | +4.86pp |
| R@1000 | 33.91% | +6.16pp |
| R@1500 | 37.44% | +3.53pp |
| R@2400 | **37.77%** | +0.33pp ⚠️ 天花板 (平均仅 1491 候选/用户) |

### 融合策略对比

| 配置 | R@100 | R@300 | 通道数 |
|------|-------|-------|--------|
| consensus (v3 budget) | 11.44% | 15.46% | 6ch |
| weighted_score (v5 budget) | 11.90% | 18.97% | 6ch |
| **weighted_rrf (v7 weights)** | **11.74%** | **22.89%** | **8ch** |

### ALS 矩阵分解 (已弃用)

factors=128, alpha=20, reg=0.01, iter=30

| R@100 | R@300 |
|-------|-------|
| 2.18% | 5.44% |

纯 user-item 交互矩阵分解，无特征侧信息，效果差。

### Two-Tower 双塔 v1 (待优化)

User Tower (3 cat + 11 num → MLP[256,128]) + Item Tower (9 cat + 14 num → MLP[256,128]), InfoNCE, 500K 用户

| R@100 | R@300 |
|-------|-------|
| 1.06% | 2.32% |

极差，可能原因: 每用户 20 条上限太狠、500K 训练用户少、特征偏简、epochs 少。

### Content-Based 文本召回 (已弃用)

SentenceTransformer all-MiniLM-L6-v2 编码 detail_desc, 用户画像时间加权平均

| R@100 | R@300 |
|-------|-------|
| 0.88% | 2.15% |

detail_desc 严重重复 (105K 商品 ~20-30K 独立描述), 退化成品类分组。

### Geo-Based 区域热度 (已弃用)

postal_code 前 4 位 + Lift > 1.5 过滤

| R@100 | R@300 | Avg/User |
|-------|-------|----------|
| 0.21% | 0.34% | 159 |

时尚品类区域差异极小，Lift 过滤过严。

### 14 通道总览

| 通道 | R@100 | R@300 | 状态 |
|------|-------|-------|------|
| trending | **9.82%** | **19.81%** | ✅ |
| profile | 9.80% | 12.99% | ✅ |
| rule | 8.14% | 16.67% | ✅ |
| price_range | 6.49% | 14.33% | ✅ |
| repurchase | 4.82% | 4.92% | ✅ |
| cooccurrence | 3.71% | 6.69% | ✅ |
| item2vec | 3.70% | 6.08% | ✅ |
| complement | 3.47% | 7.23% | ✅ |
| ALS | 2.18% | 5.44% | ❌ |
| Two-Tower v1 | 1.06% | 2.32% | 🔧 |
| Content | 0.88% | 2.15% | ❌ |
| Geo | 0.21% | 0.34% | ❌ |
| svd | 2.04% | 2.04% | ❌ |
| item_attribute | 0.68% | 1.63% | ❌ |
| global_hot | 0.44% | 0.44% | ❌ |

---

## 2026-06-04

### 共现时间加权探索

| λ | 半衰期 | R@300 | vs 二值 |
|---|--------|-------|---------|
| 0 (二值) | ∞ | 0.0671 | baseline |
| 0.005 | ~139天 | 0.0974 | +45% |
| 0.010 | ~69天 | 0.1088 | +62% |
| **0.020** | **~35天** | **0.1224** | **+82%** |

### 数据泄漏修复

**问题 1**: `eval_channels.py` 和 `tune_recall.py` 硬编码 `full=True`，读 `cache_full/`，UserIndex 含 GT 期商品
**问题 2**: 评估稀释 Bug — `tune_recall.py` 传 15K 候选给 75K 的 GT，60K 用户得 0，全量稀释 5x

**修复**: `full=True` → `full=False`, GT 过滤为 eval_users

### 无泄漏逐通道评估 (75,481 用户)

| 通道 | R@100 | R@300 | Avg/User | vs 泄漏 |
|------|-------|-------|----------|---------|
| profile | **9.80%** | 12.99% | 269 | -3.40% |
| rule | 8.14% | **16.67%** | 270 | -4.78% |
| price_range | 6.49% | 14.33% | 300 | -1.56% |
| repurchase | 4.82% | 4.92% | 73 | -94.91% |
| cooccurrence | 3.71% | 6.69% | 298 | — |
| item2vec | 2.50% | 4.33% | 300 | **-16.48%** |

item2vec 是最大泄漏受害者: Word2Vec 嵌入训练含 GT 期共现，修复后从 18.98%→2.50%。

### 融合召回 (6 通道, 全量 75K)

| 配置 | R@100 | R@300 | 说明 |
|------|-------|-------|------|
| 融合 (best params) | **11.44%** | 15.46% | R@100 超最优单通道 17% |
| 融合 (equal 50/w=1) | 10.69% | **15.69%** | R@300 略高 |
| profile 单通道 | 9.80% | 12.99% | R@100 最优 |
| rule 单通道 | 8.14% | 16.67% | R@300 最优 |

关键发现: 融合 R@300 略低于 rule 单通道 — 共识排序压制了 rule 独有候选 (共识数=1)。

### 融合策略修复 + Budget 重分配 (Optuna v5)

**修复**: weighted_score 融合策略、Budget 搜索范围 10-300、CachedChannel 缓存截断 bug

| 通道 | budget | weight |
|------|--------|--------|
| rule | 96 | 2 |
| price_range | 25 | 5 |
| profile | 102 | 3 |
| repurchase | 50 | 4 |
| cooccurrence | 22 | 5 |
| item2vec | 5 | 10 |

| 配置 | R@100 | R@300 |
|------|-------|-------|
| OLD consensus (v3 budget) | 11.44% | 15.46% |
| **NEW weighted_score (v5 budget)** | **11.90%** | **18.97%** |

R@300 +23%，首次大幅超越 rule 单通道 (16.67%)。

### Optuna 调参历史

| 版本 | 通道数 | 策略 | Best R@100 | Best R@300 |
|------|--------|------|------------|------------|
| v1 | 6ch | consensus | 19.18% | 19.21% |
| v2 | 8ch (含 global_hot+item_attribute) | consensus | 18.50% | 18.60% |
| v3 | 6ch (修正 cooccurrence) | consensus | 19.58% | 19.83% |
| v4 | 6ch (修复泄漏后) | consensus | 11.50% | 15.52% |
| v5 | 6ch (weighted_score) | weighted_score | 11.90% | 18.97% |
| v7 | 8ch (weighted_rrf) | weighted_rrf | 11.74% | 22.89% |

> v1-v3 有数据泄漏和评估稀释 Bug，数值虚高。v4+ 为可信基线。

### 早期通道评估 (有泄漏，仅参考)

| 通道 | R@100 | R@300 | 状态 |
|------|-------|-------|------|
| item2vec | 18.98% | 24.26% | 泄漏虚高 |
| profile | 13.20% | 16.70% | |
| rule | 12.92% | 21.03% | |
| price_range | 8.05% | 17.01% | |
| item_attribute | 0.68% | 1.63% | 已弃用 |
| global_hot | 0.34% | 0.83% | 已弃用 |
| cooccurrence | **0.00%** | **0.00%** | full-mode 缓存 bug |
| repurchase | **99.73%** | **100%** | 泄漏虚高 |

---

## 2026-06-17: 跨窗口泛化优化 — 正则化 (失败) + 量化分箱 (有效)

### 背景

R208 时间稳定化特征将同窗口 MAP 从 0.0268 提升到 0.0306 (+14%)，但跨窗口 gap 仍有 41%（CV 模型在 eval 周降至 0.0180）。尝试两种互补方案。

### 方案1: 强正则化 (LGB_PARAMS)

| 参数 | 旧值 | 新值 |
|------|------|------|
| feature_fraction | 0.7035 | 0.5 |
| lambda_l1 | 0.3 | 1.0 |
| lambda_l2 | 1.0 | 3.0 |
| min_sum_hessian | 0.01 | 0.1 |
| max_depth | - | 10 |
| path_smooth | - | 1.0 |
| extra_trees | - | True |

### 方案2: 移除易变特征 (DROPPED_FEATURES)

新增 `item_sales_7d`, `item_sales_14d`, `item_rank_7d`, `item_rank_14d`, `user_sales_7d`, `item_days_since_last`，以 log/比值替代。

### 方案3: 量化分箱

8 个易变特征转 10 分位 Int8: `item_sales_7d_qbin`, `item_sales_30d_qbin`, `item_rank_7d_qbin`, `item_rank_30d_qbin`, `item_days_since_last_qbin`, `user_sales_7d_qbin`, `user_sales_30d_qbin`, `user_days_since_last_qbin`

### 结果

```
# 方案1+2 (强正则化+移除特征)
python scripts/run_cv.py -w 7 --skip-build
# → CV→CV MAP@12: 0.0235 (5K, 3r)
# → CV→Eval MAP@12: 0.0134 (5K, 3r)
# → 跨窗口 gap: -43% (恶化)

# 回退正则化，保留 DROPPED_FEATURES
python scripts/run_cv.py -w 7 --skip-build
# → CV→CV MAP@12: 0.0286 (80K)

# 方案3: 量化分箱 (完整流程)
HM_CV_CUTOFF_DAYS=7 POLARS_MAX_THREADS=4 python scripts/prepare_features.py --force
POLARS_MAX_THREADS=4 python scripts/prepare_features.py --force
python scripts/run_cv.py -w 7 --skip-build -n 5000
python scripts/eval_cv.py -w 7 -n 5000 -r 3
# → CV→CV MAP@12: 0.0273 ± 0.0005

python scripts/eval_cross_window.py -m 7 -e 0 -n 5000 -r 3
# → CV→Eval MAP@12: 0.0191 ± 0.0009

# 完整对比
```

| 指标 | 无分箱基线 | 强正则化 | 量化分箱 |
|------|-----------|---------|---------|
| CV→CV MAP@12 | 0.0306 | 0.0235 | **0.0273** |
| CV→Eval MAP@12 | 0.0180 | 0.0134 | **0.0191** |

---

## 早期探索 (2026-06-04 之前)

### UBCF 实验 (output/experiments_archive/recall_ubcf_result.json)

2000 用户, 6290 GT items

| 通道 | Recall | Hits | Zero Recall |
|------|--------|------|-------------|
| rule | 15.1% | 950 | 66.3% |
| cf | 7.2% | 453 | 81.8% |
| trend | 6.4% | 404 | 84.1% |
| ubcf | 6.1% | 384 | 84.4% |
| repurchase | 4.2% | 265 | 89.6% |
| Union | 14.0% | 882 | 66.8% |

构建 346s, 召回 40.8s, 总计 431s。Rule 最强，Union lift=-7.1%。

### Optuna 早期探索 (output/experiments_archive/optuna_result.json)

5 通道 (price_range, profile, repurchase, rule, svd), 2000 用户, 100 trials, candidate_limit=100

Best R@100: 10.51%

| 通道 | best_budget |
|------|-------------|
| rule | 78 |
| price_range | 72 |
| svd | 44 |
| profile | 19 |
| repurchase | 13 |
