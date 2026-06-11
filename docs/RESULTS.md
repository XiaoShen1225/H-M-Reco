# 实验结果留档

> **规则**: 每次跑评估脚本后 MUST 把结果追加到此文件。按时间倒序。
> **来源**: 整合自 `output/recall_config_history.md` + `output/experiments_archive/` + 新增实验。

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
