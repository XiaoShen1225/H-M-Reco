# 通道配置历史

## 2026-06-04 — 各通道独立 Recall

| 通道 | R@100 | R@300 | Avg/User | 诊断 |
|------|-------|-------|----------|------|
| item2vec | **18.98%** | **24.26%** | 300 | 最强单通道 |
| profile | 13.20% | 16.70% | 276 | 正常 |
| rule | 12.92% | 21.03% | 265 | 正常 |
| price_range | 8.05% | 17.01% | 300 | 个性化弱 |
| item_attribute | 0.68% | 1.63% | 300 | 几乎无用 |
| global_hot | 0.34% | 0.83% | 300 | 全员相同 |
| cooccurrence | **0.00%** | **0.00%** | 297 | **异常，需排查** |
| repurchase | **99.73%** | **100%** | 52 | **异常，疑似数据泄漏** |

### 分析
- **cooccurrence 0%**: 不可能随机做到 0%，缓存或通道状态有问题
- **repurchase 99.73%**: 训练集商品和验证集商品高度重叠（用户复购同款）
- **item2vec 最强**: 序列嵌入有效，R@300=24.26% 超过了 6 通道融合的 19.5%
- **item_attribute 无用**: 已禁用
- **global_hot 无用**: 已禁用
- **cooccurrence 修正**: 之前 0% 是因为 full-mode parquet 的 UserIndex 包含 GT 期商品（被标记 -inf 排除）。eval-mode 重建后实际 R@100=3.71%, R@300=6.70%，弱但仍保留。
- **repurchase 验证**: 4.22% 验证购买是复购，无数据泄漏。99.73% 高召回仅适用于有过训练历史的用户（~52 items/user）。

---

## 2026-06-04 — Optuna v2: 8 通道 (新增 item2vec + item_attribute)
- RECALL_CACHE_K: 300 (缓存), RECALL_CANDIDATE_LIMIT: 100 (候选池)
- 调参: 200 trials, 15000 eval users, TPE sampler
- 目标: max Recall@300, 同步记录 Recall@100

### 结果
| 通道 | budget | weight |
|------|--------|--------|
| rule | 38 | 9 |
| price_range | 10 | 9 |
| global_hot | 32 | 3 |
| profile | 71 | 4 |
| repurchase | 22 | 10 |
| cooccurrence | 39 | 4 |
| item2vec | 34 | 9 |
| item_attribute | 54 | 8 |

- Best Recall@300: 18.60%
- Best Recall@100: 18.50%

---

## 2026-06-04 — Optuna 调参 v1 (6 通道)
- RECALL_CANDIDATE_LIMIT: 300
- 调参: 200 trials, 15000 eval users, TPE sampler
- 目标: max Recall@100

| 通道 | budget | weight |
|------|--------|--------|
| rule | 56 | 9 |
| price_range | 33 | 2 |
| global_hot | 5 | 3 |
| profile | 63 | 9 |
| repurchase | 73 | 10 |
| cooccurrence | 70 | 4 |

- Best Recall@100: 19.18%, Recall@300: 19.21%

### 对比
| 配置 | R@100 | R@300 |
|------|-------|-------|
| 6ch 等 budget=50, w=1 | 10.70% | 19.51% |
| 6ch Optuna v1 | 19.18% | 19.21% |
| 8ch Optuna v2 | 18.50% | 18.60% |
| 6ch Optuna v3 | 19.58% | 19.83% |

---

## 2026-06-04 — Optuna v3: 6 通道（移除噪声，修正 cooccurrence）
- RECALL_CACHE_K: 300, RECALL_CANDIDATE_LIMIT: 100
- 6 通道: rule, price_range, profile, repurchase, cooccurrence, item2vec
- 移除: global_hot (0.34%), item_attribute (0.68%)
- 200 trials, 15000 eval users, TPE sampler, 目标 max R@300

### 结果
| 通道 | budget | weight |
|------|--------|--------|
| rule | 52 | 4 |
| price_range | 14 | 6 |
| profile | 46 | 9 |
| repurchase | 101 | 9 |
| cooccurrence | 32 | 3 |
| item2vec | 55 | 4 |

- Best Recall@300: 19.83%
- Best Recall@100: 19.58%

### 修正后的逐通道评估
| 通道 | R@100 | R@300 | Avg/User | 状态 |
|------|-------|-------|----------|------|
| item2vec | 18.98% | 24.26% | 300 | 最强单通道 |
| profile | 13.20% | 16.70% | 276 | 正常 |
| rule | 12.92% | 21.03% | 265 | 正常 |
| price_range | 8.05% | 17.01% | 300 | 保留 |
| cooccurrence | 3.71% | 6.70% | 298 | 弱但保留（之前 0% 是因 full-mode parquet 的 UserIndex 含 GT 期商品） |
| repurchase | 99.73% | 100% | 52 | 仅覆盖有历史用户（4.22% 复购率，无泄漏） |
| ~global_hot~ | 0.34% | 0.83% | 300 | 已禁用 |
| ~item_attribute~ | 0.68% | 1.63% | 300 | 已禁用 |

---

## 2026-06-04 — 数据泄漏修复 + 评估稀释 Bug 修复

### 发现的问题

1. **数据泄漏**: `eval_channels.py` 和 `tune_recall.py` 硬编码 `full=True`，读取 `cache_full/` 的 parquet。full 模式 UserIndex 包含 GT 期（最后7天）商品，导致所有通道评估虚高。
2. **评估稀释 Bug**: `tune_recall.py` 的 `evaluate()` 将 15K 用户的候选结果传给 `recall_at_k(gt, ...)`，但 `gt` 包含全部 75K 用户。60K 用户每次都得 0 分，所有指标被稀释 5x（15K/75K）。

### 修复

- `eval_channels.py` + `tune_recall.py`: `full=True` → `full=False`
- `tune_recall.py` `evaluate()`: GT 过滤为 `{u: gt[u] for u in eval_users}`
- 重建全部 6 个 eval 模式 parquet

### 无泄漏逐通道评估（75,481 用户）

| 通道 | R@100 | R@300 | Avg/User | vs 泄漏 | 状态 |
|------|-------|-------|----------|---------|------|
| profile | **9.80%** | 12.99% | 269 | -3.40% | 最强有效通道 |
| rule | 8.14% | **16.67%** | 270 | -4.78% | R@300 最优 |
| price_range | 6.49% | 14.33% | 300 | -1.56% | 泄漏影响最小 |
| repurchase | 4.82% | 4.92% | 73 | -94.91% | 仅覆盖有历史用户 |
| cooccurrence | 3.71% | 6.69% | 298 | — | 之前用 eval 重建，无变化 |
| item2vec | 2.50% | 4.33% | 300 | **-16.48%** | 最大泄漏受害者！嵌入训练含 GT 期共现 |
| ~global_hot~ | 0.44% | 0.44% | 100 | — | 已禁用 |
| ~svd~ | 2.04% | 2.04% | 100 | — | 未启用 |

### 融合 Recall（全量 75K 用户）

| 配置 | R@100 | R@300 | 说明 |
|------|-------|-------|------|
| 融合 (best params) | **11.44%** | 15.46% | R@100 超最优单通道 17% |
| 融合 (equal 50/w=1) | 10.69% | **15.69%** | R@300 略高但 R@100 低 |
| profile 单通道 | 9.80% | 12.99% | R@100 最优单通道 |
| rule 单通道 | 8.14% | 16.67% | R@300 最优单通道 |

**关键发现**: 融合在 R@100 上有正收益（+17%），但 R@300 反而略低于 rule 单通道。因为共识排序压制了 rule 独有的候选（共识数=1）。由于 RECALL_CANDIDATE_LIMIT=100，R@100 对下游更重要。

### Optuna v4: 6 通道，修复后（200 trials, 15K users, TPE, max R@300）

| 通道 | budget | weight |
|------|--------|--------|
| rule | 52 | 4 |
| price_range | 14 | 6 |
| profile | 46 | 9 |
| repurchase | 101 | 9 |
| cooccurrence | 32 | 3 |
| item2vec | 55 | 4 |

- Best R@300: 15.52%（15K eval users）/ 15.46%（全量 75K）
- Best R@100: 11.50%（15K）/ 11.44%（全量 75K）
- 最优参数与 v3 一致（v3 的优化方向正确，只是数值被稀释 5x）

### 教训

- **item2vec 泄漏最大**: 从 18.98% → 2.50%，Word2Vec 嵌入训练必须严格时间切分
- **评估稀释 Bug 隐蔽**: 优化方向不变，但信号弱 5x，绝对数值无法与逐通道评估对比
- **共识融合局限**: 无法充分利用互补通道，单通道独有候选被压制

---

## 2026-06-04 — 融合策略修复 + Budget 重分配 (Optuna v5)

### 诊断

共识排序 `(-count, -weight_sum, best_rank)` 以 count（出现在几个通道）为第一排序键，导致：

- 52.78% GT 商品只被 1 个通道发现 → 全部排在 count≥2 的商品后面
- Rule 独有发现 3,041 个 GT 商品 → 共识排序下 @100 恢复率仅 3.42%
- 同时 rule 预算仅 52/300=17% → rank 53-300 的高质量候选完全进不了融合池

**根因：预算碎片（主因）+ 排序偏差（次因）。**

### 修复

1. **新增 weighted_score 融合策略** (`fusion.py`): `score = Σ weight × (1 - rank / actual_count)`，共识通过分数累加自然体现
2. **Budget 搜索范围扩大**: 10-300（之前 5-200），允许强通道获得更多预算
3. **修复 CachedChannel 缓存截断 bug**: 之前按 budget 截断后缓存，不同 budget 的 trial 拿到错误数据

### Optuna v5: 6 通道, weighted_score, 200 trials, 15K users

| 通道 | budget | weight |
|------|--------|--------|
| rule | 96 | 2 |
| price_range | 25 | 5 |
| profile | 102 | 3 |
| repurchase | 50 | 4 |
| cooccurrence | 22 | 5 |
| item2vec | 5 | 10 |

### 全量 75K 验证

| 配置 | R@100 | R@300 | vs 单通道最优 |
|------|-------|-------|--------------|
| OLD consensus (v3 budget) | 11.44% | 15.46% | R@300 低于 rule |
| **NEW weighted_score (v5 budget)** | **11.90%** | **18.97%** | **全面超越** |
| rule 单通道 | 8.14% | 16.67% | — |
| profile 单通道 | 9.80% | 12.99% | — |

- R@100: +4%（11.44% → 11.90%）
- R@300: **+23%**（15.46% → 18.97%），首次大幅超越 rule 单通道（16.67%）
- Rule 预算 52→96，Profile 预算 46→102，Item2Vec 预算 55→5（只保留最优头部）

### 关键洞察

- **排序策略单独改动无效**: OLD weighted_score (v3 budget) R@100=11.17%，甚至略低于 consensus 11.44%
- **Budget + 排序策略必须配合**: 预算给强通道留足空间，排序策略让它们的高质量独有候选不被压制

---

## 2026-06-05 — 新通道 trending + complement 上线 & item2vec 优化

### 优化后的 item2vec

| 超参数 | 优化前 | 优化后 |
|--------|--------|--------|
| epochs | 30 | 100 |
| ns_exponent | (默认 0.75) | -0.5 |
| sample | (默认 1e-3) | 1e-5 |
| min_count | 5 | 5 |
| vector_size | 128 | 128 |

- vocab=91,153 items, 1,355,944 user embeddings

### 逐通道最终评估（eval 模式，75,481 用户，2026-06-05）

| 通道 | R@100 | R@300 | Avg/User | 备注 |
|------|-------|-------|----------|------|
| **trending** | **9.82%** | **19.81%** | 300 | 🏆 最佳单通道，时间衰减流行度 + 类目过滤 |
| profile | 9.80% | 12.99% | 269 | R@100 与 trending 并列最优 |
| rule | 8.14% | 16.67% | 270 | R@300 第二 |
| price_range | 6.49% | 14.33% | 300 | 全覆盖，价格个性化 |
| repurchase | 4.82% | 4.92% | 73 | 仅覆盖有历史用户（4.22% 复购率） |
| complement | 3.47% | 7.23% | 300 | 同交易互补 (Lift) |
| cooccurrence | 3.71% | 6.69% | 298 | 弱，与 complement 有重叠 |
| item2vec (优化后) | 3.70% | 6.08% | 300 | 优化前 2.50%/4.33%，+48% 相对提升 |

### 已弃用通道

| 通道 | R@100 | R@300 | 弃用原因 |
|------|-------|-------|----------|
| global_hot | 0.44% | 0.44% | 全员相同，完全无个性化 |
| svd | 2.04% | 2.04% | 太弱，不如 trending |
| item_attribute | 0.68% | 1.63% | 几乎无用 |

### 8 通道融合召回曲线（weighted_rrf，75K 用户，2026-06-05）

**Optuna v7 最优权重**: rule=10, price_range=2, profile=7, repurchase=6, cooccurrence=3, item2vec=3, trending=8, complement=5（200 trials, 15K users, 等 budget=300）

| K | Recall | 增量 | 备注 |
|---|--------|------|------|
| R@100 | **11.74%** | — | 超最优单通道 trending 20% |
| R@300 | **22.89%** | +11.15pp | |
| R@500 | 27.75% | +4.86pp | |
| R@1000 | 33.91% | +6.16pp | |
| R@1500 | 37.44% | +3.53pp | |
| R@2400 | **37.77%** | +0.33pp | ⚠️ 天花板！平均仅 1491 候选/用户 |

### 融合效果对比

| 配置 | R@100 | R@300 | 通道数 |
|------|-------|-------|--------|
| consensus (v3 budget) | 11.44% | 15.46% | 6ch |
| weighted_score (v5 budget) | 11.90% | 18.97% | 6ch |
| **weighted_rrf (v7 weights)** | **11.74%** | **22.89%** | **8ch** |

### 关键发现

1. **trending 是最强单通道**: R@100=9.82% 超 profile，R@300=19.81% 超 rule，时间衰减 + 类目过滤非常有效
2. **融合理论上限 ~37.8%**: 8 通道去重后平均仅 1491 候选/用户，重叠严重。8×300=2400 理论最大但实际重叠 ~38%
3. **通道间高度重叠**: 8 通道 R@300 之和 = 88.72%，融合 R@∞ 仅 ~37.8%，说明大家都在推热门商品
4. **item2vec 优化有效但仍是弱通道**: eval 模式下 6.08% R@300，因无验证周数据导致序列特征严重缺失
5. **complement 偏弱**: R@300=7.23%，与 cooccurrence(6.69%) 接近，Lift 方法的互补信号有限
6. **To 突破 37% 天花板**: 需要完全不同类型的强通道（ALS/矩阵分解、图嵌入、session-based 等）覆盖冷门商品

---

## 2026-06-05 — ALS 矩阵分解 & Two-Tower 双塔探索

### ALS (隐式反馈矩阵分解)

| 超参数 | 值 |
|--------|-----|
| factors | 128 |
| alpha | 20 (调参最优，范围试过 1/5/10/20) |
| regularization | 0.01 |
| iterations | 30 |

| 指标 | R@100 | R@300 |
|------|-------|-------|
| 全量结果 | 2.18% | 5.44% |

**结论**: 纯 user-item 交互矩阵分解效果差，因为没有任何特征侧信息。已弃用。

### Two-Tower 双塔 (v1)

架构: User Tower (3 cat embed + 11 num → MLP[256,128]) + Item Tower (9 cat embed + 14 num → MLP[256,128])
Loss: InfoNCE (τ=0.07, in-batch negatives)
训练: 500K 用户 × 最多 20 条/用户 = 5.4M pairs, batch=4096, epochs=5, GPU

| 指标 | R@100 | R@300 |
|------|-------|-------|
| v1 结果 | 1.06% | 2.32% |

**结论**: v1 极差，可能原因和优化方向：

| 原因 | 优化方向 |
|------|---------|
| 每用户 20 条上限太狠 | 放开上限，用全量购买记录 |
| 训练用户太少 (500K) | 扩大到 1M+ 用户 |
| 特征太简 (14 用户特征 + 23 商品特征) | 加载 fav_map + user_cat 表，补全 fav codes 和品类 shares |
| 仅 in-batch negatives | 加 hard random negatives 提升区分度 |
| epochs 偏少 | 10-20 epochs，观察 loss 持续下降 |
| 未利用 item2vec 预训练嵌入 | 用户历史商品的 item2vec avg pool 作为额外特征输入 User Tower |
| CachedChannel 脱钩 | 当前 eval 用训练时预计算的 item_embs，但 CachedChannel 读 parquet 时不带模型参数，导致全量 fallback 到全局热门 |

### 14 通道总览（2026-06-05）

| 通道 | R@100 | R@300 | 状态 |
|------|-------|-------|------|
| trending | **9.82%** | **19.81%** | ✅ 最强 |
| profile | 9.80% | 12.99% | ✅ |
| rule | 8.14% | 16.67% | ✅ |
| price_range | 6.49% | 14.33% | ✅ |
| repurchase | 4.82% | 4.92% | ✅ |
| cooccurrence | 3.71% | 6.69% | ✅ |
| item2vec | 3.70% | 6.08% | ✅ |
| complement | 3.47% | 7.23% | ✅ |
| ALS | 2.18% | 5.44% | ❌ 太弱 |
| Two-Tower v1 | 1.06% | 2.32% | 🔧 待优化 |
| Content | 0.88% | 2.15% | ❌ 太弱 |
| Geo | 0.21% | 0.34% | ❌ 太弱 |
| svd | 2.04% | 2.04% | ❌ 弃用 |
| item_attribute | 0.68% | 1.63% | ❌ 弃用 |
| global_hot | 0.44% | 0.44% | ❌ 弃用 |

---

## 2026-06-05 — Content-Based 文本语义召回

### 方案
- SentenceTransformer `all-MiniLM-L6-v2` (384-dim) 编码 `detail_desc` + 品类属性
- 用户画像 = 历史商品嵌入的时间加权平均（60天半衰期）
- L2 归一化后余弦相似度检索

### 结果
| R@100 | R@300 |
|-------|-------|
| 0.88% | 2.15% |

### 失败分析
- `detail_desc` 严重重复：同款不同色/码共用描述，105K 商品实际独立描述 ~20-30K
- 文本嵌入无法区分类似款式，退化成了粗粒度品类分组
- 与 profile/rule 信号高度重叠
- 已弃用

---

## 2026-06-05 — Geo-Based 区域热度召回

### 方案
- postal_code 前 4 位划分区域（罕见区域合并为 "Other"）
- 区域热度 × Lift (区域购买数 / 全局购买数) 提取区域特有偏好
- 品类过滤：优先推荐用户历史品类内的区域热门商品
- `min_region_count >= 5` + `lift > 1.5` 过滤噪声

### 结果
| R@100 | R@300 | Avg/User |
|-------|-------|----------|
| 0.21% | 0.34% | 159 |

### 失败分析
- Lift > 1.5 过滤过严，平均仅 159 候选/用户
- 时尚品类区域差异极小（T恤在哪都是 T恤），与饮食/家居不同
- 区域偏好信号被全局热门淹没
- 已弃用

---

## 2026-06-05 — 通道内 LightGBM 重排序

### 方案
- 每个通道训练独立 LightGBM 二分类器，预测 (user, item) 是否为 GT
- 19 个特征：通道排名、商品热度/生命周期、用户画像、品类匹配、价格匹配、趋势交叉
- 正样本 = GT 商品，负样本 = 通道 300 候选中非 GT（1:50 采样）
- 按预测分数重排通道 top-300，指标对比 MRR + R@{10,20,50,100,200,300}

### 全量重排评估（75K 用户，80/20 用户划分）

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

### 关键发现
- **弱通道获益越大**：原始 R@300<8% 的通道提升最显著
- **强通道小幅提升**：trending/rule 已经排得好，重排空间有限
- **profile 唯一退化**：品类偏好信号已充分使用，再加品类特征只是噪声
- **7/8 通道正向**，平均 R@50 提升 ~37%
- 模型全部缓存至 `output/cache/channels/reranker/{channel}_reranker_v2.pkl`

### 特征重要性共识（跨通道 Top 5）
1. `log_global_pop` / `log_recent_pop` — 热度信号始终最强
2. `type_affinity` — 品类偏好强度
3. `rank_norm` — 通道原始排名仍有参考价值
4. `log_user_buy_count` — 用户活跃度
5. `price_match` — 价格匹配度

---

## 2026-06-06 — MAP@12 预测基线（确定性修复 + 保底训练 + 300 候选池）

### 关键修复
- **Polars streaming 非确定性** (features.py:1116): `collect(streaming=True)` → `collect()`
- **训练保底正样本** (models/training.py): `n_pos==0` 时从 GT 随机选 1 个 item 作正样本，不再跳过用户
- **候选池扩大**: `RECALL_CANDIDATE_LIMIT` 100 → 300

### 配置
- 8 活跃通道: rule(7), price_range(8), profile(6), repurchase(7), cooccurrence(6), item2vec(3), trending(10), complement(6)
- 特征: 96 维（剔除 14 个 SHAP 伪/死特征）
- LightGBM lambdarank, num_leaves=16, learning_rate=0.011252

### MAP@12 评估（5000 验证期买家 × 5 seed）
| Seed | MAP@12 |
|------|--------|
| 610 | 0.019547 |
| 42 | 0.017716 |
| 123 | 0.019463 |
| 777 | 0.021830 |
| 2024 | 0.018786 |
| **Mean** | **0.0194 ± 0.0015** |

### 消融
| 方法 | MAP@12 |
|------|--------|
| 模型排序 | **0.0194** |
| 融合共识（无模型） | ~0.014 |
| 模型 lift vs 融合 | +39% |

### 召回覆盖（300 候选）
| 指标 | 值 |
|------|-----|
| Recall@300 | 24.4% |
| 用户覆盖率 | 42.4% |
| 仅覆盖用户 MAP@12 | ~0.051 |

### 训练 vs 预测差距分析
- LightGBM 内部 valid MAP: 0.15-0.73（仅评估召回覆盖到的用户）
- 预测 MAP: 0.019（评估全部验证期买家）
- 根因: (1) 训练跳过 `n_pos==0` 用户 (2) GT 完整度偏差 (3) 候选池大小差异
- 保底训练已添加，差距部分缩小但仍存在

### 关键结论
- 排序模型工作正常（+39% lift），但 Recall 覆盖率是主要瓶颈
- 仅覆盖用户 MAP=0.051 说明排序仍有较大提升空间
- 下一步: 提升召回覆盖率（LightGCN 等新通道）