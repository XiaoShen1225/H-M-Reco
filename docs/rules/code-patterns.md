# 编码模式规则

## P0 — 违反导致系统不一致

> **R201** — 通道定义唯一权威来源
> **规则**：`experiment.py` → `ChannelRegistry._CHANNEL_DEFS` 是通道启用/权重/budget 的**唯一权威来源**。任何其他文件不得硬编码通道列表、权重、budget。
> **原因**：之前 60+ 处硬编码通道配置，修改权重时遗漏 → 不一致 → 指标异常。
> **检测**：`grep -rn "\"rule\"\|\"trending\"\|\"cooccurrence\"" scripts/` 审查是否有硬编码权重。

## P0 — 违反导致功能异常

> **R206** — user_id Int32 全管线一致性
> **规则**：数据加载后所有 parquet 的 `user_id`/`customer_id` 列为 Int32。下游所有代码（fusion.py / training.py / features.py / pipeline.py）MUST 以 `int` 类型操作 user_id，禁止 `str(uid)` 转换。
> **原因**：Utf8→Int32 是解决 OOM 的根本方案。混合使用 → join key 不匹配 → 静默丢失数据。
> **检测**：`grep -rn "str(uid)\|str(u)\|customer_id.*Utf8" src/hm_recommender/` 审查是否有字符串回退。

## P0 — 违反导致指标虚高（过拟合）

> **R207** — 训练验证 MUST 时序切分
> **规则**：LightGBM 训练的 train/valid split MUST 按时序切分：验证周前 75% 天数 → 训练标签，后 25% → 验证标签。**禁止随机切分**（`np.random.shuffle(all_uids)`）和纯用户级切分。
> **原因**：随机切分导致训练/验证标签来自相同的时间窗口 → early stopping 选出过拟合模型 → 本地 MAP@12 虚高 → Kaggle 腰斩。时序隔离验证模拟"预测未来"场景，与 Kaggle 评估一致。
> **检测**：审查 `train.py` 和 `pipeline.py` 中的验证切分逻辑，确认标签按时序隔离（前 5 天/后 2 天），而非随机 or 按用户分组。

> **R208** — predict/train MUST 偏移 GT 窗口以兼容 CV 缓存
> **规则**：当 `HM_CV_CUTOFF_DAYS` 环境变量不为空时，`predict.py` 和 `train.py` MUST 同步偏移 GT 窗口（`max_date - cutoff_days`），与 `get_cache_dirs()` 的 CV 缓存时间切分对齐。仅 `harness.py` 和 `run_cv.py` 已正确处理窗口偏移。
> **原因**：不偏移导致：召回候选 + 特征从 CV 缓存读取（预测周 T−1），但 GT 从实际最后 7 天计算（周 T）→ 完全错位 → MAP 虚假低至 0.006。已两次误用，浪费数小时诊断时间。
> **检测**：审查 `predict.py` 和 `train.py` 中的 `max_date = transactions["t_dat"].max()` 之后是否有 `if cutoff > 0: max_date = max_date - timedelta(days=cutoff)`。

## P1 — 违反导致质量问题或技术债务

> **R202** — 特征工程同步规则
> **规则**：添加/删除特征时 MUST 按顺序执行：1) 修改 `_precompute()` 或 `build_pair_features()` 2) 同步更新 `_build_feature_names()` 中的特征名列表 3) 同步更新 `config.py` `DROPPED_FEATURES`（如需排除） 4) 重建 Feature Store 5) 重新训练模型。
> **原因**：特征名不一致 → 训练/预测列不匹配 → 模型加载失败或静默错误。
> **检测**：`grep -c "feature_names_" src/hm_recommender/features.py` + `grep -c "DROPPED_FEATURES" src/hm_recommender/config.py` 审查一致性。

> **R203** — 不创建非必要文档
> **规则**：不创建 README/md 文档除非用户明确要求。
> **原因**：避免文档膨胀和过时信息。所有规范统一在 `docs/` 三层体系内。
> **检测**：git diff 中新增 .md 文件需经用户确认。

> **R204** — 发现新规则 MUST 同步三层
> **规则**：发现新规则/约束/bug 后，MUST 同步更新三层规范体系：
> - P0 规则 → `docs/rules/<domain>.md`（详述）+ `CLAUDE.md`（摘要）+ `docs/SPECIFICATION.md`（如影响骨架）
> - P1 规则 → `docs/rules/<domain>.md` + `docs/rules/INDEX.md`（如需新触发场景）
> **提出格式**：
> ```
> 📋 Spec 更新建议
> 域：[data-integrity / performance / code-patterns]
> 发现：[具体发现]
> 建议写入：docs/rules/<domain>.md
> 内容：[具体的修改文本]
> 原因：[为什么重要]
> 是否采纳？
> ```
> **原因**：确保规范不会过时。Agent 不默默修改 spec——必须提出建议并等待用户确认。
> **原则**：用户拒绝则接受，不坚持。Agent 可能有不知道的上下文。

> **R205** — 实验结果 MUST 留档
> **规则**：每次产出实验结果（调参、消融、基线、通道评估、bug 修复效果等）MUST 追加到 `docs/RESULTS.md`，按时间倒序排列。
> **格式要求**：命令 + 关键指标 + 结论 + 对比基线（如有）。
> **原因**：实验记录是项目知识积累的核心资产。丢失任何一次实验记录意味着将来可能重复无效尝试。
> **检测**：每次运行 `eval_channels.py`、`tune_recall.py`、`validate.py`、`train.py` 等评估脚本后，检查 `docs/RESULTS.md` mtime 是否更新。

## P2 — 模式积累

### 通道召回缓存模式

每个活跃通道 SHOULD 实现 `recall_many(uids, k) → {uid: [aid]}` 以支持批量融合。对于逐用户回调的通道，`MultiRecallFusion.recall_many()` 提供 fallback 循环。

### 特征构建纯 join 模式

`build_pair_features()` 的哲学：**零 `map_elements`、零 Python 循环、纯 Polars join**。所有特征通过预构建的 join-ready DataFrame 实现 O(N) 谓词下推。新特征 MUST 遵循此模式。

### 大数组分批处理 + 断点续传模式

`apply_reranker.py` 采用 memmap + checkpoint 模式处理千万级数组：

1. `np.memmap(path, dtype, mode='w+', shape=(n_total,))` 分配落盘数组（不占物理内存）
2. 每 batch 后 `all_scores.flush()` + 写入 batch 序号到 ckpt.txt
3. 恢复时读 ckpt.txt → 从断点 batch 继续；空文件/损坏 ckpt 自动删除重来
4. 完成后清理所有 memmap 和 checkpoint 文件

### 实验框架模式

所有实验（调参、消融、A/B）通过 `ExperimentTracker` 记录结构化 JSON，而非散落日志。`SUMMARY.md` 提供扁平摘要供对比。

### 融合 meta 追踪模式

任何执行 RRF 融合的代码 MUST 同时追踪每个候选的 **最佳来源通道** (`best_ch`) 和 **通道内排名** (`best_ch_rank`)：

```python
agg = part.group_by(["user_id", "article_id"]).agg([
    pl.col("rrf_score").sum(),
    pl.col("channel").gather(pl.col("rank").arg_min()).alias("best_ch"),
    pl.col("rank").min().alias("best_ch_rank"),
])
```

写入 `recall_meta.parquet` 时必须包含真实的 `channel` 和 `rank` 列，禁止空 DataFrame 占位。predict 特征构建依赖此信息（`meta_best_channel`、`meta_channel_count` 等）。

### 重排融合一体化模式

生产环境中通道内重排和跨通道融合应在一个脚本中完成，避免重复扫描同一 parquet：

```
apply_reranker.py (逐通道) + fusion.py (再次读所有通道)
  → 8 个通道 parquet 被扫描 2 次 (重排阶段 1 次 + 融合阶段 1 次)
  → rerank_fuse.py: 每个通道 parquet 只扫描 1 次
```

Phase 2 融合和 Phase 1 重排可在同一次运行中完成，meta 追踪也嵌入 Phase 2 无需额外扫描。
