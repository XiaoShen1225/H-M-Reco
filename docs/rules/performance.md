# 性能约束

## P0 — 违反导致 OOM 或不可逆性能退化

> **R101** — 峰值内存 ≤ 12GB
> **规则**：系统总内存 16GB，峰值 MUST ≤ 12GB。`chunk_users=15000`（30000 OOM，5000 偏慢）。
> **原因**：超出则触发 OS swap 或进程被 kill。
> **检测**：运行时监控 `psutil.Process().memory_info().rss`，任意时刻 > 12GB 则失败。

## P0 — 禁止模式（违反导致 OOM 或严重退化）

> **R102** — 禁止大列全量 to_list()
> **规则**：>100K 行的列禁止全量 `to_list()`。
> **原因**：Python list 开销是 numpy 数组的 3-5 倍，百万级 to_list 瞬间消耗 2+ GB。
> **正确**：使用 categorical encoding + `to_physical()`。
> **检测**：`grep -rn "\.to_list()" src/` 人工审查 >100K 行上下文。

> **R103** — 禁止 Polars 对字符串列排序
> **规则**：禁止对 Polars 字符串列调用 `.sort()`。
> **原因**：字符串排序 O(N log N) 且缓存不友好，百万级耗时数十秒。
> **正确**：numpy `lexsort` + int uid。
> **检测**：`grep -rn "\.sort(.*product_type\|\.sort(.*colour\|\.sort(.*index_group" src/` 必须返回空。

> **R104** — 禁止大表全量 join 后分批
> **规则**：禁止对 137 万用户表做全量 join 后再分批处理。
> **原因**：全量 join 物化 >1GB 中间结果。
> **正确**：lazy scan + per-chunk slice + batch collect。
> **检测**：`grep -rn "\.join(" src/` 审查附近是否有全量 collect 不在 chunk 循环内。

> **R105** — 禁止 Python dict 存 137 万用户
> **规则**：禁止用 Python dict/set 存储全量用户的数据。
> **原因**：Python dict 的 per-entry 开销 ~72 bytes，137 万条目 ≈ 100MB+ 纯字典开销。
> **正确**：Polars DataFrame + join 操作。
> **检测**：`grep -rn "{}\|dict()\|set()" src/` 审查是否有遍历 all_users 构造 dict。

> **R106** — 禁止 list-of-tuples 构建 DataFrame
> **规则**：禁止用 `pl.DataFrame([(a,b), (c,d), ...])` 从 list-of-tuples 构建。
> **原因**：Python tuple 对象开销巨大，百万行 → OOM。
> **正确**：numpy columnar arrays → pl.DataFrame。
> **检测**：`grep -rn "pl\.DataFrame(\[" src/` 必须返回空（除非 schema 初始化）。

> **R107** — 禁止累积 chunk 结果到 list
> **规则**：禁止在分块循环中将 chunk 结果 `append` 到 Python list。
> **原因**：累积 137 万用户的结果到 list → ~2GB Python 对象开销。
> **正确**：每块写临时 parquet，最后 concat。
> **检测**：审查 `_predict_loop` 和 `build()` 中是否有跨 chunk 的 `.append()`。

> **R108** — 禁止字符串列 to_list() 后传给 Polars
> **规则**：禁止将 Python string list 传入 Polars 构造列。
> **原因**：Python string 在 Polars 中需要重新编码为 Arrow 格式，双倍内存。
> **正确**：直接传 categorical encoding。
> **检测**：`grep -rn "to_list()" src/` 审查是否将结果用于构造新的 Polars 列。

## P0 — 确定性约束

> **R109** — 热路径禁止 streaming=True
> **规则**：Polars 1.41.2 `collect(streaming=True)` 的哈希 join 每次返回不同行值。热路径（`build_pair_features` 及所有预测相关代码）MUST 使用 `collect()`。
> **原因**：非确定性导致特征值每次不同 → 模型预测不一致 → 指标不可复现。
> **例外**：`_precompute()` 中的 streaming 不受影响（单次执行后写入 parquet，后续只读）。
> **检测**：`grep -rn "streaming=True" src/hm_recommender/features.py` 仅可在 `_precompute` 方法中。

## P1 — 推荐模式（违反不导致 OOM 但应避免）

> **R110** — 大数组排序用 memmap + argsort（避免 lexsort OOM）
> **规则**：对 3 个以上百万级数组做多键排序时，禁止直接用 `np.lexsort`（需同时加载所有数组到内存 → 3-5× 峰值）。正确做法：
> 1. `np.argsort(uid, kind='stable')` 单键排序，结果索引存 memmap
> 2. 按 uid 分组边界循环，组内 `np.lexsort((aid, -score))` 小数组排序
> 3. 多通道并行时用 `threading.Lock()` 串行化排序阶段，避免内存峰值叠加
> **原因**：`apply_reranker.py` 实测：8 通道并行 lexsort → 15+ GB OOM；argsort + SORT_LOCK → 峰值 < 4 GB。
> **检测**：审查 `np.lexsort` 调用上下文，确认输入数组行数 < 10M 或已分块。

> **R111** — user_id MUST 使用 Int32
> **规则**：全管线 user_id 统一使用 Int32（0-based sequential code）。转换入口：`convert_user_id.py`（从 customers.csv 生成映射）。所有下游代码（fusion/training/features/pipeline）MUST 以 int 操作 user_id。
> **原因**：Utf8 user_id 在 137M 行 parquet 中占额外 40+ bytes/行，字符串 join/sort 消耗 3-5× 内存。Int32 固定 4 bytes/行，且 numpy 原生支持。
> **检测**：`grep -rn "pl.Utf8.*customer_id\|str(uid)" src/hm_recommender/` 审查是否有残留字符串转换。
