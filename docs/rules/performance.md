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

> **R109** — 全局禁止 streaming=True
> **规则**：Polars 1.41.2 `collect(streaming=True)` 的哈希 join/group_by 产生非确定性且**可能错误**的结果（重复行、聚合值偏差）。`src/hm_recommender/` 下所有代码 MUST 使用 `collect()`。
> **原因**：非确定性不只是"每次结果不同"——单次执行也可能产生**逻辑错误**（如 group_by 输出重复 key）。`_precompute()` 若产生重复行，写入 parquet 后会永久污染 Feature Store，导致 downstream join 爆炸（实测：customer_id=0 被重复 154,387 次 → build_pair_features 4600 万行 → segfault）。
> **检测**：`grep -rn "streaming=True" src/hm_recommender/` 必须返回空（零例外）。
> **防御**：`prepare_features.py` 完成后 MUST 验证 Feature Store 输出无重复 customer_id（见下 R109a）。

> **R109a** — Feature Store 输出完整性验证
> **规则**：`prepare_features.py` 完成后 MUST 验证：
> 1. `user_stats.parquet` / `user_feat.parquet` 中 `customer_id` 无重复：`df["customer_id"].is_duplicated().sum() == 0`
> 2. 行数 ≤ customers 表行数（不允许超出）
> 3. `load_precomputed()` MUST 对 `user_stats` / `user_feat` 执行 `.unique(subset=["customer_id"])` 作为最后防线
> **原因**：streaming 或其他 Polars bug 可能产生重复 key，污染 Feature Store 后 downstream join 爆炸。R109 的防御实现。

## P1 — 推荐模式（违反不导致 OOM 但应避免）

> **R110** — 大数组排序用 memmap + argsort（避免 lexsort OOM）
> **规则**：对 3 个以上百万级数组做多键排序时，禁止直接用 `np.lexsort`（需同时加载所有数组到内存 → 3-5× 峰值）。正确做法：
> 1. `np.argsort(uid, kind='stable')` 单键排序，结果索引存 memmap
> 2. 按 uid 分组边界循环，组内 `np.lexsort((aid, -score))` 小数组排序
> 3. 多通道并行时用 `threading.Lock()` 串行化排序阶段，避免内存峰值叠加
> **原因**：`apply_reranker.py` 实测：8 通道并行 lexsort → 15+ GB OOM；argsort + SORT_LOCK → 峰值 < 4 GB。
> **检测**：审查 `np.lexsort` 调用上下文，确认输入数组行数 < 10M 或已分块。

> **R111** — user_id MUST 使用 Int32
> **规则**：全管线 user_id 统一使用 Int32（0-based sequential code）。转换入口：数据加载时通过 `build_user_id_mapping()` + `convert_customer_ids()` 一次性完成。所有下游代码 MUST 以 int 操作 user_id。
> **原因**：Utf8 user_id 在 137M 行 parquet 中占额外 40+ bytes/行，字符串 join/sort 消耗 3-5× 内存。Int32 固定 4 bytes/行，且 numpy 原生支持。
> **检测**：`grep -rn "pl.Utf8.*customer_id\|str(uid)" src/hm_recommender/` 审查是否有残留字符串转换。

> **R112** — Feature Store 读写文件名一致性
> **规则**：`_write_large_tables()` 写入的 parquet 文件名 MUST 与 `load_precomputed()` 读取的文件名完全一致。新增表或改名时 MUST 同步修改读写两端。
> **原因**：`cust_profile.parquet`（写入端）vs `cust_profile_lookups.parquet`（读取端）不一致 → `_cust_profile_df=None` → `user_Active` 等 6 列缺失 → 特征静默丢失 → predict 崩溃。
> **正确**：使用常量定义文件名，两端引用同一常量。或至少在一个方法内同时定义读写路径。
> **检测**：`grep -n "\.parquet" features.py | grep -E "write|cust_profile|lookups"` 人工校验成对出现。

> **R113** — 禁止 list 列 iter_rows 转为全量 Python dict（R105 强化特例）
> **规则**：禁止对含 `list[Int32]` 等嵌套类型的 parquet 做 `iter_rows(named=True)` 后存入全量 Python dict。
> **原因**：1.37M 用户 × 300 候选 = 4 亿 Python int 对象 ≈ 11GB。加载耗时 71s + 内存爆炸。每个 Python int 28 bytes，而 Polars Int32 仅 4 bytes。
> **正确**：保持惰性扫描 `pl.scan_parquet().filter().collect()` 按 chunk 查询。如需索引，用 Polars `group_by` 或 `partition_by`。
> **检测**：`grep -rn "iter_rows.*named.*True" src/` 审查是否将结果存入全量 dict/set（跨 chunk 累积）。

> **R115** — Parquet MUST 按查询键排序以保证 predicate pushdown
> **规则**：用于 `is_in()` 或范围过滤的 parquet 文件 MUST 在写入时按查询键排序。所有通道 parquet (`{ch}.parquet`, `{ch}_reranked.parquet`) MUST 按 `["user_id", "rank"]` 排序；融合缓存 (`recall_cands.parquet`, `recall_meta.parquet`) MUST 按 `customer_id` 排序。
> **原因**：未排序的 parquet 上做 `is_in(large_set)` 无法利用 row group min/max 统计做 predicate pushdown，每 chunk 全表扫描 400M 行 → 通道读取 30-50s/chunk。排序后范围过滤只读 ~3.7% row group → 1-2s/channel。`apply_reranker.py` 产出的 `_reranked.parquet` 已是排序的（lexsort by uid），但 `run_recall.py` 产出的原始通道 parquet 需通过 `save_channel_cache_streaming()` 写入时加 `.sort(["user_id", "rank"])`。
> **检测**：`grep -rn "sink_parquet" scripts/recall_channels/_base.py` 确认有 `.sort()` 前缀。
> **一次性迁移**：`scripts/sort_channels.py --full` 和 `scripts/sort_reranked.py` 可对已有 parquet 原地排序。

> **R116** — 融合范围过滤替代 is_in()
> **规则**：`fusion.py --full` 和 `rerank_fuse.py` Phase 2 中，对已排序的 parquet 做用户查询时 MUST 使用范围过滤 `(user_id >= min) & (user_id <= max)` 而非 `is_in(set)`。chunk 用户 MUST 按排序顺序切片（`all_users[ci:ci+CHUNK]`）。
> **原因**：`is_in(50000_set)` 逐行哈希判定，无视 row group 统计 → 全表扫描。范围过滤利用 row group min/max 跳过 96%+ row group → 1-2s vs 30-50s。前提：parquet 已按 R115 排序。
> **检测**：审查 `fusion.py` 和 `rerank_fuse.py` 全量路径是否使用 `recall_range()` 或 `recall_range_df()`（含范围过滤）而非 `is_in()`。

> **R117** — 融合 RRF 禁止单次 group_by 100M+ 行
> **规则**：`fusion.py` 或 `rerank_fuse.py` 做 RRF 融合时，禁止对 100M+ 行 DataFrame 做单次 `group_by(["user_id", "article_id"])`。MUST 先按 user_id 分 4 区，各区分开 group_by 后 concat 结果。
> **原因**：8 通道 × 50K 用户 × budget=300 = 101M 行。单次 group_by 哈希 101M 行 → 5+ 分钟无响应（疑似卡死）。4 分区各 ~25M 行 → 每区 5-10s → 总计 20-40s。`recall_range()` 内部 group_by 仅按 user_id（50K 组），规模可控。
> **检测**：审查 `fusion.py` full 模式是否有 4 分区循环 + `group_by`。`rerank_fuse.py` Phase 2 同理。

> **R114** — Polars list.eval 禁止 cast 类型转换
> **规则**：`list.eval(pl.element().cast(...))` 在 Polars 1.41.2 不支持，抛出 `InvalidOperationError`。MUST 在 `implode()` 之前完成列级类型转换和格式化。
> **原因**：`list.eval` 内 `cast(Int32, Utf8)` 失败，即使通过 Int64 中转也不行。
> **正确**：`.cast(pl.Utf8).str.pad_start(10, "0").implode().list.join(" ")` 替代 `implode().list.eval(cast(...).pad_start(...)).list.join(" ")`。
> **检测**：`grep -rn "list\.eval.*cast" src/` 必须返回空。
