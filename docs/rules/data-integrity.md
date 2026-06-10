# 数据完整性规则

## P0 — 违反导致全部评估指标无效

> **R001** — 双缓存隔离
> **规则**：eval 脚本 MUST 只读 `output/cache/`；full 脚本 MUST 只读 `output/cache_full/`。两者永远不可交叉。
> **原因**：交叉使用导致数据泄漏。repurchase 通道 UserIndex 含验证周商品 → Recall 虚高 ~99%。item2vec 验证周共现污染向量 → Recall 虚高 +16pp。
> **检测**：`grep -rn "cache_full" scripts/eval_channels.py scripts/tune_recall.py scripts/validate.py scripts/ab_sample.py scripts/feat_shap_audit.py` 必须返回空。

> **R002** — eval 脚本禁止 full=True
> **规则**：`eval_channels.py`、`tune_recall.py`、`validate.py`、`ab_sample.py`、`feat_shap_audit.py`、`rerank_eval.py` 禁止使用 `full=True`。
> **原因**：这些脚本的 `full=True` 模式会读 `cache_full/`，造成泄漏。
> **检测**：`grep -rn "full=True\|full = True" scripts/eval_channels.py scripts/tune_recall.py scripts/validate.py scripts/ab_sample.py scripts/feat_shap_audit.py scripts/recall_channels/rerank_eval.py` 必须返回空。

> **R003** — cache_full 使用白名单
> **规则**：`cache_full/` 仅用于以下脚本：`predict.py --full`、`fusion.py --full`、`run_recall.py --full`、`train.py --full`、`prepare_features.py --full`、`convert_user_id.py --full --all`、`apply_reranker.py --full --all`。
> **原因**：其他任何脚本使用 cache_full 都会污染 eval 指标。
> **检测**：`grep -rn "cache_full" scripts/` 的结果必须仅包含上述白名单脚本。

> **R004** — 通道变更后 MUST 重建缓存
> **规则**：修改任何通道召回逻辑后，MUST 先重建 eval 缓存再评估。不可用旧缓存评估新代码。
> **原因**：通道代码变更后，旧缓存仍包含旧的召回结果，指标不反映实际效果。
> **检测**：检查缓存文件的 mtime 是否晚于通道源文件的 mtime。
