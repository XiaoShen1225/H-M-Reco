# 规范索引

## 速查：你在做什么 → 读哪个文件

| 场景 | 文件 |
|------|------|
| 处理数据/缓存/parquet/存储 | `data-integrity.md` |
| 优化性能/内存/热路径 | `performance.md` |
| 修改通道/特征/训练/融合 | `code-patterns.md` |
| 性能优化/基准测试/重构管线 | `code-patterns.md` §R209 (六步法) |
| user_id 类型相关/断点续传模式 | `code-patterns.md` + `performance.md` |
| 概念/架构/基线有疑问 | `../SPECIFICATION.md` |
| 所有已启用通道定义 | `../SPECIFICATION.md` §5 |

## 文件→域映射

| 文件 | 域 | 规则数 | P0 数 |
|------|-----|--------|-------|
| `data-integrity.md` | 数据完整性 | 4 | 4 |
| `performance.md` | 性能约束 | 11 | 9 |
| `code-patterns.md` | 编码模式 | 7 | 2 |

## 新增规则流程

1. 确定规则属于哪个域（data-integrity / performance / code-patterns）
2. 追加到对应文件末尾（P0 规则在前，P1/P2 在后）
3. 如有新的触发场景，更新本 INDEX.md 的速查表
4. P0 规则 MUST 同步更新 `../CLAUDE.md` 摘要
