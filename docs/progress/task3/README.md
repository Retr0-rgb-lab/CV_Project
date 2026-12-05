# Task 3 — 目标匹配与变化分析

课程要求：Object Matching and Change Analysis

## 记录清单

- [x] 置信度过滤、去重(NMS)、缺失检测的处理策略
- [x] 配对规则与对应关系记录
- [x] 状态判定实现与判定依据(d、τ)的记录
- [x] 预测侧结果文件格式（与标注侧同 schema 的 events 输出）

## 记录

<!-- 在此按 <日期>-<主题>.md 追加记录文件，并在此列表出 -->

| 日期 | 主题 | 文件 | 结论摘要 |
| --- | --- | --- | --- |
| 2026-12-04 | **目标匹配与预测侧事件表** | [2026-12-04-目标匹配与预测侧事件表.md](2026-12-04-目标匹配与预测侧事件表.md) | 前 3 条要求早有实现（`tools/eval_states.py`），本次补齐第 4 条：**预测侧 events 输出**（此前只有 27 列指标表，无逐事件记录）。新增 `tools/write_pred_events.py`，复用冻结规则输出 19 列 = `dataset_format.EVENT_COLUMNS`，与标注侧逐列对应；`--self-check` 用 YOLO 标签当预测，**PASS 682 行 × 18 列逐格一致**。产物 `pred_events_valtest.csv` 248/247/248 行（s0/s1/s2），凭空事件 0。verifier 审计 PASS，并按建议加固"预测 CSV 缺图时 exit 2 报错"（原先静默当成未检出会造假事件） |
