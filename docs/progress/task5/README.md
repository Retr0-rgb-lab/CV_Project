# Task 5 — 本地应用

课程要求：Local Application

## 记录清单

- [x] 应用形态与技术栈
- [x] 启动与使用说明
- [x] 加载的 checkpoint 与所用阈值/置信度设置（须与评测一致）
- [x] 带框图与变化列表的展示效果

## 记录

<!-- 在此按 <日期>-<主题>.md 追加记录文件，并在此列表出 -->

| 日期 | 主题 | 文件 | 结论摘要 |
| --- | --- | --- | --- |
| 2026-12-05 | **本地应用：Next.js + FastAPI** | [2026-12-05-本地应用Nextjs与FastAPI.md](2026-12-05-本地应用Nextjs与FastAPI.md) | 前端 Next.js 15.5.29 + React 19 + TS + Tailwind，后端 FastAPI + uvicorn；**状态判定复用 `tools/eval_states.py` 的冻结规则未重写**。加载 `final_model/best.pt`（我们微调的 YOLOv8n，分层 lr），阈值 app_conf 0.25 / τ 0.03 / imgsz 1280 / conf 0.001 / iou 0.7，**启动时自动与评测脚本比对，不一致则拒绝启动**（实测返回 `[]`）。界面：参数面板 + SVG 带框图 + 按状态分组的变化列表，点行高亮、勾选看低置信候选。用 `G1_P10` 端到端验证 **3/3 与 GT 一致**且与 Task 4 成功案例 A 数值逐位相同。过程中修掉 3 个 bug（FastAPI `UploadFile` 作用域、框坐标 viewBox 错位、高亮与 showAll 优先级）。**范围决定：不做三人模型对比**（另两方未交付，且属整合阶段）。性能坑：`/mnt/e` NTFS 上 `npm install` >600s 超时、首页 170s，搬 ext4 后 25s / 4.2s，故 `app/start.sh` 同步源码到 ext4 再启动 |
