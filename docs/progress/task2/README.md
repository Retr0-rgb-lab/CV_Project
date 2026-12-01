# Task 2 — 检测器训练

课程要求：Training a Deep Learning Model

## 记录清单

- [x] 模型选型与基线对比（COCO 预训练 baseline 的 mAP）
- [ ] 超参数记录（架构、输入分辨率、增强、冻结层、优化器、学习率、batch size、训练时长）
- [ ] 训练日志与曲线、checkpoint 选择依据
- [x] 依赖版本与环境记录
- [ ] 每位成员的独立训练记录（模型与配置不互相覆盖）

## 记录

<!-- 在此按 <日期>-<主题>.md 追加记录文件，并在此列表出 -->

| 日期 | 主题 | 文件 | 结论摘要 |
| --- | --- | --- | --- |
| 2026-12-01 | 模型选型与 baseline 对照（调研） | [2026-12-01-模型选型与baseline对照.md](2026-12-01-模型选型与baseline对照.md) | YOLO26 已核实存在（2026-01 发布）；主线选 YOLO26n/s；COCO 零样本仅覆盖 4/6 类；mAP 报 conf 固定 0.001、应用阈值在 val 上冻结；钉死 `ultralytics==8.4.222` |
| 2026-12-01 | 训练环境打通与数据修复（实测） | [2026-12-01-训练环境打通与数据修复.md](2026-12-01-训练环境打通与数据修复.md) | 修掉 splits 相对路径导致 **148 张全部 corrupt** 的 blocker；去除 ck 的 567 个同类重复框（IoU 中位 0.987）；RTX 4060 + torch 2.11+cu128 实测 yolov8n 单 epoch 16 秒、mAP50 0.627 |
| 2026-12-01 | **训练方案定稿** | [2026-12-01-训练方案定稿.md](2026-12-01-训练方案定稿.md) | 基线 yolov8n；**imgsz=1280 由 τ 预算决定而非 mAP**（τ 折算 0.0375×imgsz，笔短边 94px vs 预算 48px）；两阶段微调（freeze=10 后全解冻）；`nbs=16` 修正梯度累积欠拟合；mosaic/fliplr/translate 全关 |
| 2026-12-01 | 训练执行计划（已被定稿取代） | [2026-12-01-训练执行计划.md](2026-12-01-训练执行计划.md) | 共同基线配方（yolov8n/imgsz 1280/mosaic=0/freeze=10/SGD）+ 分工边界 + 实验矩阵（B0/B1 共享，消融各自）+ 统一评测口径 + 两周时间线；开训前有三个前置决策 |
| 2026-12-01 | 主动学习与模型辅助标注质检（调研） | [2026-12-01-主动学习与标注质检方案.md](2026-12-01-主动学习与标注质检方案.md) | G6–G10 的 45–73px 错位使 30/553 个静态物体的人工 d>τ（状态被标注噪声翻转）；配准证据显示多为相机移动而非画框歪；100 张图有"同图同类双框"需合并；先做 QC 再做 AL；AL 一轮预算 40 张、QC 预算 25 对；落地 `tools/select_for_labeling.py` + `tools/qc_annotations.py` |
| 2026-12-01 | **训练崩溃诊断与 Colab 方案** | [2026-12-01-训练崩溃诊断与Colab方案.md](2026-12-01-训练崩溃诊断与Colab方案.md) | 定位**两条独立根因**：①WSL2 内存上限 8GB 与 Xwayland 共享，`workers=6`+`cache=ram` 触发写时复制 → MemAvailable 跌到 0.20GB、swap 归零 → `Xwayland: page allocation failure` → 终端整机死机；②Python 3.14 默认 multiprocessing 改 `forkserver`，torch DataLoader worker 起不来 → `ConnectionResetError`。修复：`workers=0`、强制 `fork`、数据搬 ext4（读速 43→886 MB/s）、新增 `tools/train_detached.py` 看门狗启动器。修复后峰值 5.75GB、swap 不动、基线约 15–30 分钟 → **基线不必上 Colab**，Colab 留给并行消融。另发现 B0 零样本存档 AP 大了 101 倍（`compute_ap` 漏除 101），需重跑 |

