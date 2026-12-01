# Task 2 — 检测器训练

课程要求：Training a Deep Learning Model

## 记录清单

- [x] 模型选型与基线对比（COCO 预训练 baseline 的 mAP）
- [x] 超参数记录（架构、输入分辨率、增强、冻结层、优化器、学习率、batch size、训练时长）
- [x] 训练日志与曲线、checkpoint 选择依据
- [x] 依赖版本与环境记录
- [ ] 每位成员的独立训练记录（模型与配置不互相覆盖）

## 记录

<!-- 在此按 <日期>-<主题>.md 追加记录文件，并在此列表出 -->

| 日期 | 主题 | 文件 | 结论摘要 |
| --- | --- | --- | --- |
| 2026-12-01 | 模型选型与 baseline 对照（调研） | [2026-12-01-模型选型与baseline对照.md](2026-12-01-模型选型与baseline对照.md) | YOLO26 已核实存在（2026-01 发布）；主线选 YOLO26n/s；COCO 零样本仅覆盖 4/6 类；mAP 报 conf 固定 0.001、应用阈值在 val 上冻结；版本统一钉 **`ultralytics==8.4.224`**（调研时 PyPI 最新为 8.4.222，实际训练环境为 8.4.224，以 8.4.224 为准） |
| 2026-12-01 | 训练环境打通与数据修复（实测） | [2026-12-01-训练环境打通与数据修复.md](2026-12-01-训练环境打通与数据修复.md) | 修掉 splits 相对路径导致 **148 张全部 corrupt** 的 blocker；去除 ck 的 567 个同类重复框（IoU 中位 0.987）；RTX 4060 + torch 2.11+cu128 实测 yolov8n 单 epoch 16 秒、mAP50 0.627 |
| 2026-12-01 | **训练方案定稿** | [2026-12-01-训练方案定稿.md](2026-12-01-训练方案定稿.md) | 基线 yolov8n；**imgsz=1280 由 τ 预算决定而非 mAP**（τ 折算 0.0375×imgsz，笔短边 94px vs 预算 48px）；两阶段微调（freeze=10 后全解冻）；`nbs=16` 修正梯度累积欠拟合；mosaic/fliplr/translate 全关 |
| 2026-12-01 | 训练执行计划（已被定稿取代） | [2026-12-01-训练执行计划.md](2026-12-01-训练执行计划.md) | 共同基线配方（yolov8n/imgsz 1280/mosaic=0/freeze=10/SGD）+ 分工边界 + 实验矩阵（B0/B1 共享，消融各自）+ 统一评测口径 + 两周时间线；开训前有三个前置决策 |
| 2026-12-01 | 主动学习与模型辅助标注质检（调研） | [2026-12-01-主动学习与标注质检方案.md](2026-12-01-主动学习与标注质检方案.md) | G6–G10 的 45–73px 错位使 30/553 个静态物体的人工 d>τ（状态被标注噪声翻转）；配准证据显示多为相机移动而非画框歪；100 张图有"同图同类双框"需合并；先做 QC 再做 AL；AL 一轮预算 40 张、QC 预算 25 对；落地 `tools/select_for_labeling.py` + `tools/qc_annotations.py` |
| 2026-12-01 | **训练崩溃诊断与 Colab 方案** | [2026-12-01-训练崩溃诊断与Colab方案.md](2026-12-01-训练崩溃诊断与Colab方案.md) | 定位**两条独立根因**：①WSL2 内存上限 8GB 与 Xwayland 共享，`workers=6`+`cache=ram` 触发写时复制 → MemAvailable 跌到 0.20GB、swap 归零 → `Xwayland: page allocation failure` → 终端整机死机；②Python 3.14 默认 multiprocessing 改 `forkserver`，torch DataLoader worker 起不来 → `ConnectionResetError`。修复：`workers=0`、强制 `fork`、数据搬 ext4（读速 43→886 MB/s）、新增 `tools/train_detached.py` 看门狗启动器。修复后峰值 5.75GB、swap 不动、基线约 15–30 分钟 → **基线不必上 Colab**，Colab 留给并行消融。另发现 B0 零样本存档 AP 大了 101 倍（`compute_ap` 漏除 101），需重跑 |
| 2026-12-01 | **基线训练结果（首份真实结果）** | [2026-12-01-基线训练结果.md](2026-12-01-基线训练结果.md) | yolov8n 两阶段跑通：stage1 30ep/171s、stage2 因 `patience=20` 在 50ep 提前停止（最佳 epoch 30）。val **AP50 0.9980 / AP50-95 0.9201**，test **AP50 0.9543 / AP50-95 0.8991**，recall@0.25 分别为 0.9844 / 0.9558。**中心误差 p95 0.0053（τ=0.03 的 5.7 倍裕度），超 τ 占比 0%** → 状态判定的定位前提成立，imgsz=1280 的决策得到验证。B0 零样本对照 val 0.6111 / test 0.5714；计算器与笔 COCO 无此类，微调后净增；零样本 @640 的电脑 AP50 仅 0.0924、@1280 升到 0.8949，直接支持"imgsz 必须 1280"。踩坑：看门狗阈值 2000MB 误杀评测阶段，已降到 1200MB 并新增 `tools/build_manifest.py` 补档案 |
| 2026-12-01 | **YOLOv8 架构拆解与微调旋钮** | [2026-12-01-YOLOv8架构拆解与微调旋钮.md](2026-12-01-YOLOv8架构拆解与微调旋钮.md) | 23 个顶层模块实测拆分：backbone(model.0–9) 1.27M/40.2%、neck(model.10–21) 0.98M/31.1%、head(model.22 Detect) 0.90M/28.4%。划分依据 = yaml 结构边界 + 预训练来源不同(head 分类分支随机初始化) + 关键部件分布(DFL 在 head)。旋钮清单按影响排序；`imgsz` 可由 τ 预算推导，其余（分层 lr 倍率、分组 wd、损失权重、容量）**只能靠实验**。组员决定：G6–G10 维持"相机移动"不做复核；① 统一 lr 全量微调作为三方案第一档；分层倍率按原文骨干 0.1×、neck/head 1.0×。实现见 `tools/train_layerwise.py`（覆盖 build_optimizer，warmup 按 `param_group` 标签判定故无 bias-lr 陷阱），并内置 `lr_by_group.csv` 回调**实测**各组 lr 曲线 |


