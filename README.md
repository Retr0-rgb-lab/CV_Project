# DeskCheck — COMP4423 计算机视觉小组项目

对比同一张桌子的前后两张照片，报告物体变化（新增 / 移除 / 移动 / 不变）。

- 需求原文：[`docs/Group Project - requirements COMP4423_202627S1.pdf`](docs/Group%20Project%20-%20requirements%20COMP4423_202627S1.pdf)
- 截止时间：2026-12-11 23:59 HKT

## 工作区结构

| 目录 | 内容 | 性质 |
| --- | --- | --- |
| `docs/` | 课程下发的需求 PDF | 原始资料 |
| `PROVENANCE.md` | 各组数据来源、处理流程、剔除依据 | 溯源文档 |
| `data/` | **主数据目录**：`data/images/<组>/*.jpg` + `data/labels/<组>/*.txt` | 原始数据 + 人工标注 |
| `docs/plans/` | 规则文档、拍摄计划、数据审核报告、格式规范 | 交付文档 |
| `annotations/` | 由标签派生的 pair 表 / 事件表 | 派生产物 |
| `figures/pairs/` | before\|after 对照图（类别框 + 对应关系连线 + 状态） | 派生产物 |
| `splits/` | train/val/test 图像清单 | 派生产物 |
| `analysis/` | 阈值标定图与数值、审核证据图 | 交付数据 |
| `tools/` | 合并 / 建标签 / 渲染 / 测量脚本 | 可复用管线 |
| `models/` | COCO 预训练权重（Task 2 的 baseline 对比用） | 备查 |

`data/` 与 `docs/` 不要改动。其余内容都能用 `tools/` 里的脚本重新生成。

## 关键文档

| 文件 | 说明 |
| --- | --- |
| [`docs/plans/final-project-scope-2026-11-19.md`](docs/docs/plans/final-project-scope-2026-11-19.md) | **状态定义与移动规则的唯一依据**。四种状态、归一化移动度 d、阈值 τ = 0.03、坐标约定、阈值决策记录 |
| [`docs/plans/data-format-spec.md`](docs/docs/plans/data-format-spec.md) | 训练输入/输出格式规范：框是唯一真源，其余全部派生 |
| [`docs/plans/data-capture-plan-2026-11-23.md`](docs/docs/plans/data-capture-plan-2026-11-23.md) | 拍摄方案：每组的数量、具体摆设、每对拍什么、位移幅度 |
| [`docs/plans/dataset-review-2026-11-23.md`](docs/docs/plans/dataset-review-2026-11-23.md) | 数据审核结论、阈值标定过程、状态分布、遗留问题 |

## 规则速查

```
d = sqrt((x_b - x_a)² + (y_b - y_a)²) / sqrt(W² + H²)
移动 ⟺ d > τ        (τ = 0.03，4032×3024 下 = 151 px)
```

- 框中心必须映射回**原图像素坐标**后再算 d
- 新增 / 移除 / 移动 记为 change，不变 记为 no-change
- 状态由脚本从人工标注框生成，人工只标框、类别、对应关系
- **原地旋转不算移动**（框中心未位移即判"不变"）

## 数据现状

| 组 | split | 图像 | 标注 | 状态 |
| --- | --- | --- | --- | --- |
| G1–G5 | 混合 | 100 | 100 | ✅ 人工标注已合并（Roboflow 导出，2026-11-26） |

| HK | 多组 | 50 | 50 | ✅ 组员数据；从滑窗链导出，剔除换设备对与手入镜对 |
| G6–G10 | train | 100 | 100 | ✅ 组员 ck 数据；标注抖动大，只用于检测器训练 |

- 全部 4032×3024，组内第 1 张 = before，第 2 张 = after
- **G1–G5 全部出自同一张桌子、同一台 LEGION 笔记本**（比对贴纸布局确认），组间变化的是机位、光照、摆法、背景
- 15 个 capture group 实际只对应 **3 张桌子**（每位成员各一张）
- 当前切分 **74/25/26 对 = 59/20/21**，按 capture group 整体切，三个 split 均 6/6 类 + 4/4 状态、零图像冲突
- 已剔除：HK 组 17 对换设备拍摄（分辨率+机位同时变）+ 12 对手入镜
- **G6–G10（ck）标注抖动大（45–73px），事件 GT 不可靠 → 强制只进 train，不参与阈值标定**（`analysis/group_jitter.csv`）
- 第三位成员的数据到齐后需重切

## 类别

标注工具（Roboflow）里的类别名与本项目一致：

| id | 标注名 | 报告用名 |
| --- | --- | --- |
| 0 | bottle | 水杯（马克杯） |
| 1 | calculator | 计算器 |
| 2 | keyboard | 键盘 |
| 3 | laptop | 电脑 |
| 4 | mouse | 鼠标 |
| 5 | pen | 笔 |

## 标注流水线

```bash
# 1. 合并 Roboflow 导出（自动去 hash、按类别名重映射 id、核对 before/after 对齐）
python3 tools/merge_roboflow.py CV_Project.yolov8.zip --apply

# 2. 由标签派生 pair 表 / 事件表 / 切分 / data.yaml
python3 tools/build_labels.py

# 3. 渲染带框图与 pair 对照图
python3 tools/render_annotations.py --data data --out .
```

合并工具会做四件事，缺一不可：

1. 读 `data.yaml` 按**类别名**（不是 id）映射，标注工具改名不会打乱 id
2. 去掉 Roboflow 的 `_jpg.rf.<hash>` 后缀，还原规范文件名
3. 校验导出图与 `data/images/` 下的原图**字节一致**（确认标注画在同一份像素上）
4. 逐对核验 before/after 对齐：配对完整性 + 每个匹配类别的 d 与阈值判定

## 打包数据集

```bash
python3 tools/build_dataset_zip.py --data data --out dist
```
