# 训练输入/输出格式规范

确定日期：2026-11-24
适用范围：检测器训练（Task 2）、事件推理（Task 3）、评测（Task 4）、应用（Task 5）

---

## 一、课程要求逐条对照

| 规范原文 | 位置 | 对格式的要求 |
| --- | --- | --- |
| "Annotate bounding boxes and class labels in both images." | Task 1 | **每张图**都要有框 + 类别标签 → YOLO 格式 `.txt` |
| "Record a pair ID, a capture-group ID, object correspondences, and ground-truth change statuses." | Task 1 | pair 级记录：pair_id、capture_group_id、**对应关系**、状态 |
| "Submit the split manifest, annotations, and any conversion scripts." | Task 1 | 切分清单 + 标注 + 转换脚本 |
| "train or fine-tune it for all selected target classes" | Task 2 | 检测器 = 6 类目标检测 |
| "Instance segmentation is also permitted if you provide bounding boxes for the common event evaluation." | Task 2 | **框是通用货币**，实例分割也要额外提供框 |
| "Each record must identify the image pair, object class, your predicted status, and the relevant before and/or after bounding boxes. For matched objects, record the correspondence and the measurements or evidence used by your rule." | Task 3 | 事件记录必须含：pair、类别、状态、before/after 框、**对应关系**、**判定依据(d)** |
| "report precision, recall, and F1 for every status ... plus macro-F1" | Task 4 | 状态级评测 → 需要事件记录表 |
| "for independently captured pairs labeled as no change ... report the proportion on which the system predicts at least one status indicating change" | Task 4 | **无变化的 pair 必须被显式记录**，否则这项无法算 |
| "Show successful examples, no-change pairs, and failure cases." | Task 4 | 需要**带框的可视化图** |
| "returns annotated detections and an object-level change list. Show correspondences and changes clearly." | Task 5 | 应用要输出带框图 + 物体级变化列表 |

**结论：带框的输出图是硬要求**（Task 4 展示、Task 5 应用），不是可选项。

---

## 二、核心设计：框是唯一真源

整个链路上**只有"框"需要人工产出**（或由检测器预测），其余全部由脚本派生：

```
                      annotations/boxes.json          ← 唯一真源
                     ┌──────────────────────┐
                     │  {图名: [{class,bbox}]} │
                     └──────────┬───────────┘
                                │
        ┌───────────────────────┼────────────────────────┐
        ▼                       ▼                        ▼
   labels/*.txt            events.csv/json          annotated/*.jpg
   (YOLO 训练标签)        (pair 级事件表)           (带框渲染图)
                                │                       
                                ▼                        ▼
                          splits/*.txt            figures/pairs/*.jpg
                          data.yaml              (before|after 对照图)
```

理由：规范要求 "Apply the same definitions to annotations, predictions, evaluation and application output"。
如果人工标注和模型预测走**两条不同的代码路径**，就必然出现"标注说移动、预测说不变"的口径分歧。
所以**同一个 schema、同一个脚本**，只是框的来源不同：

| 阶段 | 框从哪来 | 写到哪 |
| --- | --- | --- |
| 人工标注 | Label Studio / CVAT 导出 → `boxes.json` | `boxes.json` |
| 模型预测 | 检测器推理 → `boxes.json`（另一份） | `predictions.json` |

下游（算 d、判状态、评测、渲染）代码完全复用。

---

## 三、文件清单

```
data/                              ← 主数据目录
├── images/<组>/<图>.jpg           原图（唯一像素真源）
└── labels/<组>/<图>.txt           YOLO 标签: <class_id> <cx> <cy> <w> <h>  (归一化 0-1)

annotations/                       ← 由标签派生
├── pairs.csv                     一行一个 pair, 无空单元格
├── events.csv                    一行一个物体事件
└── events.json                   同上, 机器可读

splits/
├── train.txt / val.txt / test.txt  YOLO 惯例: 每行一个图像相对路径
└── split.csv                     pair_id → split

annotated/<组>/<图>.jpg             带类别框的单图标注
figures/pairs/<pair>.jpg           before|after 并排 + 对应关系连线 + 状态
data.yaml                          YOLO 数据集配置
```

`data.yaml` 的 `path:` 指向 `data/`，切分清单里写 `images/<组>/<图>.jpg`，
ultralytics 会按 `images` → `labels` 自动映射到 `data/labels/<组>/<图>.txt`。

### 类别 ID 映射

| id | 标注名（Roboflow） | 报告用名 |
| --- | --- | --- |
| 0 | bottle | 水杯（马克杯） |
| 1 | calculator | 计算器 |
| 2 | keyboard | 键盘 |
| 3 | laptop | 电脑 |
| 4 | mouse | 鼠标 |
| 5 | pen | 笔 |

> 标注工具里水杯这一类叫 `bottle`。类别 id 固定为上表顺序，合并脚本按**类别名**而非 id 做映射，
> 所以在 Roboflow 里把 `bottle` 改名（如改成 `cup`）不会打乱已有标签。

---

## 四、为什么把 pair 表和事件表拆成两个文件

原来的扁平 CSV 有 8 行"空事件行"（8 个无变化的 pair）。问题在于：**读的人无法区分"这个 pair 没有事件"和"这一行没写完"**。

而且这 8 行**不能删** —— Task 4 明确要求评估"独立采集的无变化 pair 上，系统误报 change 的比例"，删掉就没有评估对象了。

拆成两个规范化表之后：

- `pairs.csv` —— 一行一个 pair，**零空单元格**，含 `n_events` / `changes` / `statuses` 汇总列
- `events.csv` —— 一行一个物体事件，只在有事件时出现

同时 `pairs.csv` 是 **pair → 图像** 的唯一索引，Task 1 要求的 "split manifest" 和 Task 3 要求的 "each record must identify the image pair" 都由它和 events 表共同满足。

---

## 五、事件记录字段（Task 3 的"record"）

| 字段 | 含义 | Task 3 对应要求 |
| --- | --- | --- |
| `pair_id` | G1_P05 | "identify the image pair" |
| `class` / `class_cn` | mouse / 鼠标 | "object class" |
| `status` | 移动 / 新增 / 移除 / 不变 | "your predicted status" |
| `is_change` | 是 / 否 | change 与 no-change 的映射 |
| `bbox_before` / `bbox_after` | [x1,y1,x2,y2] 像素 | "the relevant before and/or after bounding boxes" |
| `center_before` / `center_after` | 框中心 | 计算 d 的中间量 |
| `matched` | True / False | "record the correspondence" |
| `displacement_px` / `d` | 位移像素 / 归一化 | "the measurements or evidence used by your rule" |
| `above_tau` | True / False | 阈值判定结果 |

`status` 由脚本按冻结规则生成，**不手工修改**：
`moved` 且 `d > 0.03` → 移动；`moved` 且 `d ≤ 0.03` → 不变；其余按新增/移除。

---

## 六、人工标注工作流

**实际采用：Roboflow 手工标注 → 导出 YOLOv8 格式 → 合并进 `data/`。**

1. 在 Roboflow 上标框（6 类，before/after 都要标）
2. 导出 YOLOv8 格式，得到 `train/images/` + `train/labels/` + `data.yaml`
3. `python3 tools/merge_roboflow.py <导出.zip> --apply` 合并：
   - 读 `data.yaml` 按**类别名**映射到本项目规范 id
   - 去掉 Roboflow 的 `_jpg.rf.<hash>` 后缀，还原规范文件名
   - 校验导出图与 `data/images/` 原图**字节一致**
   - 逐对核验 before/after 对齐（配对完整性 + 每个匹配类别的 d 与阈值判定）
4. `python3 tools/build_labels.py` 生成 pair 表 / 事件表 / 切分 / data.yaml
5. `python3 tools/render_annotations.py` 渲染带框图与 pair 对照图

> 曾评估过 COCO 预训练模型自动预标注（COCO 覆盖 4 类，键盘几乎检不出、笔与计算器完全没有），
> 实测质量不足以省掉人工标注，已放弃，改为全人工。

---

## 七、检测器训练（Task 2）的输入输出

| 项 | 内容 |
| --- | --- |
| 输入 | `images/` + `labels/` + `data.yaml` |
| 模型 | YOLO 系列（本项目用 ultralytics） |
| 预训练权重 | COCO 预训练（需在报告中做 baseline 对比） |
| 需要的论证 | 架构、预训练权重、预处理、输入分辨率、增强、可训练层、优化器、学习率、batch size、训练时长 |
| 产物 | 配置文件、训练日志/曲线、选定 checkpoint、依赖版本 |
| 输入分辨率 | 原图 4032×3024 过大，建议训练用 imgsz=1280 并在报告中说明；评测时检测框需映射回原图坐标再算 d |

**关键约束**：移动判定用的是**原图像素坐标**下的框中心位移。检测器在 imgsz=1280 推理时，框要乘回 `4032/1280` 的缩放比再算 d —— 坐标映射错一步，d 就全错。
