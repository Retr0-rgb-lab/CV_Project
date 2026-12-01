# 数据来源与处理溯源

原始数据压缩包已从工作区移除（内容全部并入 `data/`，逐字节校验一致）。
本文件记录每个组的来源、处理步骤与剔除依据。

## 各组来源

| 组 | 来源 | 原始导出 | 分辨率 | 相机 |
| --- | --- | --- | --- | --- |
| G1–G5 | 本人拍摄 | Roboflow `CV_Project` 项目（`CV_Project.yolov8.zip`） | 4032×3024 | 固定 |
| HK | 组员（huakun） | Roboflow `ddpos/cv-group-project`，手工整理为 `pairs/*.json` | 5780×4352 / 4080×3072 | 两台设备混拍 |
| G6–G10 | 组员（ck） | Roboflow `-inwhq/tabletop-object-detection-b78eh` | 4624×3472 | 固定 |

已移除的压缩包及体积：

| 文件 | 体积 | 内容 | 去向 |
| --- | --- | --- | --- |
| `CV_Project.yolov8.zip` | 58 MB | G1–G5 Roboflow 导出 | 已并入 `data/`，逐字节校验一致 |
| `haoran_data.zip` | 272 MB | G1–G5 手工整理版 | 同上（与上者逐字节一致） |
| `hh_data.zip` | 777 MB | G1–G5 + 组员 original 117 张 + pairs/*.json + metadata | G1–G5 已并入；`original` 导入为 HK 组；**pairs/*.json 与 metadata/*.json 已保留到 `analysis/`** |
| `huakun_data.zip` | 554 MB | 组员 Roboflow 原始导出 | 同一批像素，已并入 HK 组 |
| `ck_data.zip` | 176 MB | G6–G10 Roboflow 导出 | 已并入 `data/`，100/100 逐字节一致 |

保留的溯源材料：

| 路径 | 内容 |
| --- | --- |
| `analysis/pairs_source/*.json` | 组员整合包的 225 份 pair 原始记录（HK 配对的唯一原始依据） |
| `analysis/metadata/*.json` | 组合并溯源与采样扩表记录 |
| `analysis/rename_map.csv` | 原图名 ↔ 现名映射 |
| `analysis/excluded_pairs.csv` | 换设备对清单 |
| `analysis/hand_excluded_pairs.csv` | 手入镜帧清单 |
| `analysis/group_jitter.csv` | 各组标注抖动指标 |
| `analysis/handscan_all.json` | 全部 274 帧的手部筛查明细 |

## 处理流程

```
Roboflow 导出 / 整理包
   │
   ├─ tools/merge_roboflow.py      合并(去 hash 后缀 / 类别名重映射 / 对齐核验)
   ├─ tools/import_paired_dataset.py  从滑窗链挑不重叠子集(仅 HK 用过)
   ├─ tools/derive_collection_log.py  由标注框反推"物理上动了什么"
   ├─ tools/scan_hands.py           手入镜逐帧筛查(YOLO person)
   ├─ tools/measure_camera_shift.py  背景配准测相机位移(结论: ck 是周期性图案误判)
   ├─ tools/make_splits.py          按 capture group 切分 + 覆盖/冲突/质量校验
   ├─ tools/build_labels.py         派生 YOLO 标签 / pair 表 / 事件表
   └─ tools/render_annotations.py   渲染带框图与 before|after 对照图
```

## 剔除记录

| 类别 | 数量 | 依据 | 清单 |
| --- | --- | --- | --- |
| 换设备拍摄 | 17 对 | before/after 分辨率与机位同时改变，违反固定相机要求 | `analysis/excluded_pairs.csv` |
| 手入镜 | 12 对（16 帧） | 违反 "avoid identifiable people" | `analysis/hand_excluded_pairs.csv` |
| 标注抖动过大 | 5 组（G6–G10） | 同物体在两图间框位置差 45–73px，事件 GT 不可靠 → 只用于检测器训练 | `analysis/group_jitter.csv` |

## 重新获取原始数据

若需要原始包，向三位组员索取对应的 Roboflow 导出（G1–G5 用 `CV_Project` 项目，
HK 用 `ddpos/cv-group-project`，G6–G10 用 `-inwhq/tabletop-object-detection-b78eh`）。
合并脚本对导出格式是幂等的，重新导出后直接覆盖 `data/images/<组>/` 与 `data/labels/<组>/` 即可。
