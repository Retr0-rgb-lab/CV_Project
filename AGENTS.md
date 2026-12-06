# AGENTS.md

DeskCheck — COMP4423 计算机视觉小组项目。对比同一张桌子的前后两张照片，报告物体变化（新增 / 移除 / 移动 / 不变），含目标检测器、变化推理与本地应用。

## 核心规则（组内约定，优先级高于个人习惯）

1. **实验结果、数据、想法都要被记录。** 任何一次测量、跑批、排查、试错与结论都要落盘成文字，不能只留在对话里。数据本身（清单、统计、图表）也要存成机器可读的文件，不能只有截图。
2. **每个 Task 的过程记录在 `docs/progress/taskN/`**（Task 1–6 各一个目录，对应课程要求的六个 Task）。目录内按需放实验日志、结果表、图表、决策记录。文件名带日期与主题，便于回溯。
3. **分工模型：数据集共享 → 各自训练模型 → 共同的 Application → 三方方案对比与评估。** 三位成员共用同一份数据集与同一套状态规则，但各自训练自己的检测器；最后合成一个共用 Application，同时跑三人的模型做横向对比与评估。改动共享的部分（数据、规则、评测脚本）必须三人同步，改动个人部分（模型、训练配置）保持独立。

## 环境与命令

无标准 Python 清单文件，脚本直接用 `python3` 跑。

- 基础依赖（系统 Python 3.14）：`pip install numpy pillow matplotlib`
- 检测相关（独立 venv，避免污染系统）：`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` + `pip install ultralytics`
- 生成标签与清单：`python3 tools/build_labels.py`
- 切分并自检：`python3 tools/make_splits.py --apply`
- 数据集统计表（按 split 的对数/图数/每类实例/每状态事件）：`python3 tools/dataset_stats.py`
- 阈值标定：`python3 tools/calibrate_threshold.py`
- 渲染可视化：`python3 tools/render_annotations.py --data data --out .`
- 打包提交物：`python3 tools/build_dataset_zip.py --data data --out dist`
- 预测侧事件表（与标注侧同 schema）：`python3 tools/write_pred_events.py --pred-csv <preds_*.csv> --split val test`
  - `--self-check` 用 YOLO 标签当预测，要求与 `annotations/events.csv` 逐格一致（`deliberate` 列除外）
- change-only 与 no-change 分来源误报：`python3 tools/eval_change_only.py --results analysis/results/<臂>_<成员>`
  - 需要该臂已有 `pred_events_valtest.csv`（误报判定必须读预测侧事件表，读 `state_errors` 会把漏检误算成误报）
- 生成未去重训练标签镜像树：`python3 tools/make_raw_label_split.py`（输出 `~/deskcheck_raw/` 与 `splits/abl2_raw_train.txt`，供 `abl2_rawlabels` 对照使用）
- 串行跑第二轮消融矩阵：`bash tools/run_ablation2.sh`（内置内存门禁、产物校验与精简归档，单次只跑 1 个臂）
- 生成第二轮消融对比图与定性案例图：`python3 tools/figs/fig_ablation2.py`、`python3 tools/figs/fig_qualitative_cases.py`（输出至 `analysis/figures/`）
- 无 lint / typecheck / 单元测试框架；**"测试"= 跑 `make_splits.py` 的覆盖与冲突校验**，任何改动后必须重跑并确认：三个 split 均 6/6 类 + 4/4 状态、图像跨 split 冲突 0、比例约 60/20/20。

## 项目结构

- `data/` — 数据唯一真源：`images/<组>/*.jpg` + `labels/<组>/*.txt`（YOLO 格式）
- `annotations/` — 派生产物：`pairs.csv`（每对一行）、`events.csv`/`events.json`（每物体事件一行）、`collection_log.csv`（物理上动了什么）
- `splits/` — `train.txt`/`val.txt`/`test.txt`（图像相对路径）+ `split.csv`
- `analysis/` — 质检证据：剔除清单、标注抖动、手部筛查、阈值标定图
- `figures/pairs/` — before\|after 对照图（类别框 + 对应关系连线 + 状态）
- `docs/plans/` — 规则与方案文档（`final-project-scope-2026-11-19.md` 是状态规则的唯一依据）
- `docs/progress/taskN/` — 各 Task 的过程记录
- `tools/` — 管线脚本（合并 / 建标签 / 切分 / 标定 / 渲染 / 打包 / 训练 / 评测 / 对比），新增脚本需登记到本清单
- `models/` — COCO 预训练权重（Task 2 的 baseline 对比用）
- `dist/` — 提交包

## 不可动摇的不变量

改任何东西前先读 `docs/plans/final-project-scope-2026-11-19.md`，以下结论已冻结：

- **状态集合**：新增 / 移除 / 移动 / 不变。change = {新增, 移除, 移动}，no-change = {不变}
- **移动度**：`d = sqrt((x_b-x_a)² + (y_b-y_a)²) / sqrt(W²+H²)`，阈值 **τ = 0.03**
- **d 必须在归一化坐标下计算**（用每张图自身的尺寸换算像素）。把不同分辨率的框各自换算成像素再相减会把"坐标系不同"误判成"物体移动"
- **状态由脚本从标注框派生**，人工不手改标签；标注只画框、标类别、指明对应关系
- **类别 id 固定**：`bottle / calculator / keyboard / laptop / mouse / pen`（标注工具里 `bottle` 即水杯，`calcualtor` 是拼写错误，靠 `dataset_format.CLASS_ALIASES` 做名字级映射）
- **命名**：`{组}_P{两位序号}_{before|after}_{原名}.jpg`，文件名不得包含类别或状态（不得泄漏答案）
- **切分**：按 capture group 整体切；同一张图不得跨 split；每个 split 必须覆盖全部 6 类与 4 种状态；目标 60/20/20
- **标注抖动大的组只进 train**（其事件 GT 不可靠，仅用于检测器训练）

## 代码风格

- Python 3，标准库 + numpy + PIL；脚本用 `argparse`，`main()` 入口，全部从仓库根目录运行
- **代码里的一切人类可读文字一律用英文**：注释、docstring、`print`/日志输出、异常与错误消息、`--help` 说明、表格标题与列名。代码是共享资产，英文可读性与术语一致性优先
- **例外：`docs/` 下的文档、README、AGENTS.md 本身、以及代码中作为"数据值"的中文字符串**（如 `dataset_format.CLASS_CN` 的"水杯/计算器"、`events.csv` 的 `class_cn` 列）保持中文——这些是给人和报告读的，不是代码逻辑
- 每个脚本顶部写清用途、输入、输出
- 新脚本先跑 `--help` 自检；改动既有脚本后必须重跑 `make_splits.py --apply` 并检查校验输出
- 阈值、类别表、split 策略等共享常量一律放进 `tools/dataset_format.py`，不要散落在各脚本里
- 提交信息用中文或 conventional commits（commit message 不受英文代码文字规则约束）

## 安全与数据

- 不提交密钥、`.env`、个人身份信息
- 数据集已确认无 EXIF/GPS；新增图像须复查"手入镜"与"可识别人"（用 `tools/scan_hands.py`）
- 原始数据压缩包不留在工作区，内容并入 `data/` 后删除，来源记录在 `PROVENANCE.md`

## 个人报告（提交物，优先级高于写作习惯）

课程最终提交物只有两样：**一份个人报告**和**一份代码 zip**。`docs/progress/taskN/` 是过程材料，用来写报告，**不提交、不在报告正文里引用**。

写或改 `docs/progress/task6/Project_Report_*.tex` 时遵守：

1. **姓名只写全名。** 组员是 HUANG Haoran (24101322D)、HUANG Huakun (24101467D)、LUI Hoi Chun (24095117D)。不写昵称、仓库名、群名片（retr0、huakun、ck、Rachel、华坤、艾米等）。
2. **报告不引用本地路径。** 正文、图注、参考文献、附录都不得出现仓库路径、`docs/progress/`、`analysis/`、`tools/`、`app/`、`~/`、`/mnt/`、脚本名或 csv 文件名。图表用 `\includegraphics` 嵌进 PDF；数字写在正文和表里。过程文档只当素材，不写进参考文献。
3. **这是个人报告，不是全组报告。** 数据集写明三人共同采集，本人采集并提交的是 G1–G5。Task 2、3、4 各自训练、各自做匹配和评测。他人模型的对比表先留空，等对方 benchmark 出来再填，不编造。
4. **Data link 未定时不要写一个假链接。** 队内链接没统一之前，报告里写明“待组内确认后补上”。
5. **主线是分层学习率。** 交付模型在报告里叫 **Layerwise-LR**（YOLOv8n，单阶段，骨干 0.1×、neck 0.5×、head 1.0×）。内部臂名（`cmp_lwneck05` 等）不出现在报告里。其余实验写成对照，不抢主线。
6. **本地应用从轻写。** 几句话说明有一个本地页面、加载的是同一份权重和同一套阈值即可。
7. **生成式 AI 的反思按这三点写：** 未经形式化核对就会答、会漏答或藏起未核实的部分；核心想法（按 YOLO 的骨干 / neck / head 用不同学习率）是人提出的，AI 不擅长提出这种方向；结论是人掌握大方向，并明确指出哪里可以深挖。
8. **报告插图不要并排缩成半栏，也不要把多张照片拼成一张小图。** 每张图单独占满行宽。一张里超过两幅照片时，拆成多张图。图内文字用报告里的模型名 Layerwise-LR，不写内部臂名。

## 版本控制

当前目录**尚未初始化 git**。如需版本控制，先 `git init` 并把 `data/`、`dist/`、`figures/` 加入 `.gitignore`（体量大且可由脚本重建），代码、文档、记录进版本库。提交信息用中文或 conventional commits，保持"一次变更一件事"。
