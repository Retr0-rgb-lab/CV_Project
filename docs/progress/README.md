# 过程记录索引

本目录按课程要求的六个 Task 分开记录**过程**（怎么做、跑了什么、结果如何、为什么这么定）。
结论性的规则与方案写在 `docs/plans/`，**过程与实验记录写在这里**。

## 约定

- 目录：`docs/progress/taskN/`（N = 1..6，对应课程 Task 1..6）
- 文件命名：`<YYYY-MM-DD>-<主题>.md`，同一天的多件事分文件
- 每次实验记录至少包含：**怎么做的 / 跑了什么 / 结果是什么 / 结论与后续**
- 数据、清单、图表用机器可读格式存（CSV/JSON/PNG），不要只贴图
- 结论有变化时追加新记录并标注取代关系，不要删改旧记录

## 目录

| 目录 | Task | 英文名 |
| --- | --- | --- |
| `task1/` | Task 1 | Dataset Preparation and Splitting |
| `task2/` | Task 2 | Training a Deep Learning Model |
| `task3/` | Task 3 | Object Matching and Change Analysis |
| `task4/` | Task 4 | Evaluation and Error Analysis |
| `task5/` | Task 5 | Local Application |
| `task6/` | Task 6 | Individual Report |

## 三方分工对应的记录位置

三位成员共用数据集与规则、各自训练模型、最后共用 Application 并做对比评估。
因此建议在每个 task 目录下按成员分子目录（如 `task2/memberA/`）：
个人独立部分（训练配置、模型、Application 分支）记在个人子目录；
共享部分（数据集、规则、评测、对比分析）记在 task 目录根部。
