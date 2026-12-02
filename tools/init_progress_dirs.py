#!/usr/bin/env python3
"""Create the per-task progress directories and their README skeletons.

Purpose
--------
Scaffold `docs/progress/task1..task6/` with a README that lists the expected
records for each course task, plus a top-level index.

Safety
------
The per-task READMEs are **hand-maintained** afterwards (checkboxes are ticked
and the records table is appended to by hand). This script therefore NEVER
overwrites an existing README unless `--force` is given. An earlier version
wrote unconditionally, which silently wiped the task records.

Usage
-----
    python3 tools/init_progress_dirs.py            # create missing files only
    python3 tools/init_progress_dirs.py --force    # regenerate (destructive!)
    python3 tools/init_progress_dirs.py --dry-run  # show what would be created

Inputs : none (the scaffold content is defined in TASKS below).
Outputs: docs/progress/README.md
         docs/progress/taskN/README.md  (N = 1..6)
"""
import argparse
import os

TASKS = {
    "task1": ("数据集准备与切分", "Dataset Preparation and Splitting",
              ["采集方案与执行记录（每人每组拍了什么、摆位、位移档位）",
               "标注方案与工具（Roboflow 导出格式、类别名映射、复制框标注规范）",
               "质检结果（换设备对、手入镜对、标注抖动指标）",
               "切分方案与校验（capture group 划分、类别/状态覆盖、图像泄漏检查）",
               "数据集统计表（对数/图像数/每类实例数/每状态事件数，按 split）"]),
    "task2": ("检测器训练", "Training a Deep Learning Model",
              ["模型选型与基线对比（COCO 预训练 baseline 的 mAP）",
               "超参数记录（架构、输入分辨率、增强、冻结层、优化器、学习率、batch size、训练时长）",
               "训练日志与曲线、checkpoint 选择依据",
               "依赖版本与环境记录",
               "每位成员的独立训练记录（模型与配置不互相覆盖）"]),
    "task3": ("目标匹配与变化分析", "Object Matching and Change Analysis",
              ["置信度过滤、去重(NMS)、缺失检测的处理策略",
               "配对规则与对应关系记录",
               "状态判定实现与判定依据(d、τ)的记录",
               "预测侧结果文件格式（与标注侧同 schema 的 events 输出）"]),
    "task4": ("评测与误差分析", "Evaluation and Error Analysis",
              ["检测器指标：mAP@0.5 / mAP@[0.5:0.95] 与每类结果",
               "事件指标：每状态 precision/recall/F1 与 macro-F1、change-only 结果",
               "no-change 评估：独立采集无变化对上的误报比例",
               "成功案例、无变化案例、失败案例的分类归因（检测/配对/规则应用）",
               "检测器抖动对移动阈值裕量的实测"]),
    "task5": ("本地应用", "Local Application",
              ["应用形态与技术栈", "启动与使用说明",
               "加载的 checkpoint 与所用阈值/置信度设置（须与评测一致）",
               "带框图与变化列表的展示效果"]),
    "task6": ("个人报告", "Individual Report",
              ["个人贡献说明（Statement of Contribution）",
               "实验结果与讨论的引用来源（指向本目录下的记录）",
               "GenAI 使用说明与局限性讨论"]),
}

INDEX = [
    "# 过程记录索引", "",
    "本目录按课程要求的六个 Task 分开记录**过程**（怎么做、跑了什么、结果如何、为什么这么定）。",
    "结论性的规则与方案写在 `docs/plans/`，**过程与实验记录写在这里**。", "",
    "## 约定", "",
    "- 目录：`docs/progress/taskN/`（N = 1..6，对应课程 Task 1..6）",
    "- 文件命名：`<YYYY-MM-DD>-<主题>.md`，同一天的多件事分文件",
    "- 每次实验记录至少包含：**怎么做的 / 跑了什么 / 结果是什么 / 结论与后续**",
    "- 数据、清单、图表用机器可读格式存（CSV/JSON/PNG），不要只贴图",
    "- 结论有变化时追加新记录并标注取代关系，不要删改旧记录", "",
    "## 目录", "",
    "| 目录 | Task | 英文名 |", "| --- | --- | --- |",
]


def write_if_allowed(path: str, content: str, force: bool, dry_run: bool) -> str:
    """Write `content` to `path` unless the file exists and `force` is False."""
    if os.path.exists(path) and not force:
        return "kept"
    if dry_run:
        return "would write"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return "written"


def main() -> None:
    ap = argparse.ArgumentParser(description="Create docs/progress/taskN scaffolding")
    ap.add_argument("--force", action="store_true",
                    help="overwrite existing READMEs (DESTRUCTIVE: wipes the "
                         "hand-maintained checklists and records table)")
    ap.add_argument("--dry-run", action="store_true", help="show what would be written")
    args = ap.parse_args()

    index = list(INDEX)
    created, kept = [], []
    for d, (zh, en, items) in TASKS.items():
        os.makedirs(f"docs/progress/{d}", exist_ok=True)
        path = f"docs/progress/{d}/README.md"
        body = [f"# Task {d[-1]} — {zh}", "", f"课程要求：{en}", "", "## 记录清单", ""]
        body += [f"- [ ] {it}" for it in items]
        body += ["", "## 记录", "",
                 "<!-- 在此按 <日期>-<主题>.md 追加记录文件，并在此列表出 -->", "",
                 "| 日期 | 主题 | 文件 | 结论摘要 |", "| --- | --- | --- | --- |", ""]
        status = write_if_allowed(path, "\n".join(body), args.force, args.dry_run)
        (created if status != "kept" else kept).append(f"{d}/{status}")
        index.append(f"| `{d}/` | Task {d[-1]} | {en} |")

    index += ["", "## 三方分工对应的记录位置", "",
              "三位成员共用数据集与规则、各自训练模型、最后共用 Application 并做对比评估。",
              "因此建议在每个 task 目录下按成员分子目录（如 `task2/memberA/`）：",
              "个人独立部分（训练配置、模型、Application 分支）记在个人子目录；",
              "共享部分（数据集、规则、评测、对比分析）记在 task 目录根部。", ""]

    idx_path = "docs/progress/README.md"
    status = write_if_allowed(idx_path, "\n".join(index), args.force, args.dry_run)
    (created if status != "kept" else kept).append(f"README.md/{status}")

    print("Created:", " ".join(created) if created else "(nothing new)")
    if kept:
        print("Kept (already exists, use --force to overwrite):", " ".join(kept))


if __name__ == "__main__":
    main()
