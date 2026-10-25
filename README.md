# Crosswalk 车辆未礼让行人分类

本项目研究视频中的车辆与行人交互。当前设想是输入一个交互事件片段，输出礼让／未礼让二分类结果。

## 当前状态

- 已有项目提案、首次汇报材料、教师反馈及第二次报告要求。
- 已初始化项目仓库，正在整理研究方案与项目文档。
- 尚未加入训练代码、数据集或实验结果，也尚未建立项目 Python 环境。

## 项目记录

- [CURRENT_TASKS.md](CURRENT_TASKS.md)：当前目标、任务状态、完成条件和待确认事项。
- [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md)：研究进展、方法讨论和下一步计划。

## 现有材料

| 文件 | 用途 |
| --- | --- |
| `vehicle_non_yielding_project_proposal_final.pdf` | 原始项目提案 |
| `Crosswalk_Project_Proposal_5min.pptx` | 首次汇报演示文稿 |
| `Crosswalk_Speaker_Notes_EN_ZH.md` | 中英讲稿及问答准备 |
| `teacher_evaluation_after_PRE1.md` | 教师对模型选择的反馈 |
| `requirement_for_2nd_Project_Report.md` | 第二次进展报告要求 |

## 待开展工作

接下来准备数据、明确实验划分、跑通训练流程并比较候选模型。详细任务集中维护在 `CURRENT_TASKS.md`，进展与研究说明保存在 `PROJECT_PROGRESS.md`。尚无模型性能或训练耗时实测结论。

## Git 跟踪约定

跟踪代码、说明、配置、报告，以及需要复现的小型划分清单和评估表。
现有材料保留原路径。`.gitattributes` 统一文本换行并标记 PDF、PPTX 等二进制文件。

`.gitignore` 排除 Python 环境、缓存、本地凭据、视频、模型权重和生成的实验文件。
原始数据放在 `data/` 或 `datasets/`，生成结果放在 `outputs/`，模型权重放在 `checkpoints/` 或 `weights/`。
这些目录中的内容默认不进入 Git；需要跟踪的划分清单和评估表应另放在未被忽略的位置。

远程仓库链接将在建立后补充。

官方参考：<https://github.com/Nanasaki-Ai/Crosswalk>
