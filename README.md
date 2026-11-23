# Crosswalk 车辆未礼让行人分类

本项目研究车辆在斑马线是否礼让行人。最终演示的输入是一段已定位的单次车辆与行人交互视频，输出「礼让」或「未礼让」。

## 项目阶段

| 阶段 | 内容 | 材料 |
| --- | --- | --- |
| 1 | 项目提案和首次汇报 | [提案](vehicle_non_yielding_project_proposal_final.pdf) · [演示文稿](Crosswalk_Project_Proposal_5min.pptx) · [讲稿](Crosswalk_Speaker_Notes_EN_ZH.md) · [教师反馈](teacher_evaluation_after_PRE1.md) |
| 2 | 训练平均池化基线，扩展固定模型验证，完成第二次报告 | [报告 PDF](output/pdf/second_progress_report.pdf) · [报告正文](reports/second_progress_report.md) · [提交要求](requirement_for_2nd_Project_Report.md) · [基线结果](reports/baseline_pilot/summary.md) · [扩展验证](reports/validation_expansion_sequential/summary.md) |
| 3（当前） | 扩充训练数据，完成三种分类模型对照和第三次报告 | [报告 PDF](output/pdf/third_progress_report.pdf) · [报告正文](reports/third_progress_report.md) · [提交要求](requirement_for_3rd_Project_Report.md) · [对照结果](reports/temporal_comparison/summary.md) · [错误复核](reports/third_progress_preparation/expanded_error_review.md) |
| 4（计划） | 定型后在官方保留测试集评估，交付单片段推理和便携复现流程 | [验收任务](CURRENT_TASKS.md#第四阶段交付) |

## 第三阶段结果

训练集扩充到 777 个事件，验证集为 416 个事件，按源视频隔离。在这组验证数据上，GRU 的 AP 最高（0.5383）。在相同 77.45% 召回率下，小型 Transformer 有 121 个误报，平均池化基线有 150 个。官方 3,948 个测试事件保留到最终评估。

## 方法路线

复用官方 Crosswalk 数据、标签与事件定位，保留所选基准的训练／测试划分，验证集从官方训练分区按源视频划出。

每个事件顺序解码，均匀采样 16 帧并按官方过街区域裁剪，由冻结的 ImageNet 预训练 ResNet18 提取帧特征。平均池化、GRU 和小型 Transformer 在同一套特征上训练并对照。最终演示拟加载选定的检查点，对单个片段完成同样的预处理和前向计算，再按验证集确定的阈值输出类别。

实现和实验细节见[方法计划](docs/METHOD_PLAN.md)、[基线实验](docs/BASELINE_EXPERIMENT.md)、[基线错误分析](reports/baseline_pilot/error_analysis.md)、[扩展验证协议](docs/VALIDATION_EXPANSION.md)与[第三阶段对照协议](docs/TEMPORAL_COMPARISON.md)。任务和研究记录见[当前任务](CURRENT_TASKS.md)与[项目进展](PROJECT_PROGRESS.md)。

## 数据来源与获取

数据来自 [Crosswalk 官方发布](https://github.com/Nanasaki-Ai/Crosswalk#dataset-download)。本项目不托管或再分发原始视频和数据集下载包；请从官方渠道获取数据，并遵循原作者的使用与引用要求。仓库保留实验所用的划分清单、事件索引和评估结果。

## 数据准备

需要 Python 3.12–3.13、支持 RAR 的 `tar` 和 FFmpeg。从项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/fetch_sample_data.py
.\.venv\Scripts\python.exe -m crosswalk_data index --output outputs/sample_index --report outputs/sample_index/data_audit.json
.\.venv\Scripts\python.exe -m crosswalk_data preview --manifest outputs/sample_index/sample_events.csv --per-class 2
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

数据准备依赖见 `requirements.txt`，训练依赖分别记录在 `requirements-torch.txt` 和 `requirements-train.txt`。完整数据说明见[数据指南](docs/DATA_GUIDE.md)，第三阶段命令见[对照协议](docs/TEMPORAL_COMPARISON.md)。

## 最终交付范围

演示接收一个来自支持视角、已截取到单次过街交互的视频片段。用户提供视频文件，程序按预设自动抽帧和裁剪，再输出「礼让」或「未礼让」。模型和阈值由验证集确定，定型后在官方保留测试集评估。推理入口、CPU 特征提取和笔记本或免费 Colab 复现属于第四阶段。

## Git 跟踪约定

跟踪代码、说明、配置、报告，以及需要复现的小型划分清单和评估表。
现有材料保留原路径。`.gitattributes` 统一文本换行并标记 PDF、PPTX 等二进制文件。

`.gitignore` 排除 Python 环境、缓存、本地凭据、视频、模型权重和生成的实验文件。
原始数据放在 `data/` 或 `datasets/`，生成结果放在 `outputs/`，模型权重放在 `checkpoints/` 或 `weights/`。
这些目录中的内容默认不进入 Git；需要跟踪的划分清单和评估表应另放在未被忽略的位置。

项目仓库：<https://github.com/Georgechikugua/vehicle_non_yielding_project>

官方参考：<https://github.com/Nanasaki-Ai/Crosswalk>
