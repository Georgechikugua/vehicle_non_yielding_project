# Crosswalk 车辆未礼让行人分类

本项目研究视频中的车辆与行人交互。当前设想是输入一个交互事件片段，输出礼让／未礼让二分类结果。

## 当前状态

- 已有项目提案、首次汇报材料、教师反馈及第二次报告要求。
- 已建立[项目仓库](https://github.com/Georgechikugua/vehicle_non_yielding_project)、数据准备依赖和样本读取工具。
- 已核对 7,724 个官方片段标签及其定位信息，完成首个视频的事件预览，并扩展到 8 个源视频、394 个事件的首轮训练／验证子集。
- 已完成首轮 80 轮平均池化基线训练。83 个事件的验证子集上，违规类 Recall 为 80%、F1 为 0.6154；完整官方测试集未评估。
- 已完成全部 15 个错误的逐例抽帧核查，以及一页英文第二次进展报告。
- 已增加 5 个验证视频，验证扩至 416 个事件；模型和 311 个训练事件保持。修正随机跳帧偏移、完成 6,656 个输入核对后，合计验证 F1=0.4802、Recall=77.45%、Precision=34.80%，误报较多。

## 项目记录

- [CURRENT_TASKS.md](CURRENT_TASKS.md)：当前目标、任务状态、完成条件和待确认事项。
- [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md)：研究进展、方法讨论和下一步计划。
- [DATA_GUIDE.md](docs/DATA_GUIDE.md)：数据来源、安装步骤、标签含义、核对结果与复现命令。
- [METHOD_PLAN.md](docs/METHOD_PLAN.md)：官方数据采用方式、迁移学习路线、模型对照和评估方案。
- [BASELINE_EXPERIMENT.md](docs/BASELINE_EXPERIMENT.md)：首轮基线的划分、输入、训练配置和复现命令。
- [首轮基线结果](reports/baseline_pilot/summary.md)：真实指标、学习曲线、混淆矩阵、错误清单与实验局限。
- [逐例错误分析](reports/baseline_pilot/error_analysis.md)：15 个错误的画面观察、原因假设和输入核对记录。
- [第二次进展报告](output/pdf/second_progress_report.pdf)：一页英文 PDF；[可编辑正文](reports/second_progress_report.md)。
- [最新扩展验证](reports/validation_expansion_sequential/summary.md)：原有、新增及合计结果，包含解码修正与早期结果对照。
- [扩展验证说明](docs/VALIDATION_EXPANSION.md)：固定模型的评估协议、名单和复现步骤。

## 方法路线

复用官方 Crosswalk 数据、标签与事件定位，保留所选基准的训练／测试划分，验证集从官方训练分区按源视频划出。

模型采用 ImageNet 预训练 ResNet18 提取帧特征，以小型 Transformer 进行事件分类，并与相同特征上的平均池化分类头、GRU 比较。先冻结视觉骨干、训练新增模块，再根据验证结果考虑部分骨干微调。第一阶段直接使用官方事件定位，完整视频演示时再考虑接入预训练 YOLO 和跟踪。

平均池化基线已实现并完成首轮训练；GRU、Transformer 比较与部分骨干微调仍待开展。

## 数据来源与获取

数据来自 [Crosswalk 官方发布](https://github.com/Nanasaki-Ai/Crosswalk#dataset-download)。本项目不托管或再分发原始视频和数据集下载包；请从官方渠道获取数据，并遵循原作者的使用与引用要求。仓库保留实验所用的划分清单、事件索引和评估结果。

## 数据准备

需要 Python 3.12–3.13、支持 RAR 的 `tar` 和 FFmpeg。从项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/fetch_sample_data.py
.\.venv\Scripts\python.exe -m crosswalk_data index
.\.venv\Scripts\python.exe -m crosswalk_data preview --per-class 2
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

数据准备依赖见 `requirements.txt`，训练依赖分别记录在 `requirements-torch.txt` 和 `requirements-train.txt`。首轮基线命令见 `docs/BASELINE_EXPERIMENT.md`。

## 现有材料

| 文件 | 用途 |
| --- | --- |
| `vehicle_non_yielding_project_proposal_final.pdf` | 原始项目提案 |
| `Crosswalk_Project_Proposal_5min.pptx` | 首次汇报演示文稿 |
| `Crosswalk_Speaker_Notes_EN_ZH.md` | 中英讲稿及问答准备 |
| `teacher_evaluation_after_PRE1.md` | 教师对模型选择的反馈 |
| `requirement_for_2nd_Project_Report.md` | 第二次进展报告要求 |

## 待开展工作

首轮误报与漏检已完成逐例检查。下一阶段计划扩展训练覆盖并比较时序模型，同时独立研究长事件采样和目标车辆信息。详细任务集中维护在 `CURRENT_TASKS.md`，进展与研究说明保存在 `PROJECT_PROGRESS.md`。当前结果仅来自小规模验证子集，不代表完整基准测试成绩。

## Git 跟踪约定

跟踪代码、说明、配置、报告，以及需要复现的小型划分清单和评估表。
现有材料保留原路径。`.gitattributes` 统一文本换行并标记 PDF、PPTX 等二进制文件。

`.gitignore` 排除 Python 环境、缓存、本地凭据、视频、模型权重和生成的实验文件。
原始数据放在 `data/` 或 `datasets/`，生成结果放在 `outputs/`，模型权重放在 `checkpoints/` 或 `weights/`。
这些目录中的内容默认不进入 Git；需要跟踪的划分清单和评估表应另放在未被忽略的位置。

项目仓库：<https://github.com/Georgechikugua/vehicle_non_yielding_project>

官方参考：<https://github.com/Nanasaki-Ai/Crosswalk>
