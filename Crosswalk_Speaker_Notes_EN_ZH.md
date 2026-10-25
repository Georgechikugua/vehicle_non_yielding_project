# Crosswalk project: 5-minute presentation

English slides with English and Chinese scripts. Target time: 5:00. The Chinese script is an alternative, not additional spoken content.

## 1. Vehicle Non-Yielding Detection (0:00–0:25)

Our project asks a simple question: when a vehicle and a pedestrian meet at a crosswalk, did the driver give way? We want to answer this from a short video clip. Our goal is to reproduce a Crosswalk model and build a practical course project for understanding pedestrian–vehicle interactions.

中文对照：我们的项目关注一个直观的问题：当车辆和行人在斑马线相遇时，车辆有没有礼让？我们希望通过一段短视频来回答这个问题。项目目标是复现 Crosswalk 的模型，并构建一个能够理解车辆与行人交互的课程项目。

## 2. Did the vehicle give way? (0:25–1:20)

These examples come from the Crosswalk project. On the left, the vehicles wait in traffic while pedestrians cross normally. This is a non-violation. On the right, a car passes through and makes pedestrians stop, so the event is labeled as a violation. The important point is that seeing a car near a pedestrian is not enough. We need to understand how their interaction changes over time. That makes this a video classification problem. Our input is a clip containing one interaction event, and our output is a binary label. This could support traffic-video review and help us study behavior beyond detecting objects in individual frames.

中文对照：这两组示例来自 Crosswalk 官方项目。左边车辆在拥堵中等待，行人正常通过，因此属于非违规。右边车辆驶过并让行人停下，因此属于违规。重点是，单帧中出现车辆和行人，并不足以判断是否礼让，我们需要理解交互随时间如何变化。所以这是一个视频分类任务：输入一个交互事件的视频片段，输出二分类标签。它可以辅助交通视频复核，也让我们研究超越单帧目标检测的行为理解。

## 3. Crosswalk data (1:20–2:05)

We plan to use the public Crosswalk dataset. It contains about ten hours of traffic video and 7,724 annotated interaction events. Of these, 1,972 are violations and 5,752 are non-violations. The labels are therefore imbalanced: roughly three quarters of the events are non-violations. A model that always predicts non-violation would already achieve about 74.5 percent accuracy. This is a calculated reference point, not a trained model result. It explains why accuracy alone is insufficient and why our evaluation must focus on whether the model actually catches violations.

中文对照：我们计划使用公开的 Crosswalk 数据集，包含约十小时交通视频和 7,724 个交互事件，其中违规 1,972 个，非违规 5,752 个。类别明显不均衡，约四分之三的样本是非违规。因此，即使模型始终预测非违规，也能得到约 74.5% 的准确率。这只是按样本比例计算的参照值，并非训练结果。它说明不能只看准确率，还必须检查模型是否真正识别了违规。

## 4. Implementation plan (2:05–3:20)

Our first step is to reproduce a selected model from the open-source Crosswalk implementation. We will inspect the code and computational requirements before choosing the exact configuration. The diagram shows our lightweight fallback. We sample frames from each interaction clip and use a pretrained CNN to extract visual features. The CNN describes the appearance of each frame. A trainable GRU then combines those features across time, and a classification head produces the binary prediction. This division is useful because the key evidence lies in how the participants move and respond to each other. We will mainly use PyTorch, with scikit-learn for supporting evaluation. If the full reproduction is too expensive, this smaller pipeline gives us a feasible baseline. We can then investigate whether stronger temporal modeling improves the difficult cases.

中文对照：第一步是从 Crosswalk 的开源实现中选择一个模型进行复现。我们会先检查代码与计算需求，再确定具体配置。右侧展示的是轻量备选方案：从交互片段抽取视频帧，使用预训练 CNN 提取每帧的视觉特征，再由可训练的 GRU 整合时间信息，最后通过分类头输出二分类结果。CNN 负责每帧的外观表示，GRU 负责时间变化，因为关键证据来自参与者如何移动并对彼此作出反应。主要工具是 PyTorch，评估可使用 scikit-learn。如果完整复现的计算成本过高，这套较小的模型可以作为可行的基线，再探索更强的时间建模。

## 5. Training and evaluation (3:20–4:20)

For evaluation, we will create training, validation and test subsets while keeping related clips from the same source sequence together wherever possible. This reduces leakage from nearly identical scenes. We will tune using validation data and compare the reproduced model with a simpler baseline on the same test split. We will report precision, recall and F1 for the violation class. Precision helps us examine false alarms, while recall tells us how many violations we catch. AP and PR-AUC summarize ranking performance across score thresholds, and accuracy provides an overall reference. We will also inspect missed violations and false alarms to understand difficult interactions. These are our planned evaluation steps. We do not yet claim experimental performance.

中文对照：评估时，我们会划分训练、验证和测试集，尽可能将同一源视频中的相关片段保留在同一子集中，降低相似场景带来的数据泄漏。超参数在验证集上调整，复现模型和简单基线在相同测试划分上比较。我们会报告违规类的 Precision、Recall 和 F1：Precision 帮助检查误报，Recall 反映检出了多少违规。AP 和 PR-AUC 衡量不同阈值下的排序表现，Accuracy 提供整体参照。此外会分析漏检与误报，理解困难交互场景。这些都是评估计划，目前还没有实验性能结论。

## 6. Team and expected outcome (4:20–5:00)

Our responsibilities follow the pipeline. Levi will prepare the data, inspect annotations and handle preprocessing and splitting. Roy will reproduce the model, run training and tune hyperparameters. Hogan will manage evaluation, comparisons, visualization and error analysis. Our expected outcome is a reproducible pipeline with a clear evaluation and an explanation of where it fails. After establishing that baseline, we may explore lightweight models, stronger temporal modeling, class-imbalance handling or robustness. The central question remains: can video features help us recognize when a vehicle fails to give way? Thank you.

中文对照：我们的分工对应整个流程。Levi 负责数据准备、标注检查、预处理和数据划分；Roy 负责模型复现、训练和超参数调整；Hogan 负责评估、基线对比、可视化和错误分析。预期成果是一套可复现的流程，配有清晰评估以及对失败原因的解释。完成基线后，还可以进一步探索轻量模型、更强的时间建模、类别不均衡处理或鲁棒性。最终，我们希望回答：视频特征能否帮助识别车辆未礼让行人的行为？谢谢。

## Quick Q&A preparation

- Why video? Yielding is an interaction over time; static proximity is not enough.
- Why CNN + GRU? Pretrained spatial features plus trainable temporal modeling offer a feasible fallback. This choice is planned, not yet validated.
- Why not accuracy alone? Non-violation is 74.5% of all events, so the majority baseline can conceal missed violations.
- What prevents data leakage? Keep related clips from a source sequence together and use validation data for tuning.
- Is this the published full detector? The proposed minimum task is classification of interaction clips. Full event localization and its AP protocol are a separate scope; metrics must be aligned before claiming reproduction of paper results.
- What if compute is insufficient? Use the lightweight CNN + GRU baseline described in the proposal.
- What counts as success? A reproducible pipeline, a fair baseline comparison and meaningful failure-case analysis. No target accuracy was specified in the proposal.

## Sources

Project proposal: vehicle_non_yielding_project_proposal_final.pdf, p. 1.

Hu et al. (2025), Crosswalk, IEEE T-ITS. https://doi.org/10.1109/TITS.2025.3564394
Dataset and examples: https://github.com/Nanasaki-Ai/Crosswalk

Visual template: Academic Blueprint, Attention Is All You Need, PPT Master. https://hugohe3.github.io/ppt-master-examples/viewer.html?project=ppt169_attention_is_all_you_need
