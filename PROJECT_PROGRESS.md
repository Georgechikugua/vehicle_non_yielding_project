# Project Progress: Vehicle Non-Yielding Classification

Updated: 25 October 2026

## Objective

The project investigates whether a vehicle yields to pedestrians at a crosswalk. Given a video clip containing a pedestrian–vehicle interaction, the system will classify the event as yielding / non-violation or non-yielding / violation. We aim to build a reproducible pipeline and compare approaches to temporal modeling.

## Work Completed

- Prepared the project proposal and first presentation materials.
- Reviewed the Crosswalk dataset description, official implementation and evaluation protocol, including the distinction between clip classification and complete event detection.
- Identified candidate approaches and reviewed the feedback on comparing GRU with Transformer-based temporal modeling.
- Initialized the project repository and organized the documentation, task list and progress record. The remote repository link is pending.

Dataset preprocessing, model implementation and training have not yet been completed. No experimental performance results are available at this stage.

## Dataset and Evaluation Plan

The planned data source is Crosswalk, which contains approximately 10 hours of traffic video and 7,724 annotated interaction events: 1,972 violations and 5,752 non-violations. These are dataset-level figures; the exact subset and class counts used in our experiments will be verified during data preparation.

The class imbalance makes accuracy alone insufficient. We plan to report violation-class precision, recall and F1, together with AP / PR-AUC and accuracy. We will specify the positive class and metric implementation. Related clips from the same source sequence should remain in the same partition, and an official benchmark protocol will be followed when reporting a reproduction result.

The original event-detection AP protocol incorporates event localization through EIoU. Results from clip classification will therefore be reported separately from complete event-detection results.

## Models Under Consideration

We plan to select a model from the official Crosswalk implementation for reproduction. A complementary baseline will use pretrained CNN frame features with a GRU and classification head. In response to the feedback, we will also consider a small Transformer encoder operating on the same frame features.

Using a shared feature representation would help isolate the effect of temporal modeling. The comparison should use the same data split and evaluation procedure. The final architecture has not yet been selected, and no performance advantage is assumed for either approach.

## Open Issues and Next Steps

The main open issues are the exact reproduction scope, annotation and label mapping, data partitioning, and the model comparison design. We will first prepare and inspect the data, establish a runnable baseline and record the training configuration. We will then compare the selected models and analyze missed violations and false alarms.

The next progress report will document the implementation, repository link and available experimental results.

## References and Supporting Materials

- [Crosswalk official repository](https://github.com/Nanasaki-Ai/Crosswalk)
- [Project proposal](vehicle_non_yielding_project_proposal_final.pdf)
- [First presentation](Crosswalk_Project_Proposal_5min.pptx)
- [Feedback after the first presentation](teacher_evaluation_after_PRE1.md)
- [Second progress report requirements](requirement_for_2nd_Project_Report.md)
- [Current task list](CURRENT_TASKS.md)
