# Project Progress: Vehicle Non-Yielding Classification

Updated: 23 November 2026

## Objective

The project investigates whether a vehicle yields to pedestrians at a crosswalk. Given a video clip containing a pedestrian–vehicle interaction, the system will classify the event as yielding / non-violation or non-yielding / violation. We aim to build a reproducible pipeline and compare approaches to temporal modeling.

## Project Stages

| Stage | Milestone |
| --- | --- |
| 1 | [Proposal](vehicle_non_yielding_project_proposal_final.pdf) and [first presentation](Crosswalk_Project_Proposal_5min.pptx) |
| 2 | [Baseline](reports/baseline_pilot/summary.md), [expanded validation](reports/validation_expansion_sequential/summary.md) and [second report](output/pdf/second_progress_report.pdf) |
| 3 | [Temporal model comparison](reports/temporal_comparison/summary.md) and [third report](output/pdf/third_progress_report.pdf) |
| 4 | Held-out evaluation, single-clip inference and portable reproduction (planned) |

## Work Completed

- Prepared the project proposal and first presentation materials.
- Reviewed the Crosswalk dataset description, official implementation and evaluation protocol, including the distinction between clip classification and complete event detection.
- Identified candidate approaches and reviewed the feedback on comparing GRU with Transformer-based temporal modeling.
- Established the [project repository](https://github.com/Georgechikugua/vehicle_non_yielding_project) and organized the documentation, task list and progress record.
- Implemented and checked data download, benchmark label validation, event indexing, grouped splits, preprocessing and metrics. The 35 passing tests cover data handling, sequential decoding and temporal head behavior.
- Verified all 7,724 released clip labels and their localization intervals. The raw annotation archive contains 3,944 endpoint files corresponding to 1,972 violation events; non-violation clip labels are supplied separately in the released benchmarks.
- Prepared `video_019` as a development example with 18 readable events, including 4 violations and 14 non-violations. Exported two preview clips per class and inspected their sampled frames.
- Prepared a first baseline subset with 311 training events from six source videos and 83 validation events from two different source videos. Source-video overlap checks passed.
- Implemented the mean-pooling classification baseline, extracted frozen ImageNet-pretrained ResNet18 features for 16 sampled frames per event, and trained its 1,026-parameter head for 80 epochs. The predeclared checkpoint rule selected epoch 22.
- Inspected all 12 false positives and 3 false negatives using exact cached inputs and source endpoint images, with denser sampling for two missed events. All 45 source-to-cache pixel spot-checks matched. Saved a structured qualitative review and its audit record.
- Prepared the one-page [second progress report](output/pdf/second_progress_report.pdf), with an [editable source](reports/second_progress_report.md), covering data, implementation, measured results, problems and next steps.
- Added five validation videos with 333 events and 87 violations. Kept the 311-event training set, epoch-22 head, training normalization and threshold fixed; evaluated original, added and combined cohorts separately.
- Found frame-index drift in random seeking and re-evaluated all seven validation videos using sequential decoding. All 6,656 corrected input crops matched the sequential source reference. Original training inputs, checkpoint and earlier results remain preserved; no retraining was performed after this repair.

The baseline, expanded fixed-model validation and three-head comparison are complete. The official benchmark test set is reserved for final evaluation.

## Initial Validation Results

On 83 validation events from two held-out source videos, the selected checkpoint achieved 50.00% violation precision, 80.00% recall, F1 of 0.6154, average precision of 0.6639 and accuracy of 81.93%. It detected 12 of 15 violations, with 12 false positives and 3 false negatives.

Always predicting non-violation also yields 81.93% accuracy on these labels, but zero violation recall and F1. This illustrates the need to examine violation-class metrics. These results use a small convenience subset and a checkpoint selected on the same validation set; the official test set has not been evaluated. Detailed curves, per-video metrics and predictions are in the [pilot result record](reports/baseline_pilot/summary.md).

## Expanded Validation with Sequential Decoding

| Cohort | Events / violations | Precision | Recall | F1 | AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, earlier adaptive-seek inputs | 83 / 15 | 50.00% | 80.00% | 0.6154 | 0.6639 |
| Original, sequential inputs | 83 / 15 | 48.00% | 80.00% | 0.6000 | 0.6647 |
| Added, sequential inputs | 333 / 87 | 33.17% | 77.01% | 0.4637 | 0.4402 |
| Combined, sequential inputs | 416 / 102 | 34.80% | 77.45% | 0.4802 | 0.4464 |

The corrected combined confusion counts are TN=166, FP=148, FN=23 and TP=79. Added examples alone have 135 false positives and 20 false negatives. Precision and cross-video stability are limited. The constant non-violation classifier has 75.48% combined accuracy and no violation recall, compared with 58.89% model accuracy. AP remains above the combined prevalence of 0.2452, but this does not remove the false-alarm problem at the fixed threshold.

The initial expansion used the earlier adaptive-seek decoder. A sequential source audit found 3,704/5,328 pixel mismatches in that cache; one confirmed example was a one-frame offset. Both validation cohorts were then re-decoded without seeks. The head and its training-fitted statistics were not updated, and the legacy cached-input scores reproduced exactly. This is a documented input repair; the corrected evaluation does not claim that the original training inputs were repaired or that its effect was isolated in a controlled experiment.

Full protocol, per-video results, preserved references and source-pixel checks are in the [corrected expansion record](reports/validation_expansion_sequential/summary.md). The original cohort participated in checkpoint selection, so combined results are not a wholly untouched evaluation. The official test set remains unused.

## Progress Since the Second Report

- Added 466 training events from seven official videos while keeping the 416-event validation cohort. The comparison uses 777 training clips (208 violations) from 13 videos and 416 validation clips (102 violations) from seven other videos. All 20 official source files passed size and MD5 checks, and all 19,088 cached crops matched sequential source decoding. [Data preparation](reports/third_progress_preparation/data_preparation.json) · [Source pixel audit](reports/third_progress_preparation/input_audit.json)
- Implemented mean pooling, a single-layer GRU and a small Transformer with learned frame positions. All three consume the same 16 ordered ResNet18 features and completed 80 training epochs on the same cohort. [Temporal comparison protocol](docs/TEMPORAL_COMPARISON.md)
- Reviewed 12 high-score false positives and eight low-score false negatives from the five added validation videos. Several non-violations show a target waiting or creeping, and other cases show pedestrians in a different part of the crossing. Two missed events exceed 100 seconds, leaving 6.87–7.37 seconds between sampled inputs. These observations motivate experiments with frame order, target context and sampling. [Expanded error review](reports/third_progress_preparation/expanded_error_review.md)
- Compared the saved predictions with constant decisions. At the original threshold the model's violation F1 of 0.4802 exceeds the all-violation reference of 0.3938, while its accuracy of 58.89% falls below the all-non-violation reference of 75.48%. Among thresholds above that accuracy reference, the best F1 is 0.3926. This exploratory validation sweep motivates improving score separation. [Threshold audit](reports/third_progress_preparation/baseline_threshold_audit.json)
- GRU achieved the highest overall validation AP (0.5383 versus 0.4821 for mean pooling and 0.4716 for Transformer). At exactly 77.45% recall, Transformer had 121 false positives, compared with 137 for GRU and 150 for mean pooling. Each model had a validation threshold that beat both constant references, at 33.33%–46.08% recall at the best-F1 operating points. Meeting the two references near the higher recall remains open. [Comparison results](reports/temporal_comparison/summary.md)
- Prepared the one-page [third progress report](output/pdf/third_progress_report.pdf) and its [editable source](reports/third_progress_report.md), covering the implemented models, current pipeline, validation results, error analysis and remaining work.

## Dataset and Evaluation Plan

We adopt the official Crosswalk data, clip labels, event localization results and suitable preprocessing products. The dataset contains approximately 10 hours of traffic video. The released benchmark label files were checked to contain 7,724 event clips: 1,972 violations and 5,752 non-violations. The pilot subset and full source-video assignments are fixed; broader data acquisition remains planned.

The primary protocol is cross-video. The original 3,948 test clips from 60 even-numbered videos are reserved for final evaluation. A seed-42 video-level holdout within the original training pool produces 3,025 training clips and 751 validation clips. The current comparison uses 777 training clips and 416 validation clips from 20 source videos in those assignments. Cross-scene remains a separate possible extension.

The class imbalance makes accuracy alone insufficient. We plan to report violation-class precision, recall and F1, together with AP / PR-AUC and accuracy, with explicit positive-class and metric definitions.

The original event-detection AP protocol incorporates event localization through EIoU. Results from clip classification will therefore be reported separately from complete event-detection results.

## Modeling Plan

The main approach will use ImageNet-pretrained ResNet18 frame features with a small Transformer encoder and a classification head. Mean pooling with a classifier and GRU with a classifier will provide comparison models operating on the same frame features.

Initially, the visual backbone will be frozen and only the newly added modules will be trained. Partial backbone fine-tuning may follow if supported by validation results. Shared features, preprocessing and evaluation will help isolate the effect of temporal modeling. No performance advantage is assumed for either temporal encoder.

The first experiments will reuse official event localization results. YOLO and tracking may later be integrated for complete-video input. Official MAN checkpoints may be examined as a reference after checking their availability and protocol; this transfer learning classifier is not an exact implementation of MAN.

## Open Issues and Next Steps

The first baseline used the published VR region crops, 16 uniformly sampled frames per event, 224×224 input images and a frozen ResNet18 backbone. Only the 512-to-2 linear classifier was optimized, using AdamW and inverse-frequency class weights calculated on training labels. Training loss continued to fall while validation loss did not improve consistently.

The [qualitative review](reports/baseline_pilot/error_analysis.md) provisionally prioritizes interaction timing for 10 errors, target/context association for 3, and long-window sampling for 2. Several false positives show waiting followed by departure. Two error clips last 83.43 and 93.07 seconds, giving maximum sample gaps of 5.57 and 6.23 seconds. Partial overlaps are present, but severe occlusion was not identified as the primary review hypothesis. These are tentative explanations from an error-only frame review, not controlled causal findings; no labels or parameters were changed.

Stage 4 will provide a single-clip inference entry point. Given a localized interaction clip from a supported viewpoint, it will sample and crop frames using the demo preset, run the selected checkpoint and return yielding or non-yielding. A CPU path for feature extraction and a verification run on a laptop or free Colab are part of the planned delivery.

Further validation experiments can evaluate target-specific features and denser sampling for long clips separately. Select the final model and operating threshold on validation before evaluating the official held-out test set. The course minimums cover training a model, following the train/validation/test protocol and making the pipeline reproducible. Exceeding the two constant baselines is a project performance goal, tracked together with violation recall.

## References and Supporting Materials

- [Crosswalk official repository](https://github.com/Nanasaki-Ai/Crosswalk)
- [Project proposal](vehicle_non_yielding_project_proposal_final.pdf)
- [First presentation](Crosswalk_Project_Proposal_5min.pptx)
- [Feedback after the first presentation](teacher_evaluation_after_PRE1.md)
- [Second progress report requirements](requirement_for_2nd_Project_Report.md)
- [Third progress report requirements](requirement_for_3rd_Project_Report.md)
- [Current task list](CURRENT_TASKS.md)
- [Data preparation and verified counts](docs/DATA_GUIDE.md)
- [Data audit output](reports/data_audit.json)
- [Method and experiment plan](docs/METHOD_PLAN.md)
- [First baseline experiment configuration](docs/BASELINE_EXPERIMENT.md)
- [Qualitative error analysis](reports/baseline_pilot/error_analysis.md)
- [Second progress report](output/pdf/second_progress_report.pdf)
- [Corrected expanded validation](reports/validation_expansion_sequential/summary.md)
- [Expansion protocol and reproduction](docs/VALIDATION_EXPANSION.md)
