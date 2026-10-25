# Video-Based Vehicle Non-Yielding Detection at Pedestrian Crosswalks

Second Project Progress Report | 25 October 2026
Levi Li | Roy Yuan | Hogan Zhao

## 1. Data and Evaluation Scope

The Crosswalk dataset [1] contains approximately 10 hours of fixed-camera video from one intersection in Bangkok, covering two crosswalks. We verified 7,724 released interaction-event labels: 1,972 violations and 5,752 non-violations. Each localized event is classified as violation or non-violation; this stage does not evaluate complete event detection from untrimmed video.

The pilot uses 311 training events from six source videos (59 violations) and 83 validation events from two different videos (15 violations). All belong to the official cross-video training pool; source videos are disjoint. The original 3,948 test clips remain reserved. Pilot videos were selected by file size for an initial run, rather than by model performance.

## 2. Implementation and Models

Since the proposal, we implemented data acquisition, label/localization checks, video-level splits, preprocessing, training and evaluation. Configurations, predictions, learning curves and a confusion matrix have been saved. The baseline uses 16 uniformly sampled 224-by-224 region crops per event, frozen ImageNet-pretrained ResNet18 features, temporal mean pooling and a 1,026-parameter linear head. Only the head was trained, using AdamW and training-derived class weights. An 80-epoch run selected epoch 22 by validation violation F1 at a fixed 0.5 threshold.

## 3. Pilot Validation Results

| Classifier | Precision | Recall | F1 | AP | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet18 + mean pooling | 50.00% | 80.00% | 0.6154 | 0.6639 | 81.93% |
| Always non-violation | 0.00% | 0.00% | 0.0000 | 0.1807 | 81.93% |

Precision, recall, F1 and AP treat violation as positive. The learned model detected 12 of 15 violations, with 12 false positives and 3 false negatives. Equal accuracy hides the constant classifier's failure to detect violations. These are small-subset, selected-checkpoint validation results; the official test set has not been evaluated.

## 4. Problems and Error Analysis

All 15 errors were reviewed using the actual model inputs and source endpoint images, with denser sampling for two missed events. Provisional review priorities were interaction timing (10 events), target/context ambiguity (3), and long-window sampling (2). Several false alarms showed waiting before departure. Multiple vehicles share some crops without an explicit target marker. Two error clips lasted 83.43 and 93.07 seconds, producing frame gaps of up to 5.57 and 6.23 seconds. Partial overlaps occur, but severe occlusion was not the clearest common pattern. These observations motivate experiments; they do not establish causal explanations. All 45 source-to-cache pixel spot-checks matched.

## 5. Next Steps

Expand video coverage within the fixed assignments. Compare mean pooling with GRU and a small Transformer on identical ordered features: GRU models recurrent dependencies, while Transformer attention relates sampled frames. Separately investigate duration-aware sampling and target-vehicle information. Keep the official test set reserved until model choices are fixed.

[1] Crosswalk: A Traffic Monitoring Dataset for Vehicle Non-Yielding Violations Detection and Interactive Scenarios Understanding, IEEE TITS, 2025. [Official data and implementation](https://github.com/Nanasaki-Ai/Crosswalk).

Project repository (online documentation): <https://github.com/Georgechikugua/vehicle_non_yielding_project>

Supporting records: [baseline results](baseline_pilot/summary.md), [qualitative error analysis](baseline_pilot/error_analysis.md). [One-page PDF](../output/pdf/second_progress_report_pilot.pdf).
