# Video-Based Vehicle Non-Yielding Detection at Pedestrian Crosswalks

Second Project Progress Report | 25 October 2026
Levi Li | Roy Yuan | Hogan Zhao

## 1. Data and Evaluation Scope

The official Crosswalk release [1] provides about 10 hours at two crosswalks in one Bangkok intersection: 7,724 events (1,972 violations; 5,752 non-violations). We classify localized clips. We do not redistribute original videos or dataset packages; obtain data from the official source [1].

Training remains 311 events from six videos (59 violations). Validation was expanded from 83 events in two videos to 416 in seven videos, adding 333 events including 87 violations. The five additions were fixed from the existing validation assignment and Figshare part-1 availability before scoring. Training and validation source videos are disjoint; the 3,948 official test clips remain reserved.

## 2. Implementation and Models

We implemented acquisition, annotation/localization checks, video-level splits, preprocessing, training, evaluation and result exports. The baseline uses 16 uniformly sampled 224-by-224 region crops, frozen ImageNet ResNet18 features, mean pooling and a 1,026-parameter linear head. Only the head was trained with AdamW and training-derived class weights for 80 epochs; original validation F1 selected epoch 22 at threshold 0.5.

The expansion reused this head and its saved training normalization without fitting or tuning. A source audit found frame-index drift from random seeking. Validation was re-decoded sequentially; all 6,656 cached crops matched the sequential source reference exactly. Original training inputs and records were retained; the head was not retrained after this repair.

## 3. Fixed-Model Validation Results

| Validation cohort | Precision | Recall | F1 | AP | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original (83, earlier) | 50.00% | 80.00% | 0.6154 | 0.6639 | 81.93% |
| Original (83, sequential) | 48.00% | 80.00% | 0.6000 | 0.6647 | 80.72% |
| Added (333, sequential) | 33.17% | 77.01% | 0.4637 | 0.4402 | 53.45% |
| Combined (416) | 34.80% | 77.45% | 0.4802 | 0.4464 | 58.89% |

Violation is the positive class. On added data, 67 of 87 violations were detected, with 135 false positives and 20 false negatives. Combined recall remains 77.45%, but precision is only 34.80%. The constant non-violation reference has 75.48% combined accuracy and zero violation recall. The original 83 events selected the checkpoint; combined results are therefore validation evidence, not an untouched test score.

## 4. Problems and Error Analysis

Prior inspection of 15 pilot errors suggested interaction timing, target/context ambiguity and long-window sampling as hypotheses. Some false alarms showed waiting before departure. Two clips lasted 83.43 and 93.07 seconds, producing sample gaps of up to 5.57 and 6.23 seconds. Fixed crops do not mark the target vehicle; mean pooling discards frame order. Expanded validation exposes substantial false alarms and variable performance across videos. Newly generated errors remain to be inspected; the earlier qualitative review is not a review of all expanded errors.

## 5. Next Steps

Expand training within the saved assignments and compare mean pooling, GRU and a small Transformer on the same ordered features. GRU models recurrent dependencies; Transformer attention relates sampled frames. Separately investigate duration-aware sampling and target-vehicle information. Use sequential decoding and retain the official test set for final evaluation.

[1] Crosswalk: A Traffic Monitoring Dataset for Vehicle Non-Yielding Violations Detection and Interactive Scenarios Understanding, IEEE TITS, 2025. [Official data and implementation](https://github.com/Nanasaki-Ai/Crosswalk).

Project repository (online documentation): <https://github.com/Georgechikugua/vehicle_non_yielding_project>

Supporting records: [corrected expanded validation](validation_expansion_sequential/summary.md), [original pilot](baseline_pilot/summary.md), [prior qualitative review](baseline_pilot/error_analysis.md), [earlier report](second_progress_report_pilot.md). [One-page PDF](../output/pdf/second_progress_report.pdf).
