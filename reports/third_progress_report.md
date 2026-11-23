# Video-Based Vehicle Non-Yielding Detection at Pedestrian Crosswalks

Third Project Progress Report | 23 November 2026
Levi Li | Roy Yuan | Hogan Zhao

## 1. Data and Current Pipeline

We classify localized vehicle-pedestrian interaction clips from the official Crosswalk release [1]. Since Report 2, seven added training videos increased the training set from 311 to 777 events across 13 videos. Validation remains 416 events from seven separate videos. The 3,948 official test events are reserved for final evaluation.

The pipeline reads each event in order, samples 16 frames, crops the official crosswalk region, and resizes each crop to 224 by 224 pixels. Frozen ImageNet ResNet18 encodes each frame as a 512-dimensional vector. The classification heads share the ordered features and use standardization fitted on training data.

## 2. Models

Mean pooling averages the frame features and uses a linear classifier. The single-layer GRU summarizes the sequence in a 64-dimensional hidden state. The small Transformer projects frames to width 96, adds learned positions, applies one four-head attention layer, and averages the resulting frame representations. Each head trained for 80 epochs on the same data. Validation average precision (AP) selected the checkpoints.

## 3. Validation Results

| Model | AP | F1 at 0.5 | Accuracy at 0.5 | False positives at 77.45% recall |
| --- | ---: | ---: | ---: | ---: |
| Mean pooling | 0.4821 | 0.4839 | 61.54% | 150 |
| GRU | 0.5383 | 0.5081 | 70.67% | 137 |
| Transformer | 0.4716 | 0.5206 | 63.70% | 121 |

The GRU ranked violations best overall. At the same recall, Transformer reduced false positives by 29 relative to mean pooling. With 79 true positives, it needs 43 fewer false positives to beat the all-non-violation accuracy reference of 75.48%. At the best-F1 validation thresholds that also beat both constant references, recall ranged from 33.33% to 46.08%.

## 4. Problems and Responses

Sequential decoding addressed frame-index drift. All 19,088 cached crops matched a sequential source audit. We reviewed 12 high-scoring false positives and eight low-scoring false negatives from the previous baseline. Several involved vehicles waiting before moving or pedestrians crossing elsewhere. Two missed events exceeded 100 seconds, leaving about seven seconds between input frames. These cases informed the temporal-head comparison and motivate separate tests of target-vehicle information and sampling density.

## 5. Remaining Work

Build a CPU-capable demo that accepts one localized clip from a supported crosswalk view and returns yielding or non-yielding. Select and lock the final model and threshold on validation, evaluate the official held-out test set, and verify the workflow on a laptop or in Colab.

[1] Hu et al., Crosswalk, IEEE Transactions on Intelligent Transportation Systems, 2025. [Official data and implementation](https://github.com/Nanasaki-Ai/Crosswalk).

Project repository <https://github.com/Georgechikugua/vehicle_non_yielding_project>

Supporting records: [model comparison](temporal_comparison/summary.md), [error review](third_progress_preparation/expanded_error_review.md), [source pixel audit](third_progress_preparation/input_audit.json), [Report 2](second_progress_report.md), [one-page PDF](../output/pdf/third_progress_report.pdf).
