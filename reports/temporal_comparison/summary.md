# Temporal Model Comparison Results

Training and evaluation date: 23 November 2026

## Protocol

All three heads trained for 80 epochs on 777 events from 13 source videos (208 violations) and were compared on the same 416 validation events from seven other videos (102 violations). They shared 16 ordered, sequentially decoded frame features per event from frozen ImageNet-pretrained ResNet18, training-only standardization and inverse-frequency class weights. Each checkpoint was selected by validation AP, with violation F1 at 0.5 and lower validation loss as tie-breakers. The comparison used seed 42 and retained the official cross-video test set for final evaluation. [Configuration](../../configs/temporal_comparison.json) · [Data and models](../../docs/TEMPORAL_COMPARISON.md)

## Results at a fixed threshold of 0.5

| Model | Selected epoch | AP | Precision | Recall | Violation F1 | Accuracy | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean pooling | 76 | 0.4821 | 36.06% | 73.53% | 0.4839 | 61.54% | 133 | 27 |
| GRU | 28 | **0.5383** | 43.15% | 61.76% | 0.5081 | 70.67% | 83 | 39 |
| Transformer | 8 | 0.4716 | 38.50% | **80.39%** | **0.5206** | 63.70% | 131 | 20 |

Violation is the positive class. GRU gives the highest AP across the full ranking, and Transformer gives the highest recall and F1 at 0.5. All three exceed the all-violation F1 reference (0.3938) and fall below the all-non-violation accuracy reference (75.48%) at this threshold. [Per-video and aggregate metrics](metrics.json) · [Prediction scores](validation_predictions.csv)

## False positives at the same recall

An exploratory sweep of saved validation scores found thresholds attaining exactly 79/102 true positives (77.45% recall) for each model. Among thresholds with that recall, the lowest observed false-positive counts were:

| Model | Threshold | True positives | False positives |
| --- | ---: | ---: | ---: |
| Mean pooling | 0.427193 | 79 | 150 |
| GRU | 0.061757 | 79 | 137 |
| Transformer | 0.566264 | 79 | **121** |

Thresholds in the table are rounded. The detailed metrics also show an at-least-79-TP calculation, which selects 80 true positives for mean pooling with the same 150 false positives. Transformer made 29 fewer false alarms than mean pooling at exactly the same recall, a 19.3% reduction. Video 033 accounted for 15 of the 29 net reductions. With 79 true positives, beating the all-non-violation accuracy reference requires at most 78 false positives. Transformer is 43 false alarms away from that target.

## The accuracy–recall trade-off

For each model, the table shows the point with the best violation F1 among thresholds whose accuracy exceeds the all-non-violation reference. These points also exceed the all-violation F1 reference.

| Model | Accuracy | Violation F1 | Recall |
| --- | ---: | ---: | ---: |
| Mean pooling | 76.44% | 0.4096 | 33.33% |
| GRU | 76.20% | **0.4870** | **46.08%** |
| Transformer | 75.72% | 0.4656 | 43.14% |

These sweeps use the same validation clips as checkpoint selection and describe operating points on this cohort. They support two different comparisons: GRU ranks violations better overall, and Transformer makes fewer false alarms near the recall used in the second report. Meeting both baselines while retaining that recall remains open. Video 003 remains challenging, with AP between 0.1526 and 0.2110 across all three heads. The [error review](../third_progress_preparation/expanded_error_review.md) provides examples that motivate testing target-aware features and long-clip sampling.
