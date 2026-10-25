# Frozen ResNet18 Mean-Pooling Baseline: Pilot Results

Run date: 25 October 2026

## Experiment

ImageNet-pretrained ResNet18 was frozen. Sixteen frames per localized event were cropped using the published VR region rules and resized to 224×224. The 512-dimensional frame features were averaged over time; feature standardization was fitted on training examples only. A 512-to-2 linear head with 1,026 trainable parameters was optimized.

The pilot used 311 events from six training videos and 83 events from two separate validation videos. All are drawn from the official cross-video training pool. The official test set was not feature-extracted or evaluated. The subset was selected by source-file size for an initial run, not by model performance.

Training ran for 80 epochs with seed 42, AdamW, learning rate 0.001, batch size 64 and inverse-frequency class weights. The predeclared selection rule chose epoch **22** using validation violation F1, with validation loss as a tie-breaker. The score threshold was fixed at 0.5.

## Validation Results

| Metric | Learned baseline | Always non-violation |
| --- | ---: | ---: |
| Accuracy | 81.93% | 81.93% |
| Violation precision | 50.00% | 0.00% |
| Violation recall | 80.00% | 0.00% |
| Violation F1 | 0.6154 | 0.0000 |
| Average precision | 0.6639 | 0.1807 |
| Trapezoidal PR-AUC | 0.6561 | 0.5904 |

The learned classifier detected **12 of 15 violations**, with **12 false alarms** and **3 missed violations**. Both classifiers have the same overall accuracy, but the constant classifier detects no violations. Precision and recall therefore reveal behavior that accuracy alone hides.

Average precision and trapezoidal PR-AUC use different integrations. A constant-score classifier can have a nonzero interpolated PR-AUC; that value should not be interpreted as useful violation detection on its own.

## Confusion Matrix

Rows are true labels; columns are predicted labels.

| True / predicted | Non-violation | Violation |
| --- | ---: | ---: |
| Non-violation | 56 | 12 |
| Violation | 3 | 12 |

![Validation confusion matrix](confusion_matrix.png)

## Training Behavior

Weighted training loss decreased from 0.6143 at epoch 1 to 0.2286 at epoch 80. At the selected epoch, training loss was 0.3790 and validation loss was 0.5241. Validation loss did not improve consistently as training loss continued to fall, indicating a need to investigate generalization rather than simply train longer.

![Training loss and validation F1](learning_curves.png)

## Per-Video Check

| Video | Events | True violations | TP | FN | FP | Violation F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| video_015 | 24 | 1 | 0 | 1 | 1 | 0.0000 |
| video_017 | 59 | 14 | 12 | 2 | 11 | 0.6486 |

The validation set is small and its positive examples are unevenly distributed across the two videos. Per-video results should be read alongside the aggregate metrics.

## Limitations and Next Steps

These are selected-checkpoint validation results for a convenience subset, one seed and one model configuration. They are not an untouched test-set score or a complete Crosswalk MAN reproduction. Fixed RGB region crops do not explicitly identify the key vehicle, and mean pooling discards frame order. The current errors do not by themselves establish which limitation caused each mistake.

All 15 saved errors have since been inspected. The [qualitative review](error_analysis.md) prioritizes interaction timing, target/context association and long-window sampling as hypotheses rather than confirmed causes. Next steps are to expand source-video coverage and compare temporal encoders under the same input and partition policy.

## Reproducible Evidence

- [Run configuration](../../configs/baseline_pilot.json)
- [Grouped split audit](split_audit.json)
- [Metrics and software versions](metrics.json)
- [Epoch history](history.csv)
- [Validation predictions](validation_predictions.csv)
- [Misclassified events](errors.csv)
- [Per-video metrics](per_video_metrics.json)
- [Experiment procedure](../../docs/BASELINE_EXPERIMENT.md)
- [Qualitative error analysis](error_analysis.md)
- [Structured error review](error_review.csv)

Checkpoint weights and frozen feature caches are stored locally under the ignored `outputs/baseline_pilot/` directory.
