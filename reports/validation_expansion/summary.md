# Fixed-Checkpoint Validation Expansion

Evaluation date: 25 October 2026

This record uses the original adaptive-seek decoder. A subsequent sequential source check found frame-index drift. See the [corrected evaluation](../validation_expansion_sequential/summary.md) for the current results; these earlier metrics and predictions are retained for provenance.

## Protocol

The original epoch-22 ResNet18 mean-pooling head and threshold 0.5 were fixed before predicting the added videos. The training set remains 311 events from six videos. Saved training-only feature means and standard deviations were reused; there was no fitting, checkpoint reselection or threshold tuning.

The added videos are video_003, video_013, video_031, video_033 and video_037: all remaining preassigned validation videos in Figshare part 1. They contain 333 events including 87 violations. The original cohort contains 83 events including 15 violations. Original source videos and official test videos are excluded from the added cohort.

The five new source files passed their published size and MD5 checks. All original validation scores were reconstructed with a maximum absolute difference of 0. Original saved scores are retained in the combined table. The classifier checkpoint SHA-256 was identical before and after inference.

## Results

| Cohort | Videos | Events / violations | Precision | Recall | F1 | AP | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 2 | 83 / 15 | 50.00% | 80.00% | 0.6154 | 0.6639 | 81.93% |
| Added | 5 | 333 / 87 | 33.50% | 77.01% | 0.4669 | 0.4332 | 54.05% |
| Combined | 7 | 416 / 102 | 35.27% | 77.45% | 0.4847 | 0.4383 | 59.62% |

Violation (official class 0) is the positive class. AP is average precision for clip classification, rather than the official EIoU-based event-detection AP.

## Confusion Counts

| Cohort | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: |
| Original | 56 | 12 | 3 | 12 |
| Added | 113 | 133 | 20 | 67 |
| Combined | 169 | 145 | 23 | 79 |

![Added and combined validation confusion matrices](confusion_matrices.png)

## Per-Video Results

| Video | Cohort | Events / violations | Precision | Recall | F1 | AP |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| video_003 | Added | 53 / 8 | 10.00% | 12.50% | 0.1111 | 0.1877 |
| video_013 | Added | 49 / 17 | 47.62% | 58.82% | 0.5263 | 0.5397 |
| video_015 | Original | 24 / 1 | 0.00% | 0.00% | 0.0000 | 0.1667 |
| video_017 | Original | 59 / 14 | 52.17% | 85.71% | 0.6486 | 0.7020 |
| video_031 | Added | 80 / 20 | 40.00% | 90.00% | 0.5538 | 0.5979 |
| video_033 | Added | 68 / 14 | 24.56% | 100.00% | 0.3944 | 0.3422 |
| video_037 | Added | 83 / 28 | 35.82% | 85.71% | 0.5053 | 0.5529 |

## Constant Non-Violation Reference

| Cohort | Constant accuracy | Constant AP |
| --- | ---: | ---: |
| Original | 81.93% | 0.1807 |
| Added | 73.87% | 0.2613 |
| Combined | 75.48% | 0.2452 |

The constant classifier has zero violation precision, recall and F1 for every cohort. Its AP equals that cohort's violation prevalence; accuracy and AP must therefore be read with the cohort composition.

## Interpretation and Limits

The added cohort provides a broader check of the same model without changing its training. Compare it with the original cohort separately: the original 83 events were used to select epoch 22, so the combined score should not be described as a wholly untouched evaluation. Different cohort prevalences and source-video conditions can change the aggregate metrics.

These are still validation results from one intersection, one trained model and one seed. No official test features or metrics were produced. Expanded validation does not establish cross-intersection generalization or an advantage for GRU or Transformer. New errors are listed for later review; no manual cause labels are assigned to them by this evaluation script.

## Reproduction

```powershell
.\.venv\Scripts\python.exe scripts/fetch_sample_data.py --experiment configs/validation_expansion.json --max-video-mib 768 --jobs 4 --range-mib 16
.\.venv\Scripts\python.exe -m crosswalk_data.validation index
.\.venv\Scripts\python.exe -m crosswalk_data.validation extract
.\.venv\Scripts\python.exe -m crosswalk_data.validation evaluate
```

The original checkpoint, source videos and original feature cache are required locally. The evaluator refuses to overwrite completed metrics. `extract` prepares frames and performs frozen inference only.

- [Locked configuration](../../configs/validation_expansion.json)
- [Protocol and source checks](protocol.json)
- [Metrics and model hashes](metrics.json)
- [Added predictions](added_predictions.csv)
- [Combined predictions](expanded_predictions.csv)
- [Combined error list](errors.csv)
- [Original pilot record](../baseline_pilot/summary.md)
