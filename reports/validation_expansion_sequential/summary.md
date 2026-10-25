# Fixed-Checkpoint Validation Expansion

Evaluation date: 25 October 2026

## Protocol

The original epoch-22 ResNet18 mean-pooling head and threshold 0.5 were fixed before predicting the added videos. The training set remains 311 events from six videos. Saved training-only feature means and standard deviations were reused; there was no fitting, checkpoint reselection or threshold tuning.

The added videos are video_003, video_013, video_031, video_033 and video_037: all remaining preassigned validation videos in Figshare part 1. They contain 333 events including 87 violations. The original cohort contains 83 events including 15 violations. Original source videos and official test videos are excluded from the added cohort.

The five new source files passed their published size and MD5 checks. Legacy cached-input scores were reproduced with a maximum absolute difference of 0. Both validation cohorts were then re-evaluated using sequential decoding; the original scores are preserved in the earlier records rather than silently replaced. The head was not retrained after correcting decoding. The classifier checkpoint SHA-256 was identical before and after inference.

## Results

| Cohort | Videos | Events / violations | Precision | Recall | F1 | AP | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 2 | 83 / 15 | 48.00% | 80.00% | 0.6000 | 0.6647 | 80.72% |
| Added | 5 | 333 / 87 | 33.17% | 77.01% | 0.4637 | 0.4402 | 53.45% |
| Combined | 7 | 416 / 102 | 34.80% | 77.45% | 0.4802 | 0.4464 | 58.89% |

Violation (official class 0) is the positive class. AP is average precision for clip classification, rather than the official EIoU-based event-detection AP.

## Decoding Correction and Preserved Reference

A source check confirmed that random seeking can return a neighboring frame: a requested frame 817 matched sequential frame 816 in one inspected case. The first expanded cache differed from sequential source decoding for 3,704 of 5,328 crops. That count measures pixel mismatches, not a universal offset or a classification error rate. The corrected cache decodes from source frame zero without random seeks. Both original and added validation clips use this correction; the trained head and its original training-fitted normalization remain unchanged.

| Earlier adaptive-seek cohort | F1 | AP |
| --- | ---: | ---: |
| Original | 0.6154 | 0.6639 |
| Added | 0.4669 | 0.4332 |
| Combined | 0.4847 | 0.4383 |

The earlier [expansion record](../validation_expansion/summary.md) and [pilot record](../baseline_pilot/summary.md) are preserved. The head was trained on legacy adaptive-seek inputs. Corrected validation checks the fixed head after an input-decoding repair; it is not a controlled estimate of a training-data increase or of the decoding repair alone.

## Confusion Counts

| Cohort | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: |
| Original | 55 | 13 | 3 | 12 |
| Added | 111 | 135 | 20 | 67 |
| Combined | 166 | 148 | 23 | 79 |

![Added and combined validation confusion matrices](confusion_matrices.png)

## Per-Video Results

| Video | Cohort | Events / violations | Precision | Recall | F1 | AP |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| video_003 | Added | 53 / 8 | 10.00% | 12.50% | 0.1111 | 0.1755 |
| video_013 | Added | 49 / 17 | 43.48% | 58.82% | 0.5000 | 0.5382 |
| video_015 | Original | 24 / 1 | 0.00% | 0.00% | 0.0000 | 0.1667 |
| video_017 | Original | 59 / 14 | 50.00% | 85.71% | 0.6316 | 0.7025 |
| video_031 | Added | 80 / 20 | 40.91% | 90.00% | 0.5625 | 0.6176 |
| video_033 | Added | 68 / 14 | 24.56% | 100.00% | 0.3944 | 0.3531 |
| video_037 | Added | 83 / 28 | 35.29% | 85.71% | 0.5000 | 0.5546 |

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
.\.venv\Scripts\python.exe scripts/fetch_sample_data.py --experiment configs/validation_expansion_sequential.json --max-video-mib 768 --jobs 4 --range-mib 16
.\.venv\Scripts\python.exe scripts/evaluate_sequential_validation.py
.\.venv\Scripts\python.exe scripts/verify_input_cache.py --manifest manifests/cv1_validation_expanded.csv --frames outputs/validation_expansion_sequential/frames.npy --report reports/validation_expansion_sequential/input_audit.json
```

The original checkpoint, source videos and original feature cache are required. Completed metrics are preserved rather than overwritten. Frozen feature extraction and head inference do not update parameters.

- [Corrected evaluation configuration](../../configs/validation_expansion_sequential.json)
- [Locked protocol](protocol.json)
- [Metrics and model hashes](metrics.json)
- [Sequential source-pixel audit](input_audit.json)
- [Added predictions](added_predictions.csv)
- [Combined predictions](expanded_predictions.csv)
- [Combined error list](errors.csv)
