# Temporal Model Comparison

## Research question

Can modeling frame order reduce false alarms while retaining the ability to detect non-yielding? The comparison classifies localized interaction clips from the official Crosswalk release. It keeps the visual backbone and event inputs fixed so that the model comparison focuses on how each head uses the frame sequence.

## Difficulty observed in the second report

On the same 416 validation events (102 violations), the original fixed checkpoint produced 79 true positives and 148 false positives at threshold 0.5. Its violation F1 exceeded the all-violation reference and its accuracy was below the all-non-violation reference.

| Decision rule | Accuracy | Violation F1 | Violation recall |
| --- | ---: | ---: | ---: |
| Predict every event as non-violation | 75.48% | 0.0000 | 0.00% |
| Predict every event as violation | 24.52% | 0.3938 | 100.00% |
| Original head at 0.5 | 58.89% | 0.4802 | 77.45% |
| Original head, best validation F1 among thresholds that beat all-non-violation accuracy | 76.20% | 0.3926 | 31.37% |

The sweep is descriptive and uses the original head's existing validation scores. With recall at least 79/102, moving the threshold reduces the minimum false-positive count to 146. Beating all-non-violation accuracy at exactly 79 true positives requires at most 78 false positives, since the difference from all-non-violation accuracy is (TP − FP) divided by the number of clips. This gives the comparison a concrete false-alarm target. [Threshold audit](../reports/third_progress_preparation/baseline_threshold_audit.json) · [Original predictions](../reports/validation_expansion_sequential/expanded_predictions.csv).

A focused review of 12 high-score false positives and 8 low-score false negatives found waiting or creeping in five of the reviewed false positives. Two other false positives showed activity near a different part of the crossing. Two missed violations lasted over 100 seconds and had gaps of 6.87 and 7.37 seconds between sampled frames. These observations motivate testing frame order first and assessing target-specific inputs and denser sampling separately. [Expanded error review](../reports/third_progress_preparation/expanded_error_review.md).

## Comparable training and validation inputs

- Training uses 13 videos and 777 events (208 violations) from the saved cross-video training assignment. The seven additional training videos were selected from the remaining assigned videos in official Figshare part 1 before scoring. The 7-video, 416-event validation set is carried over from the second report.
- Each official event interval is decoded sequentially. Sixteen frames are sampled uniformly and cropped to the official scene/direction region, resized to 224 × 224, and normalized for ImageNet-pretrained ResNet18. The frozen encoder produces 16 ordered 512-dimensional vectors per event. Standardization statistics for head training are fitted on that experiment's training frame features.
- The original validation clips served in checkpoint selection previously. This comparison uses the 416 clips for validation, and the official cross-video test set is reserved for the final evaluation.

## Difficult training examples

The original head scored the 317 officially labeled non-violations in the seven added training videos. The shortlist takes the highest two scores per video, with clip ID as the tie-breaker. All 14 scores exceeded 0.5. Two examples from video 009 were checked against the original source and the released endpoint boxes. In `V009I01089S1D0R0A1` (score 0.918), the target passes after a pedestrian moves clear of its path. In `V009I00787S1D0R0A1` (0.911), a pedestrian moves behind the target after the target follows a lead vehicle into the crossing. Both cases illustrate the importance of the order of vehicle and pedestrian movements. The comparison uses the official labels and the same class weights for all three models. [Candidate list](../reports/third_progress_preparation/hard_negative_candidates.csv).

## Model heads

| Head | Trainable parameters | How it uses the 16 frame features |
| --- | ---: | --- |
| Mean pooling | 1,026 | Averages the 16 frame vectors and applies a two-class linear layer. |
| GRU | 111,106 | A single recurrent layer with hidden width 64 processes the frames in order. The final hidden state feeds the classifier. |
| Small Transformer | 125,762 | Projects the vectors to width 96 and adds learned frame positions. One encoder layer uses four attention heads and a 192-unit feed-forward sublayer. The encoded tokens are averaged and classified. |

The three heads share the cohort, cached frames, visual features, training-derived inverse-frequency class weighting and training budget. The comparison configuration uses AdamW, seed 42, batch size 64, learning rate 0.001, weight decay 0.01 and 80 epochs per head. Checkpoint selection uses validation AP, with violation F1 at 0.5 and lower validation loss as tie-breakers. Head sizes differ, so any difference in scores reflects the compared models as configured.

## Evaluation

Report violation AP and threshold-0.5 precision, recall, F1, accuracy and counts. For a direct false-alarm comparison, also report the fewest false positives attainable at recall of at least 79/102 on the same validation clips. The latter is a diagnostic operating point derived from validation predictions. Select the operating threshold on validation and lock it before the final test. Compare final accuracy with the all-non-violation reference and final violation F1 with the all-violation reference using that test set's class balance.

## Reproduce data preparation

```powershell
.\.venv\Scripts\python.exe scripts/fetch_sample_data.py --experiment configs/temporal_comparison.json --max-video-mib 768 --jobs 4 --range-mib 16
.\.venv\Scripts\python.exe scripts/prepare_temporal_comparison.py
.\.venv\Scripts\python.exe scripts/verify_input_cache.py --manifest outputs/temporal_preparation/input_manifest.csv --frames outputs/temporal_preparation/frames.npy --report reports/third_progress_preparation/input_audit.json
.\.venv\Scripts\python.exe -m crosswalk_data.temporal check --config configs/temporal_comparison.json --real-input --device cuda
```

The preparation script verifies published video size and MD5, checks localization bounds and preserves the video assignments. Frame and feature caches are local artifacts. See the [comparison configuration](../configs/temporal_comparison.json), [data preparation audit](../reports/third_progress_preparation/data_preparation.json) and [source pixel audit](../reports/third_progress_preparation/input_audit.json).

## Completed comparison

All three configurations completed 80 epochs on the shared features. The [comparison results](../reports/temporal_comparison/summary.md) include exact matched-recall false-positive counts, fixed-threshold results and the observed trade-off against the constant baselines.
