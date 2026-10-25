# First Baseline Experiment

## Goal and Scope

Establish a runnable frozen-feature classifier with a video-disjoint validation set, learning curves and clip-level metrics. This is a pilot experiment drawn from the official cross-video training pool. It is not the complete Crosswalk benchmark evaluation.

The experiment configuration is recorded in [baseline_pilot.json](../configs/baseline_pilot.json). Labels and event intervals come from the official release pinned in [data_sources.json](../configs/data_sources.json).

## Partition Policy

The 60 even-numbered source videos and their 3,948 clips remain the official cross-video test set. They are not downloaded, feature-extracted or evaluated for this pilot.

From the 60 official training videos, 12 validation videos were selected with seed 42. The previously inspected development video `video_019` was fixed to training before this selection. The complete resulting assignment contains 3,025 training clips and 751 validation clips, and is saved in `manifests/cv1_train.csv`, `manifests/cv1_validation.csv` and `manifests/cv1_test.csv`.

For the first run, the six smallest eligible training videos and two smallest eligible validation videos available in Figshare part 1 were selected by published file size. This reduces initial acquisition cost. Selection did not use model scores, but it is a convenience subset and should not be treated as representative of the complete dataset.

| Pilot partition | Source videos | Violations | Non-violations | Total |
| --- | --- | ---: | ---: | ---: |
| Training | 019, 021, 023, 025, 027, 029 | 59 | 252 | 311 |
| Validation | 015, 017 | 15 | 68 | 83 |

No source video occurs in more than one experiment partition. Validation checkpoint selection and any later tuning must not use official test results.

## Input and Frozen Features

- Sample 16 frames uniformly between each released detector event's inclusive endpoints.
- Apply the official VR region crop selected by crosswalk scene and vehicle direction. Resize the crop directly to 224×224, then apply ImageNet mean/std normalization.
- Read pixels from the source AVI. Inspection overlays, displayed class names and clip identifier text are not model inputs.
- Load ResNet18 `IMAGENET1K_V1` weights, replace the original classifier with an identity layer and keep the encoder frozen in evaluation mode.
- Cache a 16×512 feature sequence for each event. Frozen feature extraction uses mixed precision; cached features are stored as float32.
- Average the feature sequence over time. Fit feature standardization using pilot training features only, and apply those same statistics to validation.

The fixed crop does not explicitly mark the key vehicle. Overlapping interactions in the same region may therefore be ambiguous, which should be investigated in error analysis.

## Trainable Baseline

Only a 512-to-2 linear classification head is trained: 1,026 trainable parameters. The visual backbone receives no gradient updates.

The initial run uses seed 42, AdamW, learning rate 0.001, weight decay 0.01, batch size 64 and 80 epochs. Cross-entropy class weights are inverse class frequencies calculated on the pilot training labels. Select the checkpoint with the highest validation violation F1 at threshold 0.5, breaking ties using validation loss. These choices are fixed in the configuration before training.

## Evaluation and Evidence

The positive event is violation, official class 0. Report precision, recall and F1 for that class, accuracy, average precision and trapezoidal PR-AUC. Confusion matrices use the order `[non_violation, violation]` on both axes, giving `[[TN, FP], [FN, TP]]`.

Include an always-non-violation reference measured on the same validation labels. Its validation accuracy is 68/83 (81.93%) and violation recall/F1 are zero. The full dataset's majority proportion is not a substitute for this validation-specific reference.

The training entry point saves checkpoint weights under ignored `outputs/` and tabular metrics, learning curves, predictions and confusion matrices under `reports/baseline_pilot/`. Selected-checkpoint validation performance is not an unbiased test-set result. The pilot contains only two validation videos, one random seed and one initial training configuration.

## Commands

Install the data dependencies first, then the matched PyTorch wheels and training/reporting dependencies listed in the repository's requirements files. From the project root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-torch.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv\Scripts\python.exe scripts/fetch_sample_data.py --experiment configs/baseline_pilot.json --max-video-mib 512 --jobs 3
.\.venv\Scripts\python.exe -m crosswalk_data index
.\.venv\Scripts\python.exe -m crosswalk_data.baseline split
.\.venv\Scripts\python.exe -m crosswalk_data.baseline prepare
.\.venv\Scripts\python.exe -m crosswalk_data.baseline extract
.\.venv\Scripts\python.exe -m crosswalk_data.baseline train
.\.venv\Scripts\python.exe -m crosswalk_data.baseline summarize
```

`extract` performs frozen inference only. `train` starts the optimization loop. A completed run is retained; reruns must use new output/report directories rather than silently replacing recorded results.

## Completed Pilot

The first 80-epoch run is complete. The selected epoch-22 checkpoint achieved validation violation precision of 50.00%, recall of 80.00%, F1 of 0.6154 and accuracy of 81.93%. The official test set was not evaluated. See [summary.md](../reports/baseline_pilot/summary.md) for the full result table, curves, confusion matrix and limitations.

The `summarize` stage checks the saved predictions against the reported metrics and regenerates the result record and error tables. It does not run optimization.

## Qualitative Review

All 15 pilot errors have been inspected. See [error_analysis.md](../reports/baseline_pilot/error_analysis.md) for the frame-review procedure, per-event observations and tentative explanations. Review sheets use the exact cached model inputs; displayed endpoint boxes are inspection aids only.

```powershell
.\.venv\Scripts\python.exe scripts/review_pilot_errors.py
```

This exports sheets and source context under ignored `outputs/baseline_pilot/error_review/`. It also checks three cached frames per error against independently decoded source pixels. `--verify-only` repeats these checks and denser missed-event exports without rebuilding all sheets. Neither mode loads or updates model parameters.
