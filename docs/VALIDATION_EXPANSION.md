# Fixed-Checkpoint Validation Expansion

## Purpose

Evaluate the existing pilot classifier on more preassigned validation source videos. The experiment changes validation coverage only. It retains the 311-event training set, epoch-22 head, frozen ImageNet ResNet18 weights, input recipe, saved training normalization and decision threshold of 0.5.

The [configuration](../configs/validation_expansion.json) fixes the five added videos before obtaining their model scores. They are all remaining validation-assigned videos in Figshare part 1. They were not selected using prediction outcomes. The official cross-video test set remains excluded.

| Cohort | Videos | Events | Violations | Non-violations |
| --- | --- | ---: | ---: | ---: |
| Original | 015, 017 | 83 | 15 | 68 |
| Added | 003, 013, 031, 033, 037 | 333 | 87 | 246 |
| Combined | All seven above | 416 | 102 | 314 |

The original 83 events were used for checkpoint selection and have been inspected qualitatively. The added 333 were not used for model fitting, epoch selection or threshold selection. Results must distinguish these cohorts; the combined score is not a wholly untouched test score.

## Procedure

1. Download the five source AVIs and verify the released file sizes and MD5 values. Byte-range downloads can resume a local partial file; a video is accepted only after the complete-file checksum passes.
2. Validate the existing video-level assignment, event bounds, expected counts and absence of source-video overlap. Save a protocol snapshot and separate added / combined manifests before feature inference.
3. Sample 16 frames per added event, apply the same VR scene/direction crops and resize to 224 by 224. Extract frozen ResNet18 features with the original preprocessing and software recipe.
4. Load the saved linear head and training feature mean/std. Reconstruct the original cached-input scores as a compatibility check, then infer both original and added cohorts using sequentially decoded inputs without fitting any statistics or parameters.
5. Report original, added and combined metrics, per-video results, confusion matrices and prediction/error tables. Verify the classifier checkpoint and original experiment records are unchanged.

## Commands

From the project root with the existing environment and pilot artifacts:

```powershell
.\.venv\Scripts\python.exe scripts/fetch_sample_data.py --experiment configs/validation_expansion_sequential.json --max-video-mib 768 --jobs 4 --range-mib 16
.\.venv\Scripts\python.exe scripts/evaluate_sequential_validation.py
.\.venv\Scripts\python.exe scripts/verify_input_cache.py --manifest manifests/cv1_validation_expanded.csv --frames outputs/validation_expansion_sequential/frames.npy --report reports/validation_expansion_sequential/input_audit.json
```

The evaluator writes added / expanded manifests and a protocol before inference. Corrected frames and features go to ignored `outputs/validation_expansion_sequential/`; results go to `reports/validation_expansion_sequential/`. Completed metrics are preserved rather than overwritten. No training stage is exposed.

## Completed Evaluation and Decoding Repair

The first expansion retained the pilot's adaptive-seek decoder. An independent sequential source audit found 3,704 of its 5,328 crops differed, including a confirmed one-frame seek offset. The earlier record remains under `reports/validation_expansion/`. The corrected [configuration](../configs/validation_expansion_sequential.json) explicitly selects sequential decoding from frame zero, and both validation cohorts were re-evaluated. All 6,656 corrected crops passed exact source-pixel comparison.

The pilot head and its original training inputs were retained. Corrected-input original validation F1 is 0.6000, added validation F1 is 0.4637, and combined F1 is 0.4802. The original cached-input F1 of 0.6154 remains in the pilot record. The correction changes validation inputs; it is not a retraining experiment. See the [corrected results](../reports/validation_expansion_sequential/summary.md) for full metrics and limitations.

## Interpretation

This checks the generalization of a fixed pilot model to additional source videos within the same dataset. It does not estimate the effect of increasing training data, compare temporal models, or establish transfer to another intersection. Compare violation precision, recall, F1 and AP alongside prevalence and per-video counts. Differences between the original and added cohorts can reflect checkpoint selection, scene conditions and sampling variation; causal explanations require further experiments.
