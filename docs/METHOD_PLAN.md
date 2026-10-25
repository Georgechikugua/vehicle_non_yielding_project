# Method and Experiment Plan

Decision date: 25 October 2026

## Task and Scope

The initial task is binary classification of pedestrian–vehicle interaction clips. The input is a localized event with its source video, key vehicle and crosswalk region; the output is violation or non-violation.

The project will use transfer learning with a pretrained visual backbone. The published Crosswalk MAN architecture may be examined as a reference, but the proposed classifier is not an exact implementation of MAN. Clip-classification results will be distinguished from the original complete event-detection results.

## Data Decisions

- Adopt the official Crosswalk dataset, released clip labels and event localization results. Reuse the official preprocessing products where suitable, rather than rebuilding the detector and tracker at the start.
- Preserve the source video, track and scene identifiers, including the official encoding `0 = violation` and `1 = non-violation`. Use `is_violation` as an explicit indicator when a metric expects the positive class to be encoded as one.
- Retain the original train/test assignments for the chosen official benchmark. Select validation videos only from its training partition, keeping a source video's training and validation clips together. Do not use the test set for architecture selection, threshold tuning or checkpoint selection.
- Cross-video is the primary benchmark. Seed-42 grouped validation assignments and the first pilot subset are saved in `configs/baseline_pilot.json` and the `manifests/cv1_*.csv` files. Cross-scene remains a separate possible extension; it intentionally uses different crosswalk regions from overlapping source videos and must not be described as a video-disjoint train/test evaluation.
- Raw annotation `group_id` and detector `track_id` are different identifiers. The endpoint annotation archive contains violation events only; absent annotations do not supply negative labels. The released benchmark files provide the clip classes.
- Use the current 18-event development sample to check decoding, label alignment and pipeline execution. It is not sufficient for an independent train/validation/test experiment.
- Retain source attribution and follow the dataset's published usage terms. Raw videos and downloaded archives remain outside Git tracking.

## Classification Pipeline

```text
Official event localization
    -> event clip and crosswalk-region crop
    -> sampled frames
    -> ImageNet-pretrained ResNet18
    -> frame feature sequence
    -> temporal module and classification head
    -> violation / non-violation
```

The first baseline uses the published scene/direction-specific VR crop coordinates, uniformly samples 16 frames, resizes each crop to 224×224 and applies ImageNet normalization. Existing full-frame preview clips are inspection outputs rather than the model input. The baseline input policy and its limitations are specified in [BASELINE_EXPERIMENT.md](BASELINE_EXPERIMENT.md).

## Transfer Learning Stages

### Stage A: Frozen Visual Backbone

Load ImageNet-pretrained ResNet18 weights, freeze the visual backbone and put it in evaluation mode for feature extraction. Cache the frame features and train only the temporal module and classification head.

The newly added modules require supervised training. Their random initialization does not mean that the complete visual model is being trained from scratch. This stage is fixed-feature transfer learning; it will not be described as fine-tuning the frozen backbone.

### Stage B: Optional Partial Fine-Tuning

After the frozen-feature comparisons, consider unfreezing the final visual block and using a lower learning rate for the backbone. Compare against the frozen-backbone result under the same evaluation protocol.

Backbone fine-tuning requires forward/backward computation through the selected visual layers. Frozen feature caches cannot be used as a replacement for that computation. Whether this stage is needed will depend on the validation results.

## Planned Comparisons

| Model | Visual representation | Trainable component in Stage A | Purpose |
| --- | --- | --- | --- |
| Mean pooling + classifier | Shared pretrained ResNet18 frame features | Classification head | Reference without an explicit temporal encoder |
| GRU + classifier | Same frame features | GRU and classification head | Recurrent temporal baseline |
| Small Transformer + classifier | Same frame features | Projection, positional representation, Transformer and classification head | Main temporal modeling approach |

Use the same clip preprocessing, benchmark partition, validation policy and metric definitions across these comparisons. Record the trainable parameter counts and training configuration; account for model size when interpreting differences. No advantage for Transformer over GRU is assumed in advance.

## Role of YOLO and Official Weights

YOLO and tracking address person/vehicle localization and identities. They do not replace the event-level temporal classifier in this plan. The first classification experiments will reuse the released event information.

For a later complete-video demonstration, use an existing detector and tracker, then construct interaction events and pass them to the classifier. Detector fine-tuning is an optional later step if detection quality requires it and suitable detection annotations are available. Event class labels alone are not a complete person/vehicle detection training set.

The authors also provide MAN checkpoints. Their availability, loading compatibility and corresponding benchmark must be verified before use. Any comparison must state the checkpoint provenance, input representation and evaluation protocol. Loading an official checkpoint for inference is separate from training the proposed classifier.

## Evaluation

Report violation-class precision, recall and F1, plus AP / PR-AUC and accuracy. Define the score for the positive class, the threshold-selection policy and the AP / PR-AUC implementations. Inspect missed violations and false alarms. Any class weighting or sampling policy must be selected using training/validation data and recorded in the experiment configuration.

The complete Crosswalk event-detection AP uses localization and EIoU. It will not be presented as equivalent to clip-classification AP.

## Current Status and Next Steps

The first mean-pooling baseline has completed 80 training epochs on the eight-video pilot assignment. The selected epoch-22 checkpoint obtained validation violation F1 of 0.6154 and recall of 80.00%; it produced 12 false positives and 3 false negatives. These are validation findings on 83 events, not a full benchmark test result. See the [pilot result record](../reports/baseline_pilot/summary.md) for evidence and limitations.

The original 15 errors were inspected, and five additional validation videos were evaluated with the fixed head. Correcting random-seek frame drift and re-decoding both cohorts sequentially gives F1=0.4637 on 333 added events and F1=0.4802 on all 416 validation events. Training still uses the original 311-event run. The head was not retrained after the decoding repair. See the [expanded validation](../reports/validation_expansion_sequential/summary.md).

Next: expand training coverage within the saved assignments, inspect added errors and implement GRU / Transformer comparisons using the same ordered features. New inputs should explicitly use sequential decoding; legacy caches remain for historical reproduction.

## References

- [Crosswalk official implementation and dataset](https://github.com/Nanasaki-Ai/Crosswalk)
- [PyTorch transfer learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
- [Torchvision ResNet18 pretrained weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
- [Ultralytics tracking documentation](https://docs.ultralytics.com/modes/track/)
- [Data preparation and verified counts](DATA_GUIDE.md)
