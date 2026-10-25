# Pilot Baseline: Qualitative Error Analysis

Review date: 25 October 2026

## Scope and Procedure

The saved epoch-22 classifier produced 12 false positives and 3 false negatives on 83 validation events. This review covers all 15 errors at the original threshold of 0.5. It uses the existing predictions; no model parameters, labels, event intervals or decision thresholds were changed.

For each event, the review examined all 16 cached RGB inputs in time order and the full source image at both detector endpoints. Endpoint boxes identify the intended vehicle; a separate outline identifies the region supplied to the classifier. These overlays appear only in the review images. Denser source sampling was also inspected for the long missed SUV event and the missed van event. This is frame-based qualitative inspection, rather than a frame-by-frame annotation of every road user's motion.

Three cached input frames per error (sample indices 0, 7 and 15) were independently decoded and cropped again. All **45 pixel comparisons matched exactly**. Saved labels and predictions were checked against the validation manifest. The three missed events also contain the raw annotation intervals of the corresponding violation events:

| Missed event | Released detector interval | Corresponding raw annotation interval |
| --- | ---: | ---: |
| V015I00201S0D0R0A0 | 2965-3083 | 2988-3077 |
| V017I00374S0D1R0A0 | 2623-5126 | 2668-5085 |
| V017I01007S0D1R0A0 | 7810-8218 | 7822-8124 |

Frame numbers are zero-based and inclusive. The interval check supports consistency with the released violation labels; it does not replace the official event-matching protocol. There was no evident positive-class reversal or source/cached-pixel mismatch in these checks.

## Main Findings

Subsequent input-index audit: the 45 comparisons above used random seeking as their source reference. A later expansion audit found that seeking can return a neighboring frame; matching that API does not establish exact sequential frame identity. The descriptions here still refer to the actual original model inputs and nominal frame indices. Both validation cohorts were subsequently re-decoded sequentially and re-evaluated without retraining; see the [corrected validation record](../validation_expansion_sequential/summary.md). The original error list and this review's scope are retained.

The errors are provisionally grouped by the next issue worth testing. Each event receives one primary hypothesis for organizing the review; mechanisms can overlap, and the counts are **not confirmed causal attributions**.

| Primary review hypothesis | False positives | False negatives | Total |
| --- | ---: | ---: | ---: |
| Interaction timing / action distinction | 8 | 2 | 10 |
| Target versus surrounding traffic | 3 | 0 | 3 |
| Long event window / sparse temporal sampling | 1 | 1 | 2 |
| Total | 12 | 3 | 15 |

**Waiting and passing are not sufficiently distinguished.** Several non-violation events show a vehicle waiting or moving slowly while pedestrians cross, followed by departure. Examples include V017I00805S0D1R0A1, V017I00888S0D1R0A1 and V017I00955S0D1R0A1. A scene containing both pedestrians and a vehicle is insufficient to determine whether that particular vehicle failed to yield. Averaging frame features removes their order, providing a plausible representation limitation to test.

**The intended vehicle is not explicitly identified in the model input.** In V017I00669S0D1R0A1, the target is a small three-wheeler while a larger SUV occupies the same crop. In the two lower-crosswalk examples V017I00686S1D0R0A1 and V017I00707S1D0R0A1, multiple vehicles and motorcycles share the crop and the most visible pedestrian activity is near the other crosswalk. This makes target/context association a useful hypothesis. It does not demonstrate that the classifier attended to the wrong vehicle; no attribution or target-mask ablation was performed.

**A fixed frame count produces very different sampling densities.** V015I00004S0D1R0A1 lasts 93.07 seconds and V017I00374S0D1R0A0 lasts 83.43 seconds. Their largest gaps between the 16 sampled frames are 6.23 and 5.57 seconds, respectively. The former mostly shows the target sedan remaining near the approach. The latter includes initial movement followed by a long period with the SUV on the crossing. Sparse coverage and the equal weighting of prolonged stationary appearances can obscure brief interactions. The denser inspection confirms that relevant movement exists, but does not establish that a different sampler would correct either prediction.

**Severe occlusion is not the clearest common explanation.** Vehicles, motorcycles and pedestrians overlap in parts of these scenes. In V017I01007S0D1R0A0, the dark-clothed pedestrian is close to, and partly overlaps, the dark van's silhouette. Denser frames nevertheless retain much of the pedestrian's outline. The more direct issue to test is the vehicle-pedestrian motion relationship, with low contrast / partial overlap as a possible contributing factor. None of the 15 cases is assigned severe occlusion as its primary hypothesis; this is not a measured absence of occlusion throughout the videos.

## Event-by-Event Review

FP means a released non-violation predicted as violation; FN means a released violation predicted as non-violation. Scores are the saved violation probabilities, rounded to three decimals. Descriptions below are observations from the inspected frames; the final column is a tentative explanation.

| Event | Error / score | Visible evidence | Primary hypothesis |
| --- | --- | --- | --- |
| V015I00004S0D1R0A1 | FP / 0.591 | The white target sedan stays near the upper-left approach for most of a 93.07 s event while pedestrians cross. A different white SUV is prominent lower in the crop. | Long-window sampling; waiting behavior and other vehicles are secondary factors. |
| V015I00201S0D0R0A0 | FN / 0.251 | The dark sedan turns across the upper-right crosswalk while a pedestrian remains visible near the crossing. Both are represented in the 3.93 s input sequence. | Interaction timing / spatial relationship; no clear major occlusion or sampling gap. |
| V017I00374S0D1R0A0 | FN / 0.229 | The dark SUV approaches and enters the crossing, then remains on it for much of an 83.43 s interval. Pedestrians pass around it. The input gap reaches 5.57 s. | Long-window sampling and dilution by prolonged stationary appearances. |
| V017I00669S0D1R0A1 | FP / 0.518 | The target three-wheeler moves slowly while pedestrians traverse the crop. A larger dark SUV occupies the same crossing and is visually prominent. | Target/context association; waiting/passing order is also relevant. |
| V017I00686S0D0R0A1 | FP / 0.654 | A silver SUV turns across the upper-right crossing as pedestrians move toward the right side; a motorcycle traverses the region as well. The target stays identifiable. | Interaction timing and lane-specific separation. |
| V017I00686S1D0R0A1 | FP / 0.684 | The same silver SUV continues through the lower crossing among a white opposing vehicle and motorcycles. Most pedestrians are near the upper crossing. | Target/context association across simultaneous interactions. |
| V017I00707S1D0R0A1 | FP / 0.758 | The blue target car follows the silver SUV, creeps near the lower crossing, and shares the crop with other cars and motorcycles. | Target/context association; queue movement is a secondary factor. |
| V017I00788S0D0R0A1 | FP / 0.720 | The dark minivan follows a white vehicle; pedestrians appear near the crossing later as the target is already passing through. Motorcycles add overlapping movement. | Interaction timing / passing order, with transient overlap. |
| V017I00805S0D1R0A1 | FP / 0.822 | The blue SUV waits or creeps as a pedestrian group crosses in front, then proceeds as the group clears. Another pedestrian and an opposing vehicle appear later. | Interaction timing; waiting is confused with non-yielding. |
| V017I00829S0D0R0A1 | FP / 0.590 | A white van approaches slowly and pauses while pedestrians pass, then turns through. Another vehicle and motorcycles are present earlier. | Interaction timing; the departure relative to pedestrians matters. |
| V017I00888S0D1R0A1 | FP / 0.684 | The white target vehicle remains near the approach while pedestrians move across, then passes after the group moves to the right. | Interaction timing; stop/wait/advance distinction. |
| V017I00907S1D0R0A1 | FP / 0.697 | A dark sedan passes through the lower crossing with a pedestrian near the right curb. A motorcycle and an opposing SUV are also visible. | Interaction timing and the pedestrian's lane-specific position; surrounding traffic is secondary. |
| V017I00933S0D0R0A1 | FP / 0.526 | Pedestrians traverse the upper crossing while the target white sedan approaches behind another white vehicle, then turns through. | Interaction timing; similar neighboring vehicles can complicate target association. |
| V017I00955S0D1R0A1 | FP / 0.681 | The silver target waits or creeps while several pedestrians cross, then advances before a later pedestrian arrives. | Interaction timing; pedestrian presence alone is not a violation. |
| V017I01007S0D1R0A0 | FN / 0.091 | A dark van and a dark-clothed pedestrian move close together. Their silhouettes partly overlap; the pedestrian remains largely visible in denser frames and emerges beside the van. | Interaction timing / relative motion; partial overlap and low contrast may contribute. |

## Implications for the Next Experiment

1. Expand source-video coverage within the saved assignments before drawing broader performance conclusions. The present two validation videos contain only 15 violations, with just one in video_015.
2. Compare mean pooling, GRU and a small Transformer on identical ordered frame features and source-video splits. This tests temporal encoding; it cannot restore motion that was never sampled or guarantee better target association.
3. Separately test duration-aware or denser sampling for long events. Keep this input change distinct from the temporal-model comparison.
4. If target ambiguity persists, evaluate a target-aware input such as vehicle-box / trajectory information alongside the surrounding scene. Two endpoint boxes do not constitute a complete per-frame trajectory and should not be presented as one.

These are future experiments. This review used only saved validation predictions and pixels. There was no retraining or official test-set evaluation. Because this is an error-only qualitative review without matched correct-event controls, the hypothesis counts should not be interpreted as failure rates or confirmed model explanations.

## Evidence and Sources

- [Saved metrics](metrics.json), [all predictions](validation_predictions.csv) and [original error list](errors.csv).
- [Structured review](error_review.csv) and [review audit](error_review_audit.json), including frame indices and pixel-check results.
- [Review export script](../../scripts/review_pilot_errors.py). Run `python scripts/review_pilot_errors.py` after preparing the pilot frame cache and source videos. It exports review sheets and context frames under the ignored `outputs/baseline_pilot/error_review/` directory; `--verify-only` repeats the pixel checks and denser missed-event views.
- [Official Crosswalk source](https://github.com/Nanasaki-Ai/Crosswalk/tree/2f7b472daaa267c199edc1ecb5aed4ebfc0bf9d3): released clip labels, detector intervals, region definitions and violation annotations. The original benchmark labels are retained.

Source-video frames are kept as local inspection artifacts rather than included in this report's repository assets.
