# Expanded Validation Error Review

Review date: 23 November 2026

## Scope and Method

This review covers 20 errors from the five videos added for the second progress report. It uses the saved predictions from the original epoch-22 mean-pooling head on sequentially decoded inputs at threshold 0.5. That added cohort contains 333 events, 135 false positives and 20 false negatives.

Within each video, false positives were selected from the highest violation scores and false negatives from the lowest. Ties were ordered by clip ID. The review sampled 2 FP and 4 FN from video_003, 2 FP and 1 FN from video_013, 2 FP and 1 FN from video_031, 4 FP from video_033, and 2 FP and 2 FN from video_037. It emphasizes high-confidence errors and covers all five added videos. This purposive sample is suitable for finding examples and generating hypotheses about the input, with no matched correct-event controls or estimates of how common each pattern is.

All 16 cached 224 × 224 crops were inspected in temporal order for each clip. Full source images with released endpoint boxes identify the target before and after the event. Source contact sheets contain 24 positions across each interval for additional context. Frames were independently decoded from frame zero, and all 320 input crop comparisons matched the existing cache exactly. Crop box overlays identify review context only. The release provides target boxes at the endpoints, so continuous target trajectories and action causes remain hypotheses. Scores and labels are carried over from the saved run. [Saved errors](../validation_expansion_sequential/errors.csv) · [Validation manifest](../../manifests/cv1_validation_expanded.csv) · [Evaluation protocol](../validation_expansion_sequential/summary.md)

## What the Frames Show

- **Waiting or creeping near pedestrians.** Five high-scoring false positives show a target that remains almost stationary or advances only slightly while people walk across, with later passage visible in four cases. In V031I00639S1D0R0A1, two people move away from the target path before the white car passes. In V037I02017S0D0R0A1, the silver vehicle moves very little while pedestrians traverse the upper crossing, yet receives a score of 0.947. These clips give concrete examples of labeled non-violations with both a vehicle and crossing pedestrians in view.
- **Pedestrians around a different crossing or lane.** Two of the four sampled video_033 false positives show a truck or car passing through its part of the upper crossing while activity is visible around other parts of the junction. Both scores exceed 0.95. Another non-violation shows a pedestrian entering behind the departing target van. Shared scene crops make target identity, pedestrian position and passing order relevant even when frame gaps are short.
- **Sparse sampling and incomplete views.** Two missed events from video_003 last 102.67 and 110.17 seconds, with sampled-frame gaps up to 6.87 and 7.37 seconds. Many inputs show queued traffic in nearly the same positions. A missed green truck in video_013 also illustrates the bounds of the fixed crop, which contains about 54% of its released start box and 43% of its end box by image area. The sparse sequences and partial views motivate separate input experiments. Whether they caused the scores, or whether neighboring vehicles or short periods of overlap contributed, remains open.

## Case Notes

FP denotes false positive and FN denotes false negative. Times are relative to the released clip start. The listed scores are the saved violation scores, rounded to three decimals.

| Clip | Error | Score | Visible evidence and review interpretation |
| --- | --- | ---: | --- |
| V003I01145S0D1R0A1 | FP | 0.886 | The light-colored vehicle stays near the upper approach while successive walkers pass. It advances in the final few seconds as people clear its path. |
| V003I01050S0D0R0A1 | FP | 0.704 | The narrow, headlit target moves through the right side of the upper crossing. Other two-wheelers pass nearby and a walker is visible farther left. Different actors share the crop. |
| V013I01604S0D0R0A1 | FP | 0.841 | A red car is ahead of the silver target. Pedestrians gather along the right curb while the silver car enters and passes through the crossing. |
| V013I00119S0D0R0A1 | FP | 0.810 | The dark car stays near the right approach in early frames while pedestrians move to both edges of the crossing, then turns through. |
| V031I00639S1D0R0A1 | FP | 0.957 | The white car inches forward while two people walk toward the left edge, then proceeds across the lower marking after they move away from its path. |
| V031I00002S1D0R0A1 | FP | 0.875 | A white car stays short of the lower crossing while two pedestrians walk left, then advances. Another white vehicle is visible in front at the clip start. |
| V033I00484S0D1R0A1 | FP | 0.963 | A pedestrian enters from the right around six seconds in, while the light van is already near the far edge of the upper crossing. The pedestrian passes behind it. |
| V033I01671S0D1R0A1 | FP | 0.958 | The white box truck proceeds through its side of the upper crossing. Pedestrians in the full scene are visible elsewhere, including at the lower crossing. |
| V033I01227S0D1R0A1 | FP | 0.954 | The silver car proceeds through the upper crossing while a pedestrian group traverses another part of the junction outside the crop. |
| V033I00001S1D1R0A1 | FP | 0.948 | The silver car advances through the lower crossing. People stand on its left and several motorcycles travel on its right. |
| V037I00323S1D0R0A1 | FP | 0.961 | A brightly lit truck advances through the region. People are visible around the upper marking and along the edges of the lower crossing. Glare and a neighboring vehicle are visible in the input. |
| V037I02017S0D0R0A1 | FP | 0.947 | The silver vehicle makes little progress in this 1.93-second interval while pedestrians walk across the upper marking. The clip ends with the vehicle still near the edge. |
| V003I00165S1D1R0A0 | FN | 0.027 | A silver pickup makes little or no progress for many input frames while people pass intermittently. The 102.67-second interval leaves gaps of up to 6.87 seconds between model inputs. |
| V003I01193S1D1R0A0 | FN | 0.241 | A dark hatchback waits behind a light vehicle, then advances late while pedestrians are near its left side on the lower marking. |
| V003I00001S0D1R0A0 | FN | 0.294 | A light sedan approaches among similar cars and stays near the crossing for much of the clip. The 110.17-second interval leaves gaps of up to 7.37 seconds. |
| V003I00002S1D1R0A0 | FN | 0.302 | The white target appears nearly stationary across several frames as a pedestrian crosses in front. It advances visibly after the pedestrian is farther toward the right. The sampled view leaves the basis of the released violation label unclear. |
| V013I01459S1D0R0A0 | FN | 0.220 | The green truck advances while a dark-clothed pedestrian approaches and then passes behind it. The fixed region cuts off much of the truck at both detector endpoints. |
| V031I00373S1D1R0A0 | FN | 0.154 | Pedestrians move past the left side of the box truck and along its right edge near a pink car. The truck advances late. Several actors and partial views complicate timing assessment. |
| V037I01365S0D0R0A0 | FN | 0.323 | The blue car moves slowly across the upper crossing. People near the right curb blend with a cluster of riders, and some cross toward the end. The critical target–pedestrian ordering is unclear in the sampled views. |
| V037I01636S1D0R0A0 | FN | 0.375 | The dark truck remains close to the lower crossing through several pedestrian groups, then advances in the last sampled positions. The 35.30-second interval leaves gaps up to 2.37 seconds. |

## Implications for the Model Comparison

Use the observed false-positive patterns to identify hard negatives within training videos. Candidates include a driver waiting or creeping until pedestrians clear its path, a target passing before pedestrians enter, and a vehicle passing its part of the crossing while people use an adjacent part. The reviewed clips belong to validation and serve as error examples for identifying analogous training cases.

Compare mean pooling and temporal heads first on identical ordered features. Assess denser sampling for long events or target-aware crops separately, because they change the input rather than just how the model aggregates frames.
