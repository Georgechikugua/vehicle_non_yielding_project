# Data Preparation

## Scope and Sources

The data preparation code validates the released benchmark labels, reconstructs event intervals from the official localization files, and exports a small development preview. It does not train a model.

The reference implementation is pinned to Crosswalk commit `2f7b472daaa267c199edc1ecb5aed4ebfc0bf9d3`. Download locations and frame conventions are recorded in [data_sources.json](../configs/data_sources.json).

- [Crosswalk repository and data description](https://github.com/Nanasaki-Ai/Crosswalk)
- [Pinned reference revision](https://github.com/Nanasaki-Ai/Crosswalk/tree/2f7b472daaa267c199edc1ecb5aed4ebfc0bf9d3)
- [Figshare videos 001–040](https://figshare.com/articles/dataset/video_001_avi_video_040_avi/29983897)

Raw videos, downloaded archives, reference source files and previews are stored in ignored directories. The download script retrieves one development video, not the entire video collection.

## Adopted Data Policy

Use the official data, released labels, localization results and suitable preprocessing products as the experiment foundation. No new annotation effort or detector retraining is required for the first clip-classification experiments. Preserve source attribution and the original test partition of the chosen benchmark; select validation videos only from its training partition.

Cross-video and cross-scene are different protocols, and the primary benchmark is still to be selected. Cross-scene separates crosswalk regions and therefore does not imply video-disjoint train/test sets. The training/validation video grouping must be applied within the selected protocol rather than silently replacing its test definition.

The pretrained visual backbone, temporal-model comparisons and optional detector integration are described in [METHOD_PLAN.md](METHOD_PLAN.md).

## Installation

Use Python 3.12–3.13 and run these commands from the project root. The current data workflow was checked with Python 3.12.10.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The pinned data dependencies are NumPy 2.5.4, OpenCV headless 4.14.0.94 and Pillow 12.3.0. A libarchive-based `tar` with RAR support is required to extract the official archives. FFmpeg is required to export the example event clips. Both commands must be available on `PATH`.

Training dependencies are specified separately: `requirements-torch.txt` selects matched PyTorch/Torchvision CUDA 13.0 wheels, and `requirements-train.txt` adds scikit-learn and Matplotlib. Installation and first-run commands are in [BASELINE_EXPERIMENT.md](BASELINE_EXPERIMENT.md).

## Reproduce the Data Check

```powershell
.\.venv\Scripts\python.exe scripts/fetch_sample_data.py
.\.venv\Scripts\python.exe -m crosswalk_data index
.\.venv\Scripts\python.exe -m crosswalk_data preview --per-class 2
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The default download selects `video_019.avi`, a five-minute source video containing both classes in the official clip labels. It is a development example, not a representative evaluation set. The source file is approximately 227 MB; the two annotation/localization archives together are below 2 MB. The video download is checked against its published size and checksum.

## Label and Event Conventions

| Field | Meaning |
| --- | --- |
| `label = 0` / `A0` | Violation |
| `label = 1` / `A1` | Non-violation |
| `is_violation` | Explicit positive-class indicator: 1 for violation, 0 otherwise |
| `scene = 0` / `S0` | Upper crosswalk |
| `scene = 1` / `S1` | Lower crosswalk |
| `track_id` | Key vehicle ID in the released detector pipeline |
| `group_id` | Event ID in the raw Labelme annotations; it is not the detector track ID |

Scene must remain part of event identity. For example, `V019I00021S0D1R0A0` and `V019I00021S1D1R0A1` refer to the same tracked vehicle at different crossings and have different labels.

The raw annotation archive contains **3,944 endpoint JSON files describing 1,972 violation events**. It contains no non-violation endpoint annotations. Unannotated video intervals must not automatically be assigned a non-violation label.

Class labels for the 7,724 released clips come from the official benchmark label files. The numeric class column in the localization text files is a placeholder written as zero by `filtering_3.py`; it is not the event class. The code joins the benchmark labels to localization intervals using video, track and scene.

Manifest frame indices are zero-based and both endpoints are inclusive. Released localization text indices are reduced by one, consistent with the conversion in `preprocessing_vr.py`. Raw JSON image filenames already use the zero-based image index. Detector interval endpoints and manually annotated ground-truth endpoints need not coincide.

## Verified Counts

| Released partition | Violations | Non-violations | Total |
| --- | ---: | ---: | ---: |
| All clips | 1,972 | 5,752 | 7,724 |
| Cross-video training | 974 | 2,802 | 3,776 |
| Cross-video test | 998 | 2,950 | 3,948 |
| Cross-scene training | 1,125 | 3,021 | 4,146 |
| Cross-scene test | 847 | 2,731 | 3,578 |

The initial source video `video_019` provides 18 readable released events: 4 violations and 14 non-violations. Four preview clips were exported, two from each class. The first baseline used eight source videos and 394 events: 311 for training and 83 for validation. The retained `sample_events.csv` and `reports/data_audit.json` describe that snapshot.

The validation expansion adds five videos and 333 events. Thirteen videos and 727 events are now readable: 311 training and 416 validation. Updated acquisition metadata is in [the expansion audit](../reports/validation_expansion/data_audit.json); added / combined validation manifests are separate files, so the original manifests remain reproducible. Corrected validation inputs use sequential decoding after random-seek frame drift was discovered. All 6,656 corrected crops matched the sequential source reference; see [the expansion procedure](VALIDATION_EXPANSION.md).

All 7,724 clip IDs were matched to released localization intervals, and all 1,972 raw annotation events had two consistent endpoints in the audited release.

## Outputs

| Output | Contents |
| --- | --- |
| `manifests/official_clips.csv` | Released clip IDs, labels, original benchmark partitions, detector intervals and video availability |
| `manifests/raw_annotation_events.csv` | Raw violation event endpoints and annotation file references |
| `manifests/sample_events.csv` | Readable events in the retained first-pilot snapshot |
| `reports/data_audit.json` | First-pilot class counts, partition counts, location checks and source metadata |
| `manifests/cv1_validation_added.csv` / `cv1_validation_expanded.csv` | Added 333 / combined 416 validation event assignments |
| `reports/validation_expansion/data_audit.json` | Expanded acquisition snapshot: 13 readable videos and 727 events |
| `outputs/samples/contact_sheet.jpg` | Four uniformly sampled frames for each selected example, with detector boxes at the interval endpoints |
| `outputs/samples/*.mp4` | Four example event clips, resized for inspection |

The initial preview uses the full source frame and establishes media/label alignment. The first baseline instead uses the published VR spatial crop rules with 16 sampled frames resized to 224×224. It does not implement the RR representation or the full MAN architecture.

## Remaining Work

The first mean-pooling classifier has been trained, and its fixed checkpoint has been checked on the expanded validation subset using corrected sequential decoding. See the [pilot summary](../reports/baseline_pilot/summary.md) and [latest validation](../reports/validation_expansion_sequential/summary.md). Further training coverage, added error inspection and temporal-model comparisons remain planned; official test data is excluded from tuning.
