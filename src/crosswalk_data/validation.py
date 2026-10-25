"""Expand validation with a locked checkpoint; no optimization stage is provided."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .cli import write_csv
from .features import extract_features
from .frames import prepare_frames
from .media import video_info
from .metrics import classification_metrics
from .splits import read_manifest


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def text_digest(path):
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def select_added_rows(full_validation, original_rows, training_rows, config):
    """Enforce the pre-existing holdout assignment before reading source pixels."""
    if config["mode"] != "inference_only" or config["threshold"] != 0.5:
        raise ValueError("Only inference with the fixed threshold is supported")
    wanted = set(config["validation_videos"])
    original_videos = {r["video_id"] for r in original_rows}
    training_videos = {r["video_id"] for r in training_rows}
    if not wanted or wanted & (original_videos | training_videos):
        raise ValueError("Added videos must be distinct from training and original validation")
    if original_videos != set(config["original_validation_videos"]):
        raise ValueError("Original validation assignment changed")
    if original_videos & training_videos:
        raise ValueError("Training and original validation overlap")
    if not wanted <= {r["video_id"] for r in full_validation}:
        raise ValueError("A new video is outside the preassigned validation partition")
    added = [r.copy() for r in full_validation if r["video_id"] in wanted]
    if any(r["cv1_split"] != "train" or r["experiment_split"] != "validation" for r in added):
        raise ValueError("Official test or training-assigned events cannot enter expanded validation")
    if len({r["clip_id"] for r in added + original_rows}) != len(added) + len(original_rows):
        raise ValueError("Duplicate validation clip")
    if (len(added) != config["expected_added_events"] or
            sum(int(r["label"]) == 0 for r in added) != config["expected_added_violations"] or
            len(original_rows) != config["expected_original_events"]):
        raise ValueError("Cohort counts differ from the locked expansion plan")
    return added


def apply_saved_head(features, checkpoint, device="cuda"):
    """Apply stored training statistics and stored weights without fitting anything."""
    import torch
    import torch.nn.functional as functional

    pooled = np.asarray(features, dtype=np.float32).mean(axis=1)
    mean = checkpoint["feature_mean"].cpu().numpy()
    std = checkpoint["feature_std"].cpu().numpy()
    if mean.shape != pooled.shape[1:] or std.shape != mean.shape or not (std > 0).all():
        raise ValueError("Saved normalization statistics are invalid")
    if not np.isfinite(pooled).all() or not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Nonfinite input or saved statistics")
    normalized = ((pooled - mean) / std).astype(np.float32)
    with torch.inference_mode():
        x = torch.from_numpy(normalized).to(device)
        weight = checkpoint["head"]["weight"].detach().to(device)
        bias = checkpoint["head"]["bias"].detach().to(device)
        scores = functional.linear(x, weight, bias).softmax(dim=1)[:, 0].cpu().numpy()
    return scores


def load_features(path, rows):
    with np.load(path, allow_pickle=False) as cache:
        if cache["clip_ids"].tolist() != [r["clip_id"] for r in rows]:
            raise ValueError("Feature order differs from the cohort manifest")
        if not np.array_equal(cache["labels"], [int(r["label"]) for r in rows]):
            raise ValueError("Feature labels differ from the cohort manifest")
        recipe = json.loads(str(cache["metadata"]))
        features = cache["features"].copy()
        if features.shape != (len(rows), recipe["frame_count"], 512):
            raise ValueError("Cached feature dimensions differ from the recorded recipe")
        return features, recipe


def checked_checkpoint(config):
    path = Path(config["checkpoint"])
    if digest(path) != config["checkpoint_sha256"]:
        raise ValueError("The fixed pilot checkpoint changed")
    if digest(Path(config["encoder_weights"])) != config["encoder_sha256"]:
        raise ValueError("Frozen encoder weights differ from the original ImageNet file")
    return path


def protected_sources(config):
    paths = [Path(config["base_config"]), Path("manifests/cv1_pilot_train.csv"),
             Path("manifests/cv1_pilot_validation.csv"), Path("manifests/cv1_validation.csv"), Path("reports/baseline_pilot/metrics.json"),
             Path("reports/baseline_pilot/history.csv"), Path("reports/baseline_pilot/validation_predictions.csv")]
    return {p.as_posix(): text_digest(p) for p in paths}


def index_cohort(config, report_dir):
    checked_checkpoint(config)
    added = select_added_rows(read_manifest(Path("manifests/cv1_validation.csv")),
                              read_manifest(Path("manifests/cv1_pilot_validation.csv")),
                              read_manifest(Path("manifests/cv1_pilot_train.csv")), config)
    metadata = json.loads(Path("data/reference/crosswalk/figshare_part1.json").read_text(encoding="utf-8"))
    files = {f["name"]: f for f in metadata["files"]}
    videos = {}
    for row in added:
        path = Path(row["video_path"])
        if row["video_id"] not in videos:
            spec = files[path.name]
            with path.open("rb") as stream:
                checksum = hashlib.file_digest(stream, "md5").hexdigest()
            if path.stat().st_size != spec["size"] or checksum != spec["computed_md5"]:
                raise ValueError(f"Source video failed the published checksum: {path}")
            videos[row["video_id"]] = video_info(path) | {"bytes": path.stat().st_size, "published_md5": checksum}
        if not 0 <= int(row["start_frame"]) < int(row["end_frame"]) < videos[row["video_id"]]["frame_count"]:
            raise ValueError(f"Event is outside source video: {row['clip_id']}")
        row["video_available"] = "1"
    write_csv(Path("manifests/cv1_validation_added.csv"), added)
    original = read_manifest(Path("manifests/cv1_pilot_validation.csv"))
    combined = sorted(original + added, key=lambda r: r["clip_id"])
    write_csv(Path("manifests/cv1_validation_expanded.csv"), combined)
    report_dir.mkdir(parents=True, exist_ok=True)
    protocol = {"experiment": config["experiment"], "config": config,
                "locked_before_new_predictions": True, "checkpoint_sha256": config["checkpoint_sha256"],
                "protected_source_text_sha256_lf": protected_sources(config),
                "source_hash_policy": "UTF-8 text normalized to LF before SHA-256",
                "added_events": len(added), "added_violations": sum(int(r["label"]) == 0 for r in added),
                "added_source_videos": videos, "source_video_overlap": False, "official_test_evaluated": False}
    protocol_path = report_dir / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Existing expansion protocol differs; use a separate experiment directory")
    protocol_path.write_text(json.dumps(protocol, indent=2)+"\n", encoding="utf-8")
    print(f"INDEXED: {len(added)} added / {len(combined)} combined events; published source checksums verified", flush=True)


def prediction_rows(rows, scores, cohort, threshold):
    result = []
    for row, score in zip(rows, scores, strict=True):
        predicted = 0 if score >= threshold else 1
        result.append({"clip_id": row["clip_id"], "video_id": row["video_id"], "label": int(row["label"]),
                       "violation_score": float(score), "predicted_label": predicted,
                       "correct": int(predicted == int(row["label"])), "cohort": cohort})
    return result


def cohort_metrics(rows, threshold):
    labels, scores = [int(r["label"]) for r in rows], [float(r["violation_score"]) for r in rows]
    return {"events": len(rows), "videos": sorted({r["video_id"] for r in rows}),
            "violations": sum(label == 0 for label in labels),
            "metrics": classification_metrics(labels, scores, threshold),
            "always_non_violation": classification_metrics(labels, np.zeros(len(rows)), threshold)}


def evaluate(config, base, cache, report_dir):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    if (report_dir / "metrics.json").exists():
        raise ValueError("Completed expansion results already exist; they will not be overwritten")
    protocol = json.loads((report_dir / "protocol.json").read_text(encoding="utf-8"))
    if protocol["config"] != config or protocol["protected_source_text_sha256_lf"] != protected_sources(config):
        raise ValueError("The locked protocol or original experiment records changed")
    checkpoint_path = checked_checkpoint(config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != config["expected_epoch"] or checkpoint["config"] != base:
        raise ValueError("Checkpoint epoch or original configuration differs")
    if base["threshold"] != config["threshold"]:
        raise ValueError("The original decision threshold changed")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to match the pilot inference setup")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    added = read_manifest(Path("manifests/cv1_validation_added.csv"))
    original = read_manifest(Path("manifests/cv1_pilot_validation.csv"))
    training = read_manifest(Path("manifests/cv1_pilot_train.csv"))
    expected = select_added_rows(read_manifest(Path("manifests/cv1_validation.csv")), original, training, config)
    semantic_rows = lambda rows: [{key: value for key, value in row.items() if key != "video_available"} for row in rows]
    if semantic_rows(added) != semantic_rows(expected):
        raise ValueError("Added cohort differs from the fixed plan")
    features, recipe = load_features(cache, added)
    if recipe != checkpoint["feature_metadata"]:
        raise ValueError("The frozen-feature extraction recipe changed")
    old_features, old_recipe = load_features(Path("outputs/baseline_pilot/features.npz"), training+original)
    if old_recipe != recipe:
        raise ValueError("Original and new feature recipes differ")
    previous = read_manifest(Path("reports/baseline_pilot/validation_predictions.csv"))
    if [r["clip_id"] for r in previous] != [r["clip_id"] for r in original]:
        raise ValueError("Original prediction order differs from the manifest")
    reconstructed = apply_saved_head(old_features[len(training):], checkpoint)
    saved = np.array([float(r["violation_score"]) for r in previous])
    max_difference = float(np.max(np.abs(reconstructed-saved)))
    if not np.allclose(reconstructed, saved, atol=1e-6, rtol=0):
        raise ValueError("Original saved scores could not be reproduced with the fixed checkpoint")
    original_predictions = prediction_rows(original, saved, "original", config["threshold"])
    for old, checked in zip(previous, original_predictions, strict=True):
        for key in ("label", "predicted_label", "correct"):
            if int(old[key]) != checked[key]:
                raise ValueError("Original labels or decisions changed")
    print(f"ORIGINAL REPRODUCED: max score difference {max_difference:.3g}; no parameters updated", flush=True)
    scores = apply_saved_head(features, checkpoint)
    added_predictions = prediction_rows(added, scores, "added", config["threshold"])
    combined = sorted(original_predictions+added_predictions, key=lambda r: r["clip_id"])
    for name, rows in (("added_predictions.csv", added_predictions), ("expanded_predictions.csv", combined)):
        write_csv(report_dir / name, rows)
    errors = [r | {"error_type": "false_positive" if r["label"] == 1 else "false_negative"} for r in combined if not r["correct"]]
    if errors:
        write_csv(report_dir / "errors.csv", errors)
    cohorts = {name: cohort_metrics(rows, config["threshold"]) for name, rows in
               (("original", original_predictions), ("added", added_predictions), ("combined", combined))}
    per_video = {video: cohort_metrics([r for r in combined if r["video_id"] == video], config["threshold"])
                 for video in sorted({r["video_id"] for r in combined})}
    final_hash = digest(checkpoint_path)
    if final_hash != config["checkpoint_sha256"] or protected_sources(config) != protocol["protected_source_text_sha256_lf"]:
        raise ValueError("Protected model or experiment records changed during evaluation")
    result = {"experiment": config["experiment"], "evaluation_level": "clip classification",
              "mode": "inference_only", "parameters_updated": False, "normalization_refitted": False,
              "threshold_tuned": False, "epoch_reselected": False, "official_test_evaluated": False,
              "selected_epoch": checkpoint["epoch"], "threshold": config["threshold"],
              "checkpoint_sha256_before": config["checkpoint_sha256"], "checkpoint_sha256_after": final_hash,
              "original_score_max_abs_difference": max_difference, "training_events_unchanged": len(training),
              "feature_recipe": recipe, "cohorts": cohorts, "per_video": per_video,
              "limitations": ["Original 83 events were used for checkpoint selection",
                              "Added cohort is validation within the official training pool, not the official test set",
                              "All source videos originate from the same intersection",
                              "Five added videos were selected by the fixed assignment and Figshare part-1 availability",
                              "One trained model and one seed; no temporal-model comparison"]}
    (report_dir / "metrics.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    write_summary(result, report_dir)
    print("EVALUATION_COMPLETED", json.dumps({name: value["metrics"] for name, value in cohorts.items()}), flush=True)
    return result


def write_summary(result, report_dir):
    os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.mplconfig").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sequential = result.get("decode_policy") == "sequential_from_frame_zero"
    compatibility_text = ("Legacy cached-input scores were reproduced with a maximum absolute difference of "
                          f"{result['original_score_max_abs_difference']:.3g}. Both validation cohorts were then re-evaluated using sequential decoding; the original scores are preserved in the earlier records rather than silently replaced. The head was not retrained after correcting decoding."
                          if sequential else "All original validation scores were reconstructed with a maximum absolute difference of "
                          f"{result['original_score_max_abs_difference']:.3g}. Original saved scores are retained in the combined table.")

    table = ["| Cohort | Videos | Events / violations | Precision | Recall | F1 | AP | Accuracy |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    counts = ["| Cohort | TN | FP | FN | TP |", "| --- | ---: | ---: | ---: | ---: |"]
    for name, entry in result["cohorts"].items():
        m = entry["metrics"]; matrix = m["confusion_matrix"]
        table.append(f"| {name.title()} | {len(entry['videos'])} | {entry['events']} / {entry['violations']} | {m['violation_precision']:.2%} | {m['violation_recall']:.2%} | {m['violation_f1']:.4f} | {m['average_precision']:.4f} | {m['accuracy']:.2%} |")
        counts.append(f"| {name.title()} | {matrix[0][0]} | {matrix[0][1]} | {matrix[1][0]} | {matrix[1][1]} |")
    videos = ["| Video | Cohort | Events / violations | Precision | Recall | F1 | AP |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for video, entry in result["per_video"].items():
        m = entry["metrics"]; cohort = "Original" if video in result["cohorts"]["original"]["videos"] else "Added"
        videos.append(f"| {video} | {cohort} | {entry['events']} / {entry['violations']} | {m['violation_precision']:.2%} | {m['violation_recall']:.2%} | {m['violation_f1']:.4f} | {m['average_precision']:.4f} |")
    references = ["| Cohort | Constant accuracy | Constant AP |", "| --- | ---: | ---: |"]
    for name, entry in result["cohorts"].items():
        m = entry["always_non_violation"]
        references.append(f"| {name.title()} | {m['accuracy']:.2%} | {m['average_precision']:.4f} |")
    correction = []
    if sequential:
        correction = ["## Decoding Correction and Preserved Reference", "",
                      "A source check confirmed that random seeking can return a neighboring frame: a requested frame 817 matched sequential frame 816 in one inspected case. The first expanded cache differed from sequential source decoding for 3,704 of 5,328 crops. That count measures pixel mismatches, not a universal offset or a classification error rate. The corrected cache decodes from source frame zero without random seeks. Both original and added validation clips use this correction; the trained head and its original training-fitted normalization remain unchanged.", "",
                      "| Earlier adaptive-seek cohort | F1 | AP |", "| --- | ---: | ---: |"]
        for name, entry in result["legacy_seek_reference_cohorts"].items():
            correction.append(f"| {name.title()} | {entry['metrics']['violation_f1']:.4f} | {entry['metrics']['average_precision']:.4f} |")
        correction += ["", "The earlier [expansion record](../validation_expansion/summary.md) and [pilot record](../baseline_pilot/summary.md) are preserved. The head was trained on legacy adaptive-seek inputs. Corrected validation checks the fixed head after an input-decoding repair; it is not a controlled estimate of a training-data increase or of the decoding repair alone.", ""]
    text = ["# Fixed-Checkpoint Validation Expansion", "", "Evaluation date: 25 October 2026", "",
            "## Protocol", "", "The original epoch-22 ResNet18 mean-pooling head and threshold 0.5 were fixed before predicting the added videos. The training set remains 311 events from six videos. Saved training-only feature means and standard deviations were reused; there was no fitting, checkpoint reselection or threshold tuning.", "",
            "The added videos are video_003, video_013, video_031, video_033 and video_037: all remaining preassigned validation videos in Figshare part 1. They contain 333 events including 87 violations. The original cohort contains 83 events including 15 violations. Original source videos and official test videos are excluded from the added cohort.", "",
            "The five new source files passed their published size and MD5 checks. "+compatibility_text+" The classifier checkpoint SHA-256 was identical before and after inference.", "",
            "## Results", "", *table, "", "Violation (official class 0) is the positive class. AP is average precision for clip classification, rather than the official EIoU-based event-detection AP.", "",
            *correction,
            "## Confusion Counts", "", *counts, "", "![Added and combined validation confusion matrices](confusion_matrices.png)", "",
            "## Per-Video Results", "", *videos, "", "## Constant Non-Violation Reference", "", *references, "",
            "The constant classifier has zero violation precision, recall and F1 for every cohort. Its AP equals that cohort's violation prevalence; accuracy and AP must therefore be read with the cohort composition.", "",
            "## Interpretation and Limits", "", "The added cohort provides a broader check of the same model without changing its training. Compare it with the original cohort separately: the original 83 events were used to select epoch 22, so the combined score should not be described as a wholly untouched evaluation. Different cohort prevalences and source-video conditions can change the aggregate metrics.", "",
            "These are still validation results from one intersection, one trained model and one seed. No official test features or metrics were produced. Expanded validation does not establish cross-intersection generalization or an advantage for GRU or Transformer. New errors are listed for later review; no manual cause labels are assigned to them by this evaluation script.", "",
            "## Reproduction", "", "```powershell", ".\\.venv\\Scripts\\python.exe scripts/fetch_sample_data.py --experiment configs/validation_expansion.json --max-video-mib 768 --jobs 4 --range-mib 16",
            ".\\.venv\\Scripts\\python.exe -m crosswalk_data.validation index", ".\\.venv\\Scripts\\python.exe -m crosswalk_data.validation extract", ".\\.venv\\Scripts\\python.exe -m crosswalk_data.validation evaluate", "```", "",
            "The original checkpoint, source videos and original feature cache are required locally. The evaluator refuses to overwrite completed metrics. `extract` prepares frames and performs frozen inference only.", "",
            "- [Locked configuration](../../configs/validation_expansion.json)", "- [Protocol and source checks](protocol.json)", "- [Metrics and model hashes](metrics.json)",
            "- [Added predictions](added_predictions.csv)", "- [Combined predictions](expanded_predictions.csv)", "- [Combined error list](errors.csv)", "- [Original pilot record](../baseline_pilot/summary.md)", ""]
    if sequential:
        start = text.index("## Reproduction")
        text = text[:start] + ["## Reproduction", "", "```powershell",
                ".\\.venv\\Scripts\\python.exe scripts/fetch_sample_data.py --experiment configs/validation_expansion_sequential.json --max-video-mib 768 --jobs 4 --range-mib 16",
                ".\\.venv\\Scripts\\python.exe scripts/evaluate_sequential_validation.py",
                ".\\.venv\\Scripts\\python.exe scripts/verify_input_cache.py --manifest manifests/cv1_validation_expanded.csv --frames outputs/validation_expansion_sequential/frames.npy --report reports/validation_expansion_sequential/input_audit.json",
                "```", "", "The original checkpoint, source videos and original feature cache are required. Completed metrics are preserved rather than overwritten. Frozen feature extraction and head inference do not update parameters.", "",
                "- [Corrected evaluation configuration](../../configs/validation_expansion_sequential.json)",
                "- [Locked protocol](protocol.json)", "- [Metrics and model hashes](metrics.json)",
                "- [Sequential source-pixel audit](input_audit.json)", "- [Added predictions](added_predictions.csv)",
                "- [Combined predictions](expanded_predictions.csv)", "- [Combined error list](errors.csv)", ""]
    (report_dir / "summary.md").write_text("\n".join(text), encoding="utf-8")
    figure, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for axis, name in zip(axes, ("added", "combined"), strict=True):
        matrix = np.array(result["cohorts"][name]["metrics"]["confusion_matrix"])
        axis.imshow(matrix, cmap="Blues")
        axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Non-violation", "Violation"], yticklabels=["Non-violation", "Violation"],
                 xlabel="Predicted", ylabel="True", title=name.title()+" validation")
        for (i, j), value in np.ndenumerate(matrix):
            axis.text(j, i, str(value), ha="center", va="center", color="white" if value > matrix.max()/2 else "black", fontsize=16)
    figure.savefig(report_dir / "confusion_matrices.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["index", "prepare", "extract", "evaluate"])
    parser.add_argument("--config", type=Path, default=Path("configs/validation_expansion.json"))
    parser.add_argument("--cache", type=Path, default=Path("outputs/validation_expansion/features.npz"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/validation_expansion"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    base = json.loads(Path(config["base_config"]).read_text(encoding="utf-8"))
    checked_checkpoint(config)
    if args.stage == "index":
        index_cohort(config, args.report_dir)
    else:
        protocol = json.loads((args.report_dir / "protocol.json").read_text(encoding="utf-8"))
        if protocol["config"] != config:
            raise ValueError("Expansion configuration differs from the locked protocol")
        if args.stage == "evaluate":
            evaluate(config, base, args.cache, args.report_dir)
        else:
            rows = read_manifest(Path("manifests/cv1_validation_added.csv"))
            if args.stage == "prepare":
                prepare_frames(rows, base, args.cache.with_name("frames.npy"))
            else:
                extract_features(rows, base, args.cache)


if __name__ == "__main__":
    main()
