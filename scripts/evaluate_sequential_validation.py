"""Re-evaluate the locked pilot head using source frames decoded without seeks."""

import json
import os
from pathlib import Path

import numpy as np

from crosswalk_data.cli import write_csv
from crosswalk_data.features import extract_features
from crosswalk_data.splits import read_manifest
from crosswalk_data.validation import (apply_saved_head, checked_checkpoint, cohort_metrics, digest,
                                      index_cohort, load_features, prediction_rows, protected_sources, write_summary)


def main():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    config = json.loads(Path("configs/validation_expansion_sequential.json").read_text())
    report = Path("reports/validation_expansion_sequential")
    cache = Path("outputs/validation_expansion_sequential/features.npz")
    if (report / "metrics.json").exists():
        raise ValueError("Completed corrected evaluation is preserved; choose a new experiment for further changes")
    checkpoint_path = checked_checkpoint(config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    base = json.loads(Path(config["base_config"]).read_text())
    if checkpoint["config"] != base or checkpoint["epoch"] != config["expected_epoch"] or base["threshold"] != config["threshold"]:
        raise ValueError("Original checkpoint configuration changed")
    index_cohort(config, report)
    protected = protected_sources(config)
    rows = read_manifest(Path("manifests/cv1_validation_expanded.csv"))
    original = read_manifest(Path("manifests/cv1_pilot_validation.csv"))
    training = read_manifest(Path("manifests/cv1_pilot_train.csv"))
    feature_config = base | {"decode_policy": "sequential_from_frame_zero"}
    extract_features(rows, feature_config, cache)
    features, recipe = load_features(cache, rows)
    expected_recipe = checkpoint["feature_metadata"] | {"decode_policy": "sequential_from_frame_zero"}
    if recipe != expected_recipe:
        raise ValueError("Unexpected feature recipe beyond the declared decoding correction")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    old_features, _ = load_features(Path("outputs/baseline_pilot/features.npz"), training+original)
    previous = read_manifest(Path("reports/baseline_pilot/validation_predictions.csv"))
    if [r["clip_id"] for r in previous] != [r["clip_id"] for r in original]:
        raise ValueError("Original prediction order changed")
    saved = np.array([float(r["violation_score"]) for r in previous])
    reproduced = apply_saved_head(old_features[len(training):], checkpoint)
    compatibility_difference = float(np.max(np.abs(saved-reproduced)))
    if not np.allclose(saved, reproduced, atol=1e-6, rtol=0):
        raise ValueError("Original cached-input scores could not be reproduced")
    scores = apply_saved_head(features, checkpoint)
    combined = prediction_rows(rows, scores, "", config["threshold"])
    original_videos = set(config["original_validation_videos"])
    for row in combined:
        row["cohort"] = "original" if row["video_id"] in original_videos else "added"
    old_corrected = [r for r in combined if r["cohort"] == "original"]
    added = [r for r in combined if r["cohort"] == "added"]
    if [r["clip_id"] for r in old_corrected] != [r["clip_id"] for r in original]:
        raise ValueError("Corrected original cohort differs from the pilot")
    corrected_difference = float(np.max(np.abs(np.array([r["violation_score"] for r in old_corrected])-saved)))
    if protected != protected_sources(config) or digest(checkpoint_path) != config["checkpoint_sha256"]:
        raise ValueError("The model or original records changed")
    cohorts = {name: cohort_metrics(values, config["threshold"]) for name, values in
               (("original", old_corrected), ("added", added), ("combined", combined))}
    legacy = json.loads(Path("reports/validation_expansion/metrics.json").read_text())
    result = {"experiment": config["experiment"], "evaluation_level": "clip classification", "mode": "inference_only",
              "decode_policy": "sequential_from_frame_zero", "parameters_updated": False, "normalization_refitted": False,
              "threshold_tuned": False, "epoch_reselected": False, "official_test_evaluated": False,
              "selected_epoch": checkpoint["epoch"], "threshold": config["threshold"],
              "checkpoint_sha256_before": config["checkpoint_sha256"], "checkpoint_sha256_after": digest(checkpoint_path),
              "original_score_max_abs_difference": compatibility_difference,
              "original_corrected_vs_legacy_max_abs_score_difference": corrected_difference,
              "training_events_unchanged": len(training), "training_decode_policy": "legacy_adaptive_seek; original training run retained",
              "feature_recipe": recipe, "cohorts": cohorts,
              "legacy_seek_reference_cohorts": legacy["cohorts"],
              "per_video": {video: cohort_metrics([r for r in combined if r["video_id"] == video], config["threshold"])
                            for video in sorted({r["video_id"] for r in combined})},
              "limitations": ["Original 83 event labels were used for checkpoint selection",
                              "The pilot head was trained with the original adaptive-seek inputs; it was not retrained after the decode correction",
                              "Random seeking can return a neighboring source frame; this evaluation uses sequential decoding for all seven validation videos",
                              "Additional validation within the official training pool, not an official test-set score",
                              "One intersection, one trained model and no temporal-model comparison"]}
    write_csv(report / "added_predictions.csv", added)
    write_csv(report / "expanded_predictions.csv", combined)
    write_csv(report / "errors.csv", [r | {"error_type": "false_positive" if r["label"] == 1 else "false_negative"}
                                       for r in combined if not r["correct"]])
    (report / "metrics.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    write_summary(result, report)
    print("SEQUENTIAL_EVALUATION_COMPLETED", json.dumps({name: c["metrics"] for name, c in cohorts.items()}), flush=True)


if __name__ == "__main__":
    main()
