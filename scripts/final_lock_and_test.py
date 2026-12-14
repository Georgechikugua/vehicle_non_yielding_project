"""Step 4: lock a 3-seed ensemble and its threshold on validation, then evaluate the official test set once.

  python scripts/final_lock_and_test.py lock      # combination with the highest mean validation AP over seeds;
                                                  # ensemble = mean of the seeds' violation probabilities;
                                                  # threshold = best validation violation F1 of the ensemble
  (prepare test frames and features with the locked backbone; both scripts refuse until the lock exists)
  python scripts/final_lock_and_test.py evaluate  # one-time test evaluation; refuses if results exist

`lock` reads only step-3 validation outputs. `evaluate` checks every hash in the lock, reproduces the saved
validation scores of each seed with the same scoring code, and only then scores the 3,948 test clips.
"""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from crosswalk_data.cli import write_csv
from crosswalk_data.metrics import classification_metrics
from crosswalk_data.splits import read_manifest

LOCK = Path("configs/final_locked.json")
STEP3 = Path("outputs/final/step3")
STEP4 = Path("outputs/final/step4")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> dict:
    """Among attainable thresholds (score >= t is violation), pick the highest violation F1;
    ties go to higher precision, then to the higher threshold."""
    positive = labels == 0
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    ends = np.flatnonzero(np.r_[ordered[:-1] != ordered[1:], True])
    tp = np.cumsum(positive[order])[ends]
    fp = ends + 1 - tp
    f1 = 2 * tp / (positive.sum() + tp + fp)
    precision = tp / (tp + fp)
    best = max(range(len(ends)), key=lambda i: (f1[i], precision[i], ordered[ends[i]]))
    return {"threshold": float(ordered[ends[best]]), "f1": float(f1[best]), "tp": int(tp[best]), "fp": int(fp[best])}


def read_predictions(run_dir: Path) -> list[dict]:
    with (run_dir / "validation_predictions.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def lock() -> None:
    if LOCK.exists():
        raise SystemExit(f"{LOCK} already exists; the final model and threshold are locked")
    summary = json.loads((STEP3 / "summary.json").read_text(encoding="utf-8"))
    best = max(summary["groups"], key=lambda g: g["ap"][0])
    seeds = sorted(r["seed"] for r in summary["runs"] if (r["backbone"], r["head"]) == (best["backbone"], best["head"]))
    run_dirs = [STEP3 / f"{best['backbone']}__{best['head']}__seed{seed}" for seed in seeds]
    per_seed = [read_predictions(d) for d in run_dirs]
    clip_ids = [r["clip_id"] for r in per_seed[0]]
    if any([r["clip_id"] for r in p] != clip_ids for p in per_seed):
        raise ValueError("Seed predictions are not aligned")
    labels = np.array([int(r["label"]) for r in per_seed[0]])
    seed_scores = np.array([[float(r["violation_score"]) for r in p] for p in per_seed])
    ensemble = seed_scores.mean(axis=0)
    choice = best_f1_threshold(labels, ensemble)
    metrics = classification_metrics(labels, ensemble, choice["threshold"])
    if abs(metrics["violation_f1"] - choice["f1"]) > 1e-12:
        raise ValueError("Threshold search and metric computation disagree")
    feature_cache = Path(f"outputs/final/features_trainval_{best['backbone']}.npz")
    locked = {
        "locked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "selection": "highest mean validation AP over seeds among the six backbone x head combinations",
        "ensemble": "mean of the seeds' violation probabilities",
        "threshold_rule": "highest validation violation F1 of the ensemble over attainable thresholds (score >= threshold is violation)",
        "backbone": best["backbone"], "head": best["head"], "seeds": seeds,
        "checkpoints": [(d / "best_head.pt").as_posix() for d in run_dirs],
        "checkpoint_sha256": [sha256(d / "best_head.pt") for d in run_dirs],
        "trainval_feature_cache_sha256": sha256(feature_cache),
        "temporal_config": "configs/final_temporal.json", "temporal_config_sha256": sha256(Path("configs/final_temporal.json")),
        "threshold": choice["threshold"],
        "combination_mean_validation_ap": best["ap"],
        "seed_validation_ap": [classification_metrics(labels, s, 0.5)["average_precision"] for s in seed_scores],
        "ensemble_validation_at_threshold": metrics,
        "ensemble_validation_at_0_5": classification_metrics(labels, ensemble, 0.5),
        "official_test_used_before_lock": False,
    }
    LOCK.write_text(json.dumps(locked, indent=2) + "\n", encoding="utf-8")
    m = locked["ensemble_validation_at_threshold"]
    print("LOCKED", json.dumps({"backbone": locked["backbone"], "head": locked["head"], "seeds": seeds,
                                "threshold": locked["threshold"], "ensemble_validation_ap": m["average_precision"],
                                "ensemble_validation_f1": m["violation_f1"], "precision": m["violation_precision"],
                                "recall": m["violation_recall"], "accuracy": m["accuracy"]}))


def score_features(features: np.ndarray, checkpoint: dict, device: str) -> np.ndarray:
    import torch
    from crosswalk_data.temporal import build_model, violation_scores

    feature_size = features.shape[-1]
    mean = checkpoint["feature_mean"].cpu().numpy()
    std = checkpoint["feature_std"].cpu().numpy()
    normalized = ((features.reshape(-1, feature_size) - mean) / std).astype(np.float32).reshape(features.shape)
    model = build_model(checkpoint["model"], checkpoint["config"], feature_size).to(device)
    model.load_state_dict(checkpoint["head"])
    model.eval()
    x = torch.from_numpy(normalized).to(device)
    with torch.inference_mode():
        logits = torch.cat([model(batch) for batch in x.split(checkpoint["config"]["batch_size"])])
        return violation_scores(logits, checkpoint["config"]).cpu().numpy()


def counts(labels, scores, threshold) -> dict:
    labels, predicted = np.asarray(labels), np.asarray(scores) >= threshold
    positive = labels == 0
    return {"tp": int((positive & predicted).sum()), "fp": int((~positive & predicted).sum()),
            "fn": int((positive & ~predicted).sum()), "tn": int((~positive & ~predicted).sum()),
            "accuracy": float((positive == predicted).mean())}


def evaluate() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    if STEP4.exists():
        raise SystemExit(f"{STEP4} exists: the official test set has already been evaluated")
    locked = json.loads(LOCK.read_text(encoding="utf-8"))
    for path, digest in zip(locked["checkpoints"], locked["checkpoint_sha256"], strict=True):
        if sha256(Path(path)) != digest:
            raise ValueError(f"Locked checkpoint changed: {path}")
    if sha256(Path(f"outputs/final/features_trainval_{locked['backbone']}.npz")) != locked["trainval_feature_cache_sha256"]:
        raise ValueError("The train/validation feature cache changed after locking")
    if sha256(Path(locked["temporal_config"])) != locked["temporal_config_sha256"]:
        raise ValueError("The training configuration changed after locking")
    torch.use_deterministic_algorithms(True)
    device = "cuda"
    checkpoints = [torch.load(p, map_location=device, weights_only=True) for p in locked["checkpoints"]]
    for checkpoint, seed in zip(checkpoints, locked["seeds"], strict=True):
        if (checkpoint["model"] != locked["head"] or checkpoint["feature_metadata"]["backbone"] != locked["backbone"]
                or checkpoint["config"]["seed"] != seed):
            raise ValueError("A checkpoint does not match the lock")
    threshold = locked["threshold"]

    # Reproduce every seed's saved validation scores with this scoring path before touching the test set.
    trainval_rows = read_manifest(Path("outputs/final/trainval_manifest.csv"))
    validation_index = [i for i, r in enumerate(trainval_rows) if r["experiment_split"] == "validation"]
    with np.load(f"outputs/final/features_trainval_{locked['backbone']}.npz", allow_pickle=False) as cache:
        validation_features = cache["features"][validation_index]
    reproduction = []
    for checkpoint, path in zip(checkpoints, locked["checkpoints"], strict=True):
        saved = np.array([float(r["violation_score"]) for r in read_predictions(Path(path).parent)])
        reproduction.append(float(np.max(np.abs(score_features(validation_features, checkpoint, device) - saved))))
    if max(reproduction) > 1e-5:
        raise ValueError(f"Saved validation scores were not reproduced: {reproduction}")

    rows = read_manifest(Path("outputs/final/test_manifest.csv"))
    if rows != read_manifest(Path("manifests/cv1_test.csv")):
        raise ValueError("Test manifest differs from the official cv1 test manifest")
    feature_path = Path(f"outputs/final/features_test_{locked['backbone']}.npz")
    with np.load(feature_path, allow_pickle=False) as cache:
        if cache["clip_ids"].tolist() != [r["clip_id"] for r in rows]:
            raise ValueError("Test feature order differs from the manifest")
        if json.loads(str(cache["metadata"])) != checkpoints[0]["feature_metadata"]:
            raise ValueError("Test features were extracted with a different recipe")
        features, labels = cache["features"], cache["labels"].astype(np.int64)
    STEP4.mkdir(parents=True)
    started = time.monotonic()
    seed_scores = np.array([score_features(features, checkpoint, device) for checkpoint in checkpoints])
    scores = seed_scores.mean(axis=0)
    elapsed = time.monotonic() - started
    m = classification_metrics(labels, scores, threshold)
    majority = classification_metrics(labels, np.zeros(len(labels)), 0.5)
    everything = classification_metrics(labels, np.ones(len(labels)), 0.5)
    result = {
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "lock": locked,
        "validation_score_reproduction_max_abs_difference": reproduction,
        "test": {"events": len(rows), "violations": int((labels == 0).sum()), "videos": len({r["video_id"] for r in rows})},
        "metrics_at_locked_threshold": m, "always_non_violation": majority, "always_violation": everything,
        "beats_always_non_violation_accuracy": m["accuracy"] > majority["accuracy"],
        "beats_always_violation_f1": m["violation_f1"] > everything["violation_f1"],
        "reference_not_used_for_selection": {
            "ensemble_at_0_5": classification_metrics(labels, scores, 0.5),
            "seed_ap": {str(seed): classification_metrics(labels, s, threshold)["average_precision"]
                        for seed, s in zip(locked["seeds"], seed_scores, strict=True)}},
        "scoring_seconds": round(elapsed, 2),
    }
    predictions = []
    for i, (row, score) in enumerate(zip(rows, scores, strict=True)):
        predicted = 0 if score >= threshold else 1
        record = {"clip_id": row["clip_id"], "video_id": row["video_id"], "label": int(row["label"]),
                  "label_name": row["label_name"], "violation_score": float(score)}
        record |= {f"score_seed{seed}": float(seed_scores[k, i]) for k, seed in enumerate(locked["seeds"])}
        record |= {"predicted_label": predicted, "correct": int(predicted == int(row["label"]))}
        predictions.append(record)
    write_csv(STEP4 / "test_predictions.csv", predictions)
    grouped = defaultdict(list)
    for p in predictions:
        grouped[p["video_id"]].append(p)
    per_video = []
    for video, items in sorted(grouped.items()):
        video_labels = [p["label"] for p in items]
        video_scores = [p["violation_score"] for p in items]
        entry = {"video_id": video, "events": len(items), "violations": video_labels.count(0)}
        entry |= counts(video_labels, video_scores, threshold)
        if len(set(video_labels)) == 2:
            vm = classification_metrics(video_labels, video_scores, threshold)
            entry |= {"precision": vm["violation_precision"], "recall": vm["violation_recall"],
                      "f1": vm["violation_f1"], "ap": vm["average_precision"]}
        else:
            entry |= {"precision": None, "recall": None, "f1": None, "ap": None}
        per_video.append(entry)
    write_csv(STEP4 / "per_video_metrics.csv", per_video)
    result["per_video"] = per_video
    (STEP4 / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    name = f"{locked['backbone']} + {locked['head']}, {len(locked['seeds'])}-seed ensemble"
    table = ["| Decision rule | AP | Precision | Recall | F1 | Accuracy | TP | FP | FN | TN |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label, metrics in ((f"{name} @ {threshold:.4f} (locked)", m), ("Always non-violation", majority),
                           ("Always violation", everything),
                           ("Same ensemble @ 0.5 (reference only)", result["reference_not_used_for_selection"]["ensemble_at_0_5"])):
        (tn, fp), (fn, tp) = metrics["confusion_matrix"]
        table.append(f"| {label} | {metrics['average_precision']:.4f} | {metrics['violation_precision']:.2%} | "
                     f"{metrics['violation_recall']:.2%} | {metrics['violation_f1']:.4f} | {metrics['accuracy']:.2%} | "
                     f"{tp} | {fp} | {fn} | {tn} |")
    text = ["# Step 4: Official cv1 Test Evaluation (single run)", "",
            f"Locked {locked['locked_at']} before any test frame was decoded: {name}, threshold {threshold:.6f} "
            f"(best validation F1 of the ensemble). Evaluated {result['evaluated_at']} on {result['test']['events']} clips / "
            f"{result['test']['violations']} violations from {result['test']['videos']} videos.", "", *table, "",
            f"Beats always-non-violation accuracy: {result['beats_always_non_violation_accuracy']}; "
            f"beats always-violation F1: {result['beats_always_violation_f1']}.", "",
            "Per-seed test AP (reference only): " + ", ".join(f"seed {k} {v:.4f}" for k, v in result["reference_not_used_for_selection"]["seed_ap"].items()), "",
            "Per-video metrics: per_video_metrics.csv. Scores: test_predictions.csv.", ""]
    (STEP4 / "summary.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["lock", "evaluate"])
    lock() if parser.parse_args().stage == "lock" else evaluate()


if __name__ == "__main__":
    main()
