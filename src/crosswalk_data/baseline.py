"""Frozen ResNet18 mean-pooling baseline on video-disjoint pilot partitions."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import random

import numpy as np

from .features import extract_features
from .metrics import classification_metrics
from .splits import read_manifest, write_partitions


def load_cached_features(path: Path, rows: list[dict]):
    with np.load(path, allow_pickle=False) as cache:
        if cache["clip_ids"].tolist() != [row["clip_id"] for row in rows]:
            raise ValueError("Feature cache and experiment manifests disagree")
        labels = np.array([int(row["label"]) for row in rows], dtype=np.int64)
        if not np.array_equal(labels, cache["labels"]):
            raise ValueError("Cached labels and experiment manifests disagree")
        return cache["features"].copy(), labels, json.loads(str(cache["metadata"]))


def standardize_from_training(pooled: np.ndarray, n_train: int):
    if not 0 < n_train < len(pooled):
        raise ValueError("A nonempty training subset and holdout subset are required")
    mean = pooled[:n_train].mean(axis=0)
    std = pooled[:n_train].std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return ((pooled - mean) / std).astype(np.float32), mean, std


def plot_results(history, metrics, report_dir):
    os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.mplconfig").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    axes[0].plot([row["epoch"] for row in history], [row["train_loss"] for row in history], label="Training")
    axes[0].plot([row["epoch"] for row in history], [row["validation_loss"] for row in history], label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="Weighted cross-entropy", title="Pilot baseline loss")
    axes[0].legend()
    axes[1].plot([row["epoch"] for row in history], [row["validation_f1"] for row in history])
    axes[1].set(xlabel="Epoch", ylabel="Violation F1", title="Validation F1 at threshold 0.5", ylim=(0, 1))
    figure.savefig(report_dir / "learning_curves.png", dpi=180)
    plt.close(figure)
    matrix = np.array(metrics["confusion_matrix"])
    figure, axis = plt.subplots(figsize=(4.8, 4.2), constrained_layout=True)
    axis.imshow(matrix, cmap="Blues")
    axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Non-violation", "Violation"],
             yticklabels=["Non-violation", "Violation"], xlabel="Predicted label", ylabel="True label",
             title="Pilot validation confusion matrix")
    for (i, j), value in np.ndenumerate(matrix):
        axis.text(j, i, str(value), ha="center", va="center", fontsize=16,
                  color="white" if value > matrix.max() / 2 else "black")
    figure.savefig(report_dir / "confusion_matrix.png", dpi=180)
    plt.close(figure)


def train_head(train_rows, validation_rows, config, cache_path, output, report_dir):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    import torch.nn as nn
    import torchvision
    from importlib.metadata import version

    if (report_dir / "metrics.json").exists():
        raise ValueError("This run already has results; choose a new output/report directory")
    train_videos = {row["video_id"] for row in train_rows}
    validation_videos = {row["video_id"] for row in validation_rows}
    if train_videos & validation_videos:
        raise ValueError("Source videos overlap between training and validation")
    if any(row["cv1_split"] != "train" for row in train_rows + validation_rows):
        raise ValueError("Official test examples cannot enter this pilot training run")
    features, labels, feature_metadata = load_cached_features(cache_path, train_rows + validation_rows)
    random.seed(config["seed"]); np.random.seed(config["seed"]); torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training run")
    device = torch.device("cuda")
    pooled = features.mean(axis=1)
    n_train = len(train_rows)
    normalized, mean, std = standardize_from_training(pooled, n_train)
    x = torch.from_numpy(normalized).to(device)
    y = torch.from_numpy(labels).to(device)
    head = nn.Linear(pooled.shape[1], 2).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    counts = np.bincount(labels[:n_train], minlength=2)
    if (counts == 0).any():
        raise ValueError("Both classes are required for training")
    class_weights = torch.tensor(n_train / (2 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    output.mkdir(parents=True, exist_ok=True); report_dir.mkdir(parents=True, exist_ok=True)
    history = []; best_key = (-1.0, float("-inf")); best_epoch = None
    print(f"TRAINING_STARTED: frozen ResNet18 mean pooling; {n_train} training / {len(validation_rows)} validation events; {config['epochs']} epochs", flush=True)
    for epoch in range(1, config["epochs"] + 1):
        head.train()
        permutation = torch.randperm(n_train, device=device)
        for indices in permutation.split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(x[indices]), y[indices])
            loss.backward(); optimizer.step()
        head.eval()
        with torch.inference_mode():
            logits = head(x)
            train_loss = float(criterion(logits[:n_train], y[:n_train]).cpu())
            val_loss = float(criterion(logits[n_train:], y[n_train:]).cpu())
            scores = logits.softmax(dim=1)[:, 0].cpu().numpy()
        metrics = classification_metrics(labels[n_train:], scores[n_train:], config["threshold"])
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss,
                        "validation_f1": metrics["violation_f1"], "validation_recall": metrics["violation_recall"],
                        "validation_precision": metrics["violation_precision"], "validation_ap": metrics["average_precision"]})
        key = metrics["violation_f1"], -val_loss
        if key > best_key:
            best_key, best_epoch = key, epoch
            torch.save({"head": head.state_dict(), "feature_mean": torch.from_numpy(mean),
                        "feature_std": torch.from_numpy(std), "config": config, "epoch": epoch,
                        "feature_metadata": feature_metadata}, output / "best_head.pt")
        if epoch == 1 or epoch % 10 == 0:
            print(f"EPOCH {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_F1={metrics['violation_f1']:.4f}", flush=True)
    checkpoint = torch.load(output / "best_head.pt", map_location=device, weights_only=True)
    head.load_state_dict(checkpoint["head"])
    with torch.inference_mode():
        best_scores = head(x).softmax(dim=1)[:, 0].cpu().numpy()
    train_metrics = classification_metrics(labels[:n_train], best_scores[:n_train], config["threshold"])
    validation_metrics = classification_metrics(labels[n_train:], best_scores[n_train:], config["threshold"])
    majority_metrics = classification_metrics(labels[n_train:], np.zeros(len(validation_rows)), config["threshold"])
    def describe(rows):
        return {"events": len(rows), "videos": sorted({row["video_id"] for row in rows}),
                "classes": dict(Counter(row["label_name"] for row in rows))}
    result = {
        "experiment": "resnet18_mean_pool_pilot_v1", "evaluation_level": "clip classification",
        "scope": "pilot subset of official cross-video training partition; not a full benchmark result",
        "official_test_evaluated": False, "backbone_frozen": True, "trainable_parameters": sum(p.numel() for p in head.parameters()),
        "selected_epoch": best_epoch, "config": config, "feature_extraction": feature_metadata,
        "training_data": describe(train_rows), "validation_data": describe(validation_rows),
        "training_metrics": train_metrics, "validation_metrics": validation_metrics,
        "always_non_violation_validation": majority_metrics,
        "software": {"torch": torch.__version__, "torchvision": torchvision.__version__, "numpy": np.__version__,
                     "scikit-learn": version("scikit-learn")},
        "limitations": ["Only six training and two validation source videos", "One seed and one pilot configuration",
                        "Checkpoint selection uses validation F1; these are validation results, not untouched test results",
                        "RGB region crops do not explicitly identify the key vehicle", "No GRU or Transformer comparison yet"],
    }
    (report_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (report_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0])); writer.writeheader(); writer.writerows(history)
    with (report_dir / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["clip_id", "video_id", "label", "violation_score", "predicted_label", "correct"])
        writer.writeheader()
        for row, score in zip(validation_rows, best_scores[n_train:]):
            predicted = 0 if score >= config["threshold"] else 1
            writer.writerow({"clip_id": row["clip_id"], "video_id": row["video_id"], "label": row["label"],
                             "violation_score": float(score), "predicted_label": predicted,
                             "correct": int(predicted == int(row["label"]))})
    plot_results(history, validation_metrics, report_dir)
    print("TRAINING_COMPLETED", json.dumps({"selected_epoch": best_epoch, "validation": validation_metrics}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["split", "prepare", "extract", "train", "summarize"])
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_pilot.json"))
    parser.add_argument("--cache", type=Path, default=Path("outputs/baseline_pilot/features.npz"))
    parser.add_argument("--output", type=Path, default=Path("outputs/baseline_pilot"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/baseline_pilot"))
    args = parser.parse_args(); config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.stage == "summarize":
        from .reporting import summarize_run
        print(summarize_run(args.report_dir)); return
    if args.stage == "split":
        result = write_partitions(Path("manifests/official_clips.csv"), config, Path("manifests"), args.report_dir / "split_audit.json")
        print(json.dumps(result, indent=2)); return
    train_rows = read_manifest(Path("manifests/cv1_pilot_train.csv"))
    validation_rows = read_manifest(Path("manifests/cv1_pilot_validation.csv"))
    if args.stage == "prepare":
        from .frames import prepare_frames
        result = prepare_frames(train_rows + validation_rows, config, args.cache.with_name("frames.npy"))
        print(f"Prepared {len(result['clip_ids'])} events with {result['frame_count']} frames each")
    elif args.stage == "extract":
        print(json.dumps(extract_features(train_rows + validation_rows, config, args.cache), indent=2))
    else:
        train_head(train_rows, validation_rows, config, args.cache, args.output, args.report_dir)


if __name__ == "__main__":
    main()
