"""Compare event classifiers on a shared cache of frozen frame features (ResNet18 or DINOv2 ViT-S/14)."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from .baseline import load_cached_features, standardize_from_training
from .cli import write_csv
from .features import BACKBONES, backbone_recipe
from .metrics import classification_metrics
from .splits import read_manifest
from .validation import digest, prediction_rows


FRAME_COUNT = 16
FEATURE_SIZE = 512
MODEL_NAMES = ("mean_pool", "gru", "transformer")
DEFAULTS = {
    "threshold": 0.5,
    "recall_target": 79 / 102,
    "class_weighting": "inverse_frequency",
    "gru_hidden_size": 64,
    "transformer_embed_dim": 96,
    "transformer_heads": 4,
    "transformer_mlp_dim": 192,
    "dropout": 0.1,
}


class MeanPoolHead(nn.Module):
    def __init__(self, feature_size=FEATURE_SIZE, outputs=2):
        super().__init__()
        self.head = nn.Linear(feature_size, outputs)

    def forward(self, features):
        return self.head(features.mean(dim=1))


class GRUHead(nn.Module):
    def __init__(self, hidden_size, dropout, feature_size=FEATURE_SIZE, outputs=2):
        super().__init__()
        self.encoder = nn.GRU(feature_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, outputs)

    def forward(self, features):
        _, final_hidden = self.encoder(features)
        return self.head(self.dropout(final_hidden[0]))


class TransformerHead(nn.Module):
    def __init__(self, width, heads, feedforward_width, dropout, feature_size=FEATURE_SIZE, outputs=2):
        super().__init__()
        self.project = nn.Linear(feature_size, width)
        self.position = nn.Parameter(torch.empty(1, FRAME_COUNT, width))
        nn.init.normal_(self.position, std=0.02)
        self.encoder = nn.TransformerEncoderLayer(
            width, heads, feedforward_width, dropout=dropout, activation="gelu", batch_first=True
        )
        self.head = nn.Linear(width, outputs)

    def forward(self, features):
        positioned = self.project(features) + self.position
        return self.head(self.encoder(positioned).mean(dim=1))


def uses_bce(config):
    """bce_pos_weight: one violation logit and BCE with pos_weight; otherwise the original two-class CE."""
    loss = config.get("loss", "cross_entropy")
    if loss not in ("cross_entropy", "bce_pos_weight"):
        raise ValueError(f"Unknown loss: {loss}")
    return loss == "bce_pos_weight"


def violation_scores(logits, config):
    """Probability of official class 0 (violation) from the head's logits."""
    return torch.sigmoid(logits[:, 0]) if uses_bce(config) else logits.softmax(dim=1)[:, 0]


def build_model(name, config, feature_size=FEATURE_SIZE):
    outputs = 1 if uses_bce(config) else 2
    if name == "mean_pool":
        return MeanPoolHead(feature_size, outputs)
    if name == "gru":
        return GRUHead(config["gru_hidden_size"], config["dropout"], feature_size, outputs)
    if name == "transformer":
        return TransformerHead(
            config["transformer_embed_dim"], config["transformer_heads"],
            config["transformer_mlp_dim"], config["dropout"], feature_size, outputs,
        )
    raise ValueError(f"Unknown model: {name}")


def load_inputs(train_path, validation_path, cache_path, config):
    subsets = (read_manifest(train_path), read_manifest(validation_path))
    for split, rows in zip(("train", "validation"), subsets, strict=True):
        if {row["label"] for row in rows} != {"0", "1"}:
            raise ValueError(f"Both classes are required in {split}")
        specified_videos = config.get(f"{split}_videos")
        if specified_videos is not None and {row["video_id"] for row in rows} != set(specified_videos):
            raise ValueError(f"The {split} manifest differs from the configured source videos")
        reference = {
            row["clip_id"]: (row["video_id"], row["label"])
            for row in read_manifest(Path(f"manifests/cv1_{split}.csv"))
        }
        for row in rows:
            if (row["cv1_split"] != "train" or row["experiment_split"] != split or
                    reference.get(row["clip_id"]) != (row["video_id"], row["label"])):
                raise ValueError(f"Clip crosses the saved {split} assignment: {row['clip_id']}")

    training, validation = subsets
    rows = training + validation
    if {row["video_id"] for row in training} & {row["video_id"] for row in validation}:
        raise ValueError("Source videos overlap between training and validation")
    if len({row["clip_id"] for row in rows}) != len(rows):
        raise ValueError("Comparison manifests contain duplicate clips")
    features, labels, metadata = load_cached_features(cache_path, rows)
    backbone = metadata.get("backbone")
    if backbone not in BACKBONES:
        raise ValueError(f"Unsupported feature backbone: {backbone}")
    expected_recipe = backbone_recipe(backbone) | {
        "frame_count": FRAME_COUNT,
        "decode_policy": "sequential_from_frame_zero",
        "crop_policy": "official_vr_scene_direction",
        "image_size": [224, 224],
        "normalization": "ImageNet mean/std",
    }
    if any(metadata.get(key) != value for key, value in expected_recipe.items()):
        raise ValueError("Comparison requires sequentially decoded, frozen frame features with a pinned recipe")
    if features.shape != (len(rows), FRAME_COUNT, BACKBONES[backbone]) or not np.isfinite(features).all():
        raise ValueError("Feature cache has unexpected dimensions or nonfinite values")
    return training, validation, features, labels, metadata


def threshold_diagnostics(labels, scores, recall_target):
    """Compare attainable tied-score operating points on the validation set."""
    positive = np.asarray(labels) == 0
    scores = np.asarray(scores)
    count_positive = int(positive.sum())
    count_negative = len(positive) - count_positive
    order = np.argsort(scores)[::-1]
    score_order = scores[order]
    ends = np.flatnonzero(np.r_[score_order[:-1] != score_order[1:], True])
    thresholds = score_order[ends]
    true_positive = np.cumsum(positive[order])[ends]
    false_positive = ends + 1 - true_positive
    recall = true_positive / count_positive
    precision = true_positive / (true_positive + false_positive)
    f1 = 2 * true_positive / (count_positive + true_positive + false_positive)
    accuracy = (count_negative - false_positive + true_positive) / len(positive)

    def operating_point(index):
        return {
            "threshold": float(thresholds[index]),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "accuracy": float(accuracy[index]),
            "tp": int(true_positive[index]),
            "fp": int(false_positive[index]),
        }

    recall_candidates = np.flatnonzero(recall >= recall_target)
    fewest_false_alarms = min(recall_candidates, key=lambda i: (false_positive[i], -true_positive[i]))
    accuracy_candidates = np.flatnonzero(true_positive > false_positive)
    best_above_accuracy = max(accuracy_candidates, key=lambda i: f1[i], default=None)
    always_violation_f1 = 2 * count_positive / (2 * count_positive + count_negative)
    return {
        "scope": "exploratory validation diagnostics",
        "minimum_recall": recall_target,
        "at_minimum_recall": operating_point(fewest_false_alarms),
        "best_f1_above_always_non_violation_accuracy": (
            operating_point(best_above_accuracy) if best_above_accuracy is not None else None
        ),
        "any_threshold_beats_both_constants": bool(
            best_above_accuracy is not None and f1[best_above_accuracy] > always_violation_f1
        ),
    }


def check_models(config, device, features=None):
    if features is None:
        generator = torch.Generator().manual_seed(42)
        features = torch.randn(2, FRAME_COUNT, FEATURE_SIZE, generator=generator)
    batch = torch.as_tensor(features, dtype=torch.float32, device=device)
    results = {}
    for name in MODEL_NAMES:
        model = build_model(name, config, batch.shape[-1]).to(device).eval()
        with torch.inference_mode():
            logits = model(batch)
        if logits.shape != (len(batch), 2) or not torch.isfinite(logits).all():
            raise ValueError(f"{name} produced invalid logits for input {tuple(batch.shape)}")
        results[name] = {
            "output_shape": list(logits.shape),
            "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        }
    return {"input_shape": list(batch.shape), "device": device.type, "models": results}


def train_comparison(model_name, config, inputs, output, device, input_hashes):
    training, validation, features, labels, metadata = inputs
    n_train = len(training)
    batch_size = config["batch_size"]
    threshold = config["threshold"]
    feature_size = features.shape[-1]
    normalized, mean, std = standardize_from_training(
        features.reshape(-1, feature_size), n_train * FRAME_COUNT
    )
    x = torch.from_numpy(normalized.reshape(features.shape)).to(device)
    y = torch.from_numpy(labels).to(device)
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    shuffle = torch.Generator(device=device).manual_seed(seed)

    model = build_model(model_name, config, feature_size).to(device)
    counts = np.bincount(labels[:n_train], minlength=2)
    if uses_bce(config):
        # Violation (official class 0) is the positive target; pos_weight = negatives / positives in training.
        weights = np.array([counts[1] / counts[0]])
        bce = nn.BCEWithLogitsLoss(pos_weight=torch.as_tensor(weights, device=device, dtype=torch.float32))

        def criterion(logits, targets):
            return bce(logits[:, 0], (targets == 0).float())
    else:
        weights = n_train / (2 * counts) if config["class_weighting"] == "inverse_frequency" else np.ones(2)
        criterion = nn.CrossEntropyLoss(weight=torch.as_tensor(weights, device=device, dtype=torch.float32))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    output.mkdir(parents=True, exist_ok=False)
    checkpoint_path = output / "best_head.pt"
    history = []
    best_key = (float("-inf"),) * 3
    print(f"TRAINING_STARTED {model_name}: {n_train} train, {len(validation)} validation, "
          f"{config['epochs']} epochs", flush=True)
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        for indices in torch.randperm(n_train, device=device, generator=shuffle).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x[indices]), y[indices])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            training_logits = torch.cat([model(batch) for batch in x[:n_train].split(batch_size)])
            validation_logits = torch.cat([model(batch) for batch in x[n_train:].split(batch_size)])
            train_loss = float(criterion(training_logits, y[:n_train]).cpu())
            validation_loss = float(criterion(validation_logits, y[n_train:]).cpu())
            scores = violation_scores(validation_logits, config).cpu().numpy()
        if not np.isfinite(train_loss) or not np.isfinite(validation_loss):
            raise ValueError(f"Nonfinite training or validation loss on epoch {epoch}")
        metrics = classification_metrics(labels[n_train:], scores, threshold)
        history.append({
            "epoch": epoch, "training_loss": train_loss, "validation_loss": validation_loss,
            "validation_ap": metrics["average_precision"], "validation_f1": metrics["violation_f1"],
        })
        key = (metrics["average_precision"], metrics["violation_f1"], -validation_loss)
        if key > best_key:
            best_key = key
            torch.save({
                "head": model.state_dict(), "feature_mean": torch.from_numpy(mean),
                "feature_std": torch.from_numpy(std), "model": model_name, "config": config,
                "feature_metadata": metadata, "epoch": epoch,
            }, checkpoint_path)
        if epoch == 1 or epoch % 10 == 0 or epoch == config["epochs"]:
            print(f"EPOCH {epoch}: val_AP={metrics['average_precision']:.4f}, "
                  f"val_F1={metrics['violation_f1']:.4f}, val_loss={validation_loss:.4f}", flush=True)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["head"])
    with torch.inference_mode():
        logits = torch.cat([model(batch) for batch in x[n_train:].split(batch_size)])
        scores = violation_scores(logits, config).cpu().numpy()
    validation_labels = labels[n_train:]
    metrics = classification_metrics(validation_labels, scores, threshold)
    majority = classification_metrics(validation_labels, np.zeros(len(validation)), threshold)
    always_violation = classification_metrics(validation_labels, np.ones(len(validation)), threshold)
    predictions = prediction_rows(validation, scores, "validation", threshold)
    by_video = defaultdict(list)
    for record in predictions:
        by_video[record["video_id"]].append(record)
    per_video = []
    for video, rows in sorted(by_video.items()):
        video_labels = [row["label"] for row in rows]
        entry = {"video_id": video, "events": len(rows), "violations": video_labels.count(0)}
        entry["metrics"] = (
            classification_metrics(video_labels, [row["violation_score"] for row in rows], threshold)
            if len(set(video_labels)) == 2 else None
        )
        per_video.append(entry)

    def describe(rows):
        return {"events": len(rows), "videos": sorted({row["video_id"] for row in rows}),
                "classes": dict(Counter(row["label_name"] for row in rows))}

    result = {
        "model": model_name,
        "evaluation_level": "clip classification",
        "scope": "validation from the grouped official cross-video training pool",
        "backbone_frozen": True,
        "official_test_evaluated": False,
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "selected_epoch": checkpoint["epoch"],
        "checkpoint_selection": ["highest validation AP", "highest validation F1", "lowest validation loss"],
        "config": config,
        "feature_metadata": metadata,
        "input_sha256": input_hashes,
        "training_data": describe(training),
        "validation_data": describe(validation),
        "loss": config.get("loss", "cross_entropy"),
        "class_weights": weights.tolist(),
        "validation_metrics": metrics,
        "always_non_violation_validation": majority,
        "always_violation_validation": always_violation,
        "beats_both_constants_at_fixed_threshold": (
            metrics["accuracy"] > majority["accuracy"] and metrics["violation_f1"] > always_violation["violation_f1"]
        ),
        "validation_threshold_diagnostics": threshold_diagnostics(validation_labels, scores, config["recall_target"]),
        "per_video_validation": per_video,
    }
    write_csv(output / "history.csv", history)
    write_csv(output / "validation_predictions.csv", predictions)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("TRAINING_COMPLETED", json.dumps({"model": model_name, "validation": metrics}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "train"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model", choices=MODEL_NAMES)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--cache", type=Path, default=Path("outputs/temporal_preparation/features.npz"))
    parser.add_argument("--train-manifest", type=Path, default=Path("manifests/cv1_temporal_train.csv"))
    parser.add_argument("--validation-manifest", type=Path, default=Path("manifests/cv1_validation_expanded.csv"))
    parser.add_argument("--real-input", action="store_true", help="Check the prepared cache and run a sample forward pass")
    parser.add_argument("--output", type=Path, help="New output directory for a single training run")
    parser.add_argument("--seed", type=int, help="Override the configuration seed for this run")
    args = parser.parse_args()
    config = DEFAULTS | (json.loads(args.config.read_text(encoding="utf-8")) if args.config else {})
    if args.seed is not None:
        config["seed"] = args.seed
    if args.stage == "train":
        if not args.config or not args.model or not args.output:
            parser.error("train requires --config, --model and --output")
        if args.output.exists():
            parser.error(f"Choose a new output directory: {args.output}")
        if not {"seed", "learning_rate", "weight_decay"} <= config.keys():
            parser.error("The configuration requires seed, learning_rate and weight_decay")
        if not all(type(config.get(key)) is int and config[key] > 0 for key in ("epochs", "batch_size")):
            parser.error("epochs and batch_size must be positive integers")
        if not 0 < config["threshold"] < 1 or not 0 < config["recall_target"] <= 1:
            parser.error("threshold must be in (0, 1) and recall_target in (0, 1]")
        if uses_bce(config):
            if config["class_weighting"] != "pos_weight_negatives_over_positives":
                parser.error("bce_pos_weight requires class_weighting pos_weight_negatives_over_positives")
        elif config["class_weighting"] not in ("inverse_frequency", "uniform"):
            parser.error("class_weighting must be inverse_frequency or uniform")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device(args.device or ("cuda" if args.stage == "train" else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.stage == "check":
        inputs = load_inputs(args.train_manifest, args.validation_manifest, args.cache, config) if args.real_input else None
        print(json.dumps(check_models(config, device, inputs[2][:2] if inputs else None), indent=2))
        return
    input_paths = {"train_manifest": args.train_manifest, "validation_manifest": args.validation_manifest,
                   "feature_cache": args.cache}
    input_hashes = {name: digest(path) for name, path in input_paths.items()}
    inputs = load_inputs(args.train_manifest, args.validation_manifest, args.cache, config)
    train_comparison(args.model, config, inputs, args.output, device, input_hashes)


if __name__ == "__main__":
    main()
