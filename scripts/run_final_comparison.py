"""Step 3: train mean pooling, GRU and Transformer heads on both frozen backbones with seeds 0/1/2.

  python scripts/run_final_comparison.py train      # 18 runs, one process each; finished runs are skipped
  python scripts/run_final_comparison.py summarize  # mean +/- sample std over seeds, plus references

Each run is `python -m crosswalk_data.temporal train --seed k` with configs/final_temporal.json on the full
train (3,025) and validation (751) manifests. BCE with pos_weight = negatives/positives (training set);
the checkpoint is the validation-AP-best epoch within 80 epochs. No test data is read.
"""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from crosswalk_data.metrics import classification_metrics

BACKBONES = ("resnet18", "dinov2_vits14")
HEADS = ("mean_pool", "gru", "transformer")
OUTPUT = Path("outputs/final/step3")
CONFIG = Path("configs/final_temporal.json")
STAGE3_PREDICTIONS = Path("reports/temporal_comparison/validation_predictions.csv")


def run_dir(backbone: str, head: str, seed: int) -> Path:
    return OUTPUT / f"{backbone}__{head}__seed{seed}"


def seeds() -> list[int]:
    return json.loads(CONFIG.read_text(encoding="utf-8"))["seeds"]


def train() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started_all = time.monotonic()
    for backbone in BACKBONES:
        cache = Path(f"outputs/final/features_trainval_{backbone}.npz")
        if not cache.exists():
            raise SystemExit(f"Missing feature cache: {cache}")
        for head in HEADS:
            for seed in seeds():
                target = run_dir(backbone, head, seed)
                if (target / "metrics.json").exists():
                    print(f"SKIP {target.name}: already finished", flush=True)
                    continue
                if target.exists():
                    raise SystemExit(f"{target} exists without metrics; inspect it before rerunning")
                started = time.monotonic()
                command = [sys.executable, "-u", "-m", "crosswalk_data.temporal", "train", "--config", str(CONFIG),
                           "--model", head, "--seed", str(seed), "--device", "cuda", "--cache", str(cache),
                           "--train-manifest", "manifests/cv1_train.csv",
                           "--validation-manifest", "manifests/cv1_validation.csv", "--output", str(target)]
                print("RUN", target.name, flush=True)
                subprocess.run(command, check=True)
                elapsed = time.monotonic() - started
                (target / "elapsed_seconds.txt").write_text(f"{elapsed:.1f}\n", encoding="utf-8")
                print(f"DONE {target.name} in {elapsed:.1f}s; all runs so far {time.monotonic() - started_all:.1f}s", flush=True)


def best_f1(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Highest violation F1 over attainable thresholds (score >= t is violation), and that threshold."""
    positive = labels == 0
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    ends = np.flatnonzero(np.r_[ordered[:-1] != ordered[1:], True])
    tp = np.cumsum(positive[order])[ends]
    f1 = 2 * tp / (positive.sum() + ends + 1)
    i = int(np.argmax(f1))
    return float(f1[i]), float(ordered[ends[i]])


def evaluate_predictions(rows: list[dict], subset: set[str] | None = None) -> dict:
    if subset is not None:
        rows = [r for r in rows if r["video_id"] in subset]
    labels = np.array([int(r["label"]) for r in rows])
    scores = np.array([float(r["violation_score"]) for r in rows])
    m = classification_metrics(labels, scores, 0.5)
    f1, threshold = best_f1(labels, scores)
    return {"ap": m["average_precision"], "f1_at_0_5": m["violation_f1"], "precision_at_0_5": m["violation_precision"],
            "recall_at_0_5": m["violation_recall"], "accuracy_at_0_5": m["accuracy"],
            "best_f1": f1, "best_f1_threshold": threshold, "events": len(rows), "violations": int((labels == 0).sum())}


def mean_std(values: list[float]) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def summarize() -> None:
    with STAGE3_PREDICTIONS.open(encoding="utf-8", newline="") as stream:
        stage3 = [r for r in csv.DictReader(stream) if r["model"] == "gru"]
    old_videos = {r["video_id"] for r in stage3}
    reference = evaluate_predictions(stage3)
    runs, groups, baselines = [], [], None
    for backbone in BACKBONES:
        for head in HEADS:
            per_seed = []
            for seed in seeds():
                target = run_dir(backbone, head, seed)
                result = json.loads((target / "metrics.json").read_text(encoding="utf-8"))
                with (target / "validation_predictions.csv").open(encoding="utf-8", newline="") as stream:
                    predictions = list(csv.DictReader(stream))
                full = evaluate_predictions(predictions)
                if abs(full["ap"] - result["validation_metrics"]["average_precision"]) > 1e-9:
                    raise ValueError(f"{target.name}: recomputed AP differs from metrics.json")
                old_subset = evaluate_predictions(predictions, old_videos)
                record = {"backbone": backbone, "head": head, "seed": seed, "selected_epoch": result["selected_epoch"],
                          "trainable_parameters": result["trainable_parameters"], "loss": result["loss"],
                          "pos_weight": result["class_weights"][0],
                          "train_seconds": float((target / "elapsed_seconds.txt").read_text()), **full,
                          "ap_on_stage3_validation_subset": old_subset["ap"]}
                per_seed.append(record)
                current = {"always_non_violation": result["always_non_violation_validation"],
                           "always_violation": result["always_violation_validation"]}
                if baselines is None:
                    baselines, data = current, {"training": result["training_data"], "validation": result["validation_data"]}
                    subset_events = old_subset["events"], old_subset["violations"]
                elif current != baselines:
                    raise ValueError("Runs were validated on different clips")
            runs += per_seed
            summary = {"backbone": backbone, "head": head, "trainable_parameters": per_seed[0]["trainable_parameters"],
                       "epochs": [r["selected_epoch"] for r in per_seed],
                       "train_seconds_total": round(sum(r["train_seconds"] for r in per_seed), 1)}
            for key in ("ap", "f1_at_0_5", "best_f1", "best_f1_threshold", "ap_on_stage3_validation_subset",
                        "precision_at_0_5", "recall_at_0_5", "accuracy_at_0_5"):
                summary[key] = mean_std([r[key] for r in per_seed])
            groups.append(summary)

    def ms(pair, digits=4):
        return f"{pair[0]:.{digits}f} ± {pair[1]:.{digits}f}"

    v = data["validation"]
    lines = ["# Step 3: Backbone x Head Validation Comparison (3 seeds)", "",
             f"Training: {data['training']['events']} clips / {len(data['training']['videos'])} videos "
             f"({data['training']['classes']}). Validation: {v['events']} clips / {len(v['videos'])} videos ({v['classes']}). "
             "BCE with pos_weight = negatives/positives of the training set; checkpoint = best validation AP within 80 epochs. "
             "Values are mean ± sample standard deviation over seeds 0, 1, 2. Violation is the positive class. "
             "The official test set was not used.", "",
             "| Backbone | Head | Params | Val AP | F1@0.5 | Best F1 | Best-F1 threshold | AP on stage-3 val subset | Epochs | Train time (3 seeds) |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |"]
    for g in groups:
        lines.append(f"| {g['backbone']} | {g['head']} | {g['trainable_parameters']:,} | {ms(g['ap'])} | {ms(g['f1_at_0_5'])} | "
                     f"{ms(g['best_f1'])} | {ms(g['best_f1_threshold'], 3)} | {ms(g['ap_on_stage3_validation_subset'])} | "
                     f"{', '.join(map(str, g['epochs']))} | {g['train_seconds_total']:.0f}s |")
    for name, label in (("always_non_violation", "Always non-violation"), ("always_violation", "Always violation")):
        m = baselines[name]
        lines.append(f"| {label} | constant | 0 | {m['average_precision']:.4f} | {m['violation_f1']:.4f} | – | – | – | – | – |")
    lines += ["", "Stage-3 reference (different data, single seed 42, two-class CE): ResNet18 + GRU trained on 777 clips / 13 videos, "
              f"validated on {reference['events']} clips / {len(old_videos)} videos ({reference['violations']} violations): "
              f"AP {reference['ap']:.4f}, F1@0.5 {reference['f1_at_0_5']:.4f}, best F1 {reference['best_f1']:.4f} "
              f"at threshold {reference['best_f1_threshold']:.3f}. The column 'AP on stage-3 val subset' scores the new models "
              f"on the same {subset_events[0]} clips ({subset_events[1]} violations) for a like-for-like AP comparison.", "",
              "## Per-seed runs", "",
              "| Backbone | Head | Seed | Epoch | Val AP | F1@0.5 | P@0.5 | R@0.5 | Acc@0.5 | Best F1 | Threshold | Seconds |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in runs:
        lines.append(f"| {r['backbone']} | {r['head']} | {r['seed']} | {r['selected_epoch']} | {r['ap']:.4f} | {r['f1_at_0_5']:.4f} | "
                     f"{r['precision_at_0_5']:.2%} | {r['recall_at_0_5']:.2%} | {r['accuracy_at_0_5']:.2%} | {r['best_f1']:.4f} | "
                     f"{r['best_f1_threshold']:.3f} | {r['train_seconds']:.1f} |")
    best = max(groups, key=lambda g: g["ap"][0])
    lines += ["", f"Highest mean validation AP: {best['backbone']} + {best['head']} ({ms(best['ap'])}).", ""]
    (OUTPUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (OUTPUT / "summary.json").write_text(json.dumps({"groups": groups, "runs": runs, "baselines": baselines, "data": data,
                                                     "stage3_reference_gru": reference,
                                                     "highest_mean_validation_ap": best}, indent=2) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["train", "summarize"])
    args = parser.parse_args()
    train() if args.stage == "train" else summarize()


if __name__ == "__main__":
    main()
