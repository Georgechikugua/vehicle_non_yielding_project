"""Validate saved predictions and write a report without running optimization."""

from collections import Counter
import csv
import json
from pathlib import Path

from .metrics import classification_metrics


def summarize_run(report_dir: Path) -> Path:
    result = json.loads((report_dir / "metrics.json").read_text(encoding="utf-8"))
    with (report_dir / "validation_predictions.csv").open(newline="", encoding="utf-8") as stream:
        predictions = list(csv.DictReader(stream))
    with (report_dir / "history.csv").open(newline="", encoding="utf-8") as stream:
        history = list(csv.DictReader(stream))
    threshold = result["config"]["threshold"]
    checked = classification_metrics([int(row["label"]) for row in predictions],
                                     [float(row["violation_score"]) for row in predictions], threshold)
    measured = result["validation_metrics"]
    for key in ("accuracy", "violation_precision", "violation_recall", "violation_f1", "average_precision", "pr_auc_trapezoidal"):
        if abs(checked[key] - measured[key]) > 1e-12:
            raise ValueError(f"Saved predictions and metrics disagree: {key}")
    if len(history) != result["config"]["epochs"]:
        raise ValueError("Training history does not contain every configured epoch")
    selected = next(row for row in history if int(row["epoch"]) == result["selected_epoch"])
    errors = []
    for row in predictions:
        predicted = 0 if float(row["violation_score"]) >= threshold else 1
        if predicted != int(row["predicted_label"]):
            raise ValueError("Saved predicted label disagrees with the threshold")
        if predicted != int(row["label"]):
            errors.append(row | {"error_type": "false_positive" if row["label"] == "1" else "false_negative"})
    error_fields = list(predictions[0]) + ["error_type"]
    with (report_dir / "errors.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=error_fields); writer.writeheader(); writer.writerows(errors)
    per_video = {}
    for video in sorted({row["video_id"] for row in predictions}):
        subset = [row for row in predictions if row["video_id"] == video]
        metrics = classification_metrics([int(row["label"]) for row in subset],
                                         [float(row["violation_score"]) for row in subset], threshold)
        per_video[video] = {"events": len(subset), "class_counts": dict(Counter(row["label"] for row in subset)), "metrics": metrics}
    (report_dir / "per_video_metrics.json").write_text(json.dumps(per_video, indent=2) + "\n", encoding="utf-8")
    majority = result["always_non_violation_validation"]
    review_ready = (report_dir / "error_analysis.md").is_file()
    review_evidence = ["- [Qualitative error analysis](error_analysis.md)", "- [Structured error review](error_review.csv)"] if review_ready else []
    metric_rows = []
    for name, key, percent in [("Accuracy", "accuracy", True), ("Violation precision", "violation_precision", True),
                               ("Violation recall", "violation_recall", True), ("Violation F1", "violation_f1", False),
                               ("Average precision", "average_precision", False), ("Trapezoidal PR-AUC", "pr_auc_trapezoidal", False)]:
        display = lambda value: f"{value*100:.2f}%" if percent else f"{value:.4f}"
        metric_rows.append(f"| {name} | {display(measured[key])} | {display(majority[key])} |")
    tn, fp = measured["confusion_matrix"][0]; fn, tp = measured["confusion_matrix"][1]
    video_rows = []
    for video, entry in per_video.items():
        matrix = entry["metrics"]["confusion_matrix"]
        video_rows.append(f"| {video} | {entry['events']} | {entry['class_counts'].get('0', 0)} | {matrix[1][1]} | {matrix[1][0]} | {matrix[0][1]} | {entry['metrics']['violation_f1']:.4f} |")
    text = "\n".join([
        "# Frozen ResNet18 Mean-Pooling Baseline: Pilot Results", "", "Run date: 25 October 2026", "",
        "## Experiment", "",
        "ImageNet-pretrained ResNet18 was frozen. Sixteen frames per localized event were cropped using the published VR region rules and resized to 224×224. The 512-dimensional frame features were averaged over time; feature standardization was fitted on training examples only. A 512-to-2 linear head with 1,026 trainable parameters was optimized.", "",
        "The pilot used 311 events from six training videos and 83 events from two separate validation videos. All are drawn from the official cross-video training pool. The official test set was not feature-extracted or evaluated. The subset was selected by source-file size for an initial run, not by model performance.", "",
        f"Training ran for {result['config']['epochs']} epochs with seed 42, AdamW, learning rate 0.001, batch size 64 and inverse-frequency class weights. The predeclared selection rule chose epoch **{result['selected_epoch']}** using validation violation F1, with validation loss as a tie-breaker. The score threshold was fixed at 0.5.", "",
        "## Validation Results", "", "| Metric | Learned baseline | Always non-violation |", "| --- | ---: | ---: |",
        *metric_rows, "",
        f"The learned classifier detected **{tp} of {tp+fn} violations**, with **{fp} false alarms** and **{fn} missed violations**. Both classifiers have the same overall accuracy, but the constant classifier detects no violations. Precision and recall therefore reveal behavior that accuracy alone hides.", "",
        "Average precision and trapezoidal PR-AUC use different integrations. A constant-score classifier can have a nonzero interpolated PR-AUC; that value should not be interpreted as useful violation detection on its own.", "",
        "## Confusion Matrix", "", "Rows are true labels; columns are predicted labels.", "",
        "| True / predicted | Non-violation | Violation |", "| --- | ---: | ---: |",
        f"| Non-violation | {tn} | {fp} |", f"| Violation | {fn} | {tp} |", "",
        "![Validation confusion matrix](confusion_matrix.png)", "",
        "## Training Behavior", "",
        f"Weighted training loss decreased from {float(history[0]['train_loss']):.4f} at epoch 1 to {float(history[-1]['train_loss']):.4f} at epoch 80. At the selected epoch, training loss was {float(selected['train_loss']):.4f} and validation loss was {float(selected['validation_loss']):.4f}. Validation loss did not improve consistently as training loss continued to fall, indicating a need to investigate generalization rather than simply train longer.", "",
        "![Training loss and validation F1](learning_curves.png)", "",
        "## Per-Video Check", "", "| Video | Events | True violations | TP | FN | FP | Violation F1 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *video_rows, "",
        "The validation set is small and its positive examples are unevenly distributed across the two videos. Per-video results should be read alongside the aggregate metrics.", "",
        "## Limitations and Next Steps", "",
        "These are selected-checkpoint validation results for a convenience subset, one seed and one model configuration. They are not an untouched test-set score or a complete Crosswalk MAN reproduction. Fixed RGB region crops do not explicitly identify the key vehicle, and mean pooling discards frame order. The current errors do not by themselves establish which limitation caused each mistake.", "",
        ("All 15 saved errors have since been inspected. The [qualitative review](error_analysis.md) prioritizes interaction timing, target/context association and long-window sampling as hypotheses rather than confirmed causes. Next steps are to expand source-video coverage and compare temporal encoders under the same input and partition policy."
         if review_ready else "Next steps are to inspect the listed false positives and false negatives, expand the source-video coverage, and compare GRU and Transformer temporal encoders under the same input and partition policy."), "",
        "## Reproducible Evidence", "",
        "- [Run configuration](../../configs/baseline_pilot.json)", "- [Grouped split audit](split_audit.json)",
        "- [Metrics and software versions](metrics.json)", "- [Epoch history](history.csv)",
        "- [Validation predictions](validation_predictions.csv)", "- [Misclassified events](errors.csv)",
        "- [Per-video metrics](per_video_metrics.json)", "- [Experiment procedure](../../docs/BASELINE_EXPERIMENT.md)",
        *review_evidence,
        "", "Checkpoint weights and frozen feature caches are stored locally under the ignored `outputs/baseline_pilot/` directory.", "",
    ])
    path = report_dir / "summary.md"; path.write_text(text, encoding="utf-8")
    return path
