"""Figures and chart data for the final report and presentation, from saved results only.

Reads step-3 validation outputs, the lock file and the single step-4 test evaluation. Nothing is
re-trained or re-scored. Run from the project root:  python final_submission/make_figures.py
Writes final_submission/figures/*.png and final_submission/figures/figure_data.json.
"""

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from crosswalk_data.features import VR_CROPS, sampled_frames
from crosswalk_data.metrics import classification_metrics

OUT = Path("final_submission/figures")
NAVY, TEAL, ORANGE, GREY = "#1F2A44", "#2A8C99", "#E8971E", "#8A94A6"


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def pr_curve(labels, scores):
    """Attainable (recall, precision) points, violation (label 0) positive, score >= t predicted positive."""
    positive = np.asarray(labels) == 0
    order = np.argsort(-np.asarray(scores), kind="stable")
    ordered = np.asarray(scores)[order]
    ends = np.flatnonzero(np.r_[ordered[:-1] != ordered[1:], True])
    tp = np.cumsum(positive[order])[ends]
    return tp / positive.sum(), tp / (ends + 1), ordered[ends]


def operating_point(labels, scores, threshold):
    m = classification_metrics(labels, scores, threshold)
    return {"precision": m["violation_precision"], "recall": m["violation_recall"], "f1": m["violation_f1"],
            "accuracy": m["accuracy"], "ap": m["average_precision"]}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                         "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#555555", "axes.linewidth": 0.6})
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads(Path("outputs/final/step3/summary.json").read_text(encoding="utf-8"))
    locked = json.loads(Path("configs/final_locked.json").read_text(encoding="utf-8"))
    test_metrics = json.loads(Path("outputs/final/step4/metrics.json").read_text(encoding="utf-8"))
    threshold = locked["threshold"]

    # Validation ensemble scores from the saved per-seed predictions (as in the lock step).
    seed_rows = [read_csv(Path(c).parent / "validation_predictions.csv") for c in locked["checkpoints"]]
    val_labels = np.array([int(r["label"]) for r in seed_rows[0]])
    val_scores = np.mean([[float(r["violation_score"]) for r in rows] for rows in seed_rows], axis=0)
    test_rows = read_csv("outputs/final/step4/test_predictions.csv")
    test_labels = np.array([int(r["label"]) for r in test_rows])
    test_scores = np.array([float(r["violation_score"]) for r in test_rows])
    val_point, test_point = operating_point(val_labels, val_scores, threshold), operating_point(test_labels, test_scores, threshold)
    if abs(test_point["ap"] - test_metrics["metrics_at_locked_threshold"]["average_precision"]) > 1e-12:
        raise ValueError("Saved test predictions disagree with the step-4 metrics")
    per_video = read_csv("outputs/final/step4/per_video_metrics.csv")
    video_ap = np.array([float(r["ap"]) for r in per_video])
    video_prev = np.array([int(r["violations"]) / int(r["events"]) for r in per_video])

    heads = ["mean_pool", "gru", "transformer"]
    head_names = {"mean_pool": "Mean pooling", "gru": "GRU", "transformer": "Transformer"}
    groups = {(g["backbone"], g["head"]): g for g in summary["groups"]}
    runs = summary["runs"]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.25), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    # (a) validation AP, mean +/- std over seeds, with single seeds and the ensemble
    ax = axes[0]
    x = np.arange(len(heads))
    for offset, backbone, color, label in ((-0.19, "resnet18", NAVY, "ResNet18"), (0.19, "dinov2_vits14", TEAL, "DINOv2 ViT-S/14")):
        means = [groups[(backbone, h)]["ap"][0] for h in heads]
        stds = [groups[(backbone, h)]["ap"][1] for h in heads]
        ax.bar(x + offset, means, 0.36, color=color, alpha=0.88, label=label, yerr=stds, capsize=2,
               error_kw={"elinewidth": 0.7, "capthick": 0.7})
        for i, h in enumerate(heads):
            seeds = [r["ap"] for r in runs if r["backbone"] == backbone and r["head"] == h]
            ax.scatter([x[i] + offset] * len(seeds), seeds, s=5, color="white", edgecolor="black", linewidth=0.4, zorder=3)
    ensemble_ap = locked["ensemble_validation_at_threshold"]["average_precision"]
    ax.scatter([x[1] - 0.19], [ensemble_ap], marker="*", s=55, color=ORANGE, edgecolor="black", linewidth=0.4, zorder=4,
               label=f"3-seed ensemble ({ensemble_ap:.3f})")
    ax.axhline(np.mean(val_labels == 0), color=GREY, linestyle=":", linewidth=0.8,
               label=f"random ranking ({np.mean(val_labels == 0):.3f})")
    ax.set(xticks=x, xticklabels=[head_names[h] for h in heads], ylim=(0.2, 0.76), ylabel="Validation AP",
           title="(a) Validation AP, 3 seeds")
    ax.legend(loc="upper left", frameon=False, handlelength=1.2, borderaxespad=0.1, ncol=2, columnspacing=0.8,
              fontsize=6.3)

    # (b) precision-recall of the locked ensemble on validation and test
    ax = axes[1]
    for labels, scores, point, color, style, name in ((val_labels, val_scores, val_point, GREY, "--", "Validation"),
                                                      (test_labels, test_scores, test_point, NAVY, "-", "Test")):
        recall, precision, _ = pr_curve(labels, scores)
        ax.plot(recall, precision, style, color=color, linewidth=1.0, label=f"{name} (AP {point['ap']:.3f})")
        ax.scatter([point["recall"]], [point["precision"]], s=22, color=ORANGE if name == "Test" else "white",
                   edgecolor=color, linewidth=0.9, zorder=4)
    test_prev = float(np.mean(test_labels == 0))
    ax.axhline(test_prev, color=GREY, linestyle=":", linewidth=0.8)
    ax.text(0.02, test_prev - 0.065, f"random ranking (test) {test_prev:.3f}", color=GREY, fontsize=6.5, ha="left")
    ax.annotate(f"threshold {threshold:.3f}", (test_point["recall"], test_point["precision"]), xytext=(0.62, 0.78),
                fontsize=6.5, arrowprops={"arrowstyle": "-", "linewidth": 0.5, "color": "#444444"})
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall (violation)", ylabel="Precision",
           title="(b) Locked ensemble: precision-recall")
    ax.legend(loc="upper right", frameon=False, handlelength=1.6, borderaxespad=0.1)

    # (c) per-video test AP against that video's violation share (= AP of a random ranking)
    ax = axes[2]
    above = int((video_ap > video_prev).sum())
    ax.plot([0, 0.6], [0, 0.6], ":", color=GREY, linewidth=0.8)
    ax.scatter(video_prev, video_ap, s=9, color=NAVY, alpha=0.8, linewidth=0)
    ax.text(0.58, 0.05, "random ranking", color=GREY, fontsize=6.5, ha="right")
    ax.set(xlim=(0, 0.6), ylim=(0, 0.85), xlabel="Violation share in video", ylabel="Test AP of video",
           title=f"(c) 60 test videos: {above} above random")
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(OUT / "report_results.png", dpi=300)
    plt.close(fig)

    # Crop strips for the slides (training clips) and one full frame with the official region.
    trainval = read_csv("outputs/final/trainval_manifest.csv")
    index = {r["clip_id"]: i for i, r in enumerate(trainval)}
    frames = np.load("outputs/final/frames_trainval.npy", mmap_mode="r", allow_pickle=False)
    strips = {}
    for clip_id, name in (("V069I00770S1D0R0A0", "strip_violation.png"), ("V055I00486S0D1R0A1", "strip_non_violation.png")):
        crops = [np.asarray(frames[index[clip_id], t]) for t in (0, 3, 6, 9, 12, 15)]
        strip = np.concatenate([np.pad(c, ((0, 0), (0, 6), (0, 0)), constant_values=255) for c in crops], axis=1)[:, :-6]
        cv2.imwrite(str(OUT / name), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
        strips[name] = clip_id
    row = trainval[index["V069I00770S1D0R0A0"]]
    frame_index = sampled_frames(int(row["start_frame"]), int(row["end_frame"]), 16)[8]
    capture = cv2.VideoCapture(row["video_path"])
    for _ in range(frame_index):
        capture.grab()
    ok, image = capture.read()
    capture.release()
    if not ok:
        raise ValueError("Cannot decode the example frame")
    x1, y1, x2, y2 = VR_CROPS[(int(row["scene"]), int(row["direction"]))]
    cv2.rectangle(image, (x1, y1), (x2, y2), (30, 151, 232), 6)
    cv2.imwrite(str(OUT / "full_frame_with_region.jpg"), cv2.resize(image, (600, 550), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 90])

    def thin(recall, precision, n=120):
        keep = np.unique(np.linspace(0, len(recall) - 1, n).round().astype(int))
        return [[round(float(recall[i]), 4), round(float(precision[i]), 4)] for i in keep]

    vr, vp, _ = pr_curve(val_labels, val_scores)
    tr, tp, _ = pr_curve(test_labels, test_scores)
    data = {
        "validation_ap": {f"{g['backbone']}|{g['head']}": {"mean": g["ap"][0], "std": g["ap"][1],
                                                           "f1_at_0_5": g["f1_at_0_5"][0], "best_f1": g["best_f1"][0]}
                          for g in summary["groups"]},
        "validation_seed_ap": {f"{r['backbone']}|{r['head']}|{r['seed']}": r["ap"] for r in runs},
        "ensemble_validation": val_point, "test": test_point, "threshold": threshold,
        "test_baselines": {"always_non_violation_accuracy": test_metrics["always_non_violation"]["accuracy"],
                           "always_violation_f1": test_metrics["always_violation"]["violation_f1"],
                           "random_ap": test_metrics["always_non_violation"]["average_precision"]},
        "test_counts": test_metrics["test"],
        "test_confusion": test_metrics["metrics_at_locked_threshold"]["confusion_matrix"],
        "seed_test_ap_reference_only": test_metrics["reference_not_used_for_selection"]["seed_ap"],
        "pr_validation": thin(vr, vp), "pr_test": thin(tr, tp),
        "per_video": {"ap": video_ap.round(4).tolist(), "violation_share": video_prev.round(4).tolist(),
                      "above_random": above, "median_ap": float(np.median(video_ap))},
        "strips": strips, "lock": {"locked_at": locked["locked_at"], "evaluated_at": test_metrics["evaluated_at"],
                                   "reproduction_max_abs_difference": test_metrics["validation_score_reproduction_max_abs_difference"]},
    }
    log_lines = Path("outputs/final/logs/step4_test.log").read_text(encoding="utf-8").splitlines()
    data["lock"]["test_decode_started"] = next(l.split()[0] for l in log_lines if "RUN scripts/prepare_final_frames.py decode" in l)
    data["validation_table"] = [{"backbone": g["backbone"], "head": g["head"], "params": g["trainable_parameters"],
                                 "ap": g["ap"], "f1_at_0_5": g["f1_at_0_5"], "best_f1": g["best_f1"],
                                 "best_f1_threshold": g["best_f1_threshold"],
                                 "ap_on_stage3_subset": g["ap_on_stage3_validation_subset"]} for g in summary["groups"]]
    data["stage3_reference_gru"] = summary["stage3_reference_gru"]
    data["data_counts"] = {"training": summary["data"]["training"]["classes"] | {"videos": len(summary["data"]["training"]["videos"])},
                           "validation": summary["data"]["validation"]["classes"] | {"videos": len(summary["data"]["validation"]["videos"])},
                           "pos_weight": runs[0]["pos_weight"]}
    data["post_hoc_threshold_0_5"] = {k: test_metrics["reference_not_used_for_selection"]["ensemble_at_0_5"][k]
                                      for k in ("violation_precision", "violation_recall", "violation_f1", "accuracy")}
    data["ensemble_seed_validation_ap"] = locked["seed_validation_ap"]
    (OUT / "figure_data.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"val_point": val_point, "test_point": test_point, "videos_above_random": above,
                      "median_video_ap": data["per_video"]["median_ap"]}, indent=1))


if __name__ == "__main__":
    main()
