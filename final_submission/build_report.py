"""Build the two-page final report PDF (ReportLab) from final_submission/figures/figure_data.json.

  python final_submission/build_report.py        # run from the project root; needs reportlab

Numbers in the text come from figure_data.json, which make_figures.py writes from the saved
validation results, the lock file and the single test evaluation.
"""

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "figures" / "figure_data.json").read_text(encoding="utf-8"))
OUTPUT = HERE / "final_report.pdf"

TITLE = "Video-Based Vehicle Non-Yielding Detection at Pedestrian Crosswalks"
SUBTITLE = "Final Project Report | 15 December 2026"
AUTHORS = "Levi Li | Roy Yuan | Hogan Zhao"
REPO = "https://github.com/Georgechikugua/vehicle_non_yielding_project"
# Optional one-line team contribution statement; None leaves it out.
CONTRIBUTIONS = None

NAVY, TEAL, GREY = colors.HexColor("#1F2A44"), colors.HexColor("#2A7F8A"), colors.HexColor("#6B7380")
HEADER_FILL, RULE = colors.HexColor("#E2F1F3"), colors.HexColor("#B9C5CC")

FONT_DIR = Path("/System/Library/Fonts/Supplemental")
for name, file in (("TNR", "Times New Roman.ttf"), ("TNR-Bold", "Times New Roman Bold.ttf"),
                   ("TNR-Italic", "Times New Roman Italic.ttf"), ("TNR-BoldItalic", "Times New Roman Bold Italic.ttf")):
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
pdfmetrics.registerFontFamily("TNR", normal="TNR", bold="TNR-Bold", italic="TNR-Italic", boldItalic="TNR-BoldItalic")

BODY = ParagraphStyle("body", fontName="TNR", fontSize=9.6, leading=11.7, alignment=TA_JUSTIFY, spaceAfter=3.2)
STYLES = {
    "title": ParagraphStyle("title", fontName="TNR-Bold", fontSize=16.5, leading=19.5, textColor=NAVY, alignment=TA_CENTER),
    "subtitle": ParagraphStyle("subtitle", fontName="TNR", fontSize=9.2, leading=11.5, textColor=TEAL, alignment=TA_CENTER),
    "authors": ParagraphStyle("authors", fontName="TNR", fontSize=9.4, leading=11.5, textColor=NAVY, alignment=TA_CENTER),
    "h": ParagraphStyle("h", fontName="TNR-Bold", fontSize=11, leading=13, textColor=NAVY, spaceBefore=4.5, spaceAfter=2.2),
    "body": BODY,
    "left": ParagraphStyle("left", parent=BODY, alignment=0),
    "bullet": ParagraphStyle("bullet", parent=BODY, leftIndent=9, bulletIndent=0, spaceAfter=2.2),
    "caption": ParagraphStyle("caption", fontName="TNR", fontSize=8.1, leading=9.6, textColor=colors.HexColor("#333333"),
                              alignment=TA_JUSTIFY, spaceBefore=1.5, spaceAfter=4),
    "cell": ParagraphStyle("cell", fontName="TNR", fontSize=8.2, leading=9.6, alignment=TA_CENTER),
    "small": ParagraphStyle("small", fontName="TNR", fontSize=8.1, leading=9.7, textColor=colors.HexColor("#333333"),
                            alignment=TA_JUSTIFY, spaceAfter=1.6),
}


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}%"


def link(url, text=None):
    return f'<link href="{url}" color="#2A7F8A">{text or url}</link>'


def table(rows, widths, bold_rows=()):
    cells = [[Paragraph(str(c), STYLES["cell"]) for c in row] for row in rows]
    t = Table(cells, colWidths=widths, hAlign="CENTER")
    style = [("BACKGROUND", (0, 0), (-1, 0), HEADER_FILL), ("LINEABOVE", (0, 0), (-1, 0), 0.6, RULE),
             ("LINEBELOW", (0, 0), (-1, 0), 0.5, RULE), ("LINEBELOW", (0, -1), (-1, -1), 0.6, RULE),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 1.3),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 1.3)]
    for r in bold_rows:
        style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#F4F8F9")))
    t.setStyle(TableStyle(style))
    return t


def decorate(canvas, doc):
    width, height = A4
    canvas.saveState()
    canvas.setFillColor(TEAL)
    canvas.rect(0, height - 0.32 * inch, 0.12 * inch, 0.32 * inch, stroke=0, fill=1)
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.5)
    canvas.line(doc.leftMargin, 0.46 * inch, width - doc.rightMargin, 0.46 * inch)
    canvas.setFont("TNR", 7.6)
    canvas.setFillColor(GREY)
    canvas.drawString(doc.leftMargin, 0.31 * inch, f"Machine Learning Project | Final Report | page {doc.page} of 2")
    canvas.drawRightString(width - doc.rightMargin, 0.31 * inch, AUTHORS)
    canvas.restoreState()


def main():
    d = DATA
    test, val, base = d["test"], d["ensemble_validation"], d["test_baselines"]
    counts, tc = d["data_counts"], d["test_counts"]
    (tn, fp), (fn, tp) = d["test_confusion"]
    seeds_test = d["seed_test_ap_reference_only"]
    seeds_val = d["ensemble_seed_validation_ap"]
    vt = {(r["backbone"], r["head"]): r for r in d["validation_table"]}
    stage3 = d["stage3_reference_gru"]
    lock = d["lock"]
    ratio = test["ap"] / base["random_ap"]
    head_name = {"mean_pool": "Mean pooling", "gru": "GRU", "transformer": "Transformer"}
    backbone_name = {"resnet18": "ResNet18", "dinov2_vits14": "DINOv2 ViT-S/14"}
    rg, dg, dm = vt[("resnet18", "gru")], vt[("dinov2_vits14", "gru")], vt[("dinov2_vits14", "mean_pool")]
    f1_gain = [100 * (vt[("dinov2_vits14", h)]["f1_at_0_5"][0] - vt[("resnet18", h)]["f1_at_0_5"][0]) for h in head_name]
    order_gain = max(vt[(b, h)]["ap"][0] - vt[(b, "mean_pool")]["ap"][0] for b in backbone_name for h in ("gru", "transformer"))
    train_total = counts["training"]["violation"] + counts["training"]["non_violation"]
    val_total = counts["validation"]["violation"] + counts["validation"]["non_violation"]
    S = STYLES
    story = [Paragraph(TITLE, S["title"]), Spacer(1, 2), Paragraph(SUBTITLE, S["subtitle"]),
             Paragraph(AUTHORS, S["authors"]), Spacer(1, 3)]

    story += [Paragraph("1. Overview", S["h"]), Paragraph(
        "Drivers who do not yield to pedestrians at crosswalks put pedestrians at risk, and reviewing traffic video for "
        "such events by hand does not scale. We built a system that takes one localized vehicle–pedestrian interaction "
        "clip from a fixed traffic camera and decides whether the vehicle yielded (non-violation) or not (violation). "
        "We use the official Crosswalk release [1] and its cross-video protocol (cv1), whose test videos never appear in "
        f"training. <b>On the {tc['events']:,} held-out test clips, the final model ranks violations with average "
        f"precision (AP) {test['ap']:.3f}, {ratio:.1f} times the {base['random_ap']:.3f} of a random ranking, and "
        f"reaches violation F1 {test['f1']:.3f}.</b> The model, its threshold and every setting were fixed on validation "
        "data before the test videos were decoded, and the test set was evaluated once.", S["body"])]

    story += [Paragraph("2. Data, Models and Pipeline", S["h"]), Paragraph(
        "<b>Data.</b> Crosswalk cv1 assigns 60 videos to training and 60 to testing. We held out 12 training videos for "
        f"validation, split by source video: {train_total:,} training clips from {counts['training']['videos']} videos "
        f"({counts['training']['violation']} violations), {val_total} validation clips from {counts['validation']['videos']} "
        f"videos ({counts['validation']['violation']}) and {tc['events']:,} test clips from {tc['videos']} videos "
        f"({tc['violations']}). About one clip in four is a violation. All 120 source videos match the sizes and MD5 "
        "checksums published with the dataset.", S["body"]),
        Paragraph(
        "<b>Pipeline.</b> Every clip passes through the same steps in training, evaluation and the single-clip demo. "
        "(1) The source video is decoded sequentially from frame zero. (2) Sixteen frames are sampled uniformly over the "
        "official event interval. (3) Each frame is cropped to the official crosswalk region for its scene and direction "
        "and resized to 224 × 224. (4) A frozen pretrained backbone encodes each frame: ImageNet ResNet18 [2] (512-d) or "
        "DINOv2 ViT-S/14 [3] (384-d CLS token). (5) Features are standardized with training statistics, and (6) a small "
        "temporal head outputs one violation logit.", S["body"]),
        Paragraph(
        "<b>Heads and training.</b> Mean pooling averages the 16 vectors and applies a linear layer. A single-layer GRU "
        "with 64 hidden units reads the frames in order and classifies its last state. A one-layer Transformer projects "
        "frames to width 96, adds learned positions, applies four-head self-attention and averages the tokens. Each "
        "head is trained with binary cross-entropy weighted by pos_weight = "
        f"{counts['training']['non_violation']:,}/{counts['training']['violation']} = {counts['pos_weight']:.2f} "
        "(negatives over positives), AdamW (learning rate 10<super>−3</super>, weight decay 0.01), batch 64 and 80 epochs, "
        "with seeds 0, 1 and 2; each run keeps the epoch with the highest validation AP.", S["body"]),
        Paragraph(
        "<b>Selection and locking.</b> The backbone–head pair with the highest mean validation AP, ResNet18 + GRU, "
        "became the final model, and its three seeds are averaged (mean violation probability). The threshold "
        f"{d['threshold']:.3f} maximizes the ensemble's validation F1. A lock file recorded the model, seeds, threshold "
        f"and SHA-256 hashes of checkpoints, features and configuration at {lock['locked_at'][-8:]}, before decoding of "
        f"the test videos began at {lock['test_decode_started']}. The evaluator then re-scored the validation set with "
        "the locked checkpoints, reproduced the saved scores exactly (maximum difference 0), scored the test set once, "
        "and refuses to run again. For a single clip, given as a clip ID or as a video with start and end frames, the "
        "script <font face='Courier' size='8.3'>scripts/infer_clip.py</font> applies the same pipeline and prints the "
        "decision and score.", S["body"])]

    t1 = table([["Decision rule (test, 3,948 clips)", "AP", "Precision", "Recall", "F1", "Accuracy", "TP / FP / FN / TN"],
                [f"<b>Locked ensemble, threshold {d['threshold']:.3f}</b>", f"<b>{test['ap']:.3f}</b>", pct(test["precision"]),
                 pct(test["recall"]), f"<b>{test['f1']:.3f}</b>", pct(test["accuracy"]), f"{tp} / {fp} / {fn} / {tn}"],
                ["Always non-violation", f"{base['random_ap']:.3f}", "–", "0.0%", "0.000",
                 pct(base["always_non_violation_accuracy"]), f"0 / 0 / {tc['violations']} / {tc['events'] - tc['violations']}"],
                ["Always violation", f"{base['random_ap']:.3f}", pct(tc["violations"] / tc["events"]), "100.0%",
                 f"{base['always_violation_f1']:.3f}", pct(tc["violations"] / tc["events"]),
                 f"{tc['violations']} / {tc['events'] - tc['violations']} / 0 / 0"]],
               [2.05 * inch, 0.55 * inch, 0.7 * inch, 0.62 * inch, 0.55 * inch, 0.7 * inch, 1.25 * inch], bold_rows=(1,))
    story += [Paragraph("3. Final Results", S["h"]),
              KeepTogether([Paragraph("<b>Table 1.</b> Official cv1 test set, evaluated once with the locked model and "
                                      "threshold. Violation is the positive class.", S["caption"]), t1]),
              Spacer(1, 4), Paragraph(
        f"The locked ensemble ranks violations with AP {test['ap']:.3f} against {base['random_ap']:.3f} for a random "
        f"ranking, and it is above random in every one of the 60 test videos (Fig. 1c; median per-video AP "
        f"{d['per_video']['median_ap']:.2f}). Its violation F1 of {test['f1']:.3f} exceeds the "
        f"{base['always_violation_f1']:.3f} of flagging every clip. Accuracy ({pct(test['accuracy'])}) is below the "
        f"{pct(base['always_non_violation_accuracy'])} of never flagging a violation: with "
        f"{pct(tc['violations'] / tc['events'], 0)} violations, a classifier that detects nothing already scores that "
        "much, so accuracy does not measure detection, and the threshold, chosen for validation F1, trades false alarms "
        f"for recall: {fp} false alarms to catch {tp} of the {tc['violations']} violations.", S["body"]),
              Paragraph(
        f"From validation to test, AP fell from {val['ap']:.3f} to {test['ap']:.3f}. At the locked threshold this is "
        f"mainly a loss of recall ({pct(val['recall'])} → {pct(test['recall'])}), while precision held "
        f"({pct(val['precision'])} → {pct(test['precision'])}; Fig. 1b). On test the ensemble also outranks each of its "
        f"seeds alone (AP {seeds_test['0']:.3f}, {seeds_test['1']:.3f}, {seeds_test['2']:.3f}); these single-seed scores "
        "were computed after the evaluation and played no part in any choice.", S["body"])]

    rows = [["Backbone", "Head", "Validation AP", "F1 at 0.5", "Best F1", "AP on stage-3 validation clips"]]
    for b in backbone_name:
        for h in head_name:
            r = vt[(b, h)]
            rows.append([backbone_name[b], head_name[h], f"{r['ap'][0]:.3f} ± {r['ap'][1]:.3f}",
                         f"{r['f1_at_0_5'][0]:.3f} ± {r['f1_at_0_5'][1]:.3f}", f"{r['best_f1'][0]:.3f} ± {r['best_f1'][1]:.3f}",
                         f"{r['ap_on_stage3_subset'][0]:.3f} ± {r['ap_on_stage3_subset'][1]:.3f}"])
    rows.append(["ResNet18", "GRU, 3-seed ensemble", f"<b>{val['ap']:.3f}</b>", "–", f"{val['f1']:.3f}", "–"])
    t2 = table(rows, [1.15 * inch, 1.3 * inch, 1.05 * inch, 1.0 * inch, 1.0 * inch, 1.6 * inch], bold_rows=(2, 7))
    story += [KeepTogether([Paragraph(
        f"<b>Table 2.</b> Validation ({val_total} clips, {counts['validation']['violation']} violations), mean ± s.d. over "
        f"seeds 0–2. The last column scores the same models on the {stage3['events']} stage-3 validation clips, where the "
        f"stage-3 ResNet18 + GRU (777 training clips) reached AP {stage3['ap']:.3f}.", S["caption"]), t2]),
              ]
    figure = Image(str(HERE / "figures" / "report_results.png"), width=7.05 * inch, height=7.05 * inch * 675 / 2160)
    story += [Spacer(1, 2), KeepTogether([figure, Paragraph(
        "<b>Figure 1.</b> (a) Validation AP, mean ± s.d. over three seeds (dots: single seeds; star: the locked ensemble). "
        f"(b) Precision–recall of the locked ensemble on validation (dashed) and test (solid); markers show threshold "
        f"{d['threshold']:.3f} (filled: test). (c) Per-video test AP against the video's violation share, which is the AP "
        "of a random ranking.", S["caption"])])]

    story += [Paragraph(
        f"<b>Code.</b> {link(REPO)}. Reproduction: <font face='Courier' size='8.3'>prepare_final_frames.py → "
        "extract_final_features.py → run_final_comparison.py → final_lock_and_test.py</font> in "
        "<font face='Courier' size='8.3'>scripts/</font>; source videos come from the official release [1].", S["left"])]

    story += [Paragraph("4. Difficulties and How We Addressed Them", S["h"])]
    for text in (
        "<b>Frame drift.</b> Random seeking in the source AVI files returned neighboring frames. We decode every video "
        "sequentially from frame zero; the final parallel decoder reproduced all 1,193 clips of the earlier sequential "
        "cache bit for bit.",
        "<b>Scaling the data.</b> The full split needs all 120 source videos (about 52 GB), of which 20 were on hand. We "
        "checked each new file against its published checksum and decoded videos in parallel as they arrived; the 60 "
        "training-pool videos took about 11 CPU-minutes.",
        "<b>Class imbalance.</b> Only a quarter of the clips are violations. We weighted the loss by the class ratio, "
        "selected models by AP, and judged F1 and accuracy against both constant references.",
        f"<b>Seed sensitivity.</b> Validation AP of ResNet18 + GRU ranged from {min(seeds_val):.3f} to {max(seeds_val):.3f} "
        "across seeds. Averaging the three seeds removes the dependence on any one of them.",
        "<b>Keeping the test set clean.</b> All choices were fixed in a hashed lock file before test decoding, validation "
        "scores were reproduced before scoring, and the evaluator runs only once."):
        story.append(Paragraph(text, S["bullet"], bulletText="•"))

    story += [Paragraph("5. What We Learned", S["h"])]
    for text in (
        f"<b>Backbones differ little in AP.</b> ResNet18 + GRU had the highest mean validation AP ({rg['ap'][0]:.3f} ± "
        f"{rg['ap'][1]:.3f}), but the gap to DINOv2 + GRU ({dg['ap'][0]:.3f} ± {dg['ap'][1]:.3f}) and DINOv2 + mean pooling "
        f"({dm['ap'][0]:.3f} ± {dm['ap'][1]:.3f}) is within its seed variation. DINOv2's AP is more stable across seeds, "
        f"and its F1 is {min(f1_gain):.0f}–{max(f1_gain):.0f} points higher for all three heads (Table 2).",
        f"<b>More training data helped only slightly.</b> On the {stage3['events']} stage-3 validation clips, AP rose from "
        f"{stage3['ap']:.3f} (777 training clips) to {rg['ap_on_stage3_subset'][0]:.3f} ± {rg['ap_on_stage3_subset'][1]:.3f} "
        f"({train_total:,} clips). The two are not directly comparable: the loss and the number of seeds differ, and the "
        "stage-3 checkpoint was selected on those same clips. The stronger DINOv2 features did not raise AP either, so "
        "the bottleneck is more likely the input representation than the amount of data or the backbone.",
        f"<b>An ensemble is the better use of an unstable head.</b> Its validation AP ({val['ap']:.3f}) is "
        f"{val['ap'] - rg['ap'][0]:.3f} above the mean of its seeds, without betting on one seed when single seeds differ by "
        f"{max(seeds_val) - min(seeds_val):.3f}.",
        f"<b>Frame order added little.</b> The GRU and the Transformer gained at most {order_gain:.2f} AP over mean pooling, "
        "within seed variation, and the Transformer did not beat the GRU on either backbone.",
        "<b>Accuracy hides detection under imbalance,</b> and decisions must be fixed before the test set is opened; a "
        "lock file and a one-time evaluator made both easy to check."):
        story.append(Paragraph(text, S["bullet"], bulletText="•"))
    story.append(Paragraph(
        "<b>Limitations and next steps.</b> The crop covers the whole crossing region and does not identify the target "
        "vehicle, so other vehicles and pedestrians in the region also drive the decision; cropping or masking the target "
        "vehicle with the released endpoint boxes or a tracker is the next step. Sixteen uniformly spaced frames leave gaps "
        "of about seven seconds in clips longer than 100 seconds; denser or event-adaptive sampling should help with "
        "missed long events.", S["body"]))
    if CONTRIBUTIONS:
        story.append(Paragraph(f"<b>Contributions.</b> {CONTRIBUTIONS}", S["body"]))
    hoc = d["post_hoc_threshold_0_5"]
    story += [Spacer(1, 2), Paragraph(
        "<b>Appendix (post hoc, not used for any selection).</b> At threshold 0.5, computed after the test evaluation, "
        f"the ensemble's test precision is {pct(hoc['violation_precision'])}, recall {pct(hoc['violation_recall'])}, F1 "
        f"{hoc['violation_f1']:.3f} and accuracy {pct(hoc['accuracy'], 2)}.", S["small"]),
        Paragraph(f"[1] Hu et al., Crosswalk, IEEE Transactions on Intelligent Transportation Systems, 2025. "
                  f"{link('https://github.com/Nanasaki-Ai/Crosswalk', 'Official data and implementation')}. "
                  "[2] K. He, X. Zhang, S. Ren and J. Sun, Deep residual learning for image recognition, CVPR 2016. "
                  "[3] M. Oquab et al., DINOv2: Learning robust visual features without supervision, TMLR 2024.", S["small"])]

    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, leftMargin=0.6 * inch, rightMargin=0.6 * inch,
                            topMargin=0.5 * inch, bottomMargin=0.62 * inch, title=f"{TITLE} — Final Report",
                            author="Levi Li; Roy Yuan; Hogan Zhao", subject="Machine Learning Project Final Report")
    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)
    print(f"wrote {OUTPUT} with {doc.page} page(s)")


if __name__ == "__main__":
    main()
