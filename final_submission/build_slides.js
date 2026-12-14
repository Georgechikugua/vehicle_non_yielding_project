// Build the ~6-minute final presentation (pptxgenjs) from final_submission/figures/figure_data.json.
//   NODE_PATH=<node_modules with pptxgenjs> node final_submission/build_slides.js <path to apply_theme.js>
// Style follows the stage-1 proposal deck: dark blueprint grid, orange labels, light-blue text.
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.argv[2]);

const HERE = __dirname;
const D = JSON.parse(fs.readFileSync(path.join(HERE, "figures", "figure_data.json"), "utf8"));
const OUT = path.join(HERE, "final_presentation.pptx");
const asset = (...p) => path.join(HERE, ...p);

const THEME = {
  name: "Crosswalk Blueprint", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "0E1C33", lt1: "FFFFFF", dk2: "16294A", lt2: "E6F1FF", accent1: "FFAC19", accent2: "A8C1D9",
            accent3: "4FB3BF", accent4: "FF785A", accent5: "6ED696", accent6: "8A94A6", hlink: "9FC7E5", folHlink: "A8C1D9" },
};
const HEX = THEME.colors;
const pct = (x, d = 1) => `${(100 * x).toFixed(d)}%`;
const f3 = (x) => x.toFixed(3);

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Vehicle Non-Yielding Detection - Final Presentation";
pres.author = "Levi Li; Roy Yuan; Hogan Zhao";
const C = pres.SchemeColor;

const titleBlock = [
  { rect: { x: 10.55, y: 6.88, w: 1.25, h: 0.3, fill: { color: C.background1, transparency: 100 }, line: { color: C.accent2, width: 0.75 } } },
  { rect: { x: 11.8, y: 6.88, w: 1.0, h: 0.3, fill: { color: C.background1, transparency: 100 }, line: { color: C.accent2, width: 0.75 } } },
  { text: { text: "CROSSWALK", options: { x: 10.55, y: 6.88, w: 1.25, h: 0.3, fontSize: 8, color: C.accent2, align: "center", valign: "middle", charSpacing: 2, margin: 0 } } },
  { text: { text: "SHEET", options: { x: 11.84, y: 6.88, w: 0.5, h: 0.3, fontSize: 8, color: C.accent2, valign: "middle", charSpacing: 2, margin: 0 } } },
];
pres.defineSlideMaster({
  title: "CONTENT", background: { path: asset("slide_assets", "bg_grid.png") },
  objects: [
    ...titleBlock,
    { placeholder: { options: { name: "label", type: "body", x: 0.6, y: 0.42, w: 9, h: 0.3, fontSize: 11, bold: true, color: C.accent1, charSpacing: 3, margin: 0, valign: "middle" }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.76, w: 12.1, h: 0.75, fontFace: "Cambria", fontSize: 32, bold: true, color: C.background2, margin: 0, valign: "middle", align: "left" }, text: "" } },
  ],
  slideNumber: { x: 12.32, y: 6.88, w: 0.45, h: 0.3, fontSize: 8, color: "A8C1D9", align: "left", valign: "middle", margin: 0 },
});
pres.defineSlideMaster({
  title: "COVER", background: { path: asset("slide_assets", "bg_grid.png") },
  objects: [
    ...titleBlock,
    { placeholder: { options: { name: "label", type: "body", x: 0.7, y: 1.35, w: 6.6, h: 0.32, fontSize: 11, bold: true, color: C.accent1, charSpacing: 3, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.8, w: 6.5, h: 2.1, fontFace: "Cambria", fontSize: 40, bold: true, color: C.background2, margin: 0, valign: "top", align: "left" }, text: "" } },
  ],
  slideNumber: { x: 12.32, y: 6.88, w: 0.45, h: 0.3, fontSize: 8, color: "A8C1D9", align: "left", valign: "middle", margin: 0 },
});

const card = (slide, x, y, w, h, name) => slide.addShape(pres.ShapeType.rect, {
  x, y, w, h, fill: { color: C.text2, transparency: 15 }, line: { color: C.accent2, width: 0.75, transparency: 45 }, objectName: name });
const text = (slide, value, opts) => slide.addText(value, { isTextBox: true, margin: 0, color: C.background2, fontSize: 16, ...opts });
const chartBase = () => ({
  catAxisLabelColor: "A8C1D9", valAxisLabelColor: "A8C1D9", catAxisLabelFontSize: 13, valAxisLabelFontSize: 11,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  valGridLine: { color: "2A3F63", size: 0.75 }, catGridLine: { style: "none" }, valAxisLineShow: false,
  catAxisLineShow: true, catAxisLineColor: "4A6489", dataLabelColor: "E6F1FF", dataLabelFontSize: 13,
  plotArea: { fill: { color: "0E1C33", transparency: 100 } }, legendColor: "E6F1FF", legendFontSize: 12,
});
const section = (title) => pres.addSection({ title });

// ---------- 1. Cover ----------
section("Introduction");
let s = pres.addSlide({ masterName: "COVER", sectionTitle: "Introduction" });
s.addText("MACHINE LEARNING PROJECT · FINAL PRESENTATION", { placeholder: "label" });
s.addText("Vehicle Non-Yielding Detection at Crosswalks", { placeholder: "title" });
text(s, "A video classifier locked on validation and evaluated once on 3,948 held-out clips",
  { x: 0.7, y: 4.0, w: 6.2, h: 0.75, fontSize: 18, color: C.accent2, objectName: "subtitle" });
text(s, "Levi Li   /   Roy Yuan   /   Hogan Zhao", { x: 0.7, y: 5.2, w: 6.2, h: 0.35, fontSize: 15, objectName: "authors" });
text(s, "15 December 2026", { x: 0.7, y: 5.6, w: 6.2, h: 0.3, fontSize: 13, color: C.accent2, objectName: "date" });
s.addImage({ path: asset("figures", "full_frame_with_region.jpg"), x: 7.75, y: 1.15, w: 4.9, h: 4.49, objectName: "cover frame",
  altText: "Overhead traffic camera frame with the official crosswalk region outlined in orange" });
text(s, "One camera frame; the orange box is the official crosswalk region the model sees",
  { x: 7.75, y: 5.75, w: 4.9, h: 0.5, fontSize: 12, color: C.accent2, objectName: "cover caption" });
s.addNotes("Hi, we are Levi, Roy and Hogan. Our project asks a simple question about traffic video: when a pedestrian " +
  "is at a crosswalk, did the vehicle give way? Today we present the final model, how we locked every choice before " +
  "touching the test set, and what the single test evaluation showed.");

// ---------- 2. Task ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
s.addText("01   THE TASK", { placeholder: "label" });
s.addText("Did the vehicle give way?", { placeholder: "title" });
const strips = [["strip_violation.png", "NON-YIELDING / VIOLATION", C.accent4, "The car keeps moving while pedestrians are on the crossing."],
                ["strip_non_violation.png", "YIELDED / NON-VIOLATION", C.accent5, "Vehicles wait; pedestrians cross first."]];
strips.forEach(([file, label, color, caption], i) => {
  const y = 1.85 + i * 2.25;
  text(s, label, { x: 0.6, y, w: 6, h: 0.3, fontSize: 13, bold: true, color, charSpacing: 2, objectName: `strip label ${i}` });
  s.addImage({ path: asset("figures", file), x: 0.6, y: y + 0.38, w: 8.4, h: 8.4 * 224 / 1374, objectName: `strip ${i}`,
    altText: `Six cropped frames of a ${label.toLowerCase()} clip, earlier to later` });
  text(s, caption, { x: 0.6, y: y + 1.8, w: 8.4, h: 0.3, fontSize: 13, color: C.accent2, objectName: `strip caption ${i}` });
});
card(s, 9.45, 2.23, 3.3, 3.55, "io card");
text(s, [
  { text: "INPUT", options: { fontSize: 12, bold: true, color: C.accent1, charSpacing: 2, breakLine: true } },
  { text: "One localized interaction clip: start and end frame from the official annotations", options: { fontSize: 17, breakLine: true } },
  { text: " ", options: { fontSize: 10, breakLine: true } },
  { text: "OUTPUT", options: { fontSize: 12, bold: true, color: C.accent1, charSpacing: 2, breakLine: true } },
  { text: "Yield or non-yield, with a violation score", options: { fontSize: 17, breakLine: true } },
  { text: " ", options: { fontSize: 10, breakLine: true } },
  { text: "The answer depends on the order of events: who moves first.", options: { fontSize: 14, italic: true, color: C.accent2 } },
], { x: 9.7, y: 2.38, w: 2.85, h: 3.25, valign: "middle", objectName: "io text" });
s.addNotes("Each example is one localized interaction clip from the official Crosswalk dataset. The output is yield or " +
  "non-yield. The top row is a violation: the car keeps moving while people are on the crossing. The bottom row is a " +
  "yield: the vehicles wait. Getting it right depends on the order of events across the clip, not one frame.");

// ---------- 3. Data ----------
section("Method");
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("02   DATA", { placeholder: "label" });
s.addText("Crosswalk cv1: split by source video", { placeholder: "title" });
const dc = D.data_counts, tc = D.test_counts;
const stats = [["TRAIN", (dc.training.violation + dc.training.non_violation).toLocaleString("en-US"), `${dc.training.videos} videos`],
               ["VALIDATION", (dc.validation.violation + dc.validation.non_violation).toLocaleString("en-US"), `${dc.validation.videos} videos`],
               ["TEST · USED ONCE", tc.events.toLocaleString("en-US"), `${tc.videos} held-out videos`]];
stats.forEach(([label, value, sub], i) => {
  const x = 0.6 + i * 2.55;
  card(s, x, 1.8, 2.35, 1.75, `stat card ${i}`);
  text(s, label, { x: x + 0.2, y: 1.95, w: 2.0, h: 0.3, fontSize: 11, bold: true, color: C.accent1, charSpacing: 2, objectName: `stat label ${i}` });
  text(s, value, { x: x + 0.2, y: 2.3, w: 2.0, h: 0.65, fontFace: "Cambria", fontSize: 36, bold: true, objectName: `stat value ${i}` });
  text(s, `clips · ${sub}`, { x: x + 0.2, y: 3.0, w: 2.05, h: 0.35, fontSize: 13, color: C.accent2, objectName: `stat sub ${i}` });
});
s.addChart(pres.ChartType.bar, [
  { name: "Violation", labels: ["Train", "Validation", "Test"], values: [dc.training.violation, dc.validation.violation, tc.violations] },
  { name: "Non-violation", labels: ["Train", "Validation", "Test"], values: [dc.training.non_violation, dc.validation.non_violation, tc.events - tc.violations] },
], { ...chartBase(), x: 0.6, y: 3.8, w: 7.45, h: 2.75, barDir: "bar", barGrouping: "percentStacked", chartColors: [HEX.accent4, "3A5680"],
  showValue: true, dataLabelPosition: "ctr", dataLabelFormatCode: "#,##0", valAxisLabelFormatCode: "0%", showLegend: true,
  legendPos: "b", objectName: "class balance chart", showTitle: false });
card(s, 8.45, 1.8, 4.3, 4.75, "accuracy trap card");
text(s, [
  { text: "ONE CLIP IN FOUR IS A VIOLATION", options: { fontSize: 12, bold: true, color: C.accent1, charSpacing: 2, breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: pct(D.test_baselines.always_non_violation_accuracy), options: { fontFace: "Cambria", fontSize: 54, bold: true, color: C.accent1, breakLine: true } },
  { text: "test accuracy of always answering “no violation”", options: { fontSize: 17, color: C.accent2, breakLine: true } },
  { text: " ", options: { fontSize: 14, breakLine: true } },
  { text: "So we rank models by AP and judge F1 and accuracy against both constant answers.", options: { fontSize: 18 } },
], { x: 8.7, y: 2.05, w: 3.85, h: 4.3, valign: "middle", objectName: "accuracy trap text" });
s.addNotes("We follow the official cross-video split: test videos never appear in training. From the 60 training " +
  "videos we held out 12 for validation, so we train on 3,025 clips and validate on 751. The 3,948 test clips were used " +
  "exactly once. One clip in four is a violation, so a model that always says no violation already gets 74.7 percent " +
  "accuracy. That is why our main metrics are average precision and F1.");

// ---------- 4. Pipeline ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("03   PIPELINE", { placeholder: "label" });
s.addText("One pipeline for training, testing and the demo", { placeholder: "title" });
const steps = [["Decode", "sequentially from frame 0"], ["Sample", "16 frames over the event"], ["Crop", "official region, 224 × 224"],
               ["Encode", "frozen ResNet18 (512-d) or DINOv2 ViT-S/14 (384-d)"], ["Temporal head", "mean pooling, GRU or Transformer"],
               ["Decide", `mean of 3 seeds ≥ ${D.threshold.toFixed(3)} → non-yield`]];
const bw = 1.82, gap = 0.24;
steps.forEach(([head, body], i) => {
  const x = 0.6 + i * (bw + gap);
  card(s, x, 2.0, bw, 2.05, `step card ${i}`);
  text(s, String(i + 1).padStart(2, "0"), { x: x + 0.18, y: 2.15, w: 0.8, h: 0.45, fontFace: "Cambria", fontSize: 24, bold: true, color: C.accent1, objectName: `step number ${i}` });
  text(s, head, { x: x + 0.18, y: 2.68, w: bw - 0.3, h: 0.4, fontSize: 17, bold: true, objectName: `step head ${i}` });
  text(s, body, { x: x + 0.18, y: 3.1, w: bw - 0.3, h: 1.1, fontSize: 13, color: C.accent2, valign: "top", objectName: `step body ${i}` });
  if (i < steps.length - 1) s.addShape(pres.ShapeType.line, { x: x + bw + 0.03, y: 3.15, w: gap - 0.06, h: 0,
    line: { color: C.accent1, width: 1.5, endArrowType: "triangle" }, objectName: `step arrow ${i}` });
});
text(s, "TRAINING THE HEADS", { x: 0.6, y: 4.55, w: 6, h: 0.3, fontSize: 12, bold: true, color: C.accent1, charSpacing: 2, objectName: "training label" });
const chips = [`BCE with pos_weight ${dc.pos_weight.toFixed(2)} (${dc.training.non_violation.toLocaleString("en-US")} / ${dc.training.violation})`,
               "AdamW · lr 1e-3 · batch 64 · 80 epochs", "Seeds 0, 1, 2", "Checkpoint = best validation AP"];
const chipW = [3.55, 3.3, 1.9, 3.15];
let cx = 0.6;
chips.forEach((chip, i) => {
  s.addShape(pres.ShapeType.roundRect, { x: cx, y: 4.95, w: chipW[i], h: 0.5, rectRadius: 0.12, fill: { color: C.text2 },
    line: { color: C.accent2, width: 0.75, transparency: 40 }, objectName: `chip ${i}` });
  text(s, chip, { x: cx, y: 4.95, w: chipW[i], h: 0.5, fontSize: 14, align: "center", valign: "middle", objectName: `chip text ${i}` });
  cx += chipW[i] + 0.2;
});
text(s, "Six backbone × head combinations × 3 seeds = 18 runs; backbones stay frozen, only the small heads are trained.",
  { x: 0.6, y: 5.75, w: 12.1, h: 0.35, fontSize: 15, color: C.accent2, objectName: "runs note" });
s.addNotes("Every clip goes through the same six steps. We decode the video in order from frame zero, sample 16 frames, " +
  "crop the official crosswalk region and encode each frame with a frozen backbone, either ResNet18 or DINOv2. A small " +
  "temporal head, mean pooling, a GRU or a Transformer, turns the 16 vectors into one violation score. Heads are trained " +
  "with a weighted binary cross-entropy for the imbalance, three seeds each, keeping the epoch with the best validation AP.");

// ---------- 5. Model selection ----------
section("Results");
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("04   MODEL SELECTION ON VALIDATION", { placeholder: "label" });
s.addText("Backbones differ little in AP", { placeholder: "title" });
const heads = [["mean_pool", "Mean pooling"], ["gru", "GRU"], ["transformer", "Transformer"]];
const vap = (b, h) => D.validation_ap[`${b}|${h}`];
s.addChart(pres.ChartType.bar, [
  { name: "ResNet18", labels: heads.map((h) => h[1]), values: heads.map(([h]) => vap("resnet18", h).mean) },
  { name: "DINOv2 ViT-S/14", labels: heads.map((h) => h[1]), values: heads.map(([h]) => vap("dinov2_vits14", h).mean) },
], { ...chartBase(), x: 0.6, y: 1.75, w: 7.3, h: 4.85, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
  chartColors: ["5E7FB0", HEX.accent3], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000",
  valAxisMinVal: 0, valAxisMaxVal: 0.6, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "b",
  showTitle: true, title: "Validation AP, mean of 3 seeds (random ranking = 0.242)", titleColor: "E6F1FF", titleFontSize: 14,
  titleFontFace: "+mn-lt", objectName: "validation AP chart" });
const rg = vap("resnet18", "gru"), seedsVal = [0, 1, 2].map((k) => D.validation_seed_ap[`resnet18|gru|${k}`]);
const f1gain = heads.map(([h]) => 100 * (vap("dinov2_vits14", h).f1_at_0_5 - vap("resnet18", h).f1_at_0_5));
const callouts = [
  ["SELECTED · HIGHEST MEAN AP", `ResNet18 + GRU  ${f3(rg.mean)} ± ${f3(rg.std)}`, `seeds range ${f3(Math.min(...seedsVal))} – ${f3(Math.max(...seedsVal))}`],
  ["3-SEED ENSEMBLE", `${f3(D.ensemble_validation.ap)} validation AP`, `+${f3(D.ensemble_validation.ap - rg.mean)} over the seed mean`],
  ["DINOv2", `F1 ${Math.round(Math.min(...f1gain))}–${Math.round(Math.max(...f1gain))} points higher`, "steadier AP across seeds (s.d. ≤ 0.016)"],
];
callouts.forEach(([label, big, small], i) => {
  const y = 1.75 + i * 1.65;
  card(s, 8.3, y, 4.45, 1.45, `callout ${i}`);
  text(s, label, { x: 8.5, y: y + 0.15, w: 4.1, h: 0.28, fontSize: 11, bold: true, color: C.accent1, charSpacing: 2, objectName: `callout label ${i}` });
  text(s, big, { x: 8.5, y: y + 0.47, w: 4.1, h: 0.45, fontSize: 20, bold: true, objectName: `callout big ${i}` });
  text(s, small, { x: 8.5, y: y + 0.95, w: 4.1, h: 0.32, fontSize: 14, color: C.accent2, objectName: `callout small ${i}` });
});
s.addNotes("On validation, all six combinations land between 0.49 and 0.52 AP. ResNet18 with a GRU has the highest mean, " +
  "0.522, so our pre-set rule selected it, but its seeds range from 0.479 to 0.556, so the gap to DINOv2 is within noise. " +
  "DINOv2 is steadier and its F1 is 3 to 5 points higher. Averaging the three GRU seeds gives 0.548, above the seed mean, " +
  "and that ensemble became the final model.");

// ---------- 6. Lock protocol ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("05   PROTOCOL", { placeholder: "label" });
s.addText("Every choice was locked before the test set was opened", { placeholder: "title" });
const lk = D.lock;
const timeline = [[lk.locked_at.slice(-8), "Lock file written", `ResNet18 + GRU, seeds 0–2, threshold ${D.threshold.toFixed(3)}; SHA-256 of checkpoints, features and config`],
                  [lk.test_decode_started, "Test videos decoded", `${tc.videos} videos, ${tc.events.toLocaleString("en-US")} clips, same pipeline`],
                  ["before scoring", "Validation re-scored", "locked checkpoints reproduce the saved scores exactly (max difference 0)"],
                  [lk.evaluated_at.slice(-8), "Single evaluation", "the evaluator refuses to run a second time"]];
s.addShape(pres.ShapeType.line, { x: 1.0, y: 2.55, w: 11.3, h: 0, line: { color: C.accent2, width: 1.5, transparency: 30 }, objectName: "timeline axis" });
timeline.forEach(([time, head, body], i) => {
  const x = 0.6 + i * 3.1;
  s.addShape(pres.ShapeType.ellipse, { x: x + 0.3, y: 2.4, w: 0.3, h: 0.3, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: `timeline dot ${i}` });
  text(s, time, { x, y: 1.85, w: 2.9, h: 0.4, fontFace: "Cambria", fontSize: 20, bold: true, color: C.accent1, objectName: `timeline time ${i}` });
  card(s, x, 2.95, 2.85, 1.95, `timeline card ${i}`);
  text(s, head, { x: x + 0.2, y: 3.12, w: 2.5, h: 0.4, fontSize: 17, bold: true, objectName: `timeline head ${i}` });
  text(s, body, { x: x + 0.2, y: 3.58, w: 2.5, h: 1.25, fontSize: 15, color: C.accent2, valign: "top", objectName: `timeline body ${i}` });
});
text(s, "The threshold is the point of best validation F1 for the ensemble. No test number was fed back into any choice.",
  { x: 0.6, y: 5.35, w: 12.1, h: 0.4, fontSize: 17, objectName: "protocol note" });
s.addNotes("Because the test set can only be used once, we made the protocol checkable. At 22:19 a lock file recorded the " +
  "model, the seeds, the threshold and hashes of every checkpoint and feature file. Test decoding started only after that. " +
  "Before scoring, the evaluator re-scored validation and reproduced the saved scores exactly, then scored the test set once. " +
  "It refuses to run again.");

// ---------- 7. Test results ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("06   TEST RESULTS", { placeholder: "label" });
const ratio = D.test.ap / D.test_baselines.random_ap;
s.addText(`Test AP ${f3(D.test.ap)}: ${ratio.toFixed(1)}× a random ranking`, { placeholder: "title" });
card(s, 0.6, 1.8, 3.55, 3.35, "headline card");
text(s, [
  { text: "TEST AP", options: { fontSize: 12, bold: true, color: C.accent1, charSpacing: 2, breakLine: true } },
  { text: f3(D.test.ap), options: { fontFace: "Cambria", fontSize: 60, bold: true, color: C.accent1, breakLine: true } },
  { text: `random ranking ${f3(D.test_baselines.random_ap)}`, options: { fontSize: 15, color: C.accent2, breakLine: true } },
  { text: " ", options: { fontSize: 10, breakLine: true } },
  { text: `${D.per_video.above_random} / ${D.per_video.ap.length}`, options: { fontFace: "Cambria", fontSize: 28, bold: true, breakLine: true } },
  { text: "test videos ranked above random", options: { fontSize: 15, color: C.accent2 } },
], { x: 0.85, y: 1.95, w: 3.1, h: 3.05, valign: "top", objectName: "headline text" });
const small = (x, title, labels, values, fmt, colors, name) => s.addChart(pres.ChartType.bar,
  [{ name: title, labels, values }], { ...chartBase(), x, y: 1.8, w: 4.0, h: 3.35, barDir: "col", chartColors: colors,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: fmt, valAxisMinVal: 0, valAxisMaxVal: fmt === "0.000" ? 0.6 : 1,
    valAxisMajorUnit: fmt === "0.000" ? 0.2 : 0.25, valAxisLabelFormatCode: fmt === "0.000" ? "0.0" : "0%", showLegend: false,
    showTitle: true, title, titleColor: "E6F1FF", titleFontSize: 14, titleFontFace: "+mn-lt", barGapWidthPct: 70, objectName: name });
small(4.45, "Violation F1", ["Locked model", "Always violation"], [D.test.f1, D.test_baselines.always_violation_f1], "0.000",
  [HEX.accent1, "5E7FB0"], "F1 chart");
small(8.75, "Accuracy", ["Locked model", "Always no violation"], [D.test.accuracy, D.test_baselines.always_non_violation_accuracy], "0.0%",
  [HEX.accent1, "5E7FB0"], "accuracy chart");
const [[tn, fp], [fn, tp]] = D.test_confusion;
card(s, 0.6, 5.35, 12.15, 1.25, "accuracy reason card");
text(s, [
  { text: `F1 ${f3(D.test.f1)} (P ${pct(D.test.precision)}, R ${pct(D.test.recall)}) beats flagging everything. Accuracy does not beat never flagging: `, options: { bold: true, fontSize: 15 } },
  { text: `with 25% violations, “never” already scores ${pct(D.test_baselines.always_non_violation_accuracy)}, and our threshold (best validation F1) trades false alarms for recall: ${fp} false alarms to catch ${tp} of ${tc.violations} violations.`, options: { fontSize: 15, color: C.accent2 } },
], { x: 0.85, y: 5.45, w: 11.7, h: 1.05, valign: "middle", objectName: "accuracy reason" });
s.addNotes(`Here is the single test evaluation. Average precision is ${f3(D.test.ap)}, ${ratio.toFixed(1)} times a random ranking, ` +
  `and the model ranks violations above random in all 60 test videos. F1 is ${f3(D.test.f1)}, above the 0.404 of flagging every clip. ` +
  "Accuracy is 70.8 percent, below the 74.7 percent of never flagging anything. That is expected: with one violation in four, " +
  "accuracy rewards doing nothing, and our threshold was chosen for F1, so it accepts false alarms to catch more violations.");

// ---------- 8. Validation -> test ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("07   VALIDATION → TEST", { placeholder: "label" });
s.addText("The drop comes from recall, not precision", { placeholder: "title" });
const grid = Array.from({ length: 51 }, (_, i) => +(i * 0.02).toFixed(2));
const stepPrecision = (curve) => grid.map((r) => { const p = curve.find(([rec]) => rec >= r - 1e-9); return p ? p[1] : curve[curve.length - 1][1]; });
s.addChart(pres.ChartType.scatter, [
  { name: "Recall", values: grid },
  { name: `Validation (AP ${f3(D.ensemble_validation.ap)})`, values: stepPrecision(D.pr_validation) },
  { name: `Test (AP ${f3(D.test.ap)})`, values: stepPrecision(D.pr_test) },
], { ...chartBase(), x: 0.6, y: 1.75, w: 7.3, h: 4.85, chartColors: ["8FA5C2", HEX.accent1], lineSize: 2.5, lineDataSymbol: "none",
  valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0.0", catAxisMinVal: 0, catAxisMaxVal: 1,
  catAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "t", showValAxisTitle: true, valAxisTitle: "Precision",
  valAxisTitleColor: "A8C1D9", valAxisTitleFontSize: 12, showCatAxisTitle: true, catAxisTitle: "Recall (violation)",
  catAxisTitleColor: "A8C1D9", catAxisTitleFontSize: 12, objectName: "precision recall chart" });
const moves = [["AP", f3(D.ensemble_validation.ap), f3(D.test.ap)], ["RECALL @ 0.252", pct(D.ensemble_validation.recall), pct(D.test.recall)],
               ["PRECISION @ 0.252", pct(D.ensemble_validation.precision), pct(D.test.precision)]];
moves.forEach(([label, a, b], i) => {
  const y = 1.75 + i * 1.22;
  card(s, 8.3, y, 4.45, 1.05, `move card ${i}`);
  text(s, label, { x: 8.5, y: y + 0.12, w: 4, h: 0.28, fontSize: 11, bold: true, color: C.accent1, charSpacing: 2, objectName: `move label ${i}` });
  text(s, [{ text: `${a}  →  `, options: { color: C.accent2 } }, { text: b, options: { bold: true } }],
    { x: 8.5, y: y + 0.45, w: 4, h: 0.45, fontFace: "Cambria", fontSize: 24, objectName: `move value ${i}` });
});
const st = D.seed_test_ap_reference_only;
text(s, `Reference only, computed after the evaluation: on test the ensemble (${f3(D.test.ap)}) also beats each seed alone (${f3(st["0"])}, ${f3(st["1"])}, ${f3(st["2"])}).`,
  { x: 8.3, y: 5.5, w: 4.45, h: 1.1, fontSize: 13, color: C.accent2, valign: "top", objectName: "seed reference" });
s.addNotes("From validation to test, AP fell from 0.548 to 0.481. At the locked threshold, almost all of the change is recall, " +
  "from 68 to 58 percent, while precision stayed at about 41 to 44 percent. So on new videos the model misses more violations " +
  "but its alarms are as reliable as before. As a side check, not used for any choice, the ensemble also beat each single seed on test.");

// ---------- 9. Findings ----------
section("Conclusion");
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Conclusion" });
s.addText("08   WHAT WE LEARNED", { placeholder: "label" });
s.addText("Three findings", { placeholder: "title" });
const dg = vap("dinov2_vits14", "gru"), dm = vap("dinov2_vits14", "mean_pool");
const st3 = D.stage3_reference_gru, sub = D.validation_table.find((r) => r.backbone === "resnet18" && r.head === "gru").ap_on_stage3_subset;
const findings = [
  ["Backbones differ little in AP", `ResNet18 + GRU ${f3(rg.mean)} ± ${f3(rg.std)} vs DINOv2 ${f3(dg.mean)} / ${f3(dm.mean)} ± 0.005: within seed noise. DINOv2 has steadier AP and ${Math.round(Math.min(...f1gain))}–${Math.round(Math.max(...f1gain))} points higher F1.`],
  ["More data helped only slightly", `777 → 3,025 training clips: AP ${f3(st3.ap)} → ${f3(sub[0])} ± ${f3(sub[1])} on the same ${st3.events} clips (loss, seeds and selection differ). Stronger DINOv2 features did not raise AP either: the bottleneck is the input representation.`],
  ["An ensemble beats betting on a seed", `Validation AP ${f3(D.ensemble_validation.ap)}, ${f3(D.ensemble_validation.ap - rg.mean)} above the seed mean, while single seeds span ${f3(Math.max(...seedsVal) - Math.min(...seedsVal))}. Frame order itself added at most 0.03 AP over mean pooling.`],
];
findings.forEach(([head, body], i) => {
  const y = 1.8 + i * 1.58;
  card(s, 0.6, y, 12.15, 1.38, `finding card ${i}`);
  text(s, String(i + 1).padStart(2, "0"), { x: 0.85, y: y + 0.28, w: 0.9, h: 0.8, fontFace: "Cambria", fontSize: 36, bold: true, color: C.accent1, objectName: `finding number ${i}` });
  text(s, head, { x: 1.95, y: y + 0.17, w: 10.5, h: 0.42, fontSize: 20, bold: true, objectName: `finding head ${i}` });
  text(s, body, { x: 1.95, y: y + 0.62, w: 10.55, h: 0.65, fontSize: 15, color: C.accent2, valign: "top", objectName: `finding body ${i}` });
});
s.addNotes("Three lessons. First, the backbone barely matters for AP: the differences sit inside seed noise, though DINOv2 is " +
  "steadier and gives higher F1. Second, four times more training data gave only a small gain on the clips we can compare, " +
  "and better features did not help either, which points at what we feed the model rather than how much. Third, with an " +
  "unstable head, averaging seeds is better than betting on a lucky one.");

// ---------- 10. Limitations and demo ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Conclusion" });
s.addText("09   LIMITATIONS, NEXT STEPS AND DEMO", { placeholder: "label" });
s.addText("What limits the model, and the demo", { placeholder: "title" });
const limits = [["The crop is the whole crossing", "Not just the target vehicle: other cars and people in it move the score.", "Crop or mask the target using the released endpoint boxes or a tracker."],
                ["16 frames for clips over 100 s", "Gaps of about 7 s between sampled frames, so a short decisive moment can be missed.", "Denser or event-adaptive sampling."]];
limits.forEach(([head, why, next], i) => {
  const y = 1.8 + i * 2.45;
  card(s, 0.6, y, 5.35, 2.2, `limit card ${i}`);
  text(s, head, { x: 0.8, y: y + 0.18, w: 5.0, h: 0.42, fontSize: 19, bold: true, valign: "top", objectName: `limit head ${i}` });
  text(s, why, { x: 0.8, y: y + 0.66, w: 5.0, h: 0.65, fontSize: 15, color: C.accent2, valign: "top", objectName: `limit why ${i}` });
  text(s, [{ text: "NEXT  ", options: { bold: true, color: C.accent1, fontSize: 12, charSpacing: 2 } }, { text: next, options: { fontSize: 15 } }],
    { x: 0.8, y: y + 1.38, w: 5.0, h: 0.65, valign: "top", objectName: `limit next ${i}` });
});
s.addImage({ path: asset("demo", "single_clip_demo.gif"), x: 6.35, y: 1.8, w: 6.4, h: 3.6, objectName: "demo animation",
  altText: "Animated demo: scripts/infer_clip.py classifies two test clips; the first is non-yielding, the second yielded" });
text(s, "scripts/infer_clip.py on two random test clips: a clip ID or a video file with start and end frames in, the decision and score out. Both decisions are correct; decoding takes 1–5 s and classification about 1 s.",
  { x: 6.35, y: 5.55, w: 6.4, h: 0.95, fontSize: 13, color: C.accent2, valign: "top", objectName: "demo caption" });
s.addNotes("Two limitations stand out. The crop covers the whole crossing, so other vehicles and pedestrians also move the " +
  "score; the next step is to focus on the target vehicle using the endpoint boxes or tracking. And 16 frames are too few for " +
  "long clips, so denser sampling should help with the long violations we miss. On the right is our single-clip script: give it " +
  "a clip, and it returns yield or non-yield with a score in a few seconds.");

// ---------- 11. Closing ----------
s = pres.addSlide({ masterName: "COVER", sectionTitle: "Conclusion" });
s.addText("THANK YOU", { placeholder: "label" });
s.addText("Questions?", { placeholder: "title" });
text(s, [
  { text: `Test AP ${f3(D.test.ap)} (${ratio.toFixed(1)}× random)  ·  F1 ${f3(D.test.f1)}`, options: { fontSize: 20, bold: true, breakLine: true } },
  { text: "Locked on validation, evaluated once on 3,948 held-out clips", options: { fontSize: 16, color: C.accent2, breakLine: true } },
  { text: " ", options: { fontSize: 12, breakLine: true } },
  { text: "github.com/Georgechikugua/vehicle_non_yielding_project", options: { fontSize: 16, color: C.accent1,
    hyperlink: { url: "https://github.com/Georgechikugua/vehicle_non_yielding_project" } } },
], { x: 0.7, y: 3.3, w: 6.6, h: 1.9, valign: "top", objectName: "closing text" });
s.addImage({ path: asset("demo", "demo_clip1_decision.png"), x: 7.75, y: 1.6, w: 4.9, h: 2.76, objectName: "closing demo frame",
  altText: "Demo decision screen: non-yielding, violation score 0.678 above threshold 0.252" });
s.addNotes("To sum up: a locked ResNet18 plus GRU ensemble reaches 0.481 test AP, 1.9 times a random ranking, evaluated once. " +
  "Code and the full protocol are in our repository. Thank you, we are happy to take questions.");

// ---------- 12. Backup ----------
section("Backup");
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Backup" });
s.addText("BACKUP · POST HOC, NOT USED FOR SELECTION", { placeholder: "label" });
s.addText("Threshold 0.5, computed after the test evaluation", { placeholder: "title" });
const hoc = D.post_hoc_threshold_0_5;
const rowsT = [["Decision rule (test)", "Precision", "Recall", "F1", "Accuracy"],
  [`Locked threshold ${D.threshold.toFixed(3)}`, pct(D.test.precision), pct(D.test.recall), f3(D.test.f1), pct(D.test.accuracy)],
  ["Threshold 0.5 (post hoc)", pct(hoc.violation_precision), pct(hoc.violation_recall), f3(hoc.violation_f1), pct(hoc.accuracy, 2)],
  ["Always no violation", "–", "0.0%", "0.000", pct(D.test_baselines.always_non_violation_accuracy, 2)]];
s.addTable(rowsT.map((row, r) => row.map((cell) => ({ text: cell, options: {
  bold: r === 0, color: r === 0 ? HEX.dk1 : HEX.lt2, fill: { color: r === 0 ? HEX.accent2 : HEX.dk2 }, fontSize: 15,
  align: "center", valign: "middle" } }))), { x: 0.6, y: 1.9, w: 12.1, colW: [4.1, 2.0, 2.0, 2.0, 2.0], rowH: 0.55,
  border: { type: "solid", color: "4A6489", pt: 0.75 }, objectName: "post hoc table" });
text(s, "These numbers were computed after the single test evaluation and played no part in choosing the model or threshold; they do not show the model beating the accuracy baseline.",
  { x: 0.6, y: 4.4, w: 12.1, h: 0.8, fontSize: 15, color: C.accent2, objectName: "post hoc note" });
s.addNotes("Backup only, if asked about threshold 0.5. These were computed after the evaluation and were not used for any choice.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
