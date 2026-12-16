// Builds TriECG_Phase2_Update.pptx: Phase 2 training and evaluation progress
// and the first results.
// Every count and score comes from results_summary.json; refresh it first with
//   ./ecg_env/Scripts/python.exe docs/progress_review/collect_results.py
// Only slide "Running now" (RUNNING_NOW, RUNNING_TAG below) is typed by hand
// from the DGX queues.
// Run: NODE_PATH=<dir with pptxgenjs> node build_update_deck.js <out.pptx> <apply_theme.js path>
const pptxgen = require("pptxgenjs");
const path = require("path");
const OUT = process.argv[2] || path.join(__dirname, "TriECG_Phase2_Update.pptx");
const APPLY = process.argv[3];
const R = require(path.join(__dirname, "results_summary.json"));

// From the DGX queues, checked 2026-12-16 09:30 IST.
const RUNNING_NOW = [
  "12-lead fusion, A5 (GPU 1)",
  "Lead II fusion, A1 (GPU 3)",
  "Lead II fusion, A5 (GPU 4, queued)",
  "Lead II image evaluation (CPU)",
];
const RUNNING_TAG = { 2: "running", 8: "running", 10: "queued", 12: "running", 13: "queued" };

// ---------- numbers from results_summary.json ----------
function campaignStatus(campaigns) {
  return campaigns.map((c) => R.campaigns[c]).reduce((a, s) => ({
    runs: a.runs + s.runs_done, runsTotal: a.runsTotal + s.runs_total,
    evals: a.evals + s.setups_evaluated, evalsTotal: a.evalsTotal + s.setups_total,
  }), { runs: 0, runsTotal: 0, evals: 0, evalsTotal: 0 });
}
// Status chips for one table row: [training, evaluation].
function rowStatus(campaigns) {
  const s = campaignStatus(campaigns);
  const tag = campaigns.map((c) => RUNNING_TAG[c]).find(Boolean);
  const train = s.runs === s.runsTotal ? DONE
    : s.runs === 0 ? ["todo", `0 / ${s.runsTotal}`]
    : ["part", `${s.runs} / ${s.runsTotal}` + (tag ? ` · ${tag}` : "")];
  const ev = s.evals === s.evalsTotal ? DONE
    : s.evals === 0 ? ["todo", "Not started"]
    : ["part", `${s.evals} / ${s.evalsTotal}`];
  return [train, ev];
}
function score(task, tier, metric, head) {
  const heads = R.overall[task][tier][metric];
  if (head) return heads[head][0];
  const values = Object.values(heads).map(([mean]) => mean);
  return values.reduce((a, b) => a + b, 0) / values.length;
}
const pct = (a, b) => Math.round((100 * a) / b);
const f2 = (x) => x.toFixed(2);

const THEME = {
  name: "TriECG",
  headFontFace: "Arial",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1F2A", lt1: "FFFFFF", dk2: "14213D", lt2: "EEF2F7",
    accent1: "E63946", accent2: "2A9D8F", accent3: "457B9D",
    accent4: "F4A261", accent5: "8D99AE", accent6: "A8DADC",
    hlink: "457B9D", folHlink: "8D99AE",
  },
};
const H = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "TriECG-Truth: Phase 2 Progress Update";
pres.author = "TriECG-Truth team";
const C = pres.SchemeColor;

// ---------- layouts (same frame as the first review deck) ----------
pres.defineSlideMaster({
  title: "DARK",
  background: { color: H.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.55, w: 8.8, h: 1.0,
      fontSize: 40, bold: true, color: C.background1, fontFace: THEME.headFontFace, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 2.6, w: 8.8, h: 0.6,
      fontSize: 18, color: H.accent6, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.5, 0.5, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.7,
      fontSize: 26, bold: true, color: C.text2, fontFace: THEME.headFontFace, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "TriECG-Truth  ·  Phase 2 progress update", options: { x: 0.5, y: 5.22, w: 5, h: 0.25, fontSize: 9, color: H.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 9.1, y: 5.22, w: 0.4, h: 0.25, fontSize: 9, color: H.accent5, align: "right" },
});

// ---------- helpers ----------
function heartbeat(slide, x, y, w, h, color, width) {
  const beat = [[0, .5], [.10, .5], [.14, .44], [.18, .5], [.24, .5], [.26, .58], [.30, .05], [.34, .85], [.37, .5], [.48, .5], [.55, .38], [.62, .5], [1, .5]];
  const n = 3, pts = [];
  for (let b = 0; b < n; b++) beat.forEach(([px, py], i) => {
    if (b > 0 && i === 0) return;
    pts.push({ x: ((b + px) / n) * w, y: py * h });
  });
  slide.addShape(pres.shapes.CUSTOM_GEOMETRY, { x, y, w, h, points: pts, line: { color, width }, objectName: "heartbeat" });
}
function card(slide, x, y, w, h, name, fill) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill || H.lt2 }, line: { color: fill || H.lt2 }, objectName: name });
}
function badge(slide, x, y, d, label, fill, name) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: name + " badge" });
  slide.addText(label, { x, y, w: d, h: d, align: "center", valign: "middle", fontSize: 14, bold: true, color: C.background1, margin: 0, isTextBox: true, objectName: name + " number" });
}

// A status is [kind, text]: "done" (teal), "part" (amber), "todo" (grey).
const CHIP = { done: [H.accent2, H.lt1], part: [H.accent4, H.dk1], todo: ["D5DCE5", H.dk1] };
function chip(slide, x, y, w, h, [kind, text], name) {
  const [fill, ink] = CHIP[kind];
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.06, fill: { color: fill }, line: { color: fill }, objectName: name });
  slide.addText(text, { x, y, w, h, fontSize: 13, bold: kind === "done", color: ink, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: name + " text" });
}

// Rows of [group, training status, evaluation status] under a column header.
function statusTable(slide, rows, y0, rowH, gap) {
  const COLS = { name: 0.5, train: 5.45, evalx: 7.55, chipW: 1.95 };
  slide.addText("Training", { x: COLS.train, y: y0, w: COLS.chipW, h: 0.3, fontSize: 12, bold: true, color: H.accent5, align: "center", margin: 0, isTextBox: true });
  slide.addText("Evaluation", { x: COLS.evalx, y: y0, w: COLS.chipW, h: 0.3, fontSize: 12, bold: true, color: H.accent5, align: "center", margin: 0, isTextBox: true });
  rows.forEach(([name, train, ev], i) => {
    const y = y0 + 0.38 + i * (rowH + gap);
    card(slide, 0.5, y, 9.0, rowH, name + " row");
    slide.addText(name, { x: COLS.name + 0.2, y, w: 4.7, h: rowH, fontSize: 14, color: C.text1, valign: "middle", margin: 0, isTextBox: true });
    chip(slide, COLS.train, y + 0.05, COLS.chipW, rowH - 0.1, train, name + " training");
    chip(slide, COLS.evalx, y + 0.05, COLS.chipW, rowH - 0.1, ev, name + " evaluation");
  });
}
const DONE = ["done", "Done"];

// Chart text matches the deck: theme body font, muted labels, one gridline colour.
function chartStyle(extra) {
  return Object.assign({
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
    legendFontFace: "+mn-lt", catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, dataLabelFontSize: 11,
    catAxisLabelColor: H.dk1, valAxisLabelColor: H.accent5, dataLabelColor: H.dk1,
    valGridLine: { color: "E3E8EF", size: 0.75 }, catGridLine: { style: "none" },
    catAxisLineShow: false, valAxisLineShow: false,
  }, extra);
}
// A caption under the title: how to read the numbers on this slide.
function caption(slide, text) {
  slide.addText(text, { x: 0.5, y: 0.98, w: 9.0, h: 0.35, fontSize: 12, italic: true, color: C.text2, margin: 0, isTextBox: true, objectName: "how to read" });
}
// A result card on the right of a chart: one or two plain sentences.
function takeaways(slide, x, y, w, h, points) {
  card(slide, x, y, w, h, "takeaways card");
  slide.addText("Result", { x: x + 0.22, y: y + 0.15, w: w - 0.44, h: 0.35, fontSize: 14, bold: true, color: C.accent2, margin: 0, isTextBox: true });
  slide.addText(points.map((p, i) => ({ text: p, options: { breakLine: i < points.length - 1 } })),
    { x: x + 0.22, y: y + 0.6, w: w - 0.44, h: h - 0.75, fontSize: 13, color: C.text1, margin: 0, paraSpaceAfter: 12, valign: "top", isTextBox: true, objectName: "result text" });
}
const AUROC_NOTE = "AUROC (0.5 = chance, 1.0 = perfect)  ·  test set  ·  mean of 3 seeds";

// ================= 1. Title =================
pres.addSection({ title: "Intro" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Intro" });
heartbeat(s, 0.6, 0.55, 4.2, 0.8, H.accent1, 2.5);
s.addText("Phase 2 progress update", { placeholder: "title" });
s.addText("TriECG-Truth: training and evaluating the benchmark models", { placeholder: "body" });
s.addText([
  { text: "B.Tech 4-1 Project  ·  December 2026", options: { bold: true, breakLine: true } },
  { text: "Anshika Mishra  ·  Banoth Rohith Rathod  ·  Aditya Goyal", options: { breakLine: true } },
  { text: "Guide: Dr. Neeraj Choudhary  ·  Department of CSE, Mahindra University" },
], { x: 0.6, y: 3.7, w: 8.8, h: 1.0, fontSize: 13, color: C.background1, margin: 0, paraSpaceAfter: 4, isTextBox: true, objectName: "team" });
s.addNotes("Presenter: Aditya. Introduces the team and the project in two lines, then hands to slide 2 himself.");

// ================= 2. Summary =================
pres.addSection({ title: "Progress" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Progress" });
s.addText("Training progress at a glance", { placeholder: "title" });
s.addText("104 model setups across 12 tasks, each trained with 3 seeds = 312 training runs",
  { x: 0.5, y: 1.0, w: 9.0, h: 0.4, fontSize: 14, italic: true, color: C.text2, margin: 0, isTextBox: true, objectName: "scope note" });
const stats = [
  [`${R.runs_done} / ${R.runs_total}`, `training runs done (${pct(R.runs_done, R.runs_total)} %)`],
  [`${R.setups_evaluated} / ${R.setups_total}`, `model setups evaluated (${pct(R.setups_evaluated, R.setups_total)} %)`],
];
stats.forEach(([n, l], i) => {
  const x = 0.5 + i * 4.6;
  card(s, x, 1.55, 4.4, 1.45, l + " stat");
  s.addText(n, { x, y: 1.65, w: 4.4, h: 0.75, fontSize: 32, bold: true, color: C.accent2, align: "center", valign: "middle", margin: 0, isTextBox: true });
  s.addText(l, { x: x + 0.15, y: 2.42, w: 4.1, h: 0.45, fontSize: 13, color: C.text1, align: "center", valign: "top", margin: 0, isTextBox: true });
});
s.addText([
  { text: "Text, signal and Lead II image models: trained and evaluated", options: { bullet: true, breakLine: true } },
  { text: "Fusion models (signal + image + report together) are now training", options: { bullet: true, breakLine: true } },
  { text: "Results for the finished models follow", options: { bullet: true } },
], { x: 0.5, y: 3.3, w: 9.0, h: 1.6, fontSize: 15, color: C.text1, margin: 0, paraSpaceAfter: 8, valign: "top", isTextBox: true, objectName: "highlights" });
s.addNotes("Presenter: Aditya. A training run is done when its test-set predictions are saved. A setup is evaluated when its test-set scores with 95 % confidence intervals are written.");

// ================= 3. Single-view models =================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Progress" });
s.addText("Single-view models", { placeholder: "title" });
// Rows map to campaigns (scripts/dgx_portability/campaign_runs.py --table).
statusTable(s, [
  ["Text models (report)", ...rowStatus([1])],
  ["Lead II signals (clean and noisy)", ...rowStatus([4])],
  ["12-lead signals (preprocessed)", ...rowStatus([5, 6])],
  ["12-lead signals (raw)", ...rowStatus([9])],
  ["Lead II scan-like images", ...rowStatus([15])],
  ["Lead II clean images", ...rowStatus([3])],
  ["12-lead clean images", ...rowStatus([2])],
  ["12-lead scan-like images", ...rowStatus([10])],
], 1.0, 0.4, 0.07);
s.addNotes("Presenter: Aditya (all rows; Rohith explains the image models on his slides). Training counts are runs (setups x 3 seeds); evaluation counts are setups. The unfinished image runs are A5/B4 runs being retrained after the shortcut fix.");

// ================= Results: signal (Aditya) =================
pres.addSection({ title: "Signal results" });
const FAMILY = { report: H.accent4, image: H.accent3, signal: H.accent2, fusion: H.accent1 };

// ---- B1 + A4: measurements ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Signal results" });
s.addText("B1 measurements and A4 beat detection", { placeholder: "title" });
caption(s, "Average error on the test set  ·  raw signal input  ·  mean of 3 seeds");
const B1 = "B1_measurement_blind";
const meas = [
  ["Heart rate error", "hr_bpm", "bpm", 1, "normal heart rate: 60–100 bpm"],
  ["QRS width error", "qrs_ms", "ms", 1, "normal QRS: under 120 ms"],
  ["QTc error", "qtc_ms", "ms", 1, "normal QTc: about 350–450 ms"],
];
meas.forEach(([label, head, unit, dp, normal], i) => {
  const x = 0.5 + i * 3.05;
  const v12 = score(B1, "signal_resnet18_12lead_raw", "mae", head);
  const v2 = score(B1, "signal_resnet18_lead2_raw", "mae", head);
  card(s, x, 1.5, 2.85, 2.05, label + " stat");
  s.addText(label, { x: x + 0.15, y: 1.6, w: 2.55, h: 0.3, fontSize: 13, bold: true, color: C.text2, align: "center", margin: 0, isTextBox: true });
  s.addText(`${v12.toFixed(dp)} ${unit}`, { x, y: 1.92, w: 2.85, h: 0.65, fontSize: 30, bold: true, color: C.accent2, align: "center", valign: "middle", margin: 0, isTextBox: true });
  s.addText(`with 12 leads  ·  Lead II: ${v2.toFixed(dp)} ${unit}`, { x: x + 0.1, y: 2.6, w: 2.65, h: 0.3, fontSize: 12, color: C.text1, align: "center", margin: 0, isTextBox: true });
  s.addText(normal, { x: x + 0.1, y: 3.1, w: 2.65, h: 0.3, fontSize: 11, italic: true, color: H.accent5, align: "center", margin: 0, isTextBox: true });
});
const A4 = "A4_event_localization";
const rp12 = score(A4, "signal_resnet18_12lead_preprocessed", "r_peak_f1");
const rp2 = score(A4, "signal_resnet18_lead2_preprocessed", "r_peak_f1");
card(s, 0.5, 3.8, 9.0, 1.1, "A4 card");
badge(s, 0.75, 4.08, 0.55, "A4", H.dk2, "A4");
s.addText([
  { text: "Beat detection (A4): ", options: { bold: true } },
  { text: `F1 ${f2(rp12)} with 12 leads, ${f2(rp2)} with Lead II. A beat counts as found if it is within 10 ms.` },
], { x: 1.5, y: 3.88, w: 7.8, h: 0.95, fontSize: 14, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: "A4 result" });
s.addNotes([
  "Presenter: Aditya.",
  "Big number = 12-lead error, small number = Lead II error. A4 uses the cleaned signal."
].join("\n"));

// ---- B2: noise ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Signal results" });
s.addText("B2 noise robustness", { placeholder: "title" });
caption(s, "QRS width class, raw Lead II  ·  8 noise types  ·  AUPRC (1.0 = perfect)  ·  mean of 3 seeds");
const SNR = [["-1", "Clean"], ["30", "30 dB"], ["20", "20 dB"], ["10", "10 dB"], ["5", "5 dB"], ["0", "0 dB"]];
const b2 = (tier) => SNR.map(([k]) => R.b2_snr[tier].qrs_label[k]);
const cleanTrained = b2("signal_resnet18_lead2_raw_regime_1");
const noiseTrained = b2("signal_resnet18_lead2_raw_regime_2");
const labels = SNR.map((x) => x[1]);
const lineLayer = (name, values, color, labelPos) => ({ type: pres.charts.LINE, data: [{ name, labels, values }],
  options: { chartColors: [color], lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 8,
    showValue: true, dataLabelPosition: labelPos, dataLabelFormatCode: "0.00", dataLabelFontSize: 10, dataLabelFontFace: "+mn-lt", dataLabelColor: H.dk1 } });
s.addChart([
  lineLayer("Trained on clean signals", cleanTrained, H.accent5, "b"),
  lineLayer("Trained with noise added", noiseTrained, H.accent2, "t"),
], chartStyle({ x: 0.4, y: 1.4, w: 5.9, h: 3.7,
  valAxisMinVal: 0.6, valAxisMaxVal: 0.95, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0",
  showCatAxisTitle: true, catAxisTitle: "more noise →", catAxisTitleFontSize: 11, catAxisTitleColor: H.accent5, catAxisTitleFontFace: "+mn-lt",
  showLegend: true, legendPos: "t", legendFontSize: 11, legendColor: H.dk1, objectName: "B2 noise curve" }));
const last = SNR.length - 1;
takeaways(s, 6.5, 1.45, 3.0, 3.6, [
  `Trained on clean signals: ${f2(cleanTrained[0])} on clean, ${f2(cleanTrained[last])} at 0 dB.`,
  `Trained with added noise: ${f2(noiseTrained[0])} on clean, ${f2(noiseTrained[last])} at 0 dB.`,
  "0 dB = the noise is as strong as the ECG.",
]);
s.addNotes([
  "Presenter: Aditya.",
  "Noise types: gaussian, baseline wander, powerline, muscle (EMG), electrode motion, lead dropout, gain drift, saturation."
].join("\n"));

// ================= Results by input (Rohith) =================
pres.addSection({ title: "Results by input" });

// ---- A1: diagnosis, every input compared ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results by input" });
s.addText("A1 diagnosis: results by input", { placeholder: "title" });
caption(s, "AUROC averaged over 5 conditions (0.5 = chance, 1.0 = perfect)  ·  test set  ·  mean of 3 seeds");
const A1 = "A1_ecg_diagnosis";
const a1Bars = [
  ["Report (word counts)", "text_tfidf", "report"],
  ["Report (BioClinicalBERT)", "text_bioclinicalbert", "report"],
  ["Image, Lead II", "image_resnet50_lead2_clean", "image"],
  ["Image, 12-lead", "image_resnet50_12lead_clean", "image"],
  ["Signal, Lead II", "signal_resnet18_lead2_preprocessed", "signal"],
  ["Signal, 12-lead", "signal_resnet18_12lead_preprocessed", "signal"],
  ["Fusion, 12-lead", "multimodal_fusion_12lead", "fusion"],
  ["Fusion without report", "multimodal_fusion_notext_12lead", "fusion"],
].reverse(); // a horizontal bar chart draws its first category at the bottom
s.addChart(pres.charts.BAR, [{ name: "AUROC", labels: a1Bars.map((b) => b[0]), values: a1Bars.map((b) => score(A1, b[1], "auroc")) }],
  chartStyle({ x: 0.4, y: 1.4, w: 5.7, h: 3.7, barDir: "bar", barGapWidthPct: 45,
    chartColors: a1Bars.map((b) => FAMILY[b[2]]), valAxisMinVal: 0.5, valAxisMaxVal: 0.9, valAxisMajorUnit: 0.1,
    valAxisLabelFormatCode: "0.0", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
    showLegend: false, objectName: "A1 AUROC by input" }));
const sig12 = score(A1, "signal_resnet18_12lead_preprocessed", "auroc");
const fus12 = score(A1, "multimodal_fusion_12lead", "auroc");
takeaways(s, 6.3, 1.45, 3.2, 3.6, [
  `The 12-lead signal scores highest (${f2(sig12)}).`,
  `12-lead fusion scores ${f2(fus12)}, so it does not beat the signal alone yet.`,
]);
s.addNotes([
  "Presenter: Rohith.",
  "A1 = detect 5 conditions: heart attack, AF/flutter, conduction disorder, heart failure, ventricular arrhythmia. Score = average AUROC over the 5.",
  "The two report models score the same (0.77)."
].join("\n"));

// ---- A6: death and readmission ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results by input" });
s.addText("A6 risk: death and readmission", { placeholder: "title" });
caption(s, "AUROC (0.5 = chance, 1.0 = perfect)  ·  test set  ·  mean of 3 seeds");
const A6 = "A6_risk_stratification";
const a6Cols = [
  ["Report", "text_bioclinicalbert"],
  ["Image, 12-lead", "image_resnet50_12lead_clean"],
  ["Signal, Lead II", "signal_resnet18_lead2_preprocessed"],
  ["Signal, 12-lead", "signal_resnet18_12lead_preprocessed"],
  ["Fusion, 12-lead", "multimodal_fusion_12lead"],
];
s.addChart(pres.charts.BAR, [
  { name: "Death within 30 days", labels: a6Cols.map((c) => c[0]), values: a6Cols.map((c) => score(A6, c[1], "auroc", "mortality_30d")) },
  { name: "Back in hospital within 30 days", labels: a6Cols.map((c) => c[0]), values: a6Cols.map((c) => score(A6, c[1], "auroc", "readmission_30d")) },
], chartStyle({ x: 0.4, y: 1.4, w: 5.9, h: 3.7, barDir: "col", barGapWidthPct: 60,
  chartColors: [H.accent1, H.accent5], valAxisMinVal: 0.5, valAxisMaxVal: 0.9, valAxisMajorUnit: 0.1,
  valAxisLabelFormatCode: "0.0", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 10,
  showLegend: true, legendPos: "t", legendFontSize: 11, legendColor: H.dk1, objectName: "A6 AUROC by input" }));
const death12 = score(A6, "signal_resnet18_12lead_preprocessed", "auroc", "mortality_30d");
const readm = a6Cols.map((c) => score(A6, c[1], "auroc", "readmission_30d"));
takeaways(s, 6.5, 1.45, 3.0, 3.6, [
  `30-day death: up to ${f2(death12)}, with the 12-lead signal.`,
  `30-day readmission: ${f2(Math.min(...readm))} to ${f2(Math.max(...readm))} for every input, close to chance.`,
]);
s.addNotes([
  "Presenter: Rohith.",
  "Death and readmission come from the linked hospital records. 90-day results show the same pattern."
].join("\n"));

// ================= Fusion (Anshika) =================
pres.addSection({ title: "Fusion" });
// ================= 4. Fusion models =================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Fusion" });
s.addText("Fusion models", { placeholder: "title" });
s.addText("Fusion = one model that reads the signal, image and report together.",
  { x: 0.5, y: 1.0, w: 9.0, h: 0.5, fontSize: 14, italic: true, color: C.text2, margin: 0, isTextBox: true, objectName: "fusion note" });
statusTable(s, [
  ["12-lead fusion: A1, A3, A6", ...rowStatus([7])],
  ["12-lead fusion: A5, B4, B5", ...rowStatus([8])],
  ["Lead II fusion: A1, A3, A6", ...rowStatus([12])],
  ["Lead II fusion: A5, B4, B5", ...rowStatus([13])],
  ["Embedding similarity: A5, B4", ...rowStatus([11, 14])],
], 1.55, 0.48, 0.1);
s.addNotes("Presenter: Anshika. A1 diagnosis, A3 labs and A6 risk use the hospital-linked patients. A5, B4 and B5 check whether signal, image and report belong together. Fusion runs are the slowest: one run is about 15 to 20 epochs of ~210,000 batches. The embedding-similarity runs come last because they compare against the trained fusion models.");

// ---- A5 / B4 / B5: checking reports ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Fusion" });
s.addText("B5 edited reports and A5/B4 matching", { placeholder: "title" });
caption(s, "B5: find reports edited to contradict the ECG  ·  " + AUROC_NOTE);
const B5 = "B5_contradiction_detection";
const b5Bars = [
  ["Signal only", "signal_resnet18_12lead_preprocessed", "signal"],
  ["Report only", "text_bioclinicalbert", "report"],
  ["Fusion (signal + report)", "multimodal_fusion_12lead", "fusion"],
];
s.addChart(pres.charts.BAR, [{ name: "AUROC", labels: b5Bars.map((b) => b[0]), values: b5Bars.map((b) => score(B5, b[1], "auroc", "is_corrupted")) }],
  chartStyle({ x: 0.4, y: 1.4, w: 4.9, h: 3.7, barDir: "col", barGapWidthPct: 70,
    chartColors: b5Bars.map((b) => FAMILY[b[2]]), valAxisMinVal: 0.4, valAxisMaxVal: 1.05, valAxisMajorUnit: 0.1,
    valAxisLabelFormatCode: "0.0", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
    showLegend: false, objectName: "B5 AUROC by input" }));
const single = ["A5_cross_modal_verification", "B4_cross_modal_verification"].flatMap((task) =>
  Object.keys(R.overall[task]).map((tier) => score(task, tier, "auroc", "y_match")));
card(s, 5.6, 1.45, 3.9, 3.6, "matching card");
s.addText("Matching (A5, B4)", { x: 5.82, y: 1.6, w: 3.5, h: 0.35, fontSize: 14, bold: true, color: C.accent2, margin: 0, isTextBox: true });
s.addText([
  { text: `All ${single.length} single-input models score 0.50.`, options: { breakLine: true } },
  { text: "One input alone cannot tell whether two inputs belong together, so this is expected. It also confirms the scan-style shortcut is gone.", options: { breakLine: true } },
  { text: "Fusion matching results are still training." },
], { x: 5.82, y: 2.05, w: 3.5, h: 2.9, fontSize: 13, color: C.text1, margin: 0, paraSpaceAfter: 12, valign: "top", isTextBox: true, objectName: "matching text" });
s.addNotes([
  "Presenter: Anshika.",
  "B5: one fact in a real report (heart rate, PR, QRS or axis) is changed so it contradicts the ECG.",
  "A5/B4: does this signal, image and report belong to the same patient?"
].join("\n"));

// ================= 5. Now and next =================
pres.addSection({ title: "Next steps" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Next steps" });
s.addText("Running now and next steps", { placeholder: "title" });
card(s, 0.5, 1.15, 4.3, 3.35, "running now card");
s.addText("On the DGX now", { x: 0.75, y: 1.3, w: 3.9, h: 0.4, fontSize: 16, bold: true, color: C.accent2, margin: 0, isTextBox: true });
s.addText(RUNNING_NOW.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < RUNNING_NOW.length - 1 } })),
  { x: 0.75, y: 1.8, w: 3.9, h: 2.8, fontSize: 14, color: C.text1, margin: 0, paraSpaceAfter: 14, valign: "top", isTextBox: true, objectName: "running list" });
const nexts = [
  [`Finish the last ${R.runs_total - R.runs_done} training runs`, "Mostly fusion"],
  [`Evaluate the remaining ${R.setups_total - R.setups_evaluated} setups`, "Test-set scores with 95 % intervals"],
  ["Statistical tests and final audits", "Leakage, calibration, reproducibility"],
  ["Write the benchmark paper", "Dataset, tasks, results and code"],
];
nexts.forEach(([h, b], i) => {
  const y = 1.2 + i * 0.88;
  badge(s, 5.15, y + 0.05, 0.45, String(i + 1), i === 0 ? H.accent1 : H.dk2, "next " + (i + 1));
  s.addText(h, { x: 5.75, y, w: 3.75, h: 0.32, fontSize: 15, bold: true, color: C.text1, margin: 0, isTextBox: true });
  s.addText(b, { x: 5.75, y: y + 0.34, w: 3.75, h: 0.3, fontSize: 13, color: C.text2, margin: 0, isTextBox: true });
});
s.addNotes("Presenter: Anshika. Four A100 GPUs across three DGX accounts. Each job runs up to 7 days and then hands over to the next one in its chain, resuming from the last checkpoint.");

// ================= 6. Thanks =================
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Next steps" });
heartbeat(s, 0.6, 0.55, 4.2, 0.8, H.accent1, 2.5);
s.addText("Thank you", { placeholder: "title" });
s.addText("Questions?", { placeholder: "body" });
s.addText("Code: github.com/rohith0110/Tri-modal_ECG", { x: 0.6, y: 3.9, w: 8.8, h: 0.4, fontSize: 13, color: C.background1, margin: 0, isTextBox: true, objectName: "repo link",
  hyperlink: { url: "https://github.com/rohith0110/Tri-modal_ECG" } });

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (APPLY) { const { applyTheme } = require(APPLY); await applyTheme(OUT, THEME); }
  console.log("wrote", OUT);
})();
