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

// A caption under the title: what the numbers are.
function caption(slide, text) {
  slide.addText(text, { x: 0.5, y: 0.98, w: 9.0, h: 0.35, fontSize: 12, italic: true, color: C.text2, margin: 0, isTextBox: true, objectName: "caption" });
}
// A results table: header row on navy, value cells centred, the best value
// in each column (bestRow index or -1) in bold teal.
function resultTable(slide, header, rows, best, opts) {
  const head = header.map((t, i) => ({ text: t, options: { bold: true, color: H.lt1, fill: { color: H.dk2 }, align: i ? "center" : "left" } }));
  const body = rows.map((row, r) => row.map((t, c) => ({ text: t, options: {
    align: c ? "center" : "left", fill: { color: r % 2 ? H.lt1 : H.lt2 },
    bold: c > 0 && best[c - 1] === r, color: c > 0 && best[c - 1] === r ? H.accent2 : H.dk1 } })));
  slide.addTable([head, ...body], Object.assign({ fontSize: 14, fontFace: THEME.bodyFontFace, margin: [0, 0.12, 0, 0.12],
    border: { type: "solid", pt: 0.5, color: "D5DCE5" }, valign: "middle" }, opts));
}
const DASH = "–";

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
s.addNotes("This deck covers model training and evaluation on the DGX: what is finished, what is running and what is left.");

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
  { text: "First results: next two slides", options: { bullet: true } },
], { x: 0.5, y: 3.3, w: 9.0, h: 1.6, fontSize: 15, color: C.text1, margin: 0, paraSpaceAfter: 8, valign: "top", isTextBox: true, objectName: "highlights" });
s.addNotes("A training run is done when its test-set predictions are saved. A model setup is evaluated when its test-set scores with 95 % confidence intervals are written. The shortcut: in the matching tasks every scan-like image was a true match, so a model could score by spotting the scan style. Non-matching pairs are now scan-like half the time too, and the 16 runs trained on the old data are being redone (7 done).");

// ================= 3. Single-view models =================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Progress" });
s.addText("Single-view models: almost finished", { placeholder: "title" });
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
s.addNotes("Training counts are runs (setups x 3 seeds). Evaluation counts are model setups. The unfinished image runs are the A5/B4 matching runs being retrained after the shortcut fix.");

// ================= 4. Fusion models =================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Progress" });
s.addText("Fusion models: the main work left", { placeholder: "title" });
s.addText("Fusion = one model that reads signal, image and report together: the main comparison.",
  { x: 0.5, y: 1.0, w: 9.0, h: 0.5, fontSize: 14, italic: true, color: C.text2, margin: 0, isTextBox: true, objectName: "fusion note" });
statusTable(s, [
  ["12-lead fusion: A1, A3, A6", ...rowStatus([7])],
  ["12-lead fusion: A5, B4, B5", ...rowStatus([8])],
  ["Lead II fusion: A1, A3, A6", ...rowStatus([12])],
  ["Lead II fusion: A5, B4, B5", ...rowStatus([13])],
  ["Embedding similarity: A5, B4", ...rowStatus([11, 14])],
], 1.55, 0.48, 0.1);
s.addNotes("A1 diagnosis, A3 labs and A6 risk use the hospital-linked patients. A5, B4 and B5 check whether signal, image and report belong together. Fusion runs are the slowest: one run is about 15 to 20 epochs of ~210,000 batches. The embedding-similarity runs come last because they compare against the trained fusion models.");

// ================= Results =================
pres.addSection({ title: "Results so far" });

// ---- inputs compared on the three multimodal tasks ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results so far" });
s.addText("Results: comparing inputs", { placeholder: "title" });
caption(s, "AUROC on the test set (0.5 = chance, 1.0 = perfect), mean of 3 seeds");
const INPUTS = [
  ["Report (BioClinicalBERT)", "text_bioclinicalbert"],
  ["Image, 12-lead", "image_resnet50_12lead_clean"],
  ["Signal, Lead II", "signal_resnet18_lead2_preprocessed"],
  ["Signal, 12-lead", "signal_resnet18_12lead_preprocessed"],
  ["Fusion, 12-lead", "multimodal_fusion_12lead"],
];
const COLS = [
  ["A1_ecg_diagnosis", "auroc", null],
  ["A6_risk_stratification", "auroc", "mortality_30d"],
  ["B5_contradiction_detection", "auroc", "is_corrupted"],
];
const grid = INPUTS.map(([, tier]) => COLS.map(([task, metric, head]) =>
  R.overall[task][tier] ? score(task, tier, metric, head) : null));
const bestRow = COLS.map((_, c) => grid.reduce((b, row, r) => (row[c] !== null && (b < 0 || row[c] > grid[b][c]) ? r : b), -1));
resultTable(s, ["Input", "A1 diagnosis", "A6 30-day death", "B5 edited report"],
  INPUTS.map(([label], r) => [label, ...grid[r].map((v) => (v === null ? DASH : f2(v)))]), bestRow,
  { x: 0.5, y: 1.45, w: 9.0, colW: [2.7, 2.1, 2.1, 2.1], rowH: 0.42 });
s.addText("The 12-lead signal is the strongest single input. 12-lead fusion is close to it on A1 and A6 but not above it yet; on B5 it catches almost every edited report.",
  { x: 0.5, y: 4.2, w: 9.0, h: 0.8, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "summary" });
s.addNotes([
  "A1: detect 5 conditions (heart attack, AF/flutter, conduction disorder, heart failure, ventricular arrhythmia); the number is the average over the 5.",
  "A6: death within 30 days of the ECG. Readmission was also tested and is near chance (about 0.55) for every input.",
  "B5: a report with one fact changed to contradict the ECG. The signal alone cannot see the report, so 0.50 is expected.",
  "Dash = not part of that task. Lead II fusion results are still training.",
].join("\n"));

// ---- signal-only tasks ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results so far" });
s.addText("Results: signal tasks", { placeholder: "title" });
caption(s, "Test set, mean of 3 seeds. Lower error is better; F1 and AUPRC: 1.0 = perfect");
const sig = (task, lead, metric, head) => score(task, `signal_resnet18_${lead}_raw`, metric, head);
const sigPre = (task, lead, metric, head) => score(task, `signal_resnet18_${lead}_preprocessed`, metric, head);
const measRows = [
  ["Heart rate error (B1)", (l) => sig("B1_measurement_blind", l, "mae", "hr_bpm").toFixed(1) + " bpm"],
  ["QRS duration error (B1)", (l) => sig("B1_measurement_blind", l, "mae", "qrs_ms").toFixed(1) + " ms"],
  ["QTc error (B1)", (l) => sig("B1_measurement_blind", l, "mae", "qtc_ms").toFixed(1) + " ms"],
  ["Beat detection F1 (A4)", (l) => f2(sigPre("A4_event_localization", l, "r_peak_f1"))],
];
resultTable(s, ["Task", "Lead II", "12-lead"], measRows.map(([label, fn]) => [label, fn("lead2"), fn("12lead")]),
  [-1, -1], { x: 0.5, y: 1.45, w: 5.6, colW: [2.6, 1.5, 1.5], rowH: 0.42 });
const noisy = (regime) => R.b2_snr[`signal_resnet18_lead2_raw_${regime}`].qrs_label["0"];
card(s, 6.4, 1.45, 3.1, 1.75, "noise card");
s.addText("Heavy noise (B2, 0 dB)", { x: 6.6, y: 1.55, w: 2.7, h: 0.35, fontSize: 13, bold: true, color: C.text2, margin: 0, isTextBox: true });
s.addText([
  { text: `Trained on clean signals: ${f2(noisy("regime_1"))}`, options: { breakLine: true } },
  { text: `Trained with added noise: ${f2(noisy("regime_2"))}`, options: { bold: true, color: H.accent2 } },
], { x: 6.6, y: 1.95, w: 2.7, h: 0.9, fontSize: 13, color: C.text1, margin: 0, paraSpaceAfter: 6, valign: "top", isTextBox: true, objectName: "noise numbers" });
s.addText("QRS class AUPRC, Lead II", { x: 6.6, y: 2.75, w: 2.7, h: 0.3, fontSize: 11, italic: true, color: H.accent5, margin: 0, isTextBox: true });
s.addText("Measurement errors are a few ms against normal ranges of about 80–120 ms (QRS) and 350–450 ms (QTc), and 12 leads beat Lead II. Training with added noise keeps the model usable on very noisy signals.",
  { x: 0.5, y: 3.85, w: 9.0, h: 0.9, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "summary" });
s.addNotes([
  "B1: heart rate, QRS duration and QTc read from the raw signal alone; the number is the average absolute error.",
  "A4: finding each R-peak; a beat counts if found within 10 ms (cleaned signal input).",
  "B2: 8 kinds of noise added at 5 strengths; 0 dB means the noise is as strong as the ECG. One model was trained on clean signals only, the other with noise added during training.",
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
s.addNotes("Four A100 GPUs across three DGX accounts. Each job runs up to 7 days and then hands over to the next one in its chain, resuming from the last checkpoint.");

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
