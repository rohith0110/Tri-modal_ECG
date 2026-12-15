// Builds TriECG_Phase2_Update.pptx: Phase 2 training and evaluation progress.
// Numbers: R2 trimodal-results and DGX queues, checked 2026-12-15 ~23:40 IST.
// Training = run has test_predictions.parquet in R2 (excluding _stale_q18/);
// evaluation = (task, tier) present in a results/<task>.csv in any R2 prefix.
// Run: NODE_PATH=<dir with pptxgenjs> node build_update_deck.js <out.pptx> <apply_theme.js path>
const pptxgen = require("pptxgenjs");
const path = require("path");
const OUT = process.argv[2] || path.join(__dirname, "TriECG_Phase2_Update.pptx");
const APPLY = process.argv[3];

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
  ["253 / 312", "training runs done (81 %)", C.accent2],
  ["77 / 104", "model setups evaluated (74 %)", C.accent2],
  ["4", "A100 GPUs on the DGX for this", C.accent1],
];
stats.forEach(([n, l, col], i) => {
  const x = 0.5 + i * 3.05;
  card(s, x, 1.55, 2.85, 1.45, l + " stat");
  s.addText(n, { x, y: 1.65, w: 2.85, h: 0.75, fontSize: 32, bold: true, color: col, align: "center", valign: "middle", margin: 0, isTextBox: true });
  s.addText(l, { x: x + 0.15, y: 2.42, w: 2.55, h: 0.45, fontSize: 13, color: C.text1, align: "center", valign: "top", margin: 0, isTextBox: true });
});
s.addText([
  { text: "Text, signal and Lead II scan-like image models: trained and evaluated", options: { bullet: true, breakLine: true } },
  { text: "Found and fixed a shortcut in the matching tasks (A5, B4); the affected runs are being retrained", options: { bullet: true, breakLine: true } },
  { text: "Fusion models (signal + image + report together) are now training", options: { bullet: true } },
], { x: 0.5, y: 3.3, w: 9.0, h: 1.6, fontSize: 15, color: C.text1, margin: 0, paraSpaceAfter: 8, valign: "top", isTextBox: true, objectName: "highlights" });
s.addNotes("A training run is done when its test-set predictions are saved. A model setup is evaluated when its test-set scores with 95 % confidence intervals are written. The shortcut: in the matching tasks every scan-like image was a true match, so a model could score by spotting the scan style. Non-matching pairs are now scan-like half the time too, and the 16 runs trained on the old data are being redone (7 done).");

// ================= 3. Single-view models =================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Progress" });
s.addText("Single-view models: almost finished", { placeholder: "title" });
statusTable(s, [
  ["Text models (report)", DONE, DONE],
  ["Lead II signals (clean and noisy)", DONE, DONE],
  ["12-lead signals (preprocessed)", DONE, DONE],
  ["12-lead signals (raw)", DONE, DONE],
  ["Lead II scan-like images", DONE, DONE],
  ["Lead II clean images", DONE, ["part", "3 / 5 · running"]],
  ["12-lead clean images", ["part", "12 / 15 · running"], ["part", "3 / 5"]],
  ["12-lead scan-like images", ["part", "9 / 15"], ["part", "3 / 5"]],
], 1.0, 0.4, 0.07);
s.addNotes("Training counts are runs (setups x 3 seeds). Evaluation counts are model setups. The unfinished image runs are the A5/B4 matching runs being retrained after the shortcut fix.");

// ================= 4. Fusion models =================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Progress" });
s.addText("Fusion models: the main work left", { placeholder: "title" });
s.addText("Fusion = one model that reads signal, image and report together: the main comparison.",
  { x: 0.5, y: 1.0, w: 9.0, h: 0.5, fontSize: 14, italic: true, color: C.text2, margin: 0, isTextBox: true, objectName: "fusion note" });
statusTable(s, [
  ["12-lead fusion: A1, A3, A6", DONE, ["part", "4 / 6"]],
  ["12-lead fusion: A5, B4, B5", ["part", "5 / 15 · running"], ["part", "1 / 5"]],
  ["Lead II fusion: A1, A3, A6", ["part", "3 / 18 · running"], ["todo", "Not started"]],
  ["Lead II fusion: A5, B4, B5", ["part", "2 / 15 · queued"], ["todo", "Not started"]],
  ["Embedding similarity: A5, B4", ["todo", "0 / 12"], ["todo", "Not started"]],
], 1.55, 0.48, 0.1);
s.addNotes("A1 diagnosis, A3 labs and A6 risk use the hospital-linked patients. A5, B4 and B5 check whether signal, image and report belong together. Fusion runs are the slowest: one run is about 15 to 20 epochs of ~210,000 batches. The embedding-similarity runs come last because they compare against the trained fusion models.");

// ================= 5. Now and next =================
pres.addSection({ title: "Next steps" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Next steps" });
s.addText("Running now and next steps", { placeholder: "title" });
card(s, 0.5, 1.15, 4.3, 3.35, "running now card");
s.addText("On the DGX now", { x: 0.75, y: 1.3, w: 3.9, h: 0.4, fontSize: 16, bold: true, color: C.accent2, margin: 0, isTextBox: true });
s.addText([
  { text: "12-lead fusion, A5 (GPU 1)", options: { bullet: true, breakLine: true } },
  { text: "12-lead clean images, B4 retrain (GPU 2)", options: { bullet: true, breakLine: true } },
  { text: "Lead II fusion, A1 (GPU 3)", options: { bullet: true, breakLine: true } },
  { text: "Lead II fusion, A5 (GPU 4, queued)", options: { bullet: true, breakLine: true } },
  { text: "Lead II image evaluation (CPU)", options: { bullet: true } },
], { x: 0.75, y: 1.8, w: 3.9, h: 2.8, fontSize: 14, color: C.text1, margin: 0, paraSpaceAfter: 14, valign: "top", isTextBox: true, objectName: "running list" });
const nexts = [
  ["Finish the last 59 training runs", "Mostly fusion"],
  ["Evaluate the remaining 27 setups", "Test-set scores with 95 % intervals"],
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
