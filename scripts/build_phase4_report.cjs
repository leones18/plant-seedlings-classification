/*
 * Build docs/Phase_4_MixUp_CutMix_Results.docx and docs/paper_ready_results_phase4_mixing.md from the verified Phase-4 assets
 * (layout and helpers of scripts/build_phase3_ext_report.cjs, which is left unchanged).
 *
 *   NODE_PATH=<dir with node_modules/docx> node scripts/build_phase4_report.cjs
 *
 * Run after scripts/verify_phase4_results.py and scripts/build_phase4_assets.py. Every number that comes from data is inserted
 * through N(key, format) and recorded in paper_assets/phase4_report_claims.json; scripts/verify_phase4_report.py recomputes each
 * key from the ORIGINAL run files (predictions, histories, mixing records), not from the derived tables.
 */
"use strict";
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell, WidthType,
  ShadingType, BorderStyle, ImageRun, Header, Footer, PageNumber, LevelFormat, TableOfContents, PageBreak,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const TAB = path.join(ROOT, "paper_assets", "tables");
const FIG = path.join(ROOT, "paper_assets", "figures");
const OUT = path.join(ROOT, "docs", "Phase_4_MixUp_CutMix_Results.docx");
const OUT_MD = path.join(ROOT, "docs", "paper_ready_results_phase4_mixing.md");
const CLAIMS = path.join(ROOT, "paper_assets", "phase4_report_claims.json");

// ------------------------------------------------------------------------------------------------ data
function readCsv(file) {
  const text = fs.readFileSync(path.join(TAB, file), "utf8").replace(/\r/g, "");
  const rows = [];
  let row = [], field = "", q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) {
      if (c === '"' && text[i + 1] === '"') { field += '"'; i++; } else if (c === '"') q = false; else field += c;
    } else if (c === '"') q = true;
    else if (c === ",") { row.push(field); field = ""; }
    else if (c === "\n") { row.push(field); rows.push(row); row = []; field = ""; }
    else field += c;
  }
  if (field || row.length) { row.push(field); rows.push(row); }
  const [head, ...body] = rows.filter((r) => r.length > 1 || r[0]);
  return body.map((r) => Object.fromEntries(head.map((h, i) => [h, r[i]])));
}
const json = (p) => JSON.parse(fs.readFileSync(p, "utf8"));
const ver = json(path.join(ROOT, "results/phase4/verification/verification_60_runs.json"));
const man = json(path.join(ROOT, "results/kaggle_backup_phase4/MANIFEST_PHASE4.json"));
if (ver.passed !== ver.total || man.failures.length) throw new Error("verification or backup manifest not clean");
const T9 = readCsv("table9_p3_class_balance.csv");
const T33 = readCsv("table33_p4_all_runs.csv"), T34 = readCsv("table34_p4_summary_by_arm.csv"), T36 = readCsv("table36_p4_intervals_by_seed_set.csv");
const T37 = readCsv("table37_p4_sensitivity.csv"), T38 = readCsv("table38_p4_selection.csv"), T39 = readCsv("table39_p4_per_class.csv");
const T41 = readCsv("table41_p4_confusions.csv"), T42 = readCsv("table42_p4_image_changes.csv"), T43 = readCsv("table43_p4_error_images.csv");
const T44 = readCsv("table44_p4_training_dynamics.csv"), T45 = readCsv("table45_p4_early_stopping_split.csv"), T46 = readCsv("table46_p4_mixing_statistics.csv");

const ARMS = ["B0", "A1", "A2", "C0", "A3", "A4"], NEW = ["A1", "A2", "A3", "A4"], SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
const ARCH = { efficientnet_b0: { base: "B0", arms: ["A1", "A2"], label: "EfficientNet-B0" }, convnext_tiny: { base: "C0", arms: ["A3", "A4"], label: "ConvNeXt-Tiny" } };
const MODEL = (a) => (["B0", "A1", "A2"].includes(a) ? "efficientnet_b0" : "convnext_tiny");
const BASE = (a) => ARCH[MODEL(a)].base;
const METH = { B0: "none", C0: "none", A1: "MixUp", A3: "MixUp", A2: "CutMix", A4: "CutMix" };
const CLASSES = T9.map((r) => r.class);
const BG = "Black-grass", LSB = "Loose Silky-bent";
const find = (rows, cond) => { const r = rows.filter(cond); if (r.length !== 1) throw new Error("lookup not unique: " + cond.toString()); return r[0]; };
const num = (x) => { const v = Number(x); if (x === undefined || x === "" || Number.isNaN(v)) throw new Error("not a number: " + x); return v; };
const sum = (v) => v.reduce((a, x) => a + x, 0);
const ESPLIT = { end: "method run ended before epoch 30", last3: "method run's best epoch in its last 3 epochs" };

function lookup(key) {
  const p = key.split("|");
  switch (p[0]) {
    case "d": return num(find(T34, (r) => r.arm === p[1] && r.metric === p[2])[p[3]]);                              // arm, metric, stat (seeds 0-9)
    case "iv": return num(find(T36, (r) => r.arm === p[1] && r.seed_set === p[2] && r.metric === p[3])[p[4]]);      // arm, set, metric, column (points)
    case "sens": return num(find(T37, (r) => r.arm === p[1] && r.metric === p[2])[p[3]]);                           // arm, metric, column (points)
    case "sel": return num(find(T38, (r) => r.arm === p[1] && r.criterion === p[2]).observed);                      // arm, criterion
    case "fragile": return find(T38, (r) => r.arm === p[1] && r.criterion === "mean_gain").fragile === "True" ? 1 : 0;
    case "tr": return num(find(T44, (r) => r.arm === p[1])[p[2]]);
    case "es": return num(find(T45, (r) => r.arm === p[1] && r.split === ESPLIT[p[2]] && r.value === (p[3] === "1" ? "True" : "False"))[p[4]]);
    case "mx": { const v = T46.filter((r) => r.arm === p[1]).map((r) => (p[2] === "replaced" ? 1 - num(r.mean_lambda) : num(r[p[2]])));
      return p[3] === "mean" ? sum(v) / v.length : p[3] === "min" ? Math.min(...v) : Math.max(...v); }
    case "pc": return num(find(T39, (r) => r.arm === p[1] && r.class === p[2] && r.metric === p[3])[p[4]]);        // arm, class, metric, stat
    case "cm": return num(T41.find((r) => r.arm === p[1])[p[2]]);                                                    // arm, column
    case "cmp": { const r = T41.filter((x) => x.arm === p[1] && x.true_class === p[2] && x.predicted_class === p[3]); return r.length ? num(r[0].count_10_seeds) : 0; }
    case "chg": return sum(T42.filter((r) => r.arm === p[1]).map((r) => num(r[p[2]])));
    case "run": return num(find(T33, (r) => r.arm === p[1] && r.seed === p[2])[p[3]]);
    case "err": {
      const col = { B0: "wrong_B0_of_10", A1: "wrong_A1_of_10", A2: "wrong_A2_of_10", C0: "wrong_C0_of_10", A3: "wrong_A3_of_10", A4: "wrong_A4_of_10" };
      if (p[1] === "images") return T43.length;
      if (p[1] === "errors") return sum(T43.map((r) => num(r.wrong_of_60_runs)));
      if (p[1] === "all") return T43.filter((r) => num(r.wrong_of_60_runs) === 60).length;
      if (p[1] === "once") return T43.filter((r) => num(r.wrong_of_60_runs) === 1).length;
      if (p[1] === "atleast30") return T43.filter((r) => num(r.wrong_of_60_runs) >= 30).length;
      if (p[1] === "grass_images") return T43.filter((r) => [BG, LSB].includes(r.true)).length;
      if (p[1] === "grass_errors") return sum(T43.filter((r) => [BG, LSB].includes(r.true)).map((r) => num(r.wrong_of_60_runs)));
      if (p[1] === "arm") return sum(T43.map((r) => num(r[col[p[2]]])));
      throw new Error(key);
    }
    case "cls": return num(find(T9, (r) => r.class === p[1])[p[2]]);
    case "split": return sum(T9.map((r) => num(r[`${p[1]}_images`])));
    case "ver": return p[1] === "passed" ? ver.passed : p[1] === "total" ? ver.total : ver.groups.find((g) => g.group === p[2])[p[1] === "gpassed" ? "passed" : "total"];
    case "kag": return ver.kaggle[p[1]][p[2]];
    case "man": {
      if (p[1] === "files") return man.files.length;
      if (p[1] === "bytes") return man.total_bytes;
      if (p[1] === "count") return man.summary_counts[p[2]][+p[3]];
      const nb = man.notebooks.find((n) => n.folder === p[2]);
      if (p[1] === "nbfiles") return nb.n_files;
      if (p[1] === "nbbytes") return nb.total_bytes;
      if (p[1] === "nbpt") return nb.checkpoints;
      throw new Error(key);
    }
    default: throw new Error("unknown key " + key);
  }
}

// ------------------------------------------------------------------------------------------------ formats and claim ledger
const MINUS = "−";
const signed = (v, nd) => (Math.abs(v) < 0.5 * 10 ** -nd ? (0).toFixed(nd) : `${v > 0 ? "+" : MINUS}${Math.abs(v).toFixed(nd)}`);
const FORMATS = {
  p1: (v) => (v * 100).toFixed(1), p2: (v) => (v * 100).toFixed(2), s1: (v) => signed(v * 100, 1), s2: (v) => signed(v * 100, 2),
  i: (v) => { if (Math.abs(v - Math.round(v)) > 1e-9) throw new Error(`not an integer: ${v}`); return String(Math.round(v)); },
  si: (v) => signed(v, 0), c: (v) => Math.round(v).toLocaleString("en-US"), f0: (v) => v.toFixed(0), f1: (v) => v.toFixed(1),
  f2: (v) => v.toFixed(2), f3: (v) => v.toFixed(3), f4: (v) => v.toFixed(4), s2raw: (v) => signed(v, 2), mb: (v) => (v / 1e6).toFixed(1),
  gb: (v) => (v / 1e9).toFixed(2), min: (v) => (v / 60).toFixed(1),
};
const claims = [];
function N(key, fmt) {
  const value = lookup(key);
  if (value === undefined || value === null) throw new Error("no value for " + key);
  const text = FORMATS[fmt](value);
  claims.push({ id: claims.length, key, fmt, text });
  return `\uE000${claims.length - 1}\uE001${text}\uE002`;
}
const ledger = [];      // every text run of the document in order of creation, with the claims it contains
function parseClaims(raw) {
  let text = "", last = 0; const found = [];
  for (const m of String(raw).matchAll(/\uE000(\d+)\uE001([^\uE002]*)\uE002/g)) {
    text += String(raw).slice(last, m.index);
    found.push({ id: +m[1], start: text.length, end: text.length + m[2].length });
    text += m[2]; last = m.index + m[0].length;
  }
  text += String(raw).slice(last);
  return { text, claims: found };
}

// ------------------------------------------------------------------------------------------------ styling (as Phase 1-3)
const FONT = "Calibri";
const INK = "1F2933", MUTED = "52606D", RULE = "BFC5CC", HEAD_FILL = "E8EEF5", NOTE_FILL = "F3F6F9", HIGHLIGHT = "FBEFD9";
const CONTENT_W = 9412;
function run(raw, o = {}) {
  const parsed = parseClaims(raw);
  const node = new TextRun({ text: parsed.text, font: FONT, size: o.size || 21, bold: o.bold, italics: o.italics, color: o.color || INK,
    superScript: o.sup, subScript: o.sub });
  node.__ledger = parsed;
  return node;
}
function P(opts, runs) { for (const r of runs) if (r.__ledger) ledger.push(r.__ledger); return new Paragraph({ ...opts, children: runs }); }
function para(parts, o = {}) {
  const children = (Array.isArray(parts) ? parts : [parts]).map((p) => (typeof p === "string" ? run(p, o) : p));
  return () => P({ alignment: o.align || AlignmentType.JUSTIFIED, spacing: { before: o.before ?? 0, after: o.after ?? 120, line: 276 },
    keepNext: o.keepNext, numbering: o.numbering, indent: o.indent, shading: o.shading, border: o.border }, children);
}
const b = (t) => run(t, { bold: true });
const it = (t) => run(t, { italics: true });
const bullet = (parts) => para(parts, { numbering: { reference: "bullets", level: 0 }, after: 60, align: AlignmentType.LEFT });
const heading = (level, t) => () => { const r = new TextRun({ text: t }); r.__ledger = parseClaims(t); return P({ heading: level }, [r]); };
const h1 = (t) => heading(HeadingLevel.HEADING_1, t);
const h2 = (t) => heading(HeadingLevel.HEADING_2, t);
const eq = (parts, label) => () => {
  const runs = parts.map((p) => (typeof p === "string" ? run(p, { italics: false }) : run(p.sub ?? p.sup, { sub: p.sub !== undefined, sup: p.sup !== undefined })));
  if (label) runs.push(run(`      (${label})`, { color: MUTED }));
  return P({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 120 }, keepNext: false }, runs);
};

const TABLES = ["matrix", "criteria", "protocol", "main", "spread", "intervals", "sensitivity", "selection",
  "pc_recall", "pc_precision", "pc_f1", "minority", "blackgrass", "confusions", "changes", "persistent", "dynamics", "esplit", "realised",
  "verification", "backup", "allruns", "files"];
const FIGURES = ["main", "dist", "paired", "seedsets", "loo", "heat", "delta", "minority", "bg", "cm", "persist", "curves", "dyn", "mixing"];
const FIGFILE = { main: "fig29_p4_main_results", dist: "fig30_p4_distributions", paired: "fig31_p4_paired_intervals", seedsets: "fig32_p4_seed_sets",
  loo: "fig33_p4_leave_one_out", heat: "fig34_p4_per_class_heatmap", delta: "fig35_p4_per_class_delta", minority: "fig36_p4_minority_recall",
  bg: "fig37_p4_black_grass", cm: "fig38_p4_confusion_matrices", curves: "fig39_p4_learning_curves", dyn: "fig40_p4_training_dynamics",
  mixing: "fig41_p4_realised_mixing", persist: "fig42_p4_persistent_errors" };
const T = (k) => { const i = TABLES.indexOf(k); if (i < 0) throw new Error(k); return `Table ${i + 1}`; };
const F = (k) => { const i = FIGURES.indexOf(k); if (i < 0) throw new Error(k); return `Figure ${i + 1}`; };
let tableNo = 0, figNo = 0;
function caption(kind, key, text, source) {
  return () => {
    const list = kind === "Table" ? TABLES : FIGURES;
    const n = kind === "Table" ? ++tableNo : ++figNo;
    if (list[n - 1] !== key) throw new Error(`${kind} ${n} is ${key}, expected ${list[n - 1]}`);
    const kids = [run(`${kind} ${n}. `, { bold: true, size: 19 }), run(text, { size: 19 })];
    if (source) kids.push(run(` Source: ${source}`, { size: 17, color: MUTED, italics: true }));
    return P({ alignment: AlignmentType.LEFT, spacing: { before: kind === "Table" ? 160 : 60, after: kind === "Table" ? 80 : 220 }, keepNext: kind === "Table" }, kids);
  };
}
const cellBorder = { style: BorderStyle.SINGLE, size: 4, color: RULE };
const noBorder = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
function table(header, rows, widths, o = {}) {
  return () => {
    const total = widths.reduce((a, x) => a + x, 0);
    const w = widths.map((x) => Math.floor(x * CONTENT_W / total));
    w[w.length - 1] += CONTENT_W - w.reduce((a, x) => a + x, 0);
    const size = o.size || 17;
    const mk = (cells, isHead, rowIdx) => new TableRow({
      ...(isHead ? { tableHeader: true } : {}), cantSplit: true,
      children: cells.map((c, j) => new TableCell({
        width: { size: w[j], type: WidthType.DXA },
        shading: isHead ? { type: ShadingType.CLEAR, fill: HEAD_FILL, color: "auto" }
          : (o.highlight && o.highlight(rowIdx) ? { type: ShadingType.CLEAR, fill: HIGHLIGHT, color: "auto" } : undefined),
        margins: { top: 50, bottom: 50, left: 80, right: 80 },
        borders: { top: isHead ? cellBorder : noBorder, bottom: cellBorder, left: noBorder, right: noBorder },
        children: [P({ alignment: j === 0 || (o.leftCols || []).includes(j) ? AlignmentType.LEFT : AlignmentType.RIGHT },
          [run(String(c), { size, bold: isHead || (o.boldRow && o.boldRow(rowIdx)) })])],
      })),
    });
    return new Table({ width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: w,
      rows: [mk(header, true, -1), ...rows.map((r, k) => mk(r, false, k))] });
  };
}
function figure(key, widthPx = 620) {
  return () => {
    const name = FIGFILE[key];
    const buf = fs.readFileSync(path.join(FIG, `${name}.png`));
    const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20), width = Math.min(widthPx, 627);
    return new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
      children: [new ImageRun({ type: "png", data: buf, transformation: { width, height: Math.round(width * h / w) },
        altText: { title: name, description: `Figure ${name} from paper_assets/figures`, name } })] });
  };
}
const note = (parts) => para(parts, { shading: { type: ShadingType.CLEAR, fill: NOTE_FILL, color: "auto" }, before: 80, after: 160,
  border: { left: { style: BorderStyle.SINGLE, size: 18, color: "2A78D6", space: 6 } }, indent: { left: 120, right: 120 } });
const pageBreak = () => () => new Paragraph({ children: [new PageBreak()] });

// ------------------------------------------------------------------------------------------------ content helpers
const C = [];
const add = (...x) => C.push(...x);
const dm = (a, m) => N(`d|${a}|${m}|mean`, "p2");
const dsd = (a, m) => N(`d|${a}|${m}|sd`, "p2");
const pm = (a, m) => `${dm(a, m)} ± ${dsd(a, m)}`;
const iv = (a, m, st = "all_0-9") => N(`iv|${a}|${st}|${m}|mean_difference`, "s2raw");
const ci = (a, m, st = "all_0-9") => `[${N(`iv|${a}|${st}|${m}|ci95_low`, "s2raw")}, ${N(`iv|${a}|${st}|${m}|ci95_high`, "s2raw")}]`;
const up = (a, m, st = "all_0-9") => N(`iv|${a}|${st}|${m}|seeds_higher`, "i");
const dn = (a, m, st = "all_0-9") => N(`iv|${a}|${st}|${m}|seeds_lower`, "i");
const L = (a) => `${a}−${BASE(a)}`;
const NAME = { B0: "B0 baseline", A1: "A1 MixUp", A2: "A2 CutMix", C0: "C0 baseline", A3: "A3 MixUp", A4: "A4 CutMix" };
const LBL = (a) => `${NAME[a]} (${ARCH[MODEL(a)].label})`;
const LOO = (a) => N(`sens|${a}|val_macro_f1|mean_without_that_seed`, "s2raw");
const MLABEL = { val_accuracy: "Accuracy", val_macro_f1: "Macro-F1", val_balanced_accuracy: "Balanced accuracy", strict_accuracy: "Strict accuracy",
  strict_macro_f1: "Strict macro-F1", strict_balanced_accuracy: "Strict balanced accuracy", minority_recall: "Minority-class recall",
  black_grass_recall: "Black-grass recall", black_grass_precision: "Black-grass precision", black_grass_f1: "Black-grass F1" };
const frag = (a) => lookup(`fragile|${a}`) === 1;

// ---- title page
add(
  () => { const r = new TextRun({ text: "Plant Seedlings Classification", font: FONT, size: 52, bold: true, color: INK }); r.__ledger = parseClaims("Plant Seedlings Classification");
    return P({ spacing: { before: 2400, after: 200 }, alignment: AlignmentType.LEFT }, [r]); },
  () => { const t = "Phase 4 results: MixUp and CutMix on EfficientNet-B0 and ConvNeXt-Tiny with ten seeds per configuration";
    const r = new TextRun({ text: t, font: FONT, size: 30, color: MUTED }); r.__ledger = parseClaims(t); return P({ spacing: { after: 480 }, alignment: AlignmentType.LEFT }, [r]); },
  para([b("Project: "), run("FAU Machine Learning Challenge (Master's programme), Kaggle competition “Plant Seedlings Classification”")], { align: AlignmentType.LEFT, after: 60 }),
  para([b("Report date: "), run("7 December 2026")], { align: AlignmentType.LEFT, after: 60 }),
  para([b("Evidence base: "), run("60 training runs: 40 new MixUp / CutMix runs (two Kaggle notebooks, version 3 of each) and the 20 baseline runs of Phase 2, Phase 3 and the Phase 3 extension, backed up locally with SHA-256 manifests and independently re-computed (results/phase4/verification/)")], { align: AlignmentType.LEFT, after: 360 }),
  note([b("Scope of the reported numbers. "), run(`All performance figures are `), b("validation"), run(` results on the pinned grouped split v2d (${N("split|val", "i")} validation images; strict subset 896). The same validation set selected the checkpoints and, in Phase 2, the learning rates. The study compares `), b("two specific fixed configurations"), run(" of MixUp and CutMix with the unmixed baselines; it does not tune the methods and makes no statement about the methods in general. No predictions for the Kaggle test set have been submitted, no independent test result exists, and no statistical significance is claimed.")]),
  pageBreak(),
  () => P({ spacing: { after: 120 } }, [run("Contents", { bold: true, size: 28 })]),
  () => new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  para([it("If the table of contents is empty, update the field in Word (right-click → Update Field).")], { after: 0, align: AlignmentType.LEFT }),
  pageBreak(),
);

// ---- summary
add(h1("Summary"),
  para(`MixUp and CutMix were each applied with one fixed parameter setting to EfficientNet-B0 and ConvNeXt-Tiny and compared with the unmixed baselines B0 and C0 over ten seeds per configuration (${N("ver|passed", "c")} of ${N("ver|total", "c")} independent verification checks passed). The selection rule, fixed before any run, selected CutMix (A2) for EfficientNet-B0 and kept the baseline C0 for ConvNeXt-Tiny.`),
  bullet([b("EfficientNet-B0, CutMix (A2). "), run(`Macro-F1 ${pm("A2", "val_macro_f1")} % against ${pm("B0", "val_macro_f1")} % for B0: a mean paired difference of ${iv("A2", "val_macro_f1")} points ${ci("A2", "val_macro_f1")}, higher than B0 in ${up("A2", "val_macro_f1")} of 10 seeds. The gain stays at least ${N("sens|A2|val_macro_f1|leave_one_out_min", "s2raw")} points when any single seed is left out, so A2 is not flagged as fragile. Minority-class recall rose from ${dm("B0", "minority_recall")} % to ${dm("A2", "minority_recall")} %.`)]),
  bullet([b("EfficientNet-B0, MixUp (A1). "), run(`Mean macro-F1 difference ${iv("A1", "val_macro_f1")} points ${ci("A1", "val_macro_f1")}, higher in ${up("A1", "val_macro_f1")} of 10 seeds. A1 meets all four thresholds, but only just (${iv("A1", "val_macro_f1")} against the threshold of 0.25 points), and it is flagged fragile: without the most influential seed (seed 9, where the baseline B0 was weak) the mean difference is ${LOO("A1")} points.`)]),
  bullet([b("ConvNeXt-Tiny. "), run(`Both methods improved the macro-F1 mean slightly (A3 MixUp ${iv("A3", "val_macro_f1")} points ${ci("A3", "val_macro_f1")}, higher in ${up("A3", "val_macro_f1")} of 10 seeds; A4 CutMix ${iv("A4", "val_macro_f1")} points ${ci("A4", "val_macro_f1")}, ${up("A4", "val_macro_f1")} of 10), but below the pre-defined threshold of 0.25 points. The rule therefore keeps C0. The intervals exclude zero; they describe training variability on one validation split and are not a significance statement.`)]),
  bullet([b("Training length. "), run(`There is no sign that the mixing methods needed more epochs than the baselines within the fixed budget of 30 epochs: ${N("tr|A3|runs_best_in_last_3_epochs", "i")} and ${N("tr|A4|runs_best_in_last_3_epochs", "i")} of 10 ConvNeXt runs and ${N("tr|A2|runs_best_in_last_3_epochs", "i")} of 10 for A2 had their best epoch in the last three epochs, against ${N("tr|B0|runs_best_in_last_3_epochs", "i")} of 10 for the baseline B0. Early stopping ended ${N("tr|A2|runs_ended_before_epoch_30", "i")} of 10 A2 runs and ${N("tr|B0|runs_ended_before_epoch_30", "i")} of 10 B0 runs before epoch 30, and ${N("tr|A4|runs_ended_before_epoch_30", "i")} of 10 A4 runs and ${N("tr|C0|runs_ended_before_epoch_30", "i")} of 10 C0 runs.`)]),
  bullet([b("Errors. "), run(`${N("err|images", "i")} of ${N("split|val", "i")} validation images were misclassified by at least one of the 60 runs; ${N("err|all", "i")} by all 60. The Black-grass / Loose Silky-bent pair accounts for ${N("cm|B0|bg_lsb_pair_errors", "i")} of ${N("cm|B0|total_errors_10_seeds", "i")} errors of B0 over ten seeds and ${N("cm|A2|bg_lsb_pair_errors", "i")} of ${N("cm|A2|total_errors_10_seeds", "i")} of A2.`)]),
);

// ---- 1
add(h1("1  Purpose and design"),
  para([run("Research question: "), b("Does regularisation by mixing training examples (MixUp or CutMix) improve validation performance, minority-class recognition and stability across seeds beyond the unmixed baselines of EfficientNet-B0 and ConvNeXt-Tiny?")]),
  para("Phase 4 starts the augmentation and regularisation block of the project. This report covers only MixUp and CutMix; Label Smoothing, Dropout and Weight Decay are not part of it and were not started. The two baselines B0 (EfficientNet-B0) and C0 (ConvNeXt-Tiny) are the unbalanced baselines of Phase 2, kept in Phase 3 because none of the class-balancing variants met the selection rule. Their 20 runs (seeds 0–9 each) are reused without re-training."),
  para(`The design crosses two architectures with two mixing methods, each with exactly one fixed parameter setting (${T("matrix")}). Every configuration has seeds 0–9, so each method run is compared with the baseline run of the same architecture and seed. The mixing parameters were fixed before any run and were not tuned on the validation data; they were not varied between architectures.`),
  caption("Table", "matrix", "Experiment matrix: six configurations, 60 runs.", "configs/phase4/; results/kaggle_backup/, results/kaggle_backup_phase3_extension/, results/kaggle_backup_phase4/."),
  table(["Arm", "Architecture", "Treatment", "Parameters", "Learning rate", "Runs"],
    ARMS.map((a) => [a, ARCH[MODEL(a)].label, METH[a] === "none" ? "none (baseline, reused)" : METH[a],
      { B0: "–", C0: "–", A1: "α = 0.2, p = 1.0", A3: "α = 0.2, p = 1.0", A2: "α = 1.0, p = 0.5", A4: "α = 1.0, p = 0.5" }[a],
      MODEL(a) === "efficientnet_b0" ? "1e-3" : "1e-4", "10 (seeds 0–9)"]),
    [600, 1700, 2000, 1900, 1200, 1500], { leftCols: [1, 2, 3], size: 16 }),
  h2("1.1  Terminology: MixUp and CutMix"),
  para("Both methods build a training example from two images x_i and x_j of the same batch with labels y_i and y_j. They differ in how the images are combined and in what λ means."),
  bullet([b("MixUp "), run("(Zhang et al., 2018) interpolates pixel values: the mixed image is a convex combination of the two images, with mixing coefficient λ drawn from a Beta(α, α) distribution. Every pixel of the result is a weighted average of the two source pixels.")]),
  bullet([b("CutMix "), run("(Yun et al., 2019) replaces a patch: a rectangle of the first image is replaced by the same rectangle of the second image; no pixel is blended. The rectangle has side lengths √(1 − λ) times the image sides at a uniformly drawn centre and is clipped at the image border; λ is then reset to the exact fraction of pixels that were kept, so 1 − λ is the fraction of pixels replaced.")]),
  eq(["x̃ = λ · x", { sub: "i" }, " + (1 − λ) · x", { sub: "j" }, "   (MixUp, pixel values)"], "1"),
  eq(["x̃ = M ⊙ x", { sub: "i" }, " + (1 − M) ⊙ x", { sub: "j" }, "   (CutMix, binary patch mask M with mean λ)"], "2"),
  eq(["L = λ · CE(z, y", { sub: "i" }, ") + (1 − λ) · CE(z, y", { sub: "j" }, ")"], "3"),
  para("In both methods the loss is the soft-target cross-entropy of equation (3), computed from float32 logits; it equals the λ-weighted sum of the two hard-label losses. λ is an interpolation weight for MixUp and the kept-area fraction for CutMix, so equal λ values do not mean equal image change: for MixUp every pixel is altered, for CutMix only the patch."),
  h2("1.2  Fixed parameters"),
  para(`MixUp uses α = 0.2 and is applied to every batch (p = 1.0). With these values the smaller of λ and 1 − λ has an expected size of about 0.10, so most mixed images are dominated by one source image. CutMix uses α = 1.0 (λ uniform on [0, 1]) and is applied to half of the batches (p = 0.5); with probability 0.5 a batch is left unmixed. The CutMix probability of 0.5 is a documented design choice of this project, not a value taken from the original paper's text. The value α = 0.2 for MixUp lies in the range 0.1–0.4 that Zhang et al. report as beneficial on ImageNet, and α = 1.0 for CutMix is the value of Yun et al. The realised statistics of all 40 runs are given in Section 6.`),
  h2("1.3  Decision rule, fixed before the runs"),
  para(`The selection rule (configs/phase4/selection_criteria.yaml, SHA-256 84a99381…fe) is that of the extended ten-seed Phase 3 analysis, unchanged (${T("criteria")}). A method qualifies if all four thresholds hold; the qualifying method with the larger mean macro-F1 gain is selected, and the baseline is kept if none qualifies. Added to the plan, but not part of the rule, are the median difference, the leave-one-seed-out range and a fragility flag: a qualifying method is flagged fragile if its mean macro-F1 gain falls below the threshold when any single seed is left out.`),
  caption("Table", "criteria", "Selection criteria applied to each method against the baseline of the same architecture (paired differences over ten seeds).", "configs/phase4/selection_criteria.yaml."),
  table(["Criterion", "Threshold", "Reading"], [
    ["Mean macro-F1 gain", "≥ 0.25 points", "mean over seeds of (method − baseline)"],
    ["Positive seeds", "≥ 7 of 10", "seeds with method macro-F1 above baseline"],
    ["Accuracy guard", "≥ −0.5 points", "mean accuracy difference must not fall by more than 0.5 points"],
    ["Strict-subset guard", "≥ 0", "mean macro-F1 difference on the 896 strict validation images not negative"],
    ["Fragility flag (added)", "leave-one-out < 0.25 points", "qualifying method whose gain depends on a single seed"],
  ], [2400, 2200, 4800], { leftCols: [1, 2], size: 16 }),
);

// ---- 2
add(h1("2  Implementation and controls"),
  para(`Data, split, architectures, optimiser, schedule, augmentation, early stopping and checkpoint selection are those of the baselines (${T("protocol")}); the only change in a method run is that the training batches are mixed. The pinned grouped split v2d has ${N("split|train", "c")} training and ${N("split|val", "i")} validation images in 12 classes; near-duplicate groups do not cross the split.`),
  caption("Table", "protocol", "Training settings, identical for all runs apart from the mixing of the training batches.", "configs/phase4/*.yaml; configs/phase3/reference/*.yaml."),
  table(["Setting", "Value"], [
    ["Pretrained weights", "ImageNet-1k: timm efficientnet_b0.ra_in1k; convnext_tiny.fb_in1k"],
    ["Input and augmentation", "224 × 224; random resized crop (scale 0.6–1.0), flips, rotation up to 180°, colour jitter 0.1 (applied before mixing)"],
    ["Optimiser and schedule", "AdamW, weight decay 1e-4, cosine schedule over 30 epochs; learning rate 1e-3 (EfficientNet-B0), 1e-4 (ConvNeXt-Tiny)"],
    ["Batch, precision", "batch size 32, automatic mixed precision, no label smoothing, no class balancing"],
    ["Early stopping", "validation macro-F1, patience 7; the best checkpoint is evaluated"],
    ["Validation", "unmixed, sequential, unweighted cross-entropy; identical for all arms"],
    ["Mixing", "per batch: one decision (p), one λ, one random partner permutation; CutMix box clipped, λ re-set to the kept-pixel fraction"],
  ], [2400, 7000], { leftCols: [1], size: 16 }),
  h2("2.1  What was controlled"),
  bullet([b("Baseline equivalence. "), run("A method run sees the same images, the same augmentation and the same initialisation as the baseline run of the same seed. The mixing decisions use their own random generator (NumPy default_rng with seed + 200017), independent of the global, loader and augmentation random streams. With mixing probability zero the new code reproduces the baseline bit for bit: history, predictions and all model weights were identical in the preparation tests, including negative controls.")]),
  bullet([b("Loss. "), run("Mixed batches use the soft-target cross-entropy of equation (3) in float32; unmixed batches use the unchanged baseline criterion on hard labels. Training loss and training accuracy of mixed batches are not comparable with the baselines (training accuracy of a mixed batch is λ-weighted); validation metrics, early stopping and checkpoint selection are unchanged.")]),
  bullet([b("Tests. "), run(`The new code was covered by unit tests (the project test suite passed in both Kaggle sessions), a mutation test of the test suite (every one of 28 deliberately injected faults was detected) and a full-pipeline rehearsal on a stand-in tree.`)]),
  bullet([b("Start gates. "), run(`Each notebook ran its gates on the real GPU before any training: library and GPU identity, resolved configurations equal to the baseline configuration except for the seed and the mixing section, pretrained weights equal to the recorded commit and SHA-256, re-evaluation of the three original baseline checkpoints (no label of 950 differed), and 28 pre-flight checks that compare a mixed batch and its loss and gradient with an independent re-implementation. The gates took ${N("kag|efficientnet_b0|gate_minutes", "f1")} and ${N("kag|convnext_tiny|gate_minutes", "f1")} minutes.`)]),
  h2("2.2  Execution and one corrected launch"),
  para(`Both notebooks were run as private Kaggle notebooks on one NVIDIA Tesla T4 per run with the library versions of the baselines (Python 3.13.16, torch 2.11.0+cu130, timm 1.0.30). The first ConvNeXt-Tiny launch (version 1) stopped at the real-GPU pre-flight, before any training: the tolerance for the baseline-criterion path under float16 autocast had been specified as 1e-5 instead of the 2e-3 used for the same computation in Phase 3. The pre-flight was corrected (the float32 check stays at 1e-5; the autocast step uses 2e-3), both notebooks were rebuilt and re-tested, and the corrected versions were launched. After several versions had been cancelled in the Kaggle queue, which delayed the start by several hours without computation, version 3 of each notebook produced all results; the cancelled and failed versions produced no result files and are not part of the evidence. The two sessions ran concurrently (EfficientNet-B0 ${N("kag|efficientnet_b0|session_hours", "f2")} h, ConvNeXt-Tiny ${N("kag|convnext_tiny|session_hours", "f2")} h) with no failed or repeated run.`),
  note([b("Comparison across sessions. "), run("The baselines come from earlier sessions (seeds 0–2: Phase 2; seeds 3–9: the Phase 3 extension), the method runs from the Phase 4 sessions. All sessions used the same GPU type and library versions; the baseline checkpoints re-evaluated in the Phase 4 sessions reproduced their saved labels exactly. Differences between sessions that are not visible in these checks cannot be excluded.")]),
);

// ---- 3
add(h1("3  Statistical methods"),
  para("Metrics are computed from the saved predictions of the best checkpoint of each run: accuracy, macro-F1, balanced accuracy (mean per-class recall), the same three on the strict subset, mean recall of the seven minority classes, per-class precision, recall and F1, and the counts of Black-grass predicted as Loose Silky-bent and the reverse. For every configuration and metric the mean, sample standard deviation (n − 1), median, minimum and maximum over the ten seeds are reported."),
  para("Each method is compared with the baseline of the same architecture by paired differences per seed. For the mean difference d̄ with sample standard deviation s over n seeds the 95 % interval is"),
  eq(["d̄ ± t(0.975, n − 1) · s / √n"], "4"),
  para("The interval assumes independent, approximately normal paired differences, which cannot be checked reliably with ten seeds. A seed changes the head initialisation, the data order, the augmentation, the mixing decisions and non-deterministic GPU operations. The split and the validation images are fixed, so the interval describes training variability on this validation set only; it says nothing about new images or a test population. The intervals are not adjusted for the number of metrics and configurations compared, and no hypothesis test is carried out. An interval that excludes zero is reported as an observation, not as statistical significance. The leave-one-seed-out sensitivity recomputes the mean difference ten times, each time without one seed."),
);

// ---- 4 results
const mainRows = ARMS.map((a) => [LBL(a), pm(a, "val_accuracy"), pm(a, "val_macro_f1"), pm(a, "val_balanced_accuracy"), pm(a, "strict_macro_f1"), pm(a, "minority_recall"), pm(a, "black_grass_f1")]);
add(h1("4  Results"),
  h2("4.1  Overall performance of the six configurations"),
  para(`${T("main")} gives mean ± standard deviation over ten seeds. ConvNeXt-Tiny with CutMix (A4) and with MixUp (A3) and the EfficientNet-B0 CutMix (A2) have the highest mean macro-F1 (${dm("A3", "val_macro_f1")} %, ${dm("A4", "val_macro_f1")} % and ${dm("A2", "val_macro_f1")} %), followed by C0 (${dm("C0", "val_macro_f1")} %), A1 (${dm("A1", "val_macro_f1")} %) and B0 (${dm("B0", "val_macro_f1")} %). The spread over seeds is smallest for the ConvNeXt-Tiny configurations (SD ${dsd("C0", "val_macro_f1")}, ${dsd("A3", "val_macro_f1")} and ${dsd("A4", "val_macro_f1")} points) and largest for B0 (${dsd("B0", "val_macro_f1")}); both mixing methods have a smaller SD than B0 on EfficientNet-B0 (A1 ${dsd("A1", "val_macro_f1")}, A2 ${dsd("A2", "val_macro_f1")}).`),
  caption("Table", "main", "Mean ± SD over ten seeds (percent), validation split. The selected configuration is A2; the kept baseline for ConvNeXt-Tiny is C0.", "paper_assets/tables/table34_p4_summary_by_arm.csv, table48_p4_paper_main.csv."),
  table(["Configuration", "Accuracy", "Macro-F1", "Balanced acc.", "Strict macro-F1", "Minority recall", "Black-grass F1"], mainRows,
    [2300, 1400, 1400, 1400, 1400, 1400, 1400], { size: 14, highlight: (i) => i === 2 || i === 3 }),
  caption("Table", "spread", "Spread of macro-F1 and accuracy over ten seeds (percent): median, minimum and maximum.", "paper_assets/tables/table34_p4_summary_by_arm.csv."),
  table(["Configuration", "Macro-F1 median", "min", "max", "Accuracy median", "min", "max"],
    ARMS.map((a) => [LBL(a), ...["val_macro_f1", "val_accuracy"].flatMap((m) => ["median", "min", "max"].map((s) => N(`d|${a}|${m}|${s}`, "p2")))]),
    [2600, 1300, 1000, 1000, 1300, 1000, 1000], { size: 15 }),
  figure("main"), caption("Figure", "main", "Macro-F1, accuracy and minority-class recall of all six configurations: mean ± SD and the ten seeds.", "paper_assets/figures/fig29_p4_main_results.*."),
  figure("dist"), caption("Figure", "dist", "Distributions of macro-F1 and accuracy over ten seeds.", "paper_assets/figures/fig30_p4_distributions.*."),

  h2("4.2  Paired differences to the baseline"),
  para(`${T("intervals")} gives the mean paired macro-F1 difference with its 95 % interval for the ten seeds and, separately, for seeds 0–2 (baselines from Phase 2) and seeds 3–9 (baselines from the Phase 3 extension). A2 improved on B0 in ${up("A2", "val_macro_f1")} of 10 seeds (${iv("A2", "val_macro_f1")} points ${ci("A2", "val_macro_f1")}); the interval excludes zero in both seed sets. A1 improved in ${up("A1", "val_macro_f1")} of 10 seeds with a mean of ${iv("A1", "val_macro_f1")} points, but its interval ${ci("A1", "val_macro_f1")} includes zero; in seeds 3–9 alone the mean is ${iv("A1", "val_macro_f1", "new_3-9")} points ${ci("A1", "val_macro_f1", "new_3-9")} and A1 is below B0 in ${dn("A1", "val_macro_f1", "new_3-9")} of 7 seeds. On ConvNeXt-Tiny both methods are above C0 on average by ${iv("A3", "val_macro_f1")} (A3) and ${iv("A4", "val_macro_f1")} (A4) points, in ${up("A3", "val_macro_f1")} and ${up("A4", "val_macro_f1")} of 10 seeds, with intervals ${ci("A3", "val_macro_f1")} and ${ci("A4", "val_macro_f1")} that exclude zero but are small in size: ${iv("A3", "val_accuracy")} and ${iv("A4", "val_accuracy")} points of accuracy correspond to about one to two validation images out of ${N("split|val", "i")}.`),
  caption("Table", "intervals", "Paired macro-F1 difference to the baseline (percentage points) with 95 % interval and seeds higher / lower, by seed set.", "paper_assets/tables/table36_p4_intervals_by_seed_set.csv."),
  table(["Comparison", "Seeds", "Mean difference", "95 % interval", "Higher", "Lower"],
    NEW.flatMap((a) => ["original_0-2", "new_3-9", "all_0-9"].map((st) => [L(a), st === "original_0-2" ? "0–2" : st === "new_3-9" ? "3–9" : "0–9",
      iv(a, "val_macro_f1", st), ci(a, "val_macro_f1", st), up(a, "val_macro_f1", st), dn(a, "val_macro_f1", st)])),
    [1500, 900, 1700, 2200, 1000, 1000], { size: 16, leftCols: [], boldRow: (i) => i % 3 === 2 }),
  figure("paired"), caption("Figure", "paired", "Paired differences to the baseline for six metrics: single seeds, mean and 95 % interval.", "paper_assets/figures/fig31_p4_paired_intervals.*."),
  figure("seedsets"), caption("Figure", "seedsets", "Mean paired macro-F1 differences with 95 % intervals for seeds 0–2, 3–9 and 0–9.", "paper_assets/figures/fig32_p4_seed_sets.*."),

  h2("4.3  Sensitivity to single seeds and fragility"),
  para(`The mean difference of A1 is carried by one seed. For all four comparisons seed 9 has the largest influence on the mean macro-F1 difference: for A1 the macro-F1 difference of that seed is ${N("sens|A1|val_macro_f1|difference_of_that_seed", "s2raw")} points (B0 seed 9 was the weakest run of its configuration), while the median difference over the ten seeds is only ${N("sens|A1|val_macro_f1|median_difference", "s2raw")} points. Without seed 9 the mean falls to ${LOO("A1")} points, below the threshold of 0.25 points; A1 is therefore flagged fragile (${T("sensitivity")}). For A2 the mean stays between ${N("sens|A2|val_macro_f1|leave_one_out_min", "s2raw")} and ${N("sens|A2|val_macro_f1|leave_one_out_max", "s2raw")} points whichever seed is left out. For ConvNeXt-Tiny the means vary little (A3 from ${N("sens|A3|val_macro_f1|leave_one_out_min", "s2raw")} to ${N("sens|A3|val_macro_f1|leave_one_out_max", "s2raw")}, A4 from ${N("sens|A4|val_macro_f1|leave_one_out_min", "s2raw")} to ${N("sens|A4|val_macro_f1|leave_one_out_max", "s2raw")} points), all below the threshold.`),
  caption("Table", "sensitivity", "Leave-one-seed-out sensitivity of the paired macro-F1 difference (percentage points).", "paper_assets/tables/table37_p4_sensitivity.csv."),
  table(["Comparison", "Mean", "Median", "Leave-one-out min", "Leave-one-out max", "Most influential seed", "Mean without it", "Fragile"],
    NEW.map((a) => [L(a), N(`sens|${a}|val_macro_f1|mean_difference`, "s2raw"), N(`sens|${a}|val_macro_f1|median_difference`, "s2raw"),
      N(`sens|${a}|val_macro_f1|leave_one_out_min`, "s2raw"), N(`sens|${a}|val_macro_f1|leave_one_out_max`, "s2raw"),
      N(`sens|${a}|val_macro_f1|most_influential_seed`, "i"), N(`sens|${a}|val_macro_f1|mean_without_that_seed`, "s2raw"),
      frag(a) ? "yes" : "no"]),
    [1300, 1000, 1000, 1300, 1300, 1300, 1300, 900], { size: 15 }),
  figure("loo"), caption("Figure", "loo", "Mean, median and leave-one-seed-out range of the paired macro-F1 differences.", "paper_assets/figures/fig33_p4_leave_one_out.*."),

  h2("4.4  Selection decisions by the pre-defined rule"),
  para(`${T("selection")} applies the rule criterion by criterion. A1 and A2 both qualify on EfficientNet-B0; A2 has the larger mean macro-F1 gain (${N("sel|A2|mean_gain", "s2")} against ${N("sel|A1|mean_gain", "s2")} points) and is selected. A1 qualifies narrowly and is flagged fragile. On ConvNeXt-Tiny neither method reaches the mean-gain threshold (A3 ${N("sel|A3|mean_gain", "s2")}, A4 ${N("sel|A4|mean_gain", "s2")} points, threshold 0.25), although the other three criteria are met, so the baseline C0 is kept. The decision for ConvNeXt-Tiny rests entirely on the pre-defined size threshold: both differences are positive on average and consistent across seeds, but small.`),
  caption("Table", "selection", "Criterion values of each method; A1 and A2 qualify. Mean gain and guards in points, positive seeds out of ten.", "paper_assets/tables/table38_p4_selection.csv."),
  table(["Comparison", "Mean gain", "Positive seeds", "Accuracy guard", "Strict guard", "Qualifies", "Fragile", "Selected"],
    NEW.map((a) => [L(a), N(`sel|${a}|mean_gain`, "s2"), N(`sel|${a}|positive_seeds`, "i"), N(`sel|${a}|accuracy_guard`, "s2"), N(`sel|${a}|strict_guard`, "s2"),
      ["A1", "A2"].includes(a) ? "yes" : "no", frag(a) ? "yes" : "no", a === "A2" ? "A2 (CutMix)" : ["A1"].includes(a) ? "–" : "none (keep baseline)"]),
    [1300, 1100, 1100, 1200, 1100, 1000, 900, 1900], { size: 15, highlight: (i) => i < 2, leftCols: [7] }),

  h2("4.5  Per-class results"),
  para(`${T("pc_recall")}, ${T("pc_precision")} and ${T("pc_f1")} give per-class recall, precision and F1 (mean over ten seeds, percent). Most classes reach at least 98 % recall in every configuration; the exceptions are Black-grass, Cleavers, Loose Silky-bent, Maize and Shepherds Purse. The largest change of a per-class F1 against the baseline is that of Black-grass. ${F("heat")} shows the same information as a heatmap and ${F("delta")} the change against the baseline.`),
  ...["recall", "precision", "f1"].flatMap((q) => [
    caption("Table", `pc_${q}`, `Per-class ${q === "f1" ? "F1" : q} (mean over ten seeds, percent). * minority class.`, "paper_assets/tables/table39_p4_per_class.csv."),
    table(["Class", ...ARMS], CLASSES.map((c) => [c + (T9.find((r) => r.class === c).minority_class === "True" ? " *" : ""), ...ARMS.map((a) => N(`pc|${a}|${c}|${q}|mean`, "p1"))]),
      [2400, 1000, 1000, 1000, 1000, 1000, 1000], { size: 15 }),
  ]),
  figure("heat", 560), caption("Figure", "heat", "Per-class recall and F1, mean over ten seeds.", "paper_assets/figures/fig34_p4_per_class_heatmap.*."),
  figure("delta", 600), caption("Figure", "delta", "Change of per-class precision, recall and F1 against the baseline.", "paper_assets/figures/fig35_p4_per_class_delta.*."),

  h2("4.6  Minority classes and the Black-grass / Loose Silky-bent confusion"),
  para(`Of the twelve classes, seven lie below the mean training class size and are called minority classes (marked * in the per-class tables). The mean recall of these seven classes rose with A2 (${dm("B0", "minority_recall")} % to ${dm("A2", "minority_recall")} %) and, less, with A1 (${dm("A1", "minority_recall")} %); on ConvNeXt-Tiny it was ${dm("C0", "minority_recall")} % for C0, ${dm("A3", "minority_recall")} % for A3 and ${dm("A4", "minority_recall")} % for A4, i.e. practically unchanged (${T("minority")}). The paired difference of A3 is ${iv("A3", "minority_recall")} points ${ci("A3", "minority_recall")}, that of A4 ${iv("A4", "minority_recall")} points ${ci("A4", "minority_recall")}.`),
  caption("Table", "minority", "Mean recall of the seven minority classes over ten seeds (percent) and paired difference to the baseline (points, 95 % interval).", "paper_assets/tables/table40_p4_minority_recall.csv, table36_p4_intervals_by_seed_set.csv."),
  table(["Class", ...ARMS], [...CLASSES.filter((c) => T9.find((r) => r.class === c).minority_class === "True").map((c) => [c, ...ARMS.map((a) => N(`pc|${a}|${c}|recall|mean`, "p1"))]),
    ["Mean of the seven", ...ARMS.map((a) => dm(a, "minority_recall"))],
    ["Difference to baseline", "–", `${iv("A1", "minority_recall")} ${ci("A1", "minority_recall")}`, `${iv("A2", "minority_recall")} ${ci("A2", "minority_recall")}`, "–", `${iv("A3", "minority_recall")} ${ci("A3", "minority_recall")}`, `${iv("A4", "minority_recall")} ${ci("A4", "minority_recall")}`]],
    [2000, 900, 1500, 1500, 900, 1500, 1500], { size: 14, boldRow: (i) => i >= 7 }),
  figure("minority"), caption("Figure", "minority", "Recall of the seven minority classes, mean ± SD over ten seeds.", "paper_assets/figures/fig36_p4_minority_recall.*."),
  para(`Black-grass and Loose Silky-bent remain the dominant confusion in every configuration (${T("confusions")}). Summed over ten seeds, the pair accounts for ${N("cm|B0|bg_lsb_pair_errors", "i")} of ${N("cm|B0|total_errors_10_seeds", "i")} errors of B0 and ${N("cm|C0|bg_lsb_pair_errors", "i")} of ${N("cm|C0|total_errors_10_seeds", "i")} of C0. CutMix on EfficientNet-B0 reduced Black-grass images predicted as Loose Silky-bent (mean ${N("d|A2|bg_as_lsb|mean", "f1")} images per run against ${N("d|B0|bg_as_lsb|mean", "f1")}) and, more clearly, the reverse error (${N("d|A2|lsb_as_bg|mean", "f1")} against ${N("d|B0|lsb_as_bg|mean", "f1")}), and Black-grass F1 rose from ${dm("B0", "black_grass_f1")} % to ${dm("A2", "black_grass_f1")} % (${iv("A2", "black_grass_f1")} points ${ci("A2", "black_grass_f1")}). On ConvNeXt-Tiny Black-grass F1 changed by ${iv("A3", "black_grass_f1")} points for A3 ${ci("A3", "black_grass_f1")} and by ${iv("A4", "black_grass_f1")} points for A4 ${ci("A4", "black_grass_f1")}: MixUp raised the Black-grass precision (${dm("A3", "black_grass_precision")} % against ${dm("C0", "black_grass_precision")} %) and lowered Black-grass recall (${dm("A3", "black_grass_recall")} % against ${dm("C0", "black_grass_recall")} %).`),
  caption("Table", "blackgrass", "Black-grass metrics (mean ± SD over ten seeds, percent) and the two directions of the grass confusion (images per run, mean).", "paper_assets/tables/table34_p4_summary_by_arm.csv."),
  table(["Configuration", "Recall", "Precision", "F1", "Black-grass → Loose Silky-bent", "Loose Silky-bent → Black-grass"],
    ARMS.map((a) => [LBL(a), pm(a, "black_grass_recall"), pm(a, "black_grass_precision"), pm(a, "black_grass_f1"), N(`d|${a}|bg_as_lsb|mean`, "f1"), N(`d|${a}|lsb_as_bg|mean`, "f1")]),
    [2200, 1600, 1600, 1600, 1300, 1300], { size: 14 }),
  caption("Table", "confusions", "Errors summed over ten seeds: all errors, errors between Black-grass and Loose Silky-bent, and the two directions.", "paper_assets/tables/table41_p4_confusions.csv."),
  table(["Configuration", "All errors", "Black-grass ↔ Loose Silky-bent", "Black-grass → Loose Silky-bent", "Loose Silky-bent → Black-grass"],
    ARMS.map((a) => [LBL(a), N(`cm|${a}|total_errors_10_seeds`, "i"), N(`cm|${a}|bg_lsb_pair_errors`, "i"), N(`cmp|${a}|${BG}|${LSB}`, "i"), N(`cmp|${a}|${LSB}|${BG}`, "i")]),
    [2800, 1300, 2000, 2000, 2000], { size: 15 }),
  figure("bg"), caption("Figure", "bg", "Black-grass recall, precision, F1 and the two directions of confusion with Loose Silky-bent.", "paper_assets/figures/fig37_p4_black_grass.*."),
  figure("cm", 600), caption("Figure", "cm", "Confusion matrices summed over ten seeds.", "paper_assets/figures/fig38_p4_confusion_matrices.*."),

  h2("4.7  Image-level changes and persistent errors"),
  para(`A method changes the prediction of only a small number of the ${N("split|val", "i")} validation images. Summed over the ten seeds, A2 fixed ${N("chg|A2|fixed", "i")} and broke ${N("chg|A2|broken", "i")} images relative to B0 (net ${N("chg|A2|net", "si")}); A1 fixed ${N("chg|A1|fixed", "i")} and broke ${N("chg|A1|broken", "i")} (net ${N("chg|A1|net", "si")}); on ConvNeXt-Tiny A3 fixed ${N("chg|A3|fixed", "i")} and broke ${N("chg|A3|broken", "i")} (net ${N("chg|A3|net", "si")}) and A4 fixed ${N("chg|A4|fixed", "i")} and broke ${N("chg|A4|broken", "i")} (net ${N("chg|A4|net", "si")}) relative to C0 (${T("changes")}). Gains are the small difference of two larger and mostly cancelling sets.`),
  caption("Table", "changes", "Validation images fixed and broken by each method relative to its baseline, summed over ten seeds.", "paper_assets/tables/table42_p4_image_changes.csv."),
  table(["Comparison", "Fixed", "Broken", "Net", "Prediction changed"],
    NEW.map((a) => [L(a), N(`chg|${a}|fixed`, "i"), N(`chg|${a}|broken`, "i"), N(`chg|${a}|net`, "si"), N(`chg|${a}|prediction_changed`, "i")]), [2200, 1400, 1400, 1400, 2000], { size: 16 }),
  para(`${N("err|images", "i")} validation images were misclassified by at least one of the 60 runs, ${N("err|once", "i")} of them by exactly one run, and ${N("err|all", "i")} by all 60. ${N("err|atleast30", "i")} images were misclassified by at least 30 of the 60 runs. The images of the two grasses account for ${N("err|grass_images", "i")} of the ${N("err|images", "i")} images and ${N("err|grass_errors", "i")} of the ${N("err|errors", "c")} errors. These persistent errors are not removed by either mixing method: they are the images that no configuration classifies correctly (${T("persistent")}).`),
  caption("Table", "persistent", "Misclassified validation images and their persistence, and errors per configuration over ten seeds.", "paper_assets/tables/table43_p4_error_images.csv."),
  table(["Measure", "Count"], [
    ["Images misclassified by at least one run", N("err|images", "i")], ["…by exactly one run", N("err|once", "i")], ["…by at least 30 of 60 runs", N("err|atleast30", "i")],
    ["…by all 60 runs", N("err|all", "i")], ["Total errors of all 60 runs", N("err|errors", "c")],
    ...ARMS.map((a) => [`Errors of ${a} over ten seeds`, N(`err|arm|${a}`, "i")]),
  ], [5200, 1800], { size: 16 }),
  figure("persist"), caption("Figure", "persist", "How often each validation image is misclassified across the 60 runs, and the most frequently misclassified images.", "paper_assets/figures/fig42_p4_persistent_errors.*."),
);

// ---- 5 dynamics
add(h1("5  Training length and early stopping"),
  para("Mixing makes the training task harder, so it is plausible that the methods need more epochs than the baselines and that the fixed budget of 30 epochs or the early-stopping rule (patience 7) disadvantage them. The protocol was not changed to test this; the training histories of the 60 runs allow a descriptive check."),
  para(`Within the fixed protocol there is no sign of such a disadvantage (${T("dynamics")}). A run whose best epoch lies in the last three of 30 epochs was still improving when the budget ended: this affects ${N("tr|B0|runs_best_in_last_3_epochs", "i")} of 10 runs of the baseline B0, but only ${N("tr|A1|runs_best_in_last_3_epochs", "i")} of 10 of A1 and ${N("tr|A2|runs_best_in_last_3_epochs", "i")} of 10 of A2, and ${N("tr|C0|runs_best_in_last_3_epochs", "i")} of C0 and none of A3 or A4. The mean best epoch is ${N("tr|A1|best_epoch_mean", "f1")} for A1 against ${N("tr|B0|best_epoch_mean", "f1")} for B0, ${N("tr|A2|best_epoch_mean", "f1")} for A2, ${N("tr|A3|best_epoch_mean", "f1")} for A3 against ${N("tr|C0|best_epoch_mean", "f1")} for C0 and ${N("tr|A4|best_epoch_mean", "f1")} for A4: MixUp peaks slightly later than its baseline, CutMix earlier. The number of epochs needed to reach 99 % of the best macro-F1 is about the same for baseline and methods of one architecture (${N("tr|B0|epochs_to_99pct_of_best_mean", "f1")}, ${N("tr|A1|epochs_to_99pct_of_best_mean", "f1")} and ${N("tr|A2|epochs_to_99pct_of_best_mean", "f1")} epochs on EfficientNet-B0; ${N("tr|C0|epochs_to_99pct_of_best_mean", "f1")}, ${N("tr|A3|epochs_to_99pct_of_best_mean", "f1")} and ${N("tr|A4|epochs_to_99pct_of_best_mean", "f1")} on ConvNeXt-Tiny), and the validation loss at the best epoch is lower for CutMix than for the baseline (${N("tr|A2|val_loss_at_best_mean", "f3")} against ${N("tr|B0|val_loss_at_best_mean", "f3")} for B0; ${N("tr|A4|val_loss_at_best_mean", "f3")} against ${N("tr|C0|val_loss_at_best_mean", "f3")} for C0).`),
  caption("Table", "dynamics", "Training dynamics per configuration (ten runs each): runs ended by early stopping before epoch 30, runs whose best epoch lay in the last three epochs, best epoch, epochs to 99 % of the best macro-F1.", "paper_assets/tables/table44_p4_training_dynamics.csv."),
  table(["Configuration", "Mean epochs run", "Ended early (of 10)", "Best in last 3 (of 10)", "Best epoch mean", "Best epoch median", "Epochs to 99 %", "Val. loss at best"],
    ARMS.map((a) => [LBL(a), N(`tr|${a}|epochs_run_mean`, "f1"), N(`tr|${a}|runs_ended_before_epoch_30`, "i"), N(`tr|${a}|runs_best_in_last_3_epochs`, "i"),
      N(`tr|${a}|best_epoch_mean`, "f1"), N(`tr|${a}|best_epoch_median`, "f1"), N(`tr|${a}|epochs_to_99pct_of_best_mean`, "f1"), N(`tr|${a}|val_loss_at_best_mean`, "f3")]),
    [2500, 1000, 1000, 1100, 1000, 1000, 1000, 1000], { size: 14 }),
  para(`Early stopping ended ${N("tr|A2|runs_ended_before_epoch_30", "i")} of 10 A2 runs against ${N("tr|B0|runs_ended_before_epoch_30", "i")} of 10 B0 runs on EfficientNet-B0; A1 ended ${N("tr|A1|runs_ended_before_epoch_30", "i")} of 10. On ConvNeXt-Tiny ${N("tr|C0|runs_ended_before_epoch_30", "i")} of 10 C0 runs and ${N("tr|A4|runs_ended_before_epoch_30", "i")} of 10 A4 runs ended early, against ${N("tr|A3|runs_ended_before_epoch_30", "i")} of 10 for A3. Early stopping therefore does not hit the mixing methods disproportionately, with the possible exception of CutMix on EfficientNet-B0 (${N("tr|A2|runs_ended_before_epoch_30", "i")} against ${N("tr|B0|runs_ended_before_epoch_30", "i")} runs, a difference of two runs among ten). ${T("esplit")} splits the paired macro-F1 gain by whether the method run was ended early. For all four methods the runs that were ended early gained less on average than those that ran to epoch 30: A2 (${N("es|A2|end|1|mean_difference_points", "s2raw")} against ${N("es|A2|end|0|mean_difference_points", "s2raw")} points), A3 (${N("es|A3|end|1|mean_difference_points", "s2raw")} against ${N("es|A3|end|0|mean_difference_points", "s2raw")}), A4 (${N("es|A4|end|1|mean_difference_points", "s2raw")} against ${N("es|A4|end|0|mean_difference_points", "s2raw")}) and A1 (${N("es|A1|end|1|mean_difference_points", "s2raw")} against ${N("es|A1|end|0|mean_difference_points", "s2raw")}); the groups are small (for A1, ${N("es|A1|end|1|runs", "i")} early-ended run against ${N("es|A1|end|0|runs", "i")}), so this is descriptive and not causal.`),
  note([b("Reading. "), run("The data give no evidence that MixUp or CutMix would profit from a longer training budget in this setting; they do not exclude it. The only configuration whose best epoch is often at the budget limit is the baseline B0. If B0 benefited from more epochs, the EfficientNet-B0 gains of A1 and A2 over B0 could be smaller than reported. A test with a longer budget would be a different protocol and was not run.")]),
  caption("Table", "esplit", "Paired macro-F1 difference (points) split by whether the method run was ended by early stopping or had its best epoch in the last three epochs; ‘runs’ is the number of seeds in the group.", "paper_assets/tables/table45_p4_early_stopping_split.csv."),
  table(["Comparison", "Group", "Runs", "Mean difference", "Median difference", "Seeds higher"],
    NEW.flatMap((a) => [["end", "ended early"], ["last3", "best in last 3 epochs"]].flatMap(([w, lab]) => [1, 0].filter((f) => lookup(`es|${a}|${w}|${f}|runs`) > 0).map((f) => [L(a),
      `${lab}: ${f === 1 ? "yes" : "no"}`, N(`es|${a}|${w}|${f}|runs`, "i"), N(`es|${a}|${w}|${f}|mean_difference_points`, "s2raw"), N(`es|${a}|${w}|${f}|median_difference_points`, "s2raw"),
      N(`es|${a}|${w}|${f}|seeds_higher`, "i")]))),
    [1400, 2800, 800, 1500, 1500, 1200], { size: 14, leftCols: [1] }),
  figure("curves"), caption("Figure", "curves", "Mean validation macro-F1 and validation loss by epoch and the number of runs still training.", "paper_assets/figures/fig39_p4_learning_curves.*."),
  figure("dyn"), caption("Figure", "dyn", "Epochs run, best epoch, epochs to 99 % of the best macro-F1 and validation loss at the best epoch per run.", "paper_assets/figures/fig40_p4_training_dynamics.*."),
);

// ---- 6 realised mixing
add(h1("6  Realised mixing"),
  para(`The mixing records of all 40 method runs agree with the specified distributions (${T("realised")}; verified by an independent replay of the random stream that reproduced every epoch of every record exactly). A1 and A3 mixed every batch; A2 and A4 mixed ${N("mx|A2|mixed_batch_fraction|mean", "p1")} % and ${N("mx|A4|mixed_batch_fraction|mean", "p1")} % of the batches. The mean of min(λ, 1 − λ) of MixUp was ${N("mx|A1|mean_min_lambda|mean", "f3")} and ${N("mx|A3|mean_min_lambda|mean", "f3")}, as expected for α = 0.2. The mean fraction of pixels replaced in the mixed CutMix batches was ${N("mx|A2|replaced|mean", "f3")} and ${N("mx|A4|replaced|mean", "f3")}, i.e. about ${N("mx|A2|replaced|mean", "p1")} % of the image per mixed batch and about half of that over all batches.`),
  caption("Table", "realised", "Realised mixing over the 40 method runs: mean (minimum–maximum over ten runs).", "paper_assets/tables/table46_p4_mixing_statistics.csv."),
  table(["Arm", "Method", "Mixed batches (%)", "Mean λ of mixed batches", "Mean of min(λ, 1 − λ)", "Fraction of pixels replaced"],
    NEW.map((a) => { const r = (c, f) => `${N(`mx|${a}|${c}|mean`, f)} (${N(`mx|${a}|${c}|min`, f)}–${N(`mx|${a}|${c}|max`, f)})`;
      return [a, METH[a], r("mixed_batch_fraction", "p1"), r("mean_lambda", "f3"), r("mean_min_lambda", "f3"), METH[a] === "CutMix" ? r("replaced", "f3") : "not applicable (all pixels blended)"]; }),
    [700, 1000, 1900, 1900, 1900, 2000], { size: 15, leftCols: [1] }),
  figure("mixing"), caption("Figure", "mixing", "Realised mixing statistics of the 40 method runs against the expectation of the specified distributions.", "paper_assets/figures/fig41_p4_realised_mixing.*."),
);

// ---- 7 discussion
add(h1("7  Discussion, unexpected observations and limitations"),
  h2("7.1  Interpretation"),
  para("On EfficientNet-B0, CutMix with the fixed setting gave the clearest and most robust improvement over the unmixed baseline: a macro-F1 gain of about two thirds of a point that survives the removal of any single seed, higher minority-class recall and fewer errors between the two grasses. MixUp gave a smaller gain that depends on one seed. On ConvNeXt-Tiny, the stronger baseline, both methods left the metrics nearly unchanged (differences of about 0.2 points, i.e. about one to two validation images in accuracy terms), which is below the threshold set in advance. A plausible reading is that the pretrained ConvNeXt-Tiny is less regularisation-limited than EfficientNet-B0 on this small data set; this was not tested."),
  h2("7.2  Unexpected observations"),
  bullet([run(`The two methods on EfficientNet-B0 reduced the seed-to-seed spread of the macro-F1 (SD ${dsd("B0", "val_macro_f1")} for B0, ${dsd("A1", "val_macro_f1")} for A1, ${dsd("A2", "val_macro_f1")} for A2 points). Part of the mean gain is the absence of weak runs such as B0 seed 9; whether mixing stabilises training or whether this is chance cannot be separated with ten seeds.`)]),
  bullet([run(`MixUp on ConvNeXt-Tiny raised the precision of Black-grass (${dm("A3", "black_grass_precision")} % against ${dm("C0", "black_grass_precision")} %) and cut the reverse error (${N("d|A3|lsb_as_bg|mean", "f1")} against ${N("d|C0|lsb_as_bg|mean", "f1")} Loose Silky-bent images per run labelled Black-grass) but lowered its recall (${dm("A3", "black_grass_recall")} % against ${dm("C0", "black_grass_recall")} %): the decision boundary moved towards fewer Black-grass predictions, not towards a better separation.`)]),
  bullet([run(`The baseline B0 is the configuration most affected by the 30-epoch budget (${N("tr|B0|runs_best_in_last_3_epochs", "i")} of 10 runs with the best epoch in the last three epochs), not the mixing methods, contrary to the expectation that harder training needs longer.`)]),
  h2("7.3  Limitations"),
  bullet([b("Validation only. "), run("All results are validation results on one fixed grouped split; the validation set also selected the checkpoints. No independent test result exists.")]),
  bullet([b("Two fixed configurations. "), run("One parameter setting per method was run (MixUp α = 0.2, p = 1.0; CutMix α = 1.0, p = 0.5), without tuning. The CutMix probability of 0.5 is a design choice. Other settings could behave differently; the study does not support a general ranking of MixUp and CutMix or a claim of superiority over unmixed training.")]),
  bullet([b("Baselines from other sessions. "), run("The baselines were trained in earlier Kaggle sessions. Seeds 3–9 were added to the baselines after the Phase 3 results were known, and the baseline of seed 9 of B0 was weak; the pairing by seed is exact in data order and initialisation but not in session or GPU state.")]),
  bullet([b("Statistics. "), run("Ten seeds, t-based intervals without multiplicity adjustment, no hypothesis test. Intervals describe training variability on one validation set. The selection rule is a threshold on the mean difference; the threshold itself was chosen in Phase 3, not derived from the data of this phase.")]),
  bullet([b("What cannot be checked. "), run("The mixed training batches were not stored; the mixing is verified by an independent replay of the random stream and the per-epoch records, not by the pixels. Probabilities were stored only for the predicted class. The pretrained weights were hashed inside the Kaggle sessions.")]),
  bullet([b("Process. "), run("The first ConvNeXt-Tiny launch failed its pre-flight because of a mis-specified tolerance and was corrected before any training; Kaggle queue delays and cancelled versions did not produce results. Neither affects the reported runs.")]),
);

// ---- 8 verification / backup
add(h1("8  Verification and backup"),
  para(`All 60 runs were re-computed independently from the saved predictions, histories, mixing records and checkpoints (${N("ver|passed", "c")} of ${N("ver|total", "c")} checks passed, ${T("verification")}); the notebooks' execution logs report all 20 runs of each notebook as complete and verified. The Kaggle outputs of both notebooks were downloaded completely and hashed (${N("man|files", "c")} files, ${N("man|bytes", "gb")} GB; ${T("backup")}); all earlier backups and ${N("man|count|project files recorded before the runs unchanged|0", "c")} project files recorded before the runs are unchanged, except five files of the documented pre-flight correction, which equal their recorded post-correction hashes. Every number in this report was recomputed from the original run files by scripts/verify_phase4_report.py (paper_assets/report_verification_phase4.md).`),
  caption("Table", "verification", "Independent verification of the 60 runs (number of checks passed of total).", "results/phase4/verification/verification_60_runs.json."),
  table(["Group", "Passed", "Total"], [...ver.groups.map((g) => [g.group, N(`ver|gpassed|${g.group}`, "c"), N(`ver|gtotal|${g.group}`, "c")]),
    ["All checks", N("ver|passed", "c"), N("ver|total", "c")]], [5600, 1500, 1500], { size: 16, boldRow: (i) => i === ver.groups.length }),
  caption("Table", "backup", "Local backup of the Phase 4 notebook outputs.", "results/kaggle_backup_phase4/MANIFEST_PHASE4_SUMMARY.md."),
  table(["Notebook version", "Files", "Size (MB)", "Checkpoints", "Source = local notebook"],
    man.notebooks.map((n) => [n.folder, N(`man|nbfiles|${n.folder}`, "c"), N(`man|nbbytes|${n.folder}`, "mb"), N(`man|nbpt|${n.folder}`, "i"), n.source_vs_local]),
    [2600, 1200, 1400, 1400, 2800], { size: 16, leftCols: [4] }),
);

// ---- 9 go/no-go
add(h1("9  Decision and next steps"),
  bullet([b("Selected for EfficientNet-B0: "), run("A2, CutMix with α = 1.0 and p = 0.5, trained as in the baseline otherwise. A1 (MixUp) qualified but is fragile and has the smaller gain.")]),
  bullet([b("Kept for ConvNeXt-Tiny: "), run("the unmixed baseline C0; neither method reached the pre-defined gain threshold.")]),
  bullet([b("GO "), run("for continuing the Phase 4 block with the next regularisation method on the reference configurations, with the same protocol (ten seeds, rule fixed in advance), once approved. "), b("Not started: "), run("Label Smoothing, Dropout, Weight Decay, Phase 5, any submission to the Kaggle test set.")]),
  bullet([b("Open question: "), run("whether a longer training budget changes the picture for any configuration; it would need its own pre-defined protocol.")]),
  h1("References"),
  para("Zhang, H., Cissé, M., Dauphin, Y. N., Lopez-Paz, D. (2018). mixup: Beyond Empirical Risk Minimization. International Conference on Learning Representations. arXiv:1710.09412.", { align: AlignmentType.LEFT }),
  para("Yun, S., Han, D., Oh, S. J., Chun, S., Choe, J., Yoo, Y. (2019). CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features. IEEE/CVF International Conference on Computer Vision. arXiv:1905.04899.", { align: AlignmentType.LEFT }),
  para("Tan, M., Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. International Conference on Machine Learning.", { align: AlignmentType.LEFT }),
  para("Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., Xie, S. (2022). A ConvNet for the 2020s. IEEE/CVF Conference on Computer Vision and Pattern Recognition.", { align: AlignmentType.LEFT }),
  para("Giselsson, T. M., Dyrmann, M., Jørgensen, R. N., Jensen, P. K., Midtiby, H. S. (2017). A Public Image Database for Benchmark of Plant Seedling Classification Algorithms. arXiv:1711.05458.", { align: AlignmentType.LEFT }),
);

// ---- appendix
const runRows = ARMS.flatMap((a) => SEEDS.map((s) => [a, N(`run|${a}|${s}|seed`, "i"), N(`run|${a}|${s}|val_accuracy`, "p2"), N(`run|${a}|${s}|val_macro_f1`, "p2"),
  N(`run|${a}|${s}|best_epoch`, "i"), N(`run|${a}|${s}|epochs_run`, "i")]));
add(h1("Appendix A  All 60 runs"),
  caption("Table", "allruns", "Accuracy and macro-F1 (percent), best epoch and epochs run of every run.", "paper_assets/tables/table33_p4_all_runs.csv."),
  table(["Arm", "Seed", "Accuracy", "Macro-F1", "Best epoch", "Epochs run"], runRows, [1000, 900, 1500, 1500, 1500, 1500], { size: 15 }),
  h1("Appendix B  Files"),
  caption("Table", "files", "Where the evidence, analysis and assets are stored.", "project files."),
  table(["Item", "Location"], [
    ["Phase 4 notebooks and launch record", "notebooks/phase4/, results/phase4/launch/"],
    ["Kaggle backup (Phase 4)", "results/kaggle_backup_phase4/ (MANIFEST_PHASE4.csv, MANIFEST_PHASE4_SUMMARY.md)"],
    ["Analysis and verification", "results/phase4/analysis/, results/phase4/verification/"],
    ["Tables and figures", "paper_assets/tables/table33_p4_* to table48_p4_*, paper_assets/figures/fig29_p4_* to fig42_p4_*"],
    ["Captions", "paper_assets/captions_phase4.md"],
    ["Plan and preparation record", "docs/phase4_plan.md, results/phase4/preparation/"],
    ["Report verification", "paper_assets/report_verification_phase4.md, docs/Phase_4_Mixing_Verification_Report.md"],
    ["Paper summary", "docs/paper_ready_results_phase4_mixing.md"],
  ], [2700, 6700], { leftCols: [1], size: 16 }),
);

// ------------------------------------------------------------------------------------------------ paper-ready markdown
const mdTable = (head, rows) => [`| ${head.join(" | ")} |`, `|${head.map(() => "---").join("|")}|`, ...rows.map((r) => `| ${r.join(" | ")} |`)].join("\n");
const MD = [
  "# Paper-ready results – MixUp and CutMix (Phase 4)",
  "",
  "**Status:** validation results only (pinned grouped split, " + `${N("split|val", "i")} images). Two specific fixed configurations are compared with the unmixed baselines; no tuning, no test result, no claim of general superiority and no statistical significance. All numbers are checked against the original run files (paper_assets/report_verification_phase4.md).`,
  "",
  "## Method paragraph",
  "",
  `We compared MixUp (Zhang et al., 2018; interpolation of pixel values with mixing coefficient λ ~ Beta(α, α), α = 0.2, applied to every batch) and CutMix (Yun et al., 2019; replacement of a rectangular patch, the fraction of replaced pixels is 1 − λ, λ ~ Beta(1, 1), applied to half of the batches) with the unmixed baselines for EfficientNet-B0 and ConvNeXt-Tiny (ImageNet pretrained, fine-tuned for 30 epochs with AdamW, cosine schedule, early stopping on validation macro-F1, patience 7), using ten seeds per configuration (60 runs) on a fixed grouped split (${N("split|train", "c")} training and ${N("split|val", "i")} validation images). Each method run shares images, augmentation and initialisation with the baseline run of the same seed; mixing uses an independent random generator. Methods are compared with the baseline by paired differences per seed with t-based 95 % intervals. A method is selected if it improves mean macro-F1 by at least 0.25 points, in at least 7 of 10 seeds, without losing more than 0.5 points of accuracy or any macro-F1 on the strict subset; this rule was fixed before the runs.`,
  "",
  "## Results paragraphs",
  "",
  `On EfficientNet-B0, CutMix reached a macro-F1 of ${pm("A2", "val_macro_f1")} % against ${pm("B0", "val_macro_f1")} % for the baseline (paired difference ${iv("A2", "val_macro_f1")} points, 95 % interval ${ci("A2", "val_macro_f1")}, higher in ${up("A2", "val_macro_f1")} of 10 seeds) and raised the mean recall of the seven minority classes from ${dm("B0", "minority_recall")} % to ${dm("A2", "minority_recall")} %. The gain stayed above ${N("sens|A2|val_macro_f1|leave_one_out_min", "s2raw")} points when any seed was left out, and CutMix was selected. MixUp improved by ${iv("A1", "val_macro_f1")} points ${ci("A1", "val_macro_f1")}; it met the rule narrowly but depends on one seed (${LOO("A1")} points without it) and is flagged fragile.`,
  "",
  `On ConvNeXt-Tiny both methods stayed within a few tenths of a point of the baseline (MixUp ${iv("A3", "val_macro_f1")} points ${ci("A3", "val_macro_f1")}, CutMix ${iv("A4", "val_macro_f1")} points ${ci("A4", "val_macro_f1")}; higher in ${up("A3", "val_macro_f1")} and ${up("A4", "val_macro_f1")} of 10 seeds). The gains were below the pre-defined threshold of 0.25 points, so the baseline was kept. The best epoch lay in the last three epochs in ${N("tr|B0|runs_best_in_last_3_epochs", "i")} of 10 B0 runs but in at most ${N("tr|A2|runs_best_in_last_3_epochs", "i")} of 10 runs of any mixing configuration, and early stopping did not end the mixing runs more often than the baselines on ConvNeXt-Tiny (${N("tr|A3|runs_ended_before_epoch_30", "i")} and ${N("tr|A4|runs_ended_before_epoch_30", "i")} against ${N("tr|C0|runs_ended_before_epoch_30", "i")} of 10): the data show no need for a longer training budget. Black-grass and Loose Silky-bent remained the dominant confusion (${N("cm|A2|bg_lsb_pair_errors", "i")} of ${N("cm|A2|total_errors_10_seeds", "i")} errors of A2 over ten seeds), and ${N("err|all", "i")} validation images were misclassified by all 60 runs.`,
  "",
  "## Table A – six configurations, ten seeds (mean ± SD, %)",
  "",
  mdTable(["Configuration", "Accuracy", "Macro-F1", "Minority recall", "Black-grass F1"],
    ARMS.map((a) => [LBL(a), pm(a, "val_accuracy"), pm(a, "val_macro_f1"), pm(a, "minority_recall"), pm(a, "black_grass_f1")])),
  "",
  "## Table B – paired macro-F1 difference to the baseline (percentage points)",
  "",
  mdTable(["Comparison", "Mean difference", "95 % interval", "Higher (of 10)", "Mean without most influential seed", "Selected"],
    NEW.map((a) => [L(a), iv(a, "val_macro_f1"), ci(a, "val_macro_f1"), up(a, "val_macro_f1"), LOO(a), a === "A2" ? "yes (CutMix on EfficientNet-B0)" : "no"])),
  "",
  "## Discussion and limitations (short)",
  "",
  "Mixing acts as a regulariser; on the weaker EfficientNet-B0 baseline CutMix helped consistently, on the stronger ConvNeXt-Tiny baseline the effect was too small to pass the pre-defined rule. Limitations: validation data only, also used for checkpoint selection; one split; one fixed parameter setting per method (the CutMix probability of 0.5 is a design choice); baselines from earlier sessions; no multiplicity adjustment; no test result.",
  "",
  "## Figure recommendations for the eight-page paper",
  "",
  "1. **Main figure:** `fig31_p4_paired_intervals` (paired differences, six metrics), full width, or `fig32_p4_seed_sets` if only macro-F1 is shown.",
  "2. **Second figure, if space allows:** `fig29_p4_main_results` (all seeds, mean ± SD); otherwise rely on Table A.",
  "3. **Training length, optional:** `fig40_p4_training_dynamics` (one column).",
  "4. **Supplement only:** `fig30`, `fig33`–`fig39`, `fig41`, `fig42`.",
  "",
  "Suggested caption for the main figure: “Paired difference to the unmixed baseline of the same architecture, with 95 % intervals over training seeds (validation split). MixUp interpolates pixel values; CutMix replaces a patch.”",
  "",
  "## Wording",
  "",
  "- Write “on the validation split”, never “test performance” or “generalises”.",
  "- Write “did not meet the pre-defined selection rule”, not “has no effect”.",
  "- Do not write “significant”; give the difference, the interval and the number of seeds.",
  "- Say “MixUp interpolates pixel values (mixing coefficient λ)” and “CutMix replaces a patch (1 − λ is the fraction replaced)”; do not describe CutMix as blending.",
  "- Say “two fixed configurations”, never “MixUp is better than CutMix” or the reverse in general.",
  "",
  "## References",
  "",
  "- Zhang et al. (2018). mixup: Beyond Empirical Risk Minimization. ICLR. arXiv:1710.09412.",
  "- Yun et al. (2019). CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features. ICCV. arXiv:1905.04899.",
  "",
].join("\n");
const mdParsed = parseClaims(MD);

// ------------------------------------------------------------------------------------------------ document
const children = C.map((thunk) => thunk());
const header = "Plant Seedlings Classification – Phase 4 results: MixUp and CutMix, ten seeds (validation only)";
const doc = new Document({
  creator: "Plant Seedlings ML project",
  title: "Phase 4 MixUp and CutMix Results",
  description: "Verified ten-seed validation results of the MixUp / CutMix study",
  styles: {
    default: { document: { run: { font: FONT, size: 21, color: INK } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 30, bold: true, color: "1B4F8A" }, paragraph: { spacing: { before: 360, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, color: INK }, paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 400, hanging: 260 } } } }] }] },
  features: { updateFields: true },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1247, bottom: 1247, left: 1247, right: 1247 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
      children: [new TextRun({ text: header, font: FONT, size: 16, color: MUTED })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: MUTED })] })] }) },
    children,
  }],
});
if (tableNo !== TABLES.length || figNo !== FIGURES.length) throw new Error(`tables ${tableNo}/${TABLES.length}, figures ${figNo}/${FIGURES.length}`);

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(OUT, buf);
  const used = new Set([...ledger, mdParsed].flatMap((r) => r.claims.map((c) => c.id)));
  fs.writeFileSync(OUT_MD, mdParsed.text);
  fs.writeFileSync(CLAIMS, JSON.stringify({ claims: claims.filter((c) => used.has(c.id)), runs: ledger, markdown: mdParsed }, null, 0));
  console.log(`wrote ${path.relative(ROOT, OUT)} (${(buf.length / 1e6).toFixed(2)} MB, ${tableNo} tables, ${figNo} figures, ${used.size} data claims, ${ledger.length} text runs)`);
});
