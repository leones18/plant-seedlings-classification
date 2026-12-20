/*
 * Build docs/Phase_3_Extended_10_Seed_Results.docx from the verified 60-run assets (layout and helpers of the Phase-3
 * report builder, which is left unchanged).
 *
 *   NODE_PATH=<dir with node_modules/docx> node scripts/build_phase3_ext_report.cjs
 *
 * Run after scripts/verify_phase3_ext_results.py and scripts/build_phase3_ext_assets.py. Every number that comes from
 * data is inserted through N(key, format) and recorded in paper_assets/phase3_extended_report_claims.json;
 * scripts/verify_phase3_ext_report.py recomputes each key from the ORIGINAL run files. Tested with docx 9.5.1.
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
const OUT = path.join(ROOT, "docs", "Phase_3_Extended_10_Seed_Results.docx");
const CLAIMS = path.join(ROOT, "paper_assets", "phase3_extended_report_claims.json");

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
const ver = json(path.join(ROOT, "results/phase3_extension/verification/verification_60_runs.json"));
const man = json(path.join(ROOT, "results/kaggle_backup_phase3_extension/MANIFEST_PHASE3_EXT.json"));
if (ver.passed !== ver.total || man.failures.length) throw new Error("verification or backup manifest not clean");
const T9 = readCsv("table9_p3_class_balance.csv");
const T19 = readCsv("table19_p3x_all_runs.csv"), T20 = readCsv("table20_p3x_summary_by_arm.csv"), T21 = readCsv("table21_p3x_paired_differences.csv");
const T22 = readCsv("table22_p3x_intervals_3_7_10.csv"), T23 = readCsv("table23_p3x_selection.csv"), T24 = readCsv("table24_p3x_per_class.csv");
const T25 = readCsv("table25_p3x_minority_recall.csv"), T26 = readCsv("table26_p3x_confusions.csv"), T27 = readCsv("table27_p3x_image_changes.csv");
const T28 = readCsv("table28_p3x_error_images.csv"), T29 = readCsv("table29_p3x_training.csv"), T32 = readCsv("table32_p3x_sensitivity.csv");

const ARMS = ["B0", "B1", "B2", "C0", "B3", "B4"], NEW = ["B1", "B2", "B3", "B4"], SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
const SETS = ["original_0-2", "new_3-9", "all_0-9"];
const ARCH = { efficientnet_b0: { base: "B0", arms: ["B1", "B2"], label: "EfficientNet-B0" },
  convnext_tiny: { base: "C0", arms: ["B3", "B4"], label: "ConvNeXt-Tiny" } };
const MODEL = (a) => (["B0", "B1", "B2"].includes(a) ? "efficientnet_b0" : "convnext_tiny");
const BASE = (a) => ARCH[MODEL(a)].base;
const STRAT = { B0: "none", C0: "none", B1: "weighted loss", B3: "weighted loss", B2: "weighted sampler", B4: "weighted sampler" };
const CLASSES = T9.map((r) => r.class);
const BG = "Black-grass", LSB = "Loose Silky-bent";
const find = (rows, cond) => { const r = rows.filter(cond); if (r.length !== 1) throw new Error("lookup not unique: " + cond.toString()); return r[0]; };
const num = (x) => { const v = Number(x); if (x === undefined || x === "" || Number.isNaN(v)) throw new Error("not a number: " + x); return v; };
const sum = (v) => v.reduce((a, x) => a + x, 0);
const errAtLeast = (n) => T28.filter((r) => num(r.wrong_of_60_runs) >= n);
const grass = (rows) => rows.filter((r) => [BG, LSB].includes(r.true));

function lookup(key) {
  const p = key.split("|");
  switch (p[0]) {
    case "d": return num(find(T20, (r) => r.arm === p[1] && r.seed_set === p[2] && r.metric === p[3])[p[4]]);      // arm, set, metric, stat
    case "iv": return num(find(T22, (r) => r.arm === p[1] && r.seed_set === p[2] && r.metric === p[3])[p[4]]);     // arm, set, metric, column (points)
    case "pd": return num(find(T21, (r) => r.arm === p[1] && r.seed === p[2] && r.metric === p[3]).difference_points);
    case "run": return num(find(T19, (r) => r.arm === p[1] && r.seed === p[2])[p[3]]);
    case "pc": return num(find(T24, (r) => r.arm === p[1] && r.seed_set === p[2] && r.class === p[3] && r.metric === p[4])[p[5]]);
    case "mr": return num(find(T25, (r) => r.arm === p[1] && r.class === p[2])[p[3]]);
    case "cm": { const r = T26.filter((x) => x.arm === p[1] && x.true_class === p[2] && x.predicted_class === p[3]); return r.length ? num(r[0].count_10_seeds) : 0; }
    case "cmt": return num(T26.find((r) => r.arm === p[1])[p[2]]);                                              // arm, column
    case "chg": return sum(T27.filter((r) => r.arm === p[1]).map((r) => num(r[p[2]])));                           // arm, column (sum over 10 seeds)
    case "sens": return num(find(T32, (r) => r.arm === p[1] && r.metric === p[2])[p[3]]);
    case "tr": return num(find(T29, (r) => r.arm === p[1] && r.seed_set === p[2] && r.metric === p[3])[p[4]]);
    case "sel": return num(find(T23, (r) => r.rule.startsWith(p[1]) && r.arm === p[2] && r.criterion === p[3]).observed);
    case "cls": return num(find(T9, (r) => r.class === p[1])[p[2]]);
    case "split": {
      if (p[1] === "mean") return sum(T9.map((r) => num(r.train_images))) / T9.length;
      if (p[1] === "minority") return T9.filter((r) => r.minority_class === "True").length;
      if (p[1] === "max") return Math.max(...T9.map((r) => num(r.train_images)));
      if (p[1] === "min") return Math.min(...T9.map((r) => num(r.train_images)));
      return sum(T9.map((r) => num(r[`${p[1]}_images`])));
    }
    case "err": {
      if (p[1] === "images") return T28.length;
      if (p[1] === "errors") return sum(T28.map((r) => num(r.wrong_of_60_runs)));
      if (p[1] === "atleast_images") return errAtLeast(+p[2]).length;
      if (p[1] === "atleast_errors") return sum(errAtLeast(+p[2]).map((r) => num(r.wrong_of_60_runs)));
      if (p[1] === "atleast_strict") return errAtLeast(+p[2]).filter((r) => r.strict_subset === "True").length;
      if (p[1] === "atleast_grass") return grass(errAtLeast(+p[2])).length;
      if (p[1] === "grass_images") return grass(T28).length;
      if (p[1] === "grass_errors") return sum(grass(T28).map((r) => num(r.wrong_of_60_runs)));
      if (p[1] === "once") return T28.filter((r) => num(r.wrong_of_60_runs) === 1).length;
      if (p[1] === "all_old") return T28.filter((r) => num(r.wrong_of_18_runs_seeds_0_2) === 18).length;
      if (p[1] === "all_new") return T28.filter((r) => num(r.wrong_of_42_runs_seeds_3_9) === 42).length;
      if (p[1] === "k") return num(find(T28, (r) => r.filepath === p[2])[p[3]]);
      throw new Error(key);
    }
    case "ver": return p[1] === "passed" ? ver.passed : p[1] === "total" ? ver.total : ver.groups.find((g) => g.group === p[2])[p[1] === "gpassed" ? "passed" : "total"];
    case "kag": return ver.kaggle[p[1]][p[2]];
    case "man": {
      if (p[1] === "files") return man.files.length;
      if (p[1] === "readable") return man.files.filter((f) => f.check.startsWith("ok") || f.check.startsWith("not opened")).length;
      if (p[1] === "bytes") return man.total_bytes;
      if (p[1] === "failures") return man.failures.length;
      if (p[1] === "count") return man.summary_counts[p[2]][+p[3]];
      const nb = man.notebooks.find((n) => n.folder === p[2]);
      if (p[1] === "nbfiles") return nb.n_files;
      if (p[1] === "nbbytes") return nb.total_bytes;
      if (p[1] === "nbpt") return nb.checkpoints;
      if (p[1] === "nbout") return num(nb.output_downloaded_vs_remote.split("/")[0]);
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
  f2: (v) => v.toFixed(2), f4: (v) => v.toFixed(4), f6: (v) => v.toFixed(6), s2raw: (v) => signed(v, 2), mb: (v) => (v / 1e6).toFixed(1),
  gb: (v) => (v / 1e9).toFixed(2), min: (v) => (v / 60).toFixed(1),
};
const claims = [];
function N(key, fmt) {
  const value = lookup(key);
  if (value === undefined || value === null) throw new Error("no value for " + key);
  const text = FORMATS[fmt](value);
  claims.push({ id: claims.length, key, fmt, text });
  return `${claims.length - 1}${text}`;
}
const ledger = [];      // every text run of the document in order of creation, with the claims it contains
function parseClaims(raw) {
  let text = "", last = 0; const found = [];
  for (const m of String(raw).matchAll(/(\d+)([^]*)/g)) {
    text += String(raw).slice(last, m.index);
    found.push({ id: +m[1], start: text.length, end: text.length + m[2].length });
    text += m[2]; last = m.index + m[0].length;
  }
  text += String(raw).slice(last);
  return { text, claims: found };
}

// ------------------------------------------------------------------------------------------------ styling (as Phase 1/2)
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
// the ledger is filled when a paragraph is assembled, so its order equals the order in the document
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

const TABLES = ["matrix", "classes", "protocol", "criteria", "overall", "spread", "intervals", "perseed", "threeten", "variability", "sensitivity",
  "perclass", "minority", "blackgrass", "confusions", "changes", "persistent", "training", "decision", "history", "verification", "backup", "allruns", "files"];
const FIGURES = ["main", "dist", "paired", "threeten", "variability", "perclass", "delta", "minority", "blackgrass", "bglsb", "confusion", "persistent", "curves"];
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
function figure(name, widthPx = 620) {
  return () => {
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

// ------------------------------------------------------------------------------------------------ content (thunks, built in order)
const C = [];
const add = (...x) => C.push(...x);
const dm = (a, m, st = "all_0-9") => N(`d|${a}|${st}|${m}|mean`, "p2");
const pm = (a, m, st = "all_0-9") => `${dm(a, m, st)} ± ${N(`d|${a}|${st}|${m}|sd`, "p2")}`;
const sd = (a, m, st = "all_0-9") => N(`d|${a}|${st}|${m}|sd`, "p2");
const iv = (a, m, st = "all_0-9") => N(`iv|${a}|${st}|${m}|mean_difference`, "s2raw");
const ci = (a, m, st = "all_0-9") => `[${N(`iv|${a}|${st}|${m}|ci95_low`, "s2raw")}, ${N(`iv|${a}|${st}|${m}|ci95_high`, "s2raw")}]`;
const up = (a, m, st = "all_0-9") => N(`iv|${a}|${st}|${m}|seeds_higher`, "i");
const eqn = (a, m) => N(`iv|${a}|all_0-9|${m}|seeds_equal`, "i");
const dn = (a, m) => N(`iv|${a}|all_0-9|${m}|seeds_lower`, "i");
const L = (a) => `${a}−${BASE(a)}`;
const MLABEL = { val_accuracy: "Accuracy", val_macro_f1: "Macro-F1", val_balanced_accuracy: "Balanced accuracy", strict_accuracy: "Strict accuracy",
  strict_macro_f1: "Strict macro-F1", strict_balanced_accuracy: "Strict balanced accuracy", minority_recall: "Minority-class recall",
  black_grass_recall: "Black-grass recall", black_grass_precision: "Black-grass precision", black_grass_f1: "Black-grass F1" };
const NAME = (a) => (STRAT[a] === "none" ? "none (baseline)" : STRAT[a]);

// ---- title page
add(
  () => { const r = new TextRun({ text: "Plant Seedlings Classification", font: FONT, size: 52, bold: true, color: INK }); r.__ledger = parseClaims("Plant Seedlings Classification");
    return P({ spacing: { before: 2400, after: 200 }, alignment: AlignmentType.LEFT }, [r]); },
  () => { const t = "Phase 3 extended results: class balancing on EfficientNet-B0 and ConvNeXt-Tiny with ten seeds per configuration";
    const r = new TextRun({ text: t, font: FONT, size: 30, color: MUTED }); r.__ledger = parseClaims(t); return P({ spacing: { after: 480 }, alignment: AlignmentType.LEFT }, [r]); },
  para([b("Project: "), run("FAU Machine Learning Challenge (Master's programme), Kaggle competition “Plant Seedlings Classification”")], { align: AlignmentType.LEFT, after: 60 }),
  para([b("Report date: "), run("29 November 2026")], { align: AlignmentType.LEFT, after: 60 }),
  para([b("Evidence base: "), run("60 training runs (18 from the original Phase 2 and Phase 3 notebooks, 42 from two extension notebooks), backed up locally with SHA-256 manifests and independently re-computed (results/phase3_extension/verification/)")], { align: AlignmentType.LEFT, after: 360 }),
  note([b("Scope of the reported numbers. "), run("All performance figures are "), b("validation"), run(` results on the pinned grouped split v2d (${N("split|val", "i")} validation images; strict subset 896). The same validation set selected the checkpoints and, in Phase 2, the learning rates. The extension from three to ten seeds was decided `), b("after"), run(" the three-seed results had been observed: it is a supplementary analysis, "), b("not preregistered and not confirmatory"), run(". No predictions for the Kaggle test set have been submitted, no independent test result exists, and no statistical significance is claimed.")]),
  pageBreak(),
  () => P({ spacing: { after: 120 } }, [run("Contents", { bold: true, size: 28 })]),
  () => new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  para([it("If the table of contents is empty, update the field in Word (right-click → Update Field).")], { after: 0, align: AlignmentType.LEFT }),
  pageBreak(),
);

// ---- summary
add(h1("Summary"),
  para(`Two class-balancing strategies, inverse-frequency weighted cross-entropy and inverse-frequency weighted random sampling, were compared with the unbalanced baseline of the same architecture, now over ten seeds per configuration (60 runs; ${N("ver|passed", "c")} of ${N("ver|total", "c")} verification checks passed). None of the four balanced configurations met the extended ten-seed rule, so both baselines are kept, as in the three-seed analysis.`),
  bullet([b("ConvNeXt-Tiny. "), run(`The baseline C0 had the highest mean accuracy (${dm("C0", "val_accuracy")} %) and macro-F1 (${dm("C0", "val_macro_f1")} %) of all six configurations. Its balanced variants were lower on average: macro-F1 ${iv("B3", "val_macro_f1")} points for B3 (higher than C0 in ${up("B3", "val_macro_f1")} of 10 seeds) and ${iv("B4", "val_macro_f1")} points for B4 (${up("B4", "val_macro_f1")} of 10).`)]),
  bullet([b("EfficientNet-B0. "), run(`The mean differences were small and positive (macro-F1 ${iv("B1", "val_macro_f1")} and ${iv("B2", "val_macro_f1")} points for B1 and B2), each improving ${up("B1", "val_macro_f1")} and ${up("B2", "val_macro_f1")} of 10 seeds, with intervals spanning zero. A post-hoc check shows that these positive means depend on one weak baseline run (B0, seed 9): without it they become ${N("sens|B1|val_macro_f1|mean_without_that_seed", "s2raw")} and ${N("sens|B2|val_macro_f1|mean_without_that_seed", "s2raw")} points.`)]),
  bullet([b("Three versus ten seeds. "), run(`The seed-to-seed standard deviation of macro-F1 grew from ${sd("B0", "val_macro_f1", "original_0-2")} to ${sd("B0", "val_macro_f1")} points for B0 and from ${sd("C0", "val_macro_f1", "original_0-2")} to ${sd("C0", "val_macro_f1")} points for C0: three seeds understated the training variability of most configurations.`)]),
  bullet([b("Errors. "), run(`${N("err|images", "i")} of ${N("split|val", "i")} validation images were misclassified by at least one run; ${N("err|atleast_images|60", "i")} by all 60 runs. The Black-grass / Loose Silky-bent group accounts for ${N("err|grass_errors", "i")} of ${N("err|errors", "c")} errors.`)]),
);

// ---- 1
add(h1("1  Research question and motivation for the extension"),
  para([run("Research question: "), b("How do class-balancing strategies affect overall classification performance and minority-class recognition, and how stable is that effect across training seeds?")]),
  para(`The original Phase 3 analysis used seeds 0–2. None of the balanced configurations met its rule; the largest observed gain was on EfficientNet-B0 with the weighted loss (${iv("B1", "val_macro_f1", "original_0-2")} points of macro-F1, positive in ${up("B1", "val_macro_f1", "original_0-2")} of 3 seeds). With three paired differences the t-based 95 % intervals were wide, for example ${ci("B1", "val_macro_f1", "original_0-2")} points for this comparison and ${ci("B3", "val_macro_f1", "original_0-2")} points for B3. The differences of interest were therefore of the same order as, or smaller than, what three seeds can resolve.`),
  para("The extension adds seeds 3–9 for all six configurations to estimate mean differences and training variability with more repetitions. It was decided after the three-seed results had been seen. This has two consequences that apply to everything below: the analysis is supplementary and exploratory rather than confirmatory, and the ten-seed result includes the three observations that motivated it. The seven new seeds are therefore also reported separately. The extended selection rule and the analysis plan were written and hashed before any run with seeds 3–9 existed (docs/phase3_extension_plan.md, configs/phase3/selection_criteria_extension.yaml). The original three-seed report (docs/Phase_3_Experimental_Results.docx) is preserved unchanged as the historical record."),
);

// ---- 2
add(h1("2  Experimental design"),
  para(`The design crosses two architectures with three treatments of class imbalance (${T("matrix")}). Every configuration has seeds 0–9. Weighted loss and weighted sampling were never combined.`),
  caption("Table", "matrix", "Experiment matrix: 60 runs.", "configs/phase3/; results/kaggle_backup/, results/kaggle_backup_phase3_extension/."),
  table(["Arm", "Architecture", "Balancing", "Learning rate", "Seeds 0–2 from", "Seeds 3–9 from"],
    ARMS.map((a) => [a, ARCH[MODEL(a)].label, NAME(a), MODEL(a) === "efficientnet_b0" ? "1e-3" : "1e-4",
      STRAT[a] === "none" ? "Phase 2 notebook" : "Phase 3 notebook", `extension notebook (${ARCH[MODEL(a)].label})`]),
    [600, 1700, 1700, 1100, 1700, 2600], { leftCols: [1, 2, 4, 5], size: 16 }),
  h2("2.1  Data and split"),
  para(`All runs use the pinned grouped split v2d (fingerprint d98495d8…fbc5fd1): ${N("split|train", "c")} training and ${N("split|val", "i")} validation images in 12 classes. Near-duplicate groups do not cross the split. The strict subset of 896 validation images additionally excludes images with a training neighbour at DINOv2 cosine similarity of at least 0.95. Training classes range from ${N("split|min", "i")} to ${N("split|max", "i")} images; ${N("split|minority", "i")} classes lie below the mean class size N / C = ${N("split|mean", "f1")} and are called minority classes (${T("classes")}).`),
  caption("Table", "classes", "Class distribution and the loss weight used by B1 and B3.", "paper_assets/tables/table9_p3_class_balance.csv."),
  table(["Class", "Training images", "Validation images", "Weight N / (C·n)"],
    [...T9].sort((x, y) => num(x.train_images) - num(y.train_images) || x.class.localeCompare(y.class)).map((r) => [r.class + (r.minority_class === "True" ? " *" : ""),
      N(`cls|${r.class}|train_images`, "i"), N(`cls|${r.class}|val_images`, "i"), N(`cls|${r.class}|class_weight`, "f4")]), [3200, 1500, 1500, 1500], { size: 16 }),
  para([it("* minority class.")], { align: AlignmentType.LEFT }),
  h2("2.2  Training protocol"),
  caption("Table", "protocol", "Training settings, identical for all runs apart from architecture, learning rate, balancing and seed.", "configs/phase3/reference/*.yaml."),
  table(["Setting", "Value"], [
    ["Pretrained weights", "ImageNet-1k: timm efficientnet_b0.ra_in1k; convnext_tiny.fb_in1k"],
    ["Input", "224 × 224 pixels, ImageNet mean and standard deviation"],
    ["Training augmentation", "random resized crop (scale 0.6–1.0), horizontal and vertical flip, rotation up to 180°, colour jitter 0.1"],
    ["Evaluation transform", "resize to 224 × 224 (bilinear), no random operation"],
    ["Optimiser and schedule", "AdamW, weight decay 1e-4, cosine schedule over 30 epochs; learning rate 1e-3 (EfficientNet-B0), 1e-4 (ConvNeXt-Tiny)"],
    ["Batch, precision", "batch size 32, automatic mixed precision, no label smoothing, no gradient clipping"],
    ["Early stopping", "validation macro-F1, patience 7; the best checkpoint is evaluated"],
    ["Data loading", "4 workers; cuDNN not forced deterministic"],
  ], [2400, 7000], { leftCols: [1], size: 16 }),
  h2("2.3  Balancing methods"),
  para("With N training images, C classes and n images in class c, the weighted loss of arms B1 and B3 scales the cross-entropy of an image of class c by"),
  eq(["w", { sub: "c" }, " = N / (C · n", { sub: "c" }, ")"], "1"),
  para("and normalises each batch by the sum of its weights. The mean weight over the training images is one. Sampling order is that of the baseline with the same seed. Arms B2 and B4 keep the unweighted loss and draw N images per epoch with replacement, image i with probability"),
  eq(["p", { sub: "i" }, " = 1 / (C · n", { sub: "y(i)" }, ")"], "2"),
  para("so that every class has the same expected number of draws per epoch, and images of rare classes repeat within an epoch. Validation loss is unweighted cross-entropy in every arm."),
  h2("2.4  Execution environment and controls"),
  para(`All 60 runs used one NVIDIA Tesla T4 per run with identical library versions (Python 3.13.16, torch 2.11.0+cu130, torchvision 0.26.0+cu130, timm 1.0.30, NumPy 2.1.3, scikit-learn 1.6.1, CUDA 13.0). The Phase 2 baselines ran in an earlier container image than the Phase 3 and extension runs. Each extension notebook trained only seeds 3–9 of one architecture after passing start gates: library and GPU identity, resolved configurations equal to the original seed-0 configuration except for the seed, pretrained weights equal to the recorded commit and SHA-256, and re-evaluation of the three original baseline checkpoints (no label of 950 differed for either architecture), followed by the unchanged pre-flight checks. The two sessions ran one after the other (ConvNeXt-Tiny ${N("kag|convnext_tiny|session_hours", "f2")} h, EfficientNet-B0 ${N("kag|efficientnet_b0|session_hours", "f2")} h); a first EfficientNet-B0 save was cancelled while still queued and never ran. For seeds 3–9 a baseline and its balanced arms share one session; for seeds 0–2 they do not.`),
);

// ---- 3
add(h1("3  Statistical methods"),
  para("Metrics are computed from the saved predictions of the best checkpoint of each run: accuracy, macro-F1, balanced accuracy (mean per-class recall), the same three on the strict subset, mean recall of the minority classes, per-class precision, recall and F1, and the counts of Black-grass predicted as Loose Silky-bent and the reverse. For each configuration and metric the mean, sample standard deviation (n − 1), median, minimum and maximum over seeds are reported for seeds 0–2, seeds 3–9 and seeds 0–9."),
  para("Each balanced configuration is compared with the baseline of the same architecture by paired differences per seed. For the mean difference d̄ with sample standard deviation s over n seeds, the 95 % interval is"),
  eq(["d̄ ± t(0.975, n − 1) · s / √n"], "3"),
  para("The interval assumes independent, approximately normal paired differences, which cannot be checked reliably with n ≤ 10. A seed changes head initialisation, data order or sampling, augmentation and non-deterministic GPU operations. The split and the validation images are fixed, so the interval describes training variability on this validation set only; it says nothing about uncertainty over new images or a test population. The intervals are not adjusted for the number of metrics and configurations compared, and no hypothesis test is carried out. An interval that excludes zero is therefore reported as an observation, not as statistical significance. Pairing by seed is tighter for the weighted loss, which sees the same sample order as its baseline, than for weighted sampling."),
  para("Two analyses were added after seeing the ten-seed results and are labelled post-hoc: the median of the paired differences and the range of the mean difference when one seed is left out (leave-one-seed-out). They describe how strongly a mean depends on single runs and play no part in the decision."),
  h2("3.1  Selection rules"),
  para(`Both rules are practical decision rules, not significance tests, applied separately to each architecture (${T("criteria")}). A configuration qualifies only if it passes all four criteria. If two qualify and their mean macro-F1 differ by less than the required gain, the higher Black-grass F1 decides, then a fixed order.`),
  caption("Table", "criteria", "Original rule (seeds 0–2) and extended rule (seeds 0–9), unchanged since they were fixed.", "configs/phase3/selection_criteria.yaml, selection_criteria_extension.yaml."),
  table(["Criterion (paired, against the baseline)", "Original", "Extended"], [
    ["Mean macro-F1 gain", "≥ 0.25 points", "≥ 0.25 points"],
    ["Seeds with a positive macro-F1 gain", "≥ 2 of 3", "≥ 7 of 10"],
    ["Mean accuracy change", "≥ −0.5 points", "≥ −0.5 points"],
    ["Mean strict macro-F1 change", "≥ 0", "≥ 0"],
  ], [4600, 2400, 2400], { size: 17 }),
);

// ---- 4 results
add(h1("4  Results"),
  para(`All 42 new runs completed in the first attempt of their session; no run failed, was repeated or had to be resumed. The independent local verification passed ${N("ver|passed", "c")} of ${N("ver|total", "c")} checks (${T("verification")}).`),
  h2("4.1  Overall performance"),
  para(`${T("overall")} gives the ten-seed means, ${T("spread")} the spread, and ${F("main")} and ${F("dist")} show every run.`),
  caption("Table", "overall", "Mean ± sample SD over seeds 0–9, in percent.", "paper_assets/tables/table20_p3x_summary_by_arm.csv."),
  table(["Arm", "Accuracy", "Macro-F1", "Balanced acc.", "Strict acc.", "Strict macro-F1", "Strict bal. acc."],
    ARMS.map((a) => [a, ...["val_accuracy", "val_macro_f1", "val_balanced_accuracy", "strict_accuracy", "strict_macro_f1", "strict_balanced_accuracy"].map((m) => pm(a, m))]),
    [500, 1300, 1300, 1300, 1300, 1300, 1300], { size: 16, highlight: (k) => ["B0", "C0"].includes(ARMS[k]) }),
  caption("Table", "spread", "Median, minimum and maximum over seeds 0–9, in percent. Shaded rows: baselines.", "table20_p3x_summary_by_arm.csv."),
  table(["Arm", "Macro-F1 median", "min", "max", "Accuracy median", "min", "max"],
    ARMS.map((a) => [a, ...["val_macro_f1", "val_accuracy"].flatMap((m) => ["median", "min", "max"].map((s) => N(`d|${a}|all_0-9|${m}|${s}`, "p2")))]),
    [600, 1500, 900, 900, 1500, 900, 900], { size: 16, highlight: (k) => ["B0", "C0"].includes(ARMS[k]) }),
  figure("fig16_p3x_main_results"),
  caption("Figure", "main", "Macro-F1, accuracy and minority-class recall: mean ± SD and all ten seeds. Hollow markers are the original seeds.", "paper_assets/figures/fig16_p3x_main_results.*"),
  figure("fig17_p3x_distributions", 600),
  caption("Figure", "dist", "Distributions of macro-F1 and accuracy over ten seeds.", "fig17_p3x_distributions.*"),
  para(`Observed: C0 has the highest ten-seed mean on all six overall metrics and the smallest standard deviation of macro-F1 (${sd("C0", "val_macro_f1")} points). The largest standard deviation of macro-F1 belongs to B0 (${sd("B0", "val_macro_f1")} points), whose minimum of ${N("d|B0|all_0-9|val_macro_f1|min", "p2")} % is the lowest value of any of the 60 runs (seed 9, ${T("allruns")}).`),
  h2("4.2  Paired comparisons with the baselines"),
  caption("Table", "intervals", "Mean paired difference in percentage points over seeds 0–9 with 95 % interval, and numbers of seeds higher / equal / lower than the baseline.", "table22_p3x_intervals_3_7_10.csv."),
  table(["Comparison", "Metric", "Mean difference", "95 % interval", "Higher / equal / lower"],
    NEW.flatMap((a) => ["val_accuracy", "val_macro_f1", "val_balanced_accuracy", "strict_macro_f1", "minority_recall", "black_grass_f1"].map((m) =>
      [L(a), MLABEL[m], iv(a, m), ci(a, m), `${up(a, m)} / ${eqn(a, m)} / ${dn(a, m)}`])), [1100, 2300, 1500, 2100, 1900], { leftCols: [1], size: 15 }),
  figure("fig18_p3x_paired_intervals", 600),
  caption("Figure", "paired", "Paired differences to the baseline: single seeds, mean and 95 % interval.", "fig18_p3x_paired_intervals.*"),
  caption("Table", "perseed", "Paired macro-F1 differences per seed, percentage points.", "table21_p3x_paired_differences.csv."),
  table(["Seed", ...NEW.map(L)], SEEDS.map((s) => [String(s), ...NEW.map((a) => N(`pd|${a}|${s}|val_macro_f1`, "s2raw"))]), [900, 1500, 1500, 1500, 1500], { size: 16 }),
  para(`Observed: for B3 the accuracy and macro-F1 intervals lie below zero (${ci("B3", "val_accuracy")} and ${ci("B3", "val_macro_f1")} points) and macro-F1 is below C0 in ${dn("B3", "val_macro_f1")} of 10 seeds. For B4 the mean is similarly negative (${iv("B4", "val_macro_f1")} points) but the interval ${ci("B4", "val_macro_f1")} includes zero. For B1 and B2 all overall-metric intervals include zero. The one EfficientNet-B0 effect with a consistent direction is a shift between the two grasses under the weighted loss: fewer Black-grass images predicted as Loose Silky-bent (${iv("B1", "bg_as_lsb")} images per run, interval ${ci("B1", "bg_as_lsb")}), accompanied on average by more errors in the reverse direction (${iv("B1", "lsb_as_bg")} images, interval ${ci("B1", "lsb_as_bg")}, which includes zero).`),
  h2("4.3  Three seeds versus ten seeds"),
  caption("Table", "threeten", "Mean paired difference (percentage points) and seeds higher than the baseline for seeds 0–2, 3–9 and 0–9.", "table22_p3x_intervals_3_7_10.csv."),
  table(["Comparison", "Metric", "Seeds 0–2", "up", "Seeds 3–9", "up", "Seeds 0–9", "up"],
    NEW.flatMap((a) => ["val_macro_f1", "val_accuracy", "strict_macro_f1", "minority_recall", "black_grass_f1"].map((m) =>
      [L(a), MLABEL[m], ...SETS.flatMap((st) => [iv(a, m, st), up(a, m, st)])])), [1100, 2200, 1100, 500, 1100, 500, 1100, 500], { leftCols: [1], size: 15 }),
  figure("fig19_p3x_three_vs_ten"),
  caption("Figure", "threeten", "Mean paired differences with 95 % intervals for the three seed sets.", "fig19_p3x_three_vs_ten.*"),
  para(`Observed: on the seven new seeds alone the B1 macro-F1 difference is ${iv("B1", "val_macro_f1", "new_3-9")} points (${up("B1", "val_macro_f1", "new_3-9")} of 7 seeds higher), compared with ${iv("B1", "val_macro_f1", "original_0-2")} on seeds 0–2. The B1 gain in minority-class recall fell from ${iv("B1", "minority_recall", "original_0-2")} points (all three seeds higher) to ${iv("B1", "minority_recall", "all_0-9")} points over ten seeds (${up("B1", "minority_recall")} of 10 higher, interval ${ci("B1", "minority_recall")}). B2 changed sign (${iv("B2", "val_macro_f1", "original_0-2")} to ${iv("B2", "val_macro_f1")} points). B3 stayed negative (${iv("B3", "val_macro_f1", "original_0-2")} and ${iv("B3", "val_macro_f1", "new_3-9")} points) and B4 became more negative (${iv("B4", "val_macro_f1", "original_0-2")} to ${iv("B4", "val_macro_f1")}).`),
  h2("4.4  Training variability and dependence on single seeds"),
  caption("Table", "variability", "Sample standard deviation over seeds, percentage points.", "table20_p3x_summary_by_arm.csv."),
  table(["Arm", "Macro-F1 0–2", "3–9", "0–9", "Accuracy 0–2", "3–9", "0–9", "BG F1 0–2", "0–9"],
    ARMS.map((a) => [a, ...SETS.map((st) => sd(a, "val_macro_f1", st)), ...SETS.map((st) => sd(a, "val_accuracy", st)), sd(a, "black_grass_f1", "original_0-2"), sd(a, "black_grass_f1")]),
    [500, 1250, 750, 750, 1250, 750, 750, 1000, 750], { size: 16 }),
  figure("fig20_p3x_variability"),
  caption("Figure", "variability", "Standard deviation across seeds for the three seed sets.", "fig20_p3x_variability.*"),
  caption("Table", "sensitivity", "Post-hoc: median paired difference and range of the mean difference when one seed is left out (percentage points).", "table32_p3x_sensitivity.csv."),
  table(["Comparison", "Metric", "Mean", "Median", "Leave-one-out min", "max", "Influential seed"],
    NEW.flatMap((a) => ["val_macro_f1", "val_accuracy", "black_grass_f1"].map((m) => [L(a), MLABEL[m],
      ...["mean_difference", "median_difference", "leave_one_out_min", "leave_one_out_max"].map((c) => N(`sens|${a}|${m}|${c}`, "s2raw")),
      N(`sens|${a}|${m}|most_influential_seed`, "i")])), [1100, 1800, 900, 900, 1700, 800, 1300], { leftCols: [1], size: 15 }),
  para(`Observed: for five of the six configurations the macro-F1 standard deviation over ten seeds is larger than over seeds 0–2; the exception is B2 (${sd("B2", "val_macro_f1", "original_0-2")} to ${sd("B2", "val_macro_f1")} points). Seed 9 is the most influential seed for the macro-F1 comparisons of B1 and B2. In that seed the baseline reached ${N("run|B0|9|val_macro_f1", "p2")} % with its best epoch at ${N("run|B0|9|best_epoch", "i")} of ${N("run|B0|9|epochs_run", "i")}, after which early stopping ended the run; the other nine B0 runs ran longer. The balanced runs of seed 9 reached ${N("run|B1|9|val_macro_f1", "p2")} % (B1) and ${N("run|B2|9|val_macro_f1", "p2")} % (B2). Without seed 9 the mean B1 and B2 differences are slightly negative. For B3 and B4 the leave-one-out ranges stay below zero (B3: ${N("sens|B3|val_macro_f1|leave_one_out_min", "s2raw")} to ${N("sens|B3|val_macro_f1|leave_one_out_max", "s2raw")}; B4: ${N("sens|B4|val_macro_f1|leave_one_out_min", "s2raw")} to ${N("sens|B4|val_macro_f1|leave_one_out_max", "s2raw")} points).`),
  para("Possible explanation, not tested: the validation curve at learning rate 1e-3 is noisy early in training, so that patience-7 early stopping can end a run on a temporary plateau. Nothing was changed or repeated; the run is part of the analysis because it satisfies the protocol."),
  h2("4.5  Per-class performance and minority classes"),
  caption("Table", "perclass", "Per-class F1 (%), mean over seeds 0–9.", "table24_p3x_per_class.csv."),
  table(["Class", ...ARMS], CLASSES.map((c) => [c, ...ARMS.map((a) => N(`pc|${a}|all_0-9|${c}|f1|mean`, "p2"))]), [2900, 1000, 1000, 1000, 1000, 1000, 1000], { size: 16 }),
  figure("fig21_p3x_per_class_heatmap", 600),
  caption("Figure", "perclass", "Per-class recall and F1, mean over ten seeds.", "fig21_p3x_per_class_heatmap.*"),
  figure("fig22_p3x_per_class_delta"),
  caption("Figure", "delta", "Change of per-class precision, recall and F1 against the baseline.", "fig22_p3x_per_class_delta.*"),
  caption("Table", "minority", "Recall (%) of the minority classes and their mean, seeds 0–9.", "table25_p3x_minority_recall.csv."),
  table(["Class", ...ARMS], [...T9.filter((r) => r.minority_class === "True").map((r) => r.class), "mean over the 7 minority classes"].map((c) =>
    [c === "mean over the 7 minority classes" ? "Mean of the minority classes" : c, ...ARMS.map((a) => N(`mr|${a}|${c}|mean`, "p2"))]),
    [2900, 1000, 1000, 1000, 1000, 1000, 1000], { size: 16 }),
  figure("fig23_p3x_minority_recall", 590),
  caption("Figure", "minority", "Recall of the minority classes, mean ± SD over ten seeds.", "fig23_p3x_minority_recall.*"),
  para(`Observed: apart from Black-grass, every minority class has a mean recall of at least 95 % in every configuration. Differences in mean minority-class recall are small: ${iv("B1", "minority_recall")} (B1), ${iv("B2", "minority_recall")} (B2), ${iv("B3", "minority_recall")} (B3) and ${iv("B4", "minority_recall")} points (B4), all with intervals that include zero.`),
  h2("4.6  Black-grass and Loose Silky-bent"),
  caption("Table", "blackgrass", "Black-grass precision, recall and F1 (%, mean ± SD) and mean confusion counts per run (53 Black-grass and 131 Loose Silky-bent validation images).", "table20_p3x_summary_by_arm.csv."),
  table(["Arm", "Precision", "Recall", "F1", "BG → LSB", "LSB → BG"],
    ARMS.map((a) => [a, pm(a, "black_grass_precision"), pm(a, "black_grass_recall"), pm(a, "black_grass_f1"),
      N(`d|${a}|all_0-9|bg_as_lsb|mean`, "f1"), N(`d|${a}|all_0-9|lsb_as_bg|mean`, "f1")]), [600, 1800, 1800, 1800, 1100, 1100], { size: 16 }),
  figure("fig24_p3x_black_grass", 600),
  caption("Figure", "blackgrass", "Black-grass metrics and the two directions of confusion.", "fig24_p3x_black_grass.*"),
  figure("fig26_p3x_bg_lsb_errors"),
  caption("Figure", "bglsb", "Where Black-grass and Loose Silky-bent errors go, summed over ten seeds.", "fig26_p3x_bg_lsb_errors.*"),
  caption("Table", "confusions", "Errors summed over ten seeds: total, errors between the two grasses and their share.", "table26_p3x_confusions.csv."),
  table(["Arm", "All errors", "BG → LSB", "LSB → BG", "Between the two grasses", "Share (%)"],
    ARMS.map((a) => [a, N(`cmt|${a}|total_errors_10_seeds`, "i"), N(`cm|${a}|${BG}|${LSB}`, "i"), N(`cm|${a}|${LSB}|${BG}`, "i"),
      N(`cmt|${a}|bg_lsb_pair_errors`, "i"), N(`cmt|${a}|bg_lsb_pair_share`, "p1")]), [600, 1300, 1200, 1200, 2300, 1100], { size: 16 }),
  figure("fig25_p3x_confusion_matrices", 560),
  caption("Figure", "confusion", "Confusion matrices summed over ten seeds.", "fig25_p3x_confusion_matrices.*"),
  para(`Observed: the confusion between the two grasses is the largest source of errors in every configuration. Under the weighted loss on EfficientNet-B0, the mean change of Black-grass recall was ${iv("B1", "black_grass_recall")} points and that of precision ${iv("B1", "black_grass_precision")} points; Black-grass F1 changed by ${iv("B1", "black_grass_f1")} points. On ConvNeXt-Tiny both balanced configurations have a lower mean Black-grass F1 than C0 (${iv("B3", "black_grass_f1")} and ${iv("B4", "black_grass_f1")} points). Possible explanation, not tested: reweighting moves the decision boundary between two visually similar classes and exchanges one error direction for the other without improving their separation.`),
  h2("4.7  Image-level and persistent errors"),
  caption("Table", "changes", "Validation images fixed and broken relative to the baseline of the same seed, summed over ten seeds.", "table27_p3x_image_changes.csv."),
  table(["Comparison", "Fixed", "Broken", "Net", "Fixed (two grasses)", "Broken (two grasses)"],
    NEW.map((a) => [L(a), N(`chg|${a}|fixed`, "i"), N(`chg|${a}|broken`, "i"), N(`chg|${a}|net`, "si"), N(`chg|${a}|fixed_bg_or_lsb`, "i"), N(`chg|${a}|broken_bg_or_lsb`, "i")]),
    [1400, 1100, 1100, 1100, 2200, 2200], { size: 16 }),
  para(`Across the 60 runs, ${N("err|images", "i")} images account for ${N("err|errors", "c")} errors. ${N("err|once", "i")} images were wrong in a single run only. ${N("err|atleast_images|60", "i")} images were wrong in all 60 runs (all of them already wrong in all 18 runs of seeds 0–2), and ${N("err|atleast_images|30", "i")} images wrong in at least half of the runs account for ${N("err|atleast_errors|30", "i")} errors; ${N("err|atleast_strict|30", "i")} of these ${N("err|atleast_images|30", "i")} belong to the strict subset and ${N("err|atleast_grass|30", "i")} are Black-grass or Loose Silky-bent (${T("persistent")}, ${F("persistent")}).`),
  caption("Table", "persistent", "Images misclassified in at least 30 of the 60 runs. Probability: mean top-class probability over the wrong runs.", "table28_p3x_error_images.csv."),
  table(["Image", "True class", "Most frequent prediction", "Wrong runs", "Probability"],
    errAtLeast(30).map((r) => [r.filepath.split("/")[1].replace(".png", ""), r.true, r.most_frequent_wrong_prediction,
      N(`err|k|${r.filepath}|wrong_of_60_runs`, "i"), N(`err|k|${r.filepath}|mean_top_probability_when_wrong`, "f2")]), [1700, 2400, 2700, 1100, 1100], { leftCols: [1, 2], size: 15 }),
  figure("fig28_p3x_persistent_errors", 560),
  caption("Figure", "persistent", "Error frequency per validation image and the most frequently misclassified images.", "fig28_p3x_persistent_errors.*"),
  para("Observed: the most persistent errors are shared by both architectures and all three treatments, and several are made with high top-class probability. Possible explanations, none verified here: visually ambiguous young seedlings, images that carry too little detail at 224 × 224 pixels, or label errors. The images are not stored locally and were not inspected for this report; no label was changed."),
  h2("4.8  Training behaviour"),
  caption("Table", "training", "Mean over seeds 0–9: best epoch, epochs run, number of runs that early stopping ended before epoch 30, and training time.", "table29_p3x_training.csv."),
  table(["Arm", "Best epoch", "Epochs run", "Ended before epoch 30", "Training time (min)", "Seconds per epoch"],
    ARMS.map((a) => [a, N(`tr|${a}|all_0-9|best_epoch|mean`, "f1"), N(`tr|${a}|all_0-9|epochs_run|mean`, "f1"), N(`tr|${a}|all_0-9|runs_with_early_stop|mean`, "i"),
      N(`tr|${a}|all_0-9|train_seconds|mean`, "min"), N(`tr|${a}|all_0-9|seconds_per_epoch|mean`, "f1")]), [600, 1300, 1300, 2000, 2000, 1900], { size: 16 }),
  figure("fig27_p3x_learning_curves"),
  caption("Figure", "curves", "Learning curves of all runs with the median per configuration.", "fig27_p3x_learning_curves.*"),
  para("Training times come from different Kaggle sessions and hosts and are not a controlled cost comparison."),
);

// ---- 5 decisions
const crit = (a, c) => { const r = find(T23, (x) => x.rule.startsWith("extended") && x.arm === a && x.criterion === c); const t = r.passed === "True" ? "pass" : "fail";
  return c === "positive_seeds" ? `${N(`sel|extended|${a}|${c}`, "i")} of 10: ${t}` : `${N(`sel|extended|${a}|${c}`, "s2")}: ${t}`; };
add(h1("5  Selection decisions"),
  caption("Table", "decision", "Extended rule over seeds 0–9: observed value and outcome per criterion (changes in percentage points).", "table23_p3x_selection.csv."),
  table(["Arm", "Mean macro-F1 gain", "Positive seeds", "Accuracy change", "Strict macro-F1 change", "Qualifies"],
    NEW.map((a) => [a, crit(a, "mean_gain"), crit(a, "positive_seeds"), crit(a, "accuracy_guard"), crit(a, "strict_guard"), find(T23, (x) => x.rule.startsWith("extended") && x.arm === a && x.criterion === "mean_gain").arm_qualifies === "True" ? "yes" : "no"]),
    [600, 2000, 1700, 1800, 2200, 1100], { size: 16 }),
  note([b("Decision. "), run("EfficientNet-B0: keep the unbalanced baseline B0. ConvNeXt-Tiny: keep the unbalanced baseline C0. No balanced configuration qualifies under the extended rule, and none qualified under the original three-seed rule; the extension does not change either decision.")]),
  caption("Table", "history", "Original and extended analysis side by side (macro-F1, percentage points).", "table22_p3x_intervals_3_7_10.csv, table23_p3x_selection.csv."),
  table(["Comparison", "Gain, seeds 0–2", "Interval, seeds 0–2", "Gain, seeds 0–9", "Interval, seeds 0–9", "Decision (both rules)"],
    NEW.map((a) => [L(a), iv(a, "val_macro_f1", "original_0-2"), ci(a, "val_macro_f1", "original_0-2"), iv(a, "val_macro_f1"), ci(a, "val_macro_f1"), "not selected"]),
    [1100, 1300, 1900, 1300, 1900, 1900], { size: 16, leftCols: [5] }),
);

// ---- 6 discussion
add(h1("6  Discussion"),
  para([b("What was observed. "), run("Neither balancing method produced a gain that meets the decision rule on either architecture. On ConvNeXt-Tiny both methods were lower than the baseline on average for every overall metric. On EfficientNet-B0 the average differences were close to zero and depended on single runs; the weighted loss traded errors between Black-grass and Loose Silky-bent.")]),
  para([b("Possible explanations, not established by these experiments. "), run("The imbalance is moderate, the smallest classes are already recognised well by the baselines, and the dominant error is a confusion between two similar grasses, which reweighting by class frequency does not address directly. ImageNet pretraining and strong augmentation may further reduce the effect of the class counts. For weighted sampling, drawing with replacement shows fewer distinct images of frequent classes per epoch, which may add variability.")]),
  para([b("What the extension added. "), run("The B1 gains seen with three seeds became smaller, the intervals narrowed for most comparisons, and the larger standard deviations show that three seeds gave an optimistic picture of stability. The extension also exposed a failure mode, an early-stopped weak run, that three seeds had not shown.")]),
  para([b("What the results do not show. "), run("They do not show that the methods are ineffective on other data, with other weightings, or with a different imbalance. Differences between architectures are descriptive, since learning rates differ and architecture comparison was not the question of this phase.")]),
  h1("7  Limitations"),
  bullet("Validation only. The same 950 images selected learning rates (Phase 2) and checkpoints and are used for the comparison; absolute values are likely optimistic. No test-set estimate exists."),
  bullet("The extension was decided after observing the three-seed results; it is exploratory. The ten-seed set contains the observations that motivated it."),
  bullet("One split. Variability over splits or over new images is not measured; intervals reflect training randomness only."),
  bullet("Many comparisons without adjustment; no hypothesis test; normality of paired differences cannot be checked with ten values."),
  bullet("Seeds 0–2 of the baselines come from an earlier session and container image than their balanced counterparts; the re-evaluation gate found no differing label, which supports but does not prove equivalence of the environments."),
  bullet("One weighting rule per method (full inverse frequency); milder weightings were not tested."),
  bullet("Local verification cannot repeat inference, because the image data are not stored locally; logits and full probability vectors were not saved during training."),
);

// ---- 8, 9
add(h1("8  Reproducibility"),
  para("Code, configurations and the split are in the project folder. The extension notebooks (notebooks/phase3/extension/) embed their code with a SHA-256 check; the executed sources were downloaded again and are identical to the prepared files. Training is not bit-reproducible on the GPU. The following commands reproduce the local analysis from the backed-up artifacts:", { after: 60 }),
  bullet("scripts/build_phase3_ext_backup_manifest.py (backup manifest and re-check of earlier artifacts)"),
  bullet("scripts/phase3_ext_analysis.py (statistics and decisions), scripts/verify_phase3_ext_results.py (independent verification)"),
  bullet("scripts/build_phase3_ext_assets.py (tables and figures), build_phase3_ext_report.cjs, build_phase3_ext_pdf.cjs, verify_phase3_ext_report.py"),
  h1("9  Verification and backup"),
  para(`The verification script imports nothing from the training package, recomputes all metrics from the predictions with its own implementation and scikit-learn, re-implements the statistics and both rules, and compares them with the analysis files. It also checks the identity of the validation samples and class mapping across all 60 runs, the SHA-256 values recorded on Kaggle at the end of each new run, the strict loading of all 60 checkpoints, the start gates, logs and notebook sources, and agreement with the published three-seed values.`),
  caption("Table", "verification", "Independent verification of the 60 runs.", "results/phase3_extension/verification/verification_60_runs.md."),
  table(["Group", "Passed", "Total"], ver.groups.map((g) => [g.group, N(`ver|gpassed|${g.group}`, "i"), N(`ver|gtotal|${g.group}`, "i")]), [5400, 1500, 1500], { size: 16 }),
  caption("Table", "backup", "Extension backup (all versions of both notebooks).", "results/kaggle_backup_phase3_extension/MANIFEST_PHASE3_EXT_SUMMARY.md."),
  table(["Folder", "Files", "Size (MB)", "Checkpoints", "State"],
    man.notebooks.map((n) => [n.folder, N(`man|nbfiles|${n.folder}`, "i"), N(`man|nbbytes|${n.folder}`, "mb"), N(`man|nbpt|${n.folder}`, "i"), n.state]), [3300, 900, 1300, 1300, 2500], { leftCols: [4], size: 16 }),
  para(`The backup holds ${N("man|files", "i")} files (${N("man|bytes", "gb")} GB), all readable, with ${N("man|failures", "i")} failures; the output files of both executed notebooks match the file lists on Kaggle. The ${N("man|count|Phase-1/2 backup files unchanged (MANIFEST.csv)|1", "i")} files of the Phase 1 and 2 backup, the ${N("man|count|Phase-3 backup files unchanged (MANIFEST_PHASE3.csv)|1", "i")} files of the original Phase 3 backup and ${N("man|count|pre-existing project files unchanged|1", "c")} project files recorded before this work are unchanged.`),
  para([b("Not verifiable locally. "), run("Re-inference from the checkpoints on the validation images; logits (not saved); the pretrained weight files and the GPU and container environment as used on Kaggle, for which only the records written by the sessions are available. Checkpoints were loaded locally with newer library versions than those used for training.")]),
);

// ---- 10
add(h1("10  Conclusions and recommendations for Phase 4"),
  para("With ten seeds per configuration, inverse-frequency weighted loss and weighted sampling did not improve validation macro-F1 enough to be selected on EfficientNet-B0 or ConvNeXt-Tiny. The unbalanced ConvNeXt-Tiny C0 remains the strongest configuration studied, on validation data."),
  para("Recommendations; none of this has been started:", { after: 60 }),
  bullet("Carry C0 forward as the reference model and keep B0 as the small-model reference, both without class balancing."),
  bullet("Fix the evaluation protocol, metrics, number of seeds and decision rules for Phase 4 before any run, and treat early stopping of EfficientNet-B0 as a known risk (for example by reviewing patience or minimum epochs as a pre-declared change)."),
  bullet("Inspect the persistently misclassified images manually before further modelling; report suspected label errors without changing labels automatically."),
  bullet("If the grass confusion is targeted, consider higher input resolution as a hypothesis to test; ensembles or test-time augmentation can be evaluated on the existing checkpoints."),
  bullet("Plan an independent estimate (grouped cross-validation, and an explicitly approved Kaggle submission) before making claims about generalisation."),
);

// ---- appendices
add(h1("Appendix A: all 60 runs"),
  caption("Table", "allruns", "Single runs (percent; best epoch).", "table19_p3x_all_runs.csv."),
  table(["Arm", "Seed", "Accuracy", "Macro-F1", "Strict macro-F1", "Minority recall", "BG F1", "Best epoch"],
    ARMS.flatMap((a) => SEEDS.map((s) => [a, String(s), ...["val_accuracy", "val_macro_f1", "strict_macro_f1", "minority_recall", "black_grass_f1"].map((m) => N(`run|${a}|${s}|${m}`, "p2")), N(`run|${a}|${s}|best_epoch`, "i")])),
    [600, 600, 1200, 1200, 1500, 1500, 1100, 1100], { size: 14 }),
  h1("Appendix B: file locations"),
  caption("Table", "files", "Where the evidence and the generators are stored.", ""),
  table(["Content", "Path"], [
    ["Original backups (seeds 0–2)", "results/kaggle_backup/ (MANIFEST.csv, MANIFEST_PHASE3.csv)"],
    ["Extension backup (seeds 3–9)", "results/kaggle_backup_phase3_extension/ (MANIFEST_PHASE3_EXT.csv)"],
    ["Analysis and verification", "results/phase3_extension/analysis/, results/phase3_extension/verification/"],
    ["Tables and figures", "paper_assets/tables/table19_p3x_* to table32_p3x_*, paper_assets/figures/fig16_p3x_* to fig28_p3x_*"],
    ["Captions", "paper_assets/captions_phase3_extended.md"],
    ["Plan and launch record", "docs/phase3_extension_plan.md, results/phase3_extension/launch/launch_record.md"],
    ["Paper summary", "docs/paper_ready_results_phase3_extended.md"],
    ["Historical three-seed report", "docs/Phase_3_Experimental_Results.docx / .pdf"],
  ], [2700, 6700], { leftCols: [1], size: 16 }),
);

// ------------------------------------------------------------------------------------------------ paper-ready markdown
const mdTable = (head, rows) => [`| ${head.join(" | ")} |`, `|${head.map(() => "---").join("|")}|`, ...rows.map((r) => `| ${r.join(" | ")} |`)].join("\n");
const MD = [
  "# Paper-ready results – class balancing with ten seeds (Phase 3, extended)",
  "",
  "**Status:** validation results only (pinned grouped split, " + `${N("split|val", "i")} images). Supplementary analysis decided after the three-seed results were known: not preregistered, not confirmatory. No independent test result and no statistical significance may be claimed. All numbers are checked against the original run files (paper_assets/report_verification_phase3_extended.md).`,
  "",
  "## Method paragraph",
  "",
  `We compared inverse-frequency weighted cross-entropy and inverse-frequency weighted random sampling with an unbalanced baseline for EfficientNet-B0 and ConvNeXt-Tiny (ImageNet pretrained), using ten seeds per configuration (60 runs) on a fixed grouped split (${N("split|train", "c")} training, ${N("split|val", "i")} validation images, 12 classes; ${N("split|min", "i")} to ${N("split|max", "i")} training images per class). All other settings were identical within an architecture. We report the mean ± standard deviation over seeds and paired per-seed differences to the baseline with t-based 95 % intervals, which describe training variability on this validation set only. A configuration was to be selected if its mean macro-F1 gain was at least 0.25 points, positive in at least 7 of 10 seeds, without a mean accuracy loss above 0.5 points or a loss of macro-F1 on a stricter subset. The study was extended from three to ten seeds after the three-seed results had been observed.`,
  "",
  "## Results paragraphs",
  "",
  `Neither balancing method met the selection rule on either architecture (Table A). The unbalanced ConvNeXt-Tiny reached the highest mean accuracy (${dm("C0", "val_accuracy")} %) and macro-F1 (${pm("C0", "val_macro_f1")} %). On ConvNeXt-Tiny, weighted loss and weighted sampling changed macro-F1 by ${iv("B3", "val_macro_f1")} (95 % interval ${ci("B3", "val_macro_f1")}) and ${iv("B4", "val_macro_f1")} points (${ci("B4", "val_macro_f1")}) and exceeded the baseline in ${up("B3", "val_macro_f1")} and ${up("B4", "val_macro_f1")} of 10 seeds. On EfficientNet-B0 the changes were ${iv("B1", "val_macro_f1")} (${ci("B1", "val_macro_f1")}) and ${iv("B2", "val_macro_f1")} points (${ci("B2", "val_macro_f1")}); leaving out a single early-stopped baseline run turns both means slightly negative (${N("sens|B1|val_macro_f1|mean_without_that_seed", "s2raw")} and ${N("sens|B2|val_macro_f1|mean_without_that_seed", "s2raw")}; post-hoc check).`,
  "",
  `The seed-to-seed standard deviation of macro-F1 estimated from ten seeds was larger than from three seeds for five of the six configurations, e.g. ${sd("B0", "val_macro_f1")} versus ${sd("B0", "val_macro_f1", "original_0-2")} points for the EfficientNet-B0 baseline. Black-grass and Loose Silky-bent remained the dominant confusion. Weighted loss on EfficientNet-B0 reduced Black-grass images predicted as Loose Silky-bent (${iv("B1", "bg_as_lsb")} per run) but increased the reverse error on average (${iv("B1", "lsb_as_bg")}), and Black-grass F1 changed by ${iv("B1", "black_grass_f1")} points. ${N("err|atleast_images|60", "i")} validation images were misclassified by all 60 runs.`,
  "",
  "## Table A – six configurations, ten seeds (mean ± SD, %)",
  "",
  mdTable(["Configuration", "Accuracy", "Macro-F1", "Minority recall", "Black-grass F1"],
    ARMS.map((a) => [`${a} ${ARCH[MODEL(a)].label}, ${STRAT[a] === "none" ? "baseline" : STRAT[a]}`, pm(a, "val_accuracy"), pm(a, "val_macro_f1"), pm(a, "minority_recall"), pm(a, "black_grass_f1")])),
  "",
  "## Table B – paired macro-F1 difference to the baseline (percentage points)",
  "",
  mdTable(["Comparison", "Seeds 0–2", "Higher (of 3)", "Seeds 0–9", "95 % interval (0–9)", "Higher (of 10)", "Selected"],
    NEW.map((a) => [L(a), iv(a, "val_macro_f1", "original_0-2"), up(a, "val_macro_f1", "original_0-2"), iv(a, "val_macro_f1"), ci(a, "val_macro_f1"), up(a, "val_macro_f1"), "no"])),
  "",
  "## Discussion and limitations (short)",
  "",
  "The class imbalance is moderate and the main error is a confusion between two similar grasses, which frequency-based reweighting does not target directly; this explanation was not tested. Limitations: validation data only, also used for checkpoint selection; one split; exploratory extension; no multiplicity adjustment; one weighting rule per method.",
  "",
  "## Figure recommendations for the eight-page paper",
  "",
  "1. **Main figure:** `fig19_p3x_three_vs_ten` (paired differences, three versus ten seeds), full width. It carries the central result.",
  "2. **Second figure, if space allows:** `fig16_p3x_main_results` (all seeds, mean ± SD), full width; otherwise rely on Table A.",
  "3. **Error analysis, optional:** `fig26_p3x_bg_lsb_errors` (small, one column).",
  "4. **Supplement only:** `fig18`, `fig21`, `fig22`, `fig25`, `fig27`, `fig28`.",
  "",
  "Suggested caption for the main figure: “Mean paired difference to the unbalanced baseline of the same architecture, with 95 % intervals over training seeds (validation split). Seeds 3–9 were added after the results of seeds 0–2 had been observed.”",
  "",
  "## Wording",
  "",
  "- Write “on the validation split”, never “test performance” or “generalises”.",
  "- Write “did not meet the pre-defined selection rule”, not “has no effect”.",
  "- Do not write “significant”; give the difference, the interval and the number of seeds.",
  "- Call the ten-seed analysis “supplementary”; mention that it was decided after the first results.",
  "",
].join("\n");
const mdParsed = parseClaims(MD);

// ------------------------------------------------------------------------------------------------ document
const children = C.map((thunk) => thunk());
const header = "Plant Seedlings Classification – Phase 3 extended results, ten seeds (validation only)";
const doc = new Document({
  creator: "Plant Seedlings ML project",
  title: "Phase 3 Extended 10-Seed Results",
  description: "Verified ten-seed validation results of the class-balancing study (supplementary analysis)",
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
  fs.writeFileSync(path.join(ROOT, "docs", "paper_ready_results_phase3_extended.md"), mdParsed.text);
  fs.writeFileSync(CLAIMS, JSON.stringify({ claims: claims.filter((c) => used.has(c.id)), runs: ledger, markdown: mdParsed }, null, 0));
  console.log(`wrote ${path.relative(ROOT, OUT)} (${(buf.length / 1e6).toFixed(2)} MB, ${tableNo} tables, ${figNo} figures, ${used.size} data claims, ${ledger.length} text runs)`);
});
