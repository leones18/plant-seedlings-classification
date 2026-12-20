/*
 * Build docs/Phase_3_Experimental_Results.docx from the verified Phase-3 assets (same layout as the Phase-1/2 report).
 *
 *   NODE_PATH=<dir with node_modules/docx> node scripts/build_phase3_report.cjs
 *
 * Run after scripts/verify_phase3_results.py and scripts/build_phase3_assets.py. Every number that comes from data is
 * inserted through N(key, format) and recorded in paper_assets/phase3_report_claims.json; scripts/verify_phase3_report.py
 * recomputes each key from the ORIGINAL Kaggle files and checks the text of the finished document. Tested with docx 9.5.1.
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
const BK = path.join(ROOT, "results", "kaggle_backup");
const OUT = path.join(ROOT, "docs", "Phase_3_Experimental_Results.docx");
const CLAIMS = path.join(ROOT, "paper_assets", "phase3_report_claims.json");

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

const cross = json(path.join(ROOT, "paper_assets", "crosscheck_phase3.json"));
const man = json(path.join(BK, "MANIFEST_PHASE3.json"));
if (cross.passed !== cross.total || man.failures.length) throw new Error("verification or backup manifest not clean");
const T9 = readCsv("table9_p3_class_balance.csv"), T10 = readCsv("table10_p3_all_runs.csv"), T11 = readCsv("table11_p3_summary_by_arm.csv");
const T12 = readCsv("table12_p3_paired_deltas.csv"), T14 = readCsv("table14_p3_per_class.csv"), T15 = readCsv("table15_p3_confusions.csv");
const T16 = readCsv("table16_p3_image_changes.csv"), T17 = readCsv("table17_p3_error_images.csv");

const ARMS = ["B0", "B1", "B2", "C0", "B3", "B4"], NEW = ["B1", "B2", "B3", "B4"], SEEDS = [0, 1, 2];
const ARCH = { efficientnet_b0: { base: "B0", arms: ["B1", "B2"], lr: "0.001", label: "EfficientNet-B0" },
  convnext_tiny: { base: "C0", arms: ["B3", "B4"], lr: "0.0001", label: "ConvNeXt-Tiny" } };
const MODEL = (a) => (["B0", "B1", "B2"].includes(a) ? "efficientnet_b0" : "convnext_tiny");
const BASE = (a) => ARCH[MODEL(a)].base;
const STRAT = { B0: "none", C0: "none", B1: "weighted loss", B3: "weighted loss", B2: "weighted sampler", B4: "weighted sampler" };
const CLASSES = T9.map((r) => r.class);
const BG = "Black-grass", LSB = "Loose Silky-bent";
const runDir = (a, s) => {
  const m = MODEL(a), tail = path.join(m, `lr${ARCH[m].lr}_seed${s}`);
  if (a === BASE(a)) return path.join(BK, "phase2b_e3_e4_notebook428cc7fd3f_v1/kaggle_output/outputs_e3_e4/runs", tail);
  const folder = m === "efficientnet_b0" ? "phase3_efficientnet_b0_notebookd88e9f6b27_v1" : "phase3_convnext_tiny_notebook65ee84282e_v1";
  return path.join(BK, folder, "kaggle_output/outputs_p3/runs", a, tail);
};
const metricsJson = Object.fromEntries(ARMS.flatMap((a) => SEEDS.map((s) => [`${a}${s}`, json(path.join(runDir(a, s), "metrics.json"))])));
const envJson = json(path.join(runDir("B1", 0), "environment.json"));
const mean = (v) => v.reduce((a, x) => a + x, 0) / v.length;
const find = (rows, cond) => { const r = rows.filter(cond); if (r.length !== 1) throw new Error("lookup not unique: " + cond.toString()); return r[0]; };
const num = (x) => { const v = Number(x); if (Number.isNaN(v)) throw new Error("not a number: " + x); return v; };
const folderOf = (v) => man.notebooks.find((n) => n.folder.startsWith(`phase3_smoke_notebookfb0a8015fb_v${v}_`)).folder;
const pairErrors = (rows) => rows.filter((r) => [BG, LSB].includes(r.true));

function lookup(key) {
  const p = key.split("|");
  switch (p[0]) {
    case "sum": return num(find(T11, (r) => r.arm === p[1] && r.metric === p[2])[p[3]]);                    // arm, metric, mean|sd
    case "delta": return num(find(T12, (r) => r.arm === p[1] && r.metric === p[2])[p[3]]);                  // arm, metric, mean|seedK|seeds_up
    case "run": return num(find(T10, (r) => r.arm === p[1] && r.seed === p[2])[p[3]]);                      // arm, seed, metric
    case "pc": return num(find(T14, (r) => r.arm === p[1] && r.class === p[2] && r.metric === p[3])[p[4]]); // arm, class, metric, mean|sd
    case "pcdelta": return lookup(`pc|${p[1]}|${p[2]}|${p[3]}|mean`) - lookup(`pc|${BASE(p[1])}|${p[2]}|${p[3]}|mean`);
    case "cls": return num(find(T9, (r) => r.class === p[1])[p[2]]);                                        // class, column
    case "split": {
      if (p[1] === "ratio") return Math.max(...T9.map((r) => num(r.train_images))) / Math.min(...T9.map((r) => num(r.train_images)));
      if (p[1] === "mean") return T9.reduce((a, r) => a + num(r.train_images), 0) / T9.length;
      if (p[1] === "minority") return T9.filter((r) => r.minority_class === "True").length;
      if (p[1] === "classes") return T9.length;
      if (p[1] === "max") return Math.max(...T9.map((r) => num(r.train_images)));
      if (p[1] === "min") return Math.min(...T9.map((r) => num(r.train_images)));
      return T9.reduce((a, r) => a + num(r[`${p[1]}_images`]), 0);
    }
    case "strictn": return json(path.join(runDir("B1", 0), "strict_metrics.json")).strict.n;
    case "cm": {                                                                                            // arm, true, predicted
      const r = T15.filter((x) => x.arm === p[1] && x.true_class === p[2] && x.predicted_class === p[3]);
      return r.length ? num(r[0].count_3_seeds) : 0;
    }
    case "onepoint": return p[1] === "val" ? 1 / lookup("split|val") : 1 / lookup(`cls|${BG}|val_images`);
    case "nruns": return p[1] === "all" ? T10.length : T10.filter((r) => MODEL(r.arm) === p[1] && NEW.includes(r.arm)).length;
    case "maxother": return Math.max(...T15.filter((r) => !([BG, LSB].includes(r.true_class) && [BG, LSB].includes(r.predicted_class))).map((r) => num(r.count_3_seeds)));
    case "errtotal": return num(T15.find((r) => r.arm === p[1]).total_errors_3_seeds);
    case "pairerr": return num(T15.find((r) => r.arm === p[1]).bg_lsb_pair_errors);
    case "pairshare": return lookup(`pairerr|${p[1]}`) / lookup(`errtotal|${p[1]}`);
    case "chg": return num(find(T16, (r) => r.arm === p[1] && r.seed === p[2])[p[3]]);                      // arm, seed, column
    case "chgsum": return T16.filter((r) => r.arm === p[1]).reduce((a, r) => a + num(r[p[2]]), 0);          // arm, column
    case "chgmin": return Math.min(...T16.map((r) => num(r[p[1]])));
    case "chgmax": return Math.max(...T16.map((r) => num(r[p[1]])));
    case "img": {
      const e = T17.map((r) => ({ ...r, k: num(r.wrong_of_18_runs) }));
      const atLeast = (n) => e.filter((r) => r.k >= n);
      if (p[1] === "images") return e.length;
      if (p[1] === "errors") return e.reduce((a, r) => a + r.k, 0);
      if (p[1] === "atleast_images") return atLeast(+p[2]).length;
      if (p[1] === "atleast_errors") return atLeast(+p[2]).reduce((a, r) => a + r.k, 0);
      if (p[1] === "atleast_strict") return atLeast(+p[2]).filter((r) => r.strict_subset === "True").length;
      if (p[1] === "atleast_pair") return pairErrors(atLeast(+p[2])).length;
      if (p[1] === "once") return e.filter((r) => r.k === 1).length;
      if (p[1] === "pair_images") return pairErrors(e).length;
      if (p[1] === "pair_errors") return pairErrors(e).reduce((a, r) => a + r.k, 0);
      if (p[1] === "k") return num(find(T17, (r) => r.filepath === p[2])[p[3]]);
      throw new Error(key);
    }
    case "loss": return mean(SEEDS.map((s) => metricsJson[`${p[1]}${s}`].val_loss));
    case "epochsec": return mean(SEEDS.map((s) => metricsJson[`${p[1]}${s}`].mean_epoch_seconds));
    case "params": return metricsJson[`${ARCH[p[1]].base}0`].num_parameters;
    case "log": return cross.logs[p[1]][p[2]];
    case "logtime": {
      const f = folderOf(p[1]);
      return Math.max(...json(path.join(BK, f, "kaggle_output", "notebookfb0a8015fb.log")).map((r) => r.time));
    }
    case "reload": return cross.smoke.v6.reload[p[1]][p[2]];
    case "v2loss": return num(cross.smoke.v2.failed_check.detail.match(p[1] === "amp" ? /^([\d.]+) vs/ : /vs\.? ([\d.]+)/)[1]);
    case "estimate": return cross.smoke.v6_estimate[p[1]];
    case "cross": return p[1] === "passed" ? cross.passed : p[1] === "total" ? cross.total : cross.groups.find((g) => g.group === p[2])[p[1] === "gpassed" ? "passed" : "total"];
    case "overlay": return cross.provenance[Object.keys(cross.provenance).find((f) => f.includes(p[1]))].overlay_files;
    case "man": {
      if (p[1] === "files") return man.files.length;
      if (p[1] === "readable") return man.files.filter((f) => f.check.startsWith("ok") || f.check.startsWith("not opened")).length;
      if (p[1] === "bytes") return man.files.reduce((a, f) => a + f.bytes, 0);
      if (p[1] === "failures") return man.failures.length;
      if (p[1] === "newckpt") return man.checkpoint_loads.filter((x) => x.kind === "new run" && !x.problems.length).length;
      if (p[1] === "ckpt") return man.checkpoint_loads.filter((x) => !x.problems.length).length;
      if (p[1] === "old") return man.phase12_manifest_reverified.unchanged;
      if (p[1] === "hashes") return man.kaggle_recorded_checkpoint_hashes.filter((x) => x.match).length;
      if (p[1] === "copies") return Object.values(man.baseline_copy_identity).reduce((a, x) => a + x.equal, 0);
      if (p[1] === "copyckpt") return Object.values(man.baseline_copy_identity).reduce((a, x) => a + x.checkpoints_equal, 0);
      const nb = man.notebooks.find((n) => n.folder === p[2]);
      if (p[1] === "nbfiles") return nb.n_files;
      if (p[1] === "nbbytes") return nb.total_bytes;
      if (p[1] === "nbpt") return nb.checkpoints_pt;
      if (p[1] === "nbout") return num(nb.output_files_downloaded_vs_remote.split("/")[0]);
      if (p[1] === "nbzip") return nb.zip_checks.length ? nb.zip_checks[0].members_compared : 0;
      if (p[1] === "zipbytes") return nb.zip_checks[0].bytes;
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

const TABLES = ["matrix", "classes", "protocol", "versions", "allruns", "sumEff", "sumCnx", "deltas", "changes", "f1", "recall", "precision",
  "blackgrass", "persistent", "confusions", "curves", "criteria", "decision", "verification", "backup", "files", "corrections"];
const FIGURES = ["imbalance", "main", "deltas", "perclass", "blackgrass", "confusion", "curves"];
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
const pm = (a, m) => `${N(`sum|${a}|${m}|mean`, "p2")} ± ${N(`sum|${a}|${m}|sd`, "p2")}`;
const dmean = (a, m) => N(`delta|${a}|${m}|mean`, "s2");
const up = (a, m) => N(`delta|${a}|${m}|seeds_up`, "i");
const NAME = (a) => `${a} (${ARCH[MODEL(a)].label}, ${STRAT[a] === "none" ? "no balancing" : STRAT[a]})`;

// ---- title page
add(
  () => { const r = new TextRun({ text: "Plant Seedlings Classification", font: FONT, size: 52, bold: true, color: INK }); r.__ledger = parseClaims("Plant Seedlings Classification");
    return P({ spacing: { before: 2400, after: 200 }, alignment: AlignmentType.LEFT }, [r]); },
  () => { const t = "Phase 3 Experimental Results: effect of two class-balancing strategies on EfficientNet-B0 and ConvNeXt-Tiny";
    const r = new TextRun({ text: t, font: FONT, size: 30, color: MUTED }); r.__ledger = parseClaims(t); return P({ spacing: { after: 480 }, alignment: AlignmentType.LEFT }, [r]); },
  para([b("Project: "), run("FAU Machine Learning Challenge (Master's programme), Kaggle competition “Plant Seedlings Classification”")], { align: AlignmentType.LEFT, after: 60 }),
  para([b("Report date: "), run("29 November 2026")], { align: AlignmentType.LEFT, after: 60 }),
  para([b("Evidence base: "), run("all versions of the three private Phase 3 Kaggle notebooks and the Phase 2 baseline runs, backed up locally with SHA-256 manifests (results/kaggle_backup/) and independently re-computed (paper_assets/crosscheck_report_phase3.md)")], { align: AlignmentType.LEFT, after: 360 }),
  note([b("Scope of the reported numbers. "), run("All performance figures are "), b("validation"), run(` results on the pinned grouped split v2d (${N("split|val", "i")} validation images; strict subset ${N("strictn", "i")}). The same validation set selected the checkpoints and, in Phase 2, the learning rates. `),
    b("No predictions for the Kaggle test set have been submitted, no independent test result exists, and no statistical significance is claimed.")]),
  pageBreak(),
  () => P({ spacing: { after: 120 } }, [run("Contents", { bold: true, size: 28 })]),
  () => new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  para([it("If the table of contents is empty, update the field in Word (right-click → Update Field).")], { after: 0, align: AlignmentType.LEFT }),
  pageBreak(),
);

// ---- 1 research question
add(h1("1  Research question and objectives"),
  para([run("Phase 3 addresses one question: "), b("How do class-balancing strategies affect overall classification performance and minority-class recognition?")]),
  para(`Phase 2 established unbalanced baselines and identified the confusion between Black-grass and Loose Silky-bent as the dominant error. The training classes are imbalanced (${N("split|min", "i")} to ${N("split|max", "i")} images). Phase 3 therefore tests two standard remedies, each in isolation, against the unchanged Phase 2 runs of the same architecture and seed:`, { after: 60 }),
  bullet("inverse-frequency weighted cross-entropy (the loss of a class is scaled by the inverse of its training frequency);"),
  bullet("inverse-frequency weighted random sampling (images of rare classes are drawn more often)."),
  para("Objectives: a controlled comparison in which only the balancing strategy differs; three seeds per arm; selection rules fixed before any full training run; macro-F1 as the primary metric, with minority-class recall and the Black-grass scores analysed alongside; documentation of negative results without tuning on intermediate results."),
  note([b("Outcome in one sentence. "), run(`None of the four balanced arms met the pre-defined criteria; the mean paired macro-F1 differences to the baselines were ${dmean("B1", "val_macro_f1")}, ${dmean("B2", "val_macro_f1")}, ${dmean("B3", "val_macro_f1")} and ${dmean("B4", "val_macro_f1")} percentage points (B1–B4), so both unbalanced baselines are kept.`)]),
);

// ---- 2 design
add(h1("2  Experimental design"),
  para(`The matrix (${T("matrix")}) crosses two architectures with three treatments of the class imbalance. The two baselines, B0 and C0, are the Phase 2 runs at the selected learning rate and were not retrained; the four balanced arms add ${N("man|newckpt", "i")} new runs (four arms × three seeds). Weighted loss and weighted sampling were never combined.`),
  caption("Table", "matrix", "Experiment matrix.", "configs/phase2/, configs/phase3/; results/kaggle_backup/."),
  table(["Arm", "Architecture", "Balancing", "Learning rate", "Seeds", "Runs from"],
    ARMS.map((a) => [a, ARCH[MODEL(a)].label, STRAT[a] === "none" ? "none (baseline)" : STRAT[a], MODEL(a) === "efficientnet_b0" ? "1e-3" : "1e-4", "0, 1, 2",
      STRAT[a] === "none" ? "Phase 2 (existing)" : "Phase 3 (new)"]), [600, 1700, 2000, 1200, 800, 1900], { leftCols: [1, 2, 5] }),
  para([b("Why both architectures. "), run(`ConvNeXt-Tiny was the strongest and most stable Phase 2 baseline; EfficientNet-B0 is close behind with about a seventh of the parameters (${N("params|efficientnet_b0", "c")} versus ${N("params|convnext_tiny", "c")}). Testing both shows whether an effect carries over between two architecture families and two baseline levels. The selection rule is applied to each architecture separately; comparisons across architectures are descriptive.`)], { before: 120 }),
  para([b("Why not the Simple CNN and ResNet18. "), run("Both lie clearly below the two selected models in Phase 2 and are not candidates for the final model; repeating the study on them would roughly double the training budget without changing a project decision. Conclusions therefore do not extend to training from scratch or to ResNet18.")]),
  para([b("Metrics. "), run(`Primary: macro-F1 on the full validation set. Also: accuracy, balanced accuracy (mean per-class recall), the same three on the strict subset (${N("strictn", "i")} validation images without a training neighbour at DINOv2 cosine ≥ 0.95), mean recall of the ${N("split|minority", "i")} minority classes (training count below N / C = ${N("split|mean", "f1")}), Black-grass precision, recall and F1, and the two confusion counts between Black-grass and Loose Silky-bent. Means are over seeds 0–2, standard deviations (SD) use n − 1, and differences are paired by seed against the baseline of the same architecture.`)]),
);

// ---- 3 imbalance
add(h1("3  Class imbalance analysis"),
  para(`The pinned training partition holds ${N("split|train", "c")} images in ${N("split|classes", "i")} classes. The largest class has ${N(`cls|${LSB}|train_images`, "i")} images (Loose Silky-bent), the smallest ${N("split|min", "i")} (Common wheat and Maize): a ratio of ${N("split|ratio", "f2")}. This is a moderate imbalance. Black-grass, the hardest class, has ${N(`cls|${BG}|train_images`, "i")} training and ${N(`cls|${BG}|val_images`, "i")} validation images; it is rare but not the rarest class (${T("classes")}, ${F("imbalance")}).`),
  caption("Table", "classes", "Class distribution, loss weight (B1, B3), expected share of distinct images seen per epoch under weighted sampling (B2, B4), observed mean draws per epoch, and baseline validation recall.",
    "paper_assets/tables/table9_p3_class_balance.csv (splits/v2_grouped, balancing.json, train_class_counts.csv, per_class_report.csv)."),
  table(["Class", "Train", "Val.", "Weight", "Distinct (%)", "Draws B2", "Draws B4", "B0 recall (%)", "C0 recall (%)"],
    [...T9].sort((x, y) => num(x.train_images) - num(y.train_images) || x.class.localeCompare(y.class)).map((r) => [r.class + (r.minority_class === "True" ? " *" : ""),
      N(`cls|${r.class}|train_images`, "i"), N(`cls|${r.class}|val_images`, "i"), N(`cls|${r.class}|class_weight`, "f4"), N(`cls|${r.class}|expected_unique_fraction`, "p1"),
      N(`cls|${r.class}|mean_draws_per_epoch_B2`, "f1"), N(`cls|${r.class}|mean_draws_per_epoch_B4`, "f1"),
      N(`cls|${r.class}|B0_recall_mean`, "p1"), N(`cls|${r.class}|C0_recall_mean`, "p1")]),
    [2500, 600, 550, 750, 950, 850, 850, 1000, 1000], { size: 16 }),
  para([it("* minority class (training count below N / C). Distinct = expected share of a class's training images drawn at least once in one epoch (equation 7). Draws = mean images drawn per epoch over all epochs and seeds.")], { align: AlignmentType.LEFT }),
  figure("fig9_p3_class_balance"),
  caption("Figure", "imbalance", "Training images per class, the inverse-frequency loss weight and the expected share of distinct images per epoch under weighted sampling.", "paper_assets/figures/fig9_p3_class_balance.*"),
  para(`Observed in the baselines: class frequency alone does not predict difficulty. The two smallest classes are recalled at ${N("cls|Common wheat|B0_recall_mean", "p1")} % and ${N("cls|Maize|B0_recall_mean", "p1")} % by B0 and at ${N("cls|Common wheat|C0_recall_mean", "p1")} % and ${N("cls|Maize|C0_recall_mean", "p1")} % by C0, whereas Black-grass reaches only ${N(`cls|${BG}|B0_recall_mean`, "p1")} % and ${N(`cls|${BG}|C0_recall_mean`, "p1")} %.`),
);

// ---- 4 methods
add(h1("4  The two balancing methods"),
  para("Let x be an image with label y among C classes, n with a class index the number of training images of that class, N the size of the training partition and B a mini-batch. All quantities are computed from the training partition only. The per-image cross-entropy is"),
  eq(["ℓ", { sub: "i" }, " = − log p", { sub: "θ" }, "(y", { sub: "i" }, " | x", { sub: "i" }, ")"], "1"),
  para("The baselines use the plain batch mean, with every training image drawn exactly once per epoch:"),
  eq(["L = (1 / |B|) Σ", { sub: "i∈B" }, " ℓ", { sub: "i" }], "2"),
  h2("4.1  Inverse-frequency weighted cross-entropy (B1, B3)"),
  para("Each class receives the weight"),
  eq(["w", { sub: "c" }, " = N / (C · n", { sub: "c" }, ")"], "3"),
  para("and the batch loss is the weighted mean (the reduction used by the PyTorch cross-entropy with class weights):"),
  eq(["L", { sub: "w" }, " = Σ", { sub: "i∈B" }, " w", { sub: "y(i)" }, " ℓ", { sub: "i" }, "  /  Σ", { sub: "i∈B" }, " w", { sub: "y(i)" }], "4"),
  para(`The weights satisfy Σ n w = N over the classes, so the mean weight over all training images is one; they range from ${N(`cls|${LSB}|class_weight`, "f4")} (Loose Silky-bent) to ${N("cls|Maize|class_weight", "f4")} (Common wheat, Maize). Sampling is unchanged: the same images in the same order as the baseline of the same seed (checked before every full run). Validation loss is always unweighted, so it is comparable across arms.`),
  h2("4.2  Inverse-frequency weighted random sampling (B2, B4)"),
  para("The loss stays unweighted (equation 2), but each epoch draws N images with replacement, image i with probability"),
  eq(["p", { sub: "i" }, " = 1 / (C · n", { sub: "y(i)" }, "),     Σ", { sub: "i" }, " p", { sub: "i" }, " = 1"], "5"),
  para("so that every class is drawn with the same probability and has the same expected number of draws:"),
  eq(["P(y = c) = n", { sub: "c" }, " · 1 / (C · n", { sub: "c" }, ") = 1 / C,     E[draws of class c] = N / C"], "6"),
  para("An individual image of class c is drawn at least once in an epoch with probability"),
  eq(["u", { sub: "c" }, " = 1 − (1 − 1 / (C · n", { sub: "c" }, "))", { sup: "N" }], "7"),
  para(`N / C is ${N("split|mean", "f1")} draws; the observed means per class lie close to it (${T("classes")}). u ranges from ${N(`cls|${LSB}|expected_unique_fraction`, "p1")} % for Loose Silky-bent to ${N("cls|Maize|expected_unique_fraction", "p1")} % for the smallest classes: in a typical epoch more than half of the Loose Silky-bent images are not seen, while rare images are repeated (with fresh random augmentation at every draw). The sampler has its own random generator, seeded with the run seed plus a fixed offset.`),
  h2("4.3  Relationship between the two methods"),
  para("For one draw from the sampler the expected loss equals the weighted empirical risk over the training set:"),
  eq(["E", { sub: "i∼p" }, " [ℓ", { sub: "i" }, "] = (1 / C) Σ", { sub: "c" }, " (1 / n", { sub: "c" }, ") Σ", { sub: "i: y(i)=c" }, " ℓ", { sub: "i" }, " = (1 / N) Σ", { sub: "i" }, " w", { sub: "y(i)" }, " ℓ", { sub: "i" }], "8"),
  para("Both methods therefore aim at the same class-balanced objective in expectation. They are not equivalent in practice: the weighted loss sees every image once per epoch but normalises each batch by its own weight sum (equation 4), whereas the sampler changes which images enter an epoch and how often. Equation 8 is a property of the method, not an experimental result."),
);

// ---- 5 controlled conditions
add(h1("5  Controlled experimental conditions"),
  para(`Every new run uses the resolved configuration of the baseline run of the same architecture and seed; the only intended difference is balancing.strategy (${T("protocol")}). This was checked before training on Kaggle (pre-flight) and again in this analysis on the stored files: configurations, software versions, GPU model, split fingerprint, validation file list and order, class counts, class weights and per-epoch class draws (${N("cross|gpassed|experimental conditions", "i")} of ${N("cross|gtotal|experimental conditions", "i")} condition checks passed).`),
  caption("Table", "protocol", "Training protocol, identical for the baselines and the balanced arms.", "config.yaml and environment.json of every run; configs/base.yaml."),
  table(["Component", "Setting"], [
    ["Data", `pinned grouped split v2d, ${N("split|train", "c")} training and ${N("split|val", "i")} validation images, fingerprint d98495d8…fbc5fd1`],
    ["Input", "224 × 224 RGB, ImageNet mean/std normalisation"],
    ["Augmentation (train)", "RandomResizedCrop (scale 0.6–1.0), rotation ±180°, horizontal and vertical flip, colour jitter 0.1"],
    ["Pretraining", "timm ImageNet-1k weights efficientnet_b0.ra_in1k and convnext_tiny.fb_in1k, fine-tuned end to end, dropout 0.0"],
    ["Optimiser", "AdamW, weight decay 1e-4, batch size 32, mixed precision, 4 data-loader workers"],
    ["Learning rate", "EfficientNet-B0 1e-3, ConvNeXt-Tiny 1e-4 (selected in Phase 2), cosine schedule over 30 epochs"],
    ["Stopping / checkpoint", "max. 30 epochs, patience 7 on validation macro-F1; checkpoint of the best epoch is evaluated"],
    ["Seeds", "0, 1, 2; cuDNN not forced into deterministic mode"],
    ["Software", `Python ${envJson.python}, PyTorch ${envJson.torch}, torchvision ${envJson.torchvision}, timm ${envJson.timm}, NumPy ${envJson.numpy}, scikit-learn ${envJson.sklearn}, CUDA ${envJson.cuda_version}`],
    ["Hardware", "Kaggle “GPU T4 x2”; one NVIDIA Tesla T4 per run"],
  ], [2200, 7200], { leftCols: [1] }),
  para("Two conditions could not be held identical: the baselines were trained in an earlier Kaggle session than the new arms, so wall-clock times are not strictly comparable; and the weighted sampler necessarily changes the order and composition of the training batches. The strict subset, the split, the evaluation transform and the metric code are shared by all arms.", { before: 120 }),
);

// ---- 6 execution
const V = (v) => folderOf(v);
add(h1("6  Execution on Kaggle and pre-training verification"),
  para(`All training ran in private Kaggle notebooks. Each full notebook first verified the GPU, the pinned split, the baseline runs, identical library versions, the unit tests and a pre-flight on the real data, and then trained the six runs of its architecture, interleaved by seed. The two full runs completed in ${N("log|efficientnet_b0|notebook_minutes", "f1")} min (EfficientNet-B0) and ${N("log|convnext_tiny|notebook_minutes", "f1")} min (ConvNeXt-Tiny) without a failed run or a missing artefact. ${T("versions")} lists every notebook version, including the failed and cancelled ones.`),
  caption("Table", "versions", "All Phase 3 notebook versions. Smoke versions train one epoch per arm; their metrics are pipeline checks, not results.", "results/kaggle_backup/MANIFEST_PHASE3_SUMMARY.md, execution logs, docs/phase3_plan.md."),
  table(["Notebook (version)", "Purpose", "Outcome"], [
    ["…fb0a8015fb (V1)", "EfficientNet-B0 smoke", "cancelled while queued; never executed"],
    ["…fb0a8015fb (V2)", "EfficientNet-B0 smoke", "failed: one pre-flight loss check; no training"],
    ["…fb0a8015fb (V3)", "smoke, corrected pre-flight", "passed; checkpoint reload identical"],
    ["…fb0a8015fb (V4)", "ConvNeXt-Tiny smoke", "failed: checkpoint-reload check (B4)"],
    ["…fb0a8015fb (V5)", "smoke, new reload check", "cancelled while queued; never executed"],
    ["…fb0a8015fb (V6)", "smoke, new reload check", "passed"],
    ["…d88e9f6b27 (V1)", "full run B1, B2", `passed, ${N("nruns|efficientnet_b0", "i")} new runs completed`],
    ["…65ee84282e (V1)", "full run B3, B4", `passed, ${N("nruns|convnext_tiny", "i")} new runs completed`],
  ], [2300, 2900, 4200], { leftCols: [1, 2] }),
  h2("6.1  Defects found by the smoke tests and their correction"),
  para([b("Version 2: loss check too strict for mixed precision. "), run(`The pre-flight compared the loss reported inside the mixed-precision step (${N("v2loss|amp", "f6")}) with a float32 re-computation (${N("v2loss|ref", "f6")}) at a tolerance of 1e-4. Under mixed precision the log-probabilities are float16, so a correct loss can differ by more. The check was split into an exact float32 comparison (tolerance 1e-5), a tolerance of 0.002 for the mixed-precision value and a check of the class weights. Training code, hyperparameters and criteria were not changed.`)]),
  para([b("Version 4: one prediction changed after reloading a checkpoint. "), run(`The former check compared only predicted labels; for B4 one of ${N("split|val", "i")} predictions differed in the reloading process. It was replaced by a check of bitwise identical model tensors, identical evaluation conditions and stored logits. In Version 6 all tensors were identical, the largest logit differences were ${N("reload|B3|max_logit_difference", "f6")} (B3) and ${N("reload|B4|max_logit_difference", "f6")} (B4), and no prediction differed. The cause of the Version 4 difference could not be established, because that run had not stored the logits. Reported metrics are always those of the in-process final evaluation, as in Phase 2; re-evaluating a checkpoint can change an almost exactly tied prediction.`)]),
);

// ---- 7 all seeds
add(h1("7  Results across all seeds"),
  para(`${T("allruns")} lists all eighteen runs (six baseline, twelve new). Differences between runs correspond to few images: one validation image is about ${N("onepoint|val", "p1")} percentage points of accuracy.`),
  caption("Table", "allruns", "Validation results of every run. F1 = macro-F1; BA = balanced accuracy; best/run = best epoch / epochs trained.", "paper_assets/tables/table10_p3_all_runs.csv (recomputed from val_predictions.csv; equal to the notebooks' runs.csv)."),
  table(["Arm", "Seed", "Acc. (%)", "F1 (%)", "BA (%)", "Strict acc.", "Strict F1", "Min. recall", "Best/run", "Time (s)"],
    ARMS.flatMap((a) => SEEDS.map((s) => [a, String(s), ...["val_accuracy", "val_macro_f1", "val_balanced_accuracy", "strict_accuracy", "strict_macro_f1", "minority_recall"].map((m) => N(`run|${a}|${s}|${m}`, "p2")),
      `${N(`run|${a}|${s}|best_epoch`, "i")}/${N(`run|${a}|${s}|epochs_run`, "i")}`, N(`run|${a}|${s}|train_seconds`, "f0")])),
    [550, 550, 950, 950, 950, 1000, 950, 1000, 850, 800], { size: 15, highlight: (k) => k % 3 === 0 && false }),
);

// ---- 8 mean and SD
const METRIC_ROWS = [["Macro-F1 (primary)", "val_macro_f1"], ["Accuracy", "val_accuracy"], ["Balanced accuracy", "val_balanced_accuracy"],
  ["Strict macro-F1", "strict_macro_f1"], ["Strict accuracy", "strict_accuracy"], ["Strict balanced acc.", "strict_balanced_accuracy"],
  ["Minority-class recall", "minority_recall"], ["Black-grass recall", "black_grass_recall"], ["Black-grass precision", "black_grass_precision"], ["Black-grass F1", "black_grass_f1"]];
const sumTable = (model) => {
  const { base, arms } = ARCH[model]; const all = [base, ...arms];
  return table(["Metric (%)", base, arms[0], arms[1], `${arms[0]} − ${base} (up)`, `${arms[1]} − ${base} (up)`],
    [...METRIC_ROWS.map(([label, m]) => [label, ...all.map((a) => pm(a, m)), ...arms.map((a) => `${dmean(a, m)} (${up(a, m)}/3)`)]),
      ["BG → LSB (images/run)", ...all.map((a) => N(`sum|${a}|bg_as_lsb|mean`, "f1")), ...arms.map((a) => N(`delta|${a}|bg_as_lsb|mean`, "s2raw"))],
      ["LSB → BG (images/run)", ...all.map((a) => N(`sum|${a}|lsb_as_bg|mean`, "f1")), ...arms.map((a) => N(`delta|${a}|lsb_as_bg|mean`, "s2raw"))],
      ["Best epoch", ...all.map((a) => N(`sum|${a}|best_epoch|mean`, "f1")), "", ""],
      ["Training time (s)", ...all.map((a) => `${N(`sum|${a}|train_seconds|mean`, "f0")} ± ${N(`sum|${a}|train_seconds|sd`, "f0")}`), "", ""]],
    [2300, 1350, 1350, 1350, 1500, 1500], { size: 16, boldRow: (k) => k === 0 });
};
add(h1("8  Mean and standard deviation over seeds"),
  para(`${T("sumEff")} and ${T("sumCnx")} give mean ± SD for each architecture; the last two columns are mean paired differences to the baseline in percentage points, with the number of seeds in which the arm was higher. ${F("main")} shows the individual seeds.`),
  caption("Table", "sumEff", "EfficientNet-B0: baseline B0, weighted loss B1, weighted sampler B2 (mean ± SD, seeds 0–2).", "paper_assets/tables/table11_p3_summary_by_arm.csv, table12_p3_paired_deltas.csv."),
  sumTable("efficientnet_b0"),
  caption("Table", "sumCnx", "ConvNeXt-Tiny: baseline C0, weighted loss B3, weighted sampler B4 (mean ± SD, seeds 0–2).", "paper_assets/tables/table11_p3_summary_by_arm.csv, table12_p3_paired_deltas.csv."),
  sumTable("convnext_tiny"),
  figure("fig10_p3_main_results"),
  caption("Figure", "main", "Macro-F1, accuracy and minority-class recall of the six arms. Filled marker: mean; bar: ±1 SD; hollow: seeds; dashed: baseline mean of the architecture.", "paper_assets/figures/fig10_p3_main_results.*"),
);

// ---- 9 comparison against baselines
add(h1("9  Comparison against both baselines"),
  h2("9.1  EfficientNet-B0 against B0"),
  para(`B1 (weighted loss) changed macro-F1 by ${dmean("B1", "val_macro_f1")} points on average (higher in ${up("B1", "val_macro_f1")} of 3 seeds) and accuracy by ${dmean("B1", "val_accuracy")} points. Its clearest observed effect is on minority-class recall, ${dmean("B1", "minority_recall")} points and higher in ${up("B1", "minority_recall")} of 3 seeds. B2 (weighted sampler) was lower on average in macro-F1 (${dmean("B2", "val_macro_f1")}), accuracy (${dmean("B2", "val_accuracy")}) and minority-class recall (${dmean("B2", "minority_recall")}), and it had the larger spread (macro-F1 SD ${N("sum|B2|val_macro_f1|sd", "p2")} against ${N("sum|B0|val_macro_f1|sd", "p2")} points for B0).`),
  h2("9.2  ConvNeXt-Tiny against C0"),
  para(`Both balanced arms were lower than C0 on average in all ten scores of ${T("sumCnx")}. Macro-F1 changed by ${dmean("B3", "val_macro_f1")} points for B3 (higher in ${up("B3", "val_macro_f1")} of 3 seeds) and by ${dmean("B4", "val_macro_f1")} points for B4 (higher in ${up("B4", "val_macro_f1")} of 3). B4 produced the highest single-run macro-F1 of the study (seed 2, ${N("run|B4|2|val_macro_f1", "p2")} %), but its other two seeds were below C0 (${N("delta|B4|val_macro_f1|seed0", "s2")} and ${N("delta|B4|val_macro_f1|seed1", "s2")} points). C0 is also far more stable across seeds (macro-F1 SD ${N("sum|C0|val_macro_f1|sd", "p2")} points).`),
  caption("Table", "deltas", "Paired differences to the baseline of the same architecture, per seed and mean (percentage points).", "paper_assets/tables/table12_p3_paired_deltas.csv."),
  table(["Arm − baseline", "Metric", "Seed 0", "Seed 1", "Seed 2", "Mean", "Seeds up"],
    NEW.flatMap((a) => [["Macro-F1", "val_macro_f1"], ["Accuracy", "val_accuracy"], ["Strict macro-F1", "strict_macro_f1"], ["Minority recall", "minority_recall"], ["Black-grass F1", "black_grass_f1"]]
      .map(([label, m], j) => [j === 0 ? `${a} − ${BASE(a)}` : "", label, ...SEEDS.map((s) => N(`delta|${a}|${m}|seed${s}`, "s2")), dmean(a, m), `${up(a, m)}/3`])),
    [1700, 2100, 1100, 1100, 1100, 1100, 1000], { size: 16, leftCols: [1] }),
  figure("fig11_p3_paired_deltas", 600),
  caption("Figure", "deltas", "Paired per-seed differences to the baseline. The dashed line marks the required mean macro-F1 gain of +0.25 points.", "paper_assets/figures/fig11_p3_paired_deltas.*"),
  h2("9.3  Changes at the level of single images"),
  para(`Comparing each new run with its baseline run image by image shows how small the net changes are (${T("changes")}). Between ${N("chgmin|prediction_changed", "i")} and ${N("chgmax|prediction_changed", "i")} of ${N("split|val", "i")} predictions differ per run; the net change in correct images lies between ${N("chgmin|net", "si")} and ${N("chgmax|net", "si")}.`),
  caption("Table", "changes", "Images that became correct (fixed) or wrong (broken) relative to the baseline run of the same seed. Pair = images whose true class is Black-grass or Loose Silky-bent.", "paper_assets/tables/table16_p3_image_changes.csv (val_predictions.csv)."),
  table(["Arm", "Seed", "Correct baseline", "Correct arm", "Fixed", "Broken", "Net", "Fixed pair", "Broken pair"],
    NEW.flatMap((a) => SEEDS.map((s) => [a, String(s), ...["correct_baseline", "correct_arm", "fixed", "broken"].map((c) => N(`chg|${a}|${s}|${c}`, "i")),
      N(`chg|${a}|${s}|net`, "si"), N(`chg|${a}|${s}|fixed_bg_or_lsb`, "i"), N(`chg|${a}|${s}|broken_bg_or_lsb`, "i")])),
    [700, 700, 1400, 1300, 900, 900, 900, 1300, 1300], { size: 16 }),
);

// ---- 10 per class
const pcTable = (q) => table(["Class", ...ARMS], CLASSES.map((c) => [c, ...ARMS.map((a) => N(`pc|${a}|${c}|${q}|mean`, "p1"))]),
  [3000, 1000, 1000, 1000, 1000, 1000, 1000], { size: 16, highlight: (k) => [BG, LSB].includes(CLASSES[k]) });
add(h1("10  Per-class performance"),
  para(`${T("f1")} to ${T("precision")} give per-class F1, recall and precision; ${F("perclass")} shows the changes against the baselines. Charlock and Small-flowered Cranesbill show no change in mean recall in any arm. Outside Black-grass, the largest change of mean recall is that of Common wheat under B2 (${N("pcdelta|B2|Common wheat|recall", "s1")} points; the class has ${N("cls|Common wheat|val_images", "i")} validation images).`),
  caption("Table", "f1", "Per-class F1 (%), mean over seeds 0–2.", "paper_assets/tables/table14_p3_per_class.csv."), pcTable("f1"),
  caption("Table", "recall", "Per-class recall (%), mean over seeds 0–2.", "paper_assets/tables/table14_p3_per_class.csv."), pcTable("recall"),
  caption("Table", "precision", "Per-class precision (%), mean over seeds 0–2.", "paper_assets/tables/table14_p3_per_class.csv."), pcTable("precision"),
  figure("fig12_p3_per_class_delta"),
  caption("Figure", "perclass", "Change of per-class recall and F1 against the baseline of the same architecture (mean over seeds, percentage points).", "paper_assets/figures/fig12_p3_per_class_delta.*"),
);

// ---- 11 Black-grass
add(h1("11  Black-grass and Loose Silky-bent"),
  para(`The confusion between these two grasses is the largest group of errors in every arm. Summed over three seeds, the two directions of this confusion account for ${N("pairerr|B0", "i")} of ${N("errtotal|B0", "i")} errors for B0 (${N("pairshare|B0", "p1")} %) and ${N("pairerr|C0", "i")} of ${N("errtotal|C0", "i")} for C0 (${N("pairshare|C0", "p1")} %); in the balanced arms the shares are ${N("pairshare|B1", "p1")} % (B1), ${N("pairshare|B2", "p1")} % (B2), ${N("pairshare|B3", "p1")} % (B3) and ${N("pairshare|B4", "p1")} % (B4).`),
  caption("Table", "blackgrass", "Black-grass recall (R), precision (P) and F1 (%) per seed, and images confused with Loose Silky-bent (BG→LSB, LSB→BG).", "paper_assets/tables/table10_p3_all_runs.csv."),
  table(["Arm", "Seed", "R", "P", "F1", "BG→LSB", "LSB→BG"],
    ARMS.flatMap((a) => SEEDS.map((s) => [a, String(s), ...["black_grass_recall", "black_grass_precision", "black_grass_f1"].map((m) => N(`run|${a}|${s}|${m}`, "p2")),
      N(`run|${a}|${s}|bg_as_lsb`, "i"), N(`run|${a}|${s}|lsb_as_bg`, "i")])), [900, 900, 1500, 1500, 1500, 1500, 1500], { size: 15 }),
  figure("fig13_p3_black_grass"),
  caption("Figure", "blackgrass", "Black-grass scores and the two confusion directions per arm: mean ± SD and individual seeds.", "paper_assets/figures/fig13_p3_black_grass.*"),
  para([b("Observed. "), run(`B1 moved errors from one direction to the other: over three seeds, Black-grass predicted as Loose Silky-bent fell from ${N(`cm|B0|${BG}|${LSB}`, "i")} to ${N(`cm|B1|${BG}|${LSB}`, "i")} images, while the reverse rose from ${N(`cm|B0|${LSB}|${BG}`, "i")} to ${N(`cm|B1|${LSB}|${BG}`, "i")}. Accordingly Black-grass recall rose (${dmean("B1", "black_grass_recall")} points) and Black-grass precision fell (${dmean("B1", "black_grass_precision")} points). On ConvNeXt-Tiny the reverse confusion increased from ${N(`cm|C0|${LSB}|${BG}`, "i")} (C0) to ${N(`cm|B3|${LSB}|${BG}`, "i")} (B3) and ${N(`cm|B4|${LSB}|${BG}`, "i")} (B4), and Black-grass F1 fell in both arms (${dmean("B3", "black_grass_f1")} and ${dmean("B4", "black_grass_f1")} points). With ${N(`cls|${BG}|val_images`, "i")} validation images, one image changes Black-grass recall by ${N("onepoint|bg", "p1")} points.`)]),
  h2("11.1  Errors concentrate on few images"),
  para(`Across all eighteen runs there are ${N("img|errors", "i")} errors, made on only ${N("img|images", "i")} distinct images (${N("nruns|all", "i")} runs × ${N("split|val", "i")} predictions). Of these, ${N("img|atleast_images|18", "i")} are misclassified in every run, and the ${N("img|atleast_images|15", "i")} images that are wrong in at least 15 runs account for ${N("img|atleast_errors|15", "i")} of all errors (${T("persistent")}). Images of the two grasses make up ${N("img|pair_images", "i")} of the ${N("img|images", "i")} images and ${N("img|pair_errors", "i")} errors. The strict subset contains ${N("img|atleast_strict|15", "i")} of these ${N("img|atleast_images|15", "i")} images, so none of those has a training neighbour at cosine ≥ 0.95.`),
  caption("Table", "persistent", "Validation images misclassified in at least 15 runs: number of wrong runs per arm (maximum 3) and the most frequent wrong prediction.", "paper_assets/tables/table17_p3_error_images.csv."),
  table(["Image", "Most frequent wrong prediction", "B0", "B1", "B2", "C0", "B3", "B4", "All"],
    T17.filter((r) => num(r.wrong_of_18_runs) >= 15).map((r) => [r.filepath, r.most_frequent_wrong_prediction, ...ARMS.map((a) => N(`img|k|${r.filepath}|wrong_${a}`, "i")), N(`img|k|${r.filepath}|wrong_of_18_runs`, "i")]),
    [3100, 2400, 500, 500, 500, 500, 500, 500, 700], { size: 15, leftCols: [1] }),
);

// ---- 12 confusion matrices
add(h1("12  Confusion matrices"),
  para(`${F("confusion")} shows the six confusion matrices summed over the three seeds; ${T("confusions")} lists the three most frequent error pairs per arm. In every arm the two largest pairs are the two directions of the grass confusion (in B1 Loose Silky-bent predicted as Black-grass is the more frequent one). Every other pair occurs at most ${N("maxother", "i")} times in the three runs of an arm.`),
  figure("fig14_p3_confusion_matrices", 590),
  caption("Figure", "confusion", "Confusion matrices, counts summed over seeds 0–2; shading is row-normalised; empty cells are zero. Left: EfficientNet-B0; right: ConvNeXt-Tiny.", "paper_assets/figures/fig14_p3_confusion_matrices.*"),
  caption("Table", "confusions", "Three most frequent confusions per arm, summed over seeds 0–2.", "paper_assets/tables/table15_p3_confusions.csv."),
  table(["Arm", "True class", "Predicted class", "Count", "All errors"],
    ARMS.flatMap((a) => T15.filter((r) => r.arm === a && num(r.rank) <= 3).map((r, k) => [k === 0 ? a : "", r.true_class, r.predicted_class,
      N(`cm|${a}|${r.true_class}|${r.predicted_class}`, "i"), k === 0 ? N(`errtotal|${a}`, "i") : ""])),
    [700, 3000, 3000, 1000, 1200], { size: 16, leftCols: [1, 2] }),
);

// ---- 13 learning curves
add(h1("13  Learning curves"),
  para(`${F("curves")} shows all eighteen training histories. All runs converge; the validation loss (unweighted for every arm) flattens at a similar level within each architecture. On both architectures the weighted sampler reached its best epoch earlier on average than the baseline and than the weighted loss: ${N("sum|B2|best_epoch|mean", "f1")} against ${N("sum|B0|best_epoch|mean", "f1")} (B0) and ${N("sum|B1|best_epoch|mean", "f1")} (B1), and ${N("sum|B4|best_epoch|mean", "f1")} against ${N("sum|C0|best_epoch|mean", "f1")} (C0) and ${N("sum|B3|best_epoch|mean", "f1")} (B3). The lower total training time of B4 follows from fewer epochs.`),
  figure("fig15_p3_learning_curves"),
  caption("Figure", "curves", "Validation macro-F1, validation loss and training loss per epoch, all seeds. The training loss of the weighted-loss arms is a weighted mean and not directly comparable.", "paper_assets/figures/fig15_p3_learning_curves.* (history.csv)."),
  caption("Table", "curves", "Training behaviour per arm, mean over seeds. Validation loss: unweighted cross-entropy of the evaluated checkpoint.", "metrics.json of every run."),
  table(["Arm", "Best epoch", "Epochs run", "Val. loss", "s per epoch", "Training time (s)"],
    ARMS.map((a) => [a, N(`sum|${a}|best_epoch|mean`, "f1"), N(`sum|${a}|epochs_run|mean`, "f1"), N(`loss|${a}`, "f4"), N(`epochsec|${a}`, "f1"), N(`sum|${a}|train_seconds|mean`, "f0")]),
    [900, 1600, 1600, 1600, 1600, 2000], { size: 16 }),
);

// ---- 14 selection
add(h1("14  Pre-defined selection criteria and decisions"),
  para(`The rule was fixed and approved before any full training run and is applied mechanically to each architecture. A balanced arm qualifies only if it meets all four criteria (${T("criteria")}). If both arms qualify, the primary metric decides, and Black-grass F1 breaks a difference smaller than the required gain. These are practical decision rules, not significance tests.`),
  caption("Table", "criteria", "Selection criteria.", "configs/phase3/selection_criteria.yaml."),
  table(["Criterion", "Requirement (paired against the baseline, seeds 0–2)"], [
    ["Mean gain", "mean macro-F1 difference at least +0.25 percentage points"],
    ["Seed consistency", "macro-F1 higher in at least 2 of 3 seeds"],
    ["Accuracy guard", "mean accuracy not more than 0.5 percentage points lower"],
    ["Strict-subset guard", "mean strict macro-F1 not lower"],
  ], [2400, 7000], { leftCols: [1] }),
  para("Minority-class recall and Black-grass precision, recall and F1 are reported with every decision but are not decisive.", { before: 120 }),
  caption("Table", "decision", "Application of the criteria. Values: mean difference in percentage points or number of seeds; pass / fail per criterion.", "paper_assets/tables/table13_p3_selection.csv; equals selection.json written on Kaggle."),
  table(["Arm", "Mean gain", "Seeds up", "Accuracy guard", "Strict guard", "Qualifies"],
    NEW.map((a) => {
      const g = lookup(`delta|${a}|val_macro_f1|mean`), n = lookup(`delta|${a}|val_macro_f1|seeds_up`), acc = lookup(`delta|${a}|val_accuracy|mean`), s = lookup(`delta|${a}|strict_macro_f1|mean`);
      const ok = [g >= 0.0025 - 1e-12, n >= 2, acc >= -0.005 - 1e-12, s >= -1e-12], w = (x) => (x ? "pass" : "fail");
      return [`${a} − ${BASE(a)}`, `${dmean(a, "val_macro_f1")} ${w(ok[0])}`, `${up(a, "val_macro_f1")}/3 ${w(ok[1])}`, `${dmean(a, "val_accuracy")} ${w(ok[2])}`,
        `${dmean(a, "strict_macro_f1")} ${w(ok[3])}`, ok.every(Boolean) ? "yes" : "no"];
    }), [1500, 1700, 1500, 1700, 1700, 1300], { size: 16 }),
  note([b("Decision. "), run("EfficientNet-B0: no strategy qualifies; keep B0 (unbalanced). ConvNeXt-Tiny: no strategy qualifies; keep C0 (unbalanced). C0 has the highest mean macro-F1 of the six arms (descriptive comparison across architectures, not part of the rule).")]),
  para([b("Provenance of the criteria. "), run("The code embedded in the first, failed smoke version (V2) still contained a draft that required a gain in all three seeds; the approved version (two of three) is embedded in V3, V4 and V6, all executed before the full runs, and the thresholds stored by both full runs equal the repository file. The outcome does not depend on this change: all four arms already fail the mean-gain criterion.")]),
);

// ---- 15 verification
add(h1("15  Technical verification and reproducibility"),
  para(`All performance results were recomputed from the stored per-image predictions and histories by code that does not import the training package, cross-checked with scikit-learn and compared with the files written on Kaggle: ${N("cross|passed", "i")} of ${N("cross|total", "i")} checks passed (${T("verification")}). A second script checks the data values in the text and tables of this document against the original files (scripts/verify_phase3_report.py).`),
  caption("Table", "verification", "Independent cross-check by group.", "paper_assets/crosscheck_report_phase3.md."),
  table(["Group of checks", "Content", "Passed"], [
    ["reference", "split and strict subset equal to the Phase 1 backup", "reference"],
    ["per-run artifacts", "metrics, confusion, per-class report, history, stopping rule, schedule", "per-run artifacts"],
    ["experimental conditions", "configs, libraries, validation order, weights, sampling", "experimental conditions"],
    ["Kaggle comparison files", "aggregates, paired differences, selection, verification reports", "Kaggle comparison files"],
    ["execution logs", "every epoch line equals history.csv", "execution logs"],
    ["repository files", "transcribed CSVs and tables of docs/phase3_plan.md", "repository files"],
    ["smoke tests", "pre-flight results, reload logits, failures", "smoke tests"],
    ["code and criteria provenance", "code embedded in the notebooks equals the repository", "code and criteria provenance"],
  ].map(([g, c]) => [g, c, `${N(`cross|gpassed|${g}`, "i")} / ${N(`cross|gtotal|${g}`, "i")}`]), [2700, 5300, 1400], { leftCols: [1] }),
  para([b("Backup. "), run(`All versions of the three notebooks were downloaded with the Kaggle command-line tool (source, execution log and every output file): ${N("man|files", "c")} files, ${N("man|bytes", "gb")} GB, ${N("man|readable", "c")} readable with a type-specific reader, ${N("man|failures", "i")} failures (${T("backup")}). The number and names of the output files equal the remote file lists, the notebook sources contain the same cells as the executed local files, the result archives match the extracted files, and every file is listed with its SHA-256 hash.`)], { before: 120 }),
  caption("Table", "backup", "Local backup of the Phase 3 notebooks. Outputs = downloaded output files (equal to the remote list); zip = archive members identical to extracted files.", "results/kaggle_backup/MANIFEST_PHASE3_SUMMARY.md, MANIFEST_PHASE3.csv."),
  table(["Folder", "Files", "Size (MB)", ".pt files", "Outputs", "Zip"],
    man.notebooks.map((n) => [n.folder, N(`man|nbfiles|${n.folder}`, "i"), N(`man|nbbytes|${n.folder}`, "mb"), N(`man|nbpt|${n.folder}`, "i"), N(`man|nbout|${n.folder}`, "i"),
      n.zip_checks.length ? N(`man|nbzip|${n.folder}`, "i") : "–"]), [4600, 800, 1100, 900, 1000, 1000], { size: 15 }),
  para([b("Checkpoints. "), run(`All ${N("man|newckpt", "i")} new full-run checkpoints were loaded with weights-only deserialisation and strictly into a newly built model: parameter count, best epoch and class order agree with the run files, and a forward pass on random input is finite. In total ${N("man|ckpt", "i")} best.pt files (including smoke runs and baseline copies) load in this way. ${N("man|copies", "i")} baseline files that the notebooks had copied are byte-identical to the Phase 2 backup (${N("man|copyckpt", "i")} of them checkpoints), the ${N("man|hashes", "i")} checkpoint hashes recorded on Kaggle at save time (V6) match, and all ${N("man|old", "i")} files of the Phase 1 and 2 backup are unchanged. The validation images are not stored locally, so predictions were not re-generated from the checkpoints.`)], { before: 120 }),
  para([b("Reproducibility. "), run("Both full notebooks embed identical code and configuration files, equal to the repository state; every run stores its resolved configuration, environment, split manifest, history, predictions, confusion matrix and best checkpoint. cuDNN was not deterministic, so a repetition reproduces configuration and data order but not bit-identical weights.")]),
);

// ---- 16 findings and hypotheses
add(h1("16  Findings and possible explanations"),
  h2("16.1  Observed"),
  bullet(`No balanced arm met the criteria. Mean macro-F1 differences: B1 ${dmean("B1", "val_macro_f1")}, B2 ${dmean("B2", "val_macro_f1")}, B3 ${dmean("B3", "val_macro_f1")}, B4 ${dmean("B4", "val_macro_f1")} points.`),
  bullet(`Only B1 raised mean minority-class recall (${dmean("B1", "minority_recall")} points, ${up("B1", "minority_recall")} of 3 seeds), mainly through Black-grass recall, at lower Black-grass precision.`),
  bullet("On ConvNeXt-Tiny both strategies were lower on average in every reported score."),
  bullet(`On both architectures the weighted sampler had a larger macro-F1 spread than the weighted loss (SD ${N("sum|B2|val_macro_f1|sd", "p2")} vs. ${N("sum|B1|val_macro_f1|sd", "p2")} and ${N("sum|B4|val_macro_f1|sd", "p2")} vs. ${N("sum|B3|val_macro_f1|sd", "p2")} points) and an earlier best epoch.`),
  bullet(`Errors are concentrated: ${N("img|atleast_errors|15", "i")} of ${N("img|errors", "i")} errors fall on ${N("img|atleast_images|15", "i")} images that almost every run misses, with or without balancing.`),
  h2("16.2  Hypotheses (not tested in this phase)"),
  bullet(`Little room for reweighting: the imbalance is moderate (ratio ${N("split|ratio", "f2")}) and the rarest classes are already recognised almost completely by the baselines.`),
  bullet("The Black-grass / Loose Silky-bent errors may come mainly from visual similarity at the seedling stage and from lost leaf detail at 224 px, which a change of class priors does not address. Some persistent images may be ambiguous or mislabelled; this was not examined and no label was changed."),
  bullet("Weighting rare classes may mostly move decision thresholds between similar classes (as seen for B1) instead of improving the representation."),
  bullet("Under weighted sampling, each epoch omits a large part of the frequent classes and repeats rare images. This could reduce useful variety and contribute to the earlier best epoch and larger spread; no experiment isolated this mechanism."),
  bullet("For ConvNeXt-Tiny, whose baseline is already close to the level at which the persistent images dominate, additional perturbation of the training distribution may be more likely to cost than to gain performance."),
);

// ---- 17 limitations
add(h1("17  Limitations"),
  bullet([b("Validation only. "), run("The same validation images selected checkpoints (and learning rates in Phase 2) and are used to compare the arms; the values are optimistic and no independent test estimate exists.")]),
  bullet([b("Three seeds, no significance. "), run("Means and SDs from three seeds are imprecise. Differences of a few tenths of a point correspond to a few images; no hypothesis test was performed and none of the differences should be read as statistically established.")]),
  bullet([b("One setting per method. "), run("Only full inverse-frequency weighting and sampling were tested, each at the learning rate selected without balancing; softer weighting, class-balanced losses, focal loss, combinations or re-tuned learning rates may behave differently.")]),
  bullet([b("Small classes. "), run(`Black-grass has ${N(`cls|${BG}|val_images`, "i")} validation images, the smallest classes fewer; per-class values are coarse.`)]),
  bullet([b("Scope. "), run("Two pretrained architectures, one dataset, one split. Residual repeat recordings below the strict-subset threshold cannot be excluded.")]),
  bullet([b("Comparability and verification. "), run("Baselines and new runs come from different Kaggle sessions (times not comparable); cuDNN is non-deterministic; predictions were not re-generated locally from the checkpoints.")]),
);

// ---- 18 conclusions
add(h1("18  Conclusions and recommendations for Phase 4"),
  para([b("Conclusion. "), run("In this setup, inverse-frequency weighted cross-entropy and inverse-frequency weighted sampling did not improve macro-F1 enough, on either architecture, to replace the unbalanced baselines. The weighted loss on EfficientNet-B0 raised minority-class recall in every seed, largely through a precision–recall trade-off on the grass pair, and without a sufficient overall gain. The project continues with unbalanced training; ConvNeXt-Tiny (C0) remains the reference model and EfficientNet-B0 (B0) the light-weight reference.")]),
  para([b("Recommendations for Phase 4"), run(" (proposals; Phase 4 has not been started):")], { after: 60 }),
  bullet([b("Fix the final evaluation first. "), run("Decide before further tuning how performance will be estimated (grouped cross-validation, or one final Kaggle submission of a frozen model) and pre-register the selection rules.")]),
  bullet([b("Review the persistent images. "), run(`Inspect the images of ${T("persistent")} manually (ambiguity, image quality, possible label errors); document the findings and change no label automatically.`)]),
  bullet([b("Target the grass pair. "), run("Test higher input resolution (320–384 px) or plant-centred crops on ConvNeXt-Tiny, judged on Black-grass precision and recall together with macro-F1.")]),
  bullet([b("Reduce variance. "), run("Evaluate test-time augmentation and an ensemble of ConvNeXt-Tiny and EfficientNet-B0; use at least as many seeds as here, preferably more or grouped folds, since effects below 0.25 points are hard to resolve.")]),
  bullet([b("Balancing only as a secondary ablation. "), run("If revisited, use a pre-registered milder variant (for example square-root inverse frequency) for the weighted loss; low priority.")]),
);

// ---- appendix
add(h1("Appendix A: file locations"),
  caption("Table", "files", "Where the evidence and the generators are stored.", ""),
  table(["Content", "Path"], [
    ["Kaggle backup and manifest", "results/kaggle_backup/phase3_*/, MANIFEST_PHASE3.csv, .json, _SUMMARY.md"],
    ["Tables and figures", "paper_assets/tables/table9_p3_* to table18_p3_*, paper_assets/figures/fig9_p3_* to fig15_p3_*"],
    ["Captions", "paper_assets/captions_phase3.md"],
    ["Cross-check", "paper_assets/crosscheck_report_phase3.md, crosscheck_phase3.json"],
    ["Generators and checks", "scripts/backup_phase3_kaggle.sh, build_phase3_backup_manifest.py, verify_phase3_results.py, build_phase3_assets.py, build_phase3_report.cjs, build_phase3_pdf.cjs, verify_phase3_report.py"],
    ["Plan and run history", "docs/phase3_plan.md"],
    ["Paper summary", "docs/paper_ready_results_phase3.md"],
  ], [2500, 6900], { leftCols: [1], size: 16 }),
  h1("Appendix B: corrections to earlier notes"),
  para("The cross-check found no discrepancy between any reported value and the original artefacts. Reviewing the earlier running documentation against them showed the following points; existing files were left unchanged and the correct reading is given here.", { before: 60 }),
  caption("Table", "corrections", "Points to correct in earlier notes.", ""),
  table(["Location", "Earlier wording", "Correct reading"], [
    ["docs/phase3_plan.md, section 9", "B1 changed overall scores by about one image per run", `net change in correct images per seed: ${N("chg|B1|0|net", "si")}, ${N("chg|B1|1|net", "si")}, ${N("chg|B1|2|net", "si")}; about one image only on average`],
    ["configs/phase3/selection_criteria.yaml, last comment", "B3 is proposed only if a strategy qualifies", "superseded by the final matrix: B3 and B4 are the two strategies on ConvNeXt-Tiny; no threshold changed"],
    ["smoke notebook V2 (embedded code)", "gain required in all three seeds", "draft; the approved rule (two of three) applies from V3 on, before any full run"],
  ], [2600, 2600, 4200], { leftCols: [1, 2], size: 16 }),
);

// ------------------------------------------------------------------------------------------------ document
const children = C.map((thunk) => thunk());
const header = "Plant Seedlings Classification – Phase 3 results (validation only)";
const doc = new Document({
  creator: "Plant Seedlings ML project",
  title: "Phase 3 Experimental Results",
  description: "Verified validation results of the class-balancing study",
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
  const used = new Set(ledger.flatMap((r) => r.claims.map((c) => c.id)));
  fs.writeFileSync(CLAIMS, JSON.stringify({ claims: claims.filter((c) => used.has(c.id)), runs: ledger }, null, 0));
  console.log(`wrote ${path.relative(ROOT, OUT)} (${(buf.length / 1e6).toFixed(2)} MB, ${tableNo} tables, ${figNo} figures, ${used.size} data claims, ${ledger.length} text runs)`);
});
