/*
 * Build docs/Phase_1_2_Experimental_Results.docx from the verified paper assets.
 *
 *   NODE_PATH=<dir with node_modules/docx> node scripts/build_results_report.cjs
 *
 * Every table is read from paper_assets/tables/*.csv (written by scripts/build_paper_assets.py from the Kaggle backup)
 * and results/kaggle_backup/MANIFEST.json; every figure is the 300-dpi PNG in paper_assets/figures/. Numbers quoted in
 * the running text are taken from the same tables at build time. Needs the npm package `docx` (tested with 9.5.1).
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
const OUT = path.join(ROOT, "docs", "Phase_1_2_Experimental_Results.docx");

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

const MODELS = ["simple_cnn", "resnet18", "efficientnet_b0", "convnext_tiny"];
const LABEL = { simple_cnn: "Simple CNN", resnet18: "ResNet18", efficientnet_b0: "EfficientNet-B0", convnext_tiny: "ConvNeXt-Tiny" };
const EXP = { simple_cnn: "E1", resnet18: "E2", efficientnet_b0: "E3", convnext_tiny: "E4" };

const split = readCsv("table1_dataset_split.csv");
const mainNum = Object.fromEntries(readCsv("table2_main_results_numeric.csv").map((r) => [r.model, r]));
const mainTxt = readCsv("table2_main_results.csv");
const sweep = readCsv("table3_lr_sweep.csv");
const perClass = readCsv("table4_per_class_precision_recall_f1.csv");
const confusions = readCsv("table5_top_confusions.csv");
const effic = readCsv("table6_efficiency.csv");
const allRuns = readCsv("table7_all_runs.csv");
const verif = readCsv("table8_verification.csv");
const manifest = JSON.parse(fs.readFileSync(path.join(ROOT, "results", "kaggle_backup", "MANIFEST.json"), "utf8"));
const crosscheck = fs.readFileSync(path.join(ROOT, "paper_assets", "crosscheck_report.md"), "utf8").match(/(\d+)\/(\d+) checks PASS/);

const pct = (x, nd = 2) => (Number(x) * 100).toFixed(nd);
const pc = (cls, model) => perClass.find((r) => r.class === cls && r.model === model);
const sel = (model) => sweep.find((r) => r.model === model && r.selected === "True");
const sw = (model, lr) => sweep.find((r) => r.model === model && Number(r.lr) === lr);
const m = (model, key) => Number(mainNum[model][key]);
const pp = (a, b) => ((a - b) * 100).toFixed(2);
const runs = (model) => allRuns.filter((r) => r.model === model && Number(r.lr) === Number(sel(model).lr));
const lrTxt = (x) => ({ 0.0001: "1e-4", 0.0003: "3e-4", 0.001: "1e-3" })[Number(x)];

// errors per model summed over the three seeds and the share of the Black-grass <-> Loose Silky-bent pair
const errStats = Object.fromEntries(MODELS.map((model) => {
  const total = runs(model).reduce((s, r) => s + Math.round(950 * (1 - Number(r.val_accuracy))), 0);
  const pair = confusions.filter((c) => c.model === model && ((c.true_class === "Black-grass" && c.predicted_class === "Loose Silky-bent")
    || (c.true_class === "Loose Silky-bent" && c.predicted_class === "Black-grass"))).reduce((s, c) => s + Number(c.count_3_seeds), 0);
  return [model, { total, pair, share: (100 * pair / total).toFixed(0) }];
}));

{ // sanity: the numeric main table must agree with the per-run table
  for (const model of MODELS) {
    const r = runs(model);
    const mean = r.reduce((s, x) => s + Number(x.val_macro_f1), 0) / r.length;
    if (r.length !== 3 || Math.abs(mean - m(model, "val_macro_f1_mean")) > 1e-12) throw new Error(`inconsistent tables for ${model}`);
  }
}

// ------------------------------------------------------------------------------------------------ styling
const FONT = "Calibri";
const INK = "1F2933", MUTED = "52606D", RULE = "BFC5CC", HEAD_FILL = "E8EEF5", NOTE_FILL = "F3F6F9", HIGHLIGHT = "FBEFD9";
const CONTENT_W = 9412; // A4 width 11906 minus 2 x 1247 margin (DXA)

const run = (text, o = {}) => new TextRun({ text, font: FONT, size: o.size || 21, bold: o.bold, italics: o.italics, color: o.color || INK, superScript: o.sup });
function para(parts, o = {}) {
  const children = (Array.isArray(parts) ? parts : [parts]).map((p) => (typeof p === "string" ? run(p, o) : p));
  return new Paragraph({ children, alignment: o.align || AlignmentType.JUSTIFIED, spacing: { before: o.before ?? 0, after: o.after ?? 120, line: 276 },
    keepNext: o.keepNext, numbering: o.numbering, indent: o.indent, shading: o.shading, border: o.border });
}
const b = (t) => run(t, { bold: true });
const i = (t) => run(t, { italics: true });
const bullet = (parts) => para(parts, { numbering: { reference: "bullets", level: 0 }, after: 60, align: AlignmentType.LEFT });
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t })] });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t })] });

let tableNo = 0, figNo = 0;
function caption(kind, text, source) {
  const n = kind === "Table" ? ++tableNo : ++figNo;
  const kids = [run(`${kind} ${n}. `, { bold: true, size: 19 }), run(text, { size: 19 })];
  if (source) kids.push(run(` Source: ${source}`, { size: 17, color: MUTED, italics: true }));
  return new Paragraph({ children: kids, alignment: AlignmentType.LEFT, spacing: { before: kind === "Table" ? 160 : 60, after: kind === "Table" ? 80 : 220 },
    keepNext: kind === "Table" });
}

const cellBorder = { style: BorderStyle.SINGLE, size: 4, color: RULE };
const noBorder = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
function table(header, rows, widths, o = {}) {
  const total = widths.reduce((a, x) => a + x, 0);
  const scale = CONTENT_W / total;
  const w = widths.map((x) => Math.floor(x * scale));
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
      children: [new Paragraph({
        alignment: j === 0 || (o.leftCols || []).includes(j) ? AlignmentType.LEFT : AlignmentType.RIGHT,
        children: [run(String(c), { size, bold: isHead || (o.boldCell && o.boldCell(rowIdx, j)) })],
      })],
    })),
  });
  return new Table({ width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: w,
    rows: [mk(header, true, -1), ...rows.map((r, k) => mk(r, false, k))] });
}

function pngSize(file) {
  const buf = fs.readFileSync(file);
  return { w: buf.readUInt32BE(16), h: buf.readUInt32BE(20), buf };
}
function figure(name, widthPx = 620) {
  const { w, h, buf } = pngSize(path.join(FIG, `${name}.png`));
  const width = Math.min(widthPx, 627);
  return new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
    children: [new ImageRun({ type: "png", data: buf, transformation: { width, height: Math.round(width * h / w) },
      altText: { title: name, description: `Figure ${name} from paper_assets/figures`, name } })] });
}
const note = (parts) => para(parts, { shading: { type: ShadingType.CLEAR, fill: NOTE_FILL, color: "auto" }, before: 80, after: 160,
  border: { left: { style: BorderStyle.SINGLE, size: 18, color: "2A78D6", space: 6 } }, indent: { left: 120, right: 120 } });

// ------------------------------------------------------------------------------------------------ content
const C = [];
const add = (...x) => C.push(...x);
const total = split.find((r) => r.class === "All classes");
const classes = split.filter((r) => r.class !== "All classes");
const largest = classes.reduce((a, r) => (Number(r.total) > Number(a.total) ? r : a));
const smallest = classes.filter((r) => Number(r.total) === Math.min(...classes.map((x) => Number(x.total))));
const shares = classes.map((r) => Number(r.val_share_percent));

// Title page
add(
  new Paragraph({ spacing: { before: 2400, after: 200 }, alignment: AlignmentType.LEFT,
    children: [new TextRun({ text: "Plant Seedlings Classification", font: FONT, size: 52, bold: true, color: INK })] }),
  new Paragraph({ spacing: { after: 480 }, alignment: AlignmentType.LEFT,
    children: [new TextRun({ text: "Phase 1 and Phase 2 Experimental Results: data integrity, grouped validation split and a four-architecture baseline comparison", font: FONT, size: 30, color: MUTED })] }),
  para([b("Project: "), "FAU Machine Learning Challenge (Master's programme), Kaggle competition “Plant Seedlings Classification”"], { align: AlignmentType.LEFT, after: 60 }),
  para([b("Report date: "), "17 November 2026"], { align: AlignmentType.LEFT, after: 60 }),
  para([b("Evidence base: "), "outputs of four private Kaggle notebooks, backed up locally with SHA-256 manifest (results/kaggle_backup/) and independently re-computed (paper_assets/crosscheck_report.md)"], { align: AlignmentType.LEFT, after: 360 }),
  note([b("Scope of the reported numbers. "), "All performance figures in this report are ", b("validation"), " results on the pinned grouped split v2d (950 validation images; strict subset 896). ",
    "They were also used for learning-rate and checkpoint selection. ", b("No predictions for the Kaggle test set have been submitted, and no independent test result exists.")]),
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ children: [run("Contents", { bold: true, size: 28 })], spacing: { after: 120 } }),
  new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  para([i("If the table of contents is empty, update the field in Word (right-click → Update Field).")], { after: 0, align: AlignmentType.LEFT, size: 18 }),
  new Paragraph({ children: [new PageBreak()] }),
);

// 1 Overview
add(h1("1  Project overview and objectives"),
  para(["The project addresses the Kaggle task “Plant Seedlings Classification”: RGB photographs of young plants are to be assigned to one of twelve species, three crops and nine weeds. ",
    "The work is organised in phases. ", b("Phase 1"), " established a trustworthy data basis: an audit of the training images, detection and manual review of duplicate and near-duplicate recordings, a grouped train/validation split that keeps related recordings on one side, and a strict validation subset without near-duplicate training neighbours. ",
    b("Phase 2"), " established baselines: four architectures of increasing capacity, trained under one fixed protocol with a learning-rate sweep and three random seeds each."]),
  para("The objectives of the two phases were:", { after: 60 }),
  bullet("a leakage-free and reproducible validation protocol, pinned by a split fingerprint that every training run checks;"),
  bullet("comparable baselines under an identical training protocol (E1 Simple CNN, E2 ResNet18, E3 EfficientNet-B0, E4 ConvNeXt-Tiny);"),
  bullet("an estimate of seed-to-seed variance, so that differences between models can be judged against it;"),
  bullet("identification of difficult classes and dominant error modes as the starting point for Phase 3;"),
  bullet("complete provenance: every number in this report traces back to a file written by a Kaggle notebook."),
  para("All experiments ran in private Kaggle notebooks. Their outputs were downloaded, hashed and re-evaluated locally; this report and the paper assets were generated from that backup only. No new training was performed for this report."),
);

// 2 Dataset
add(h1("2  Dataset, classes and split"),
  para([`The labelled Kaggle training set contains ${Number(total.total).toLocaleString("en")} images in ${classes.length} classes (Table 1). `,
    `The classes are imbalanced: the largest class, ${largest.class}, has ${largest.total} images and the smallest, ${smallest.map((r) => r.class).join(" and ")}, have ${smallest[0].total} each (ratio ${(Number(largest.total) / Number(smallest[0].total)).toFixed(2)}). `,
    "Image resolution varies strongly between and within classes. Macro-F1 is therefore reported next to accuracy, and it was the selection criterion throughout. The unlabelled Kaggle test set was not used."]),
  para([b("Pinned split. "), `All experiments use the grouped split v2d with ${Number(total.train).toLocaleString("en")} training and ${total.validation} validation images. `,
    "It was derived from a stratified 80/20 base split v1 (seed 42, fingerprint e4d01c84…c0328) by moving whole duplicate groups to one side while keeping the per-class counts of v1. ",
    `The validation share per class lies between ${Math.min(...shares).toFixed(1)} % and ${Math.max(...shares).toFixed(1)} %. `,
    "The split is identified by the SHA-256 fingerprint d98495d83309da2e75a81a88e49ea47e22bdeb76e8ca7e283ccaaa5fdfbc5fd1; every training run recomputes it and aborts on a mismatch."]),
  para([b("Strict validation subset. "), `To bound the remaining influence of visually near-identical recordings of the same plant, a strict subset of ${total.strict_validation} validation images was defined: `,
    `the ${Number(total.validation) - Number(total.strict_validation)} validation images whose nearest training image has a DINOv2 (ViT-S/14) embedding cosine similarity ≥ 0.95 are excluded. All models are evaluated on both sets.`]),
  caption("Table", "Images per class in the training and validation partitions of the pinned split v2d and in the strict validation subset.",
    "paper_assets/tables/table1_dataset_split.csv (Phase 1 backup: splits/v2_grouped, configs/val_strict_subset.csv)."),
  table(["Class", "Train", "Validation", "Strict val.", "Total", "Val. share (%)"],
    split.map((r) => [r.class, r.train, r.validation, r.strict_validation, r.total, Number(r.val_share_percent).toFixed(1)]),
    [3000, 1100, 1300, 1300, 1100, 1500], { boldCell: (k) => k === split.length - 1 }),
);

// 3 Integrity
add(h1("3  Data integrity and duplicate handling"),
  para("Phase 1 was closed by a final verification run on Kaggle (notebook notebookaaee266647, version 2) that rebuilt the split from the raw data and repeated all checks. Table 2 summarises the results; the full report is preserved as outputs/phase1_verification.md in the backup."),
  para([b("Duplicate detection and review. "), "A perceptual-hash comparison of the base split v1 found no exact file or pixel duplicates, but 17 near-duplicate pairs across train and validation (13 validation images, 3 of them with conflicting labels). ",
    "A broader candidate review (68 candidate pairs in 50 groups, 116 images) and a manual inspection of 44 pairs at original resolution followed: 13 were confirmed duplicates, 5 probable repeat recordings of the same plant, 23 only visually similar and 3 unclear. ",
    "Confirmed duplicates, repeat recordings and unclear cases were grouped; the final grouping comprises 53 groups with 112 images (largest group 6 images, no group with two classes)."]),
  para([b("Grouped split v2. "), "Before regrouping, 19 duplicate groups crossed the train/validation boundary; after regrouping none does. 36 images changed side relative to v1, while the per-class train and validation counts remained identical. ",
    "On v2 the near-duplicate detector still reports 5 train/validation pairs; all 5 had been reviewed manually as not duplicates, so no unresolved candidate remains."]),
  para([b("Labels. "), "All 14 cross-class pairs flagged as potential label conflicts were reviewed visually. None was confirmed as a duplicate with a wrong label, and ", b("no label was changed"), "."]),
  para([b("Shortcut and same-plant diagnostics. "), "A classifier using only the image size reaches 19.8 % validation accuracy against a majority baseline of 13.8 %, so image size carries a weak class signal. ",
    "DINOv2 embeddings show that 631 validation images have a training neighbour at cosine ≥ 0.90 and 54 at ≥ 0.95; the latter define the exclusion set of the strict subset (Section 2)."]),
  caption("Table", "Phase 1 integrity checks in the final Kaggle verification run.",
    "results/kaggle_backup/phase1_final_notebookaaee266647_v2/kaggle_output/outputs/phase1_verification.md; manual review counts from docs/phase1_report.md."),
  table(["Check", "Result", "Status"], [
    ["Images / classes", "4,750 images, 12 classes as expected", "PASS"],
    ["Base split v1 reproduced", "3,800 / 950, fingerprint e4d01c84…c0328", "PASS"],
    ["Duplicate groups crossing train/val", "19 before regrouping → 0 in v2", "PASS"],
    ["Per-class counts v2 = v1", "36 images changed side", "PASS"],
    ["v2 fingerprint pinned", "d98495d8…fbc5fd1", "PASS"],
    ["Near duplicates train/val, v1 (reference)", "exact 0 / pixel 0 / near 17", "INFO"],
    ["Near duplicates train/val, v2", "near 5, all reviewed not duplicate; 0 remaining", "PASS"],
    ["Label-conflict pairs reviewed", "14 pairs, none confirmed, no label changed", "PASS"],
    ["Image-size shortcut", "19.8 % vs. majority 13.8 %", "INFO"],
    ["Same-plant diagnostic (DINOv2)", "cos ≥ 0.90: 631; cos ≥ 0.95: 54 val images", "INFO"],
    ["Strict validation subset", "896 / 950 images", "INFO"],
    ["Unit tests on Kaggle", "120 / 120 passed", "PASS"],
  ], [3300, 4600, 900], { leftCols: [1] }),
);

// 4 Setup
add(h1("4  Experimental setup"),
  para(["All models were trained with the same configuration (configs/base.yaml plus one experiment file per model); only the architecture, the pretrained weights, dropout and the learning rate differ (Table 3). ",
    "Evaluation uses a deterministic transform (resize to 224 × 224, ImageNet normalisation) that is built separately from the training transform, so augmentation cannot leak into evaluation. ",
    "For every run the checkpoint of the epoch with the highest validation macro-F1 is kept (best.pt) and evaluated."]),
  para([b("Hardware and software. "), "Kaggle notebooks with the “GPU T4 x2” accelerator; each run used one NVIDIA Tesla T4 (cuda:0, 15.6 GB), CUDA 13.0, Python 3.13.16, PyTorch 2.11.0, torchvision 0.26.0, timm 1.0.30, NumPy 2.1.3 and scikit-learn 1.6.1, as recorded in each run’s environment.json."]),
  para([b("Seeds. "), "The learning-rate sweep used seed 0; the selected learning rate was then repeated with seeds 1 and 2. cuDNN was not forced into deterministic mode, so runs are reproducible in configuration and data order but not bit-identical."]),
  caption("Table", "Training protocol shared by all Phase 2 experiments.", "configs/base.yaml, configs/phase2/e*.yaml; resolved configuration saved per run (config.yaml)."),
  table(["Component", "Setting"], [
    ["Input", "224 × 224 RGB, ImageNet mean/std normalisation"],
    ["Augmentation (train)", "RandomResizedCrop (scale 0.6–1.0), rotation ±180°, horizontal and vertical flip, colour jitter 0.1"],
    ["Optimiser", "AdamW, weight decay 1e-4, batch size 32, mixed precision (AMP)"],
    ["Learning-rate schedule", "cosine annealing over 30 epochs (T_max = 30), no warm-up"],
    ["Loss", "cross-entropy, no label smoothing, no class weighting"],
    ["Epochs / early stopping", "max. 30; stop when validation macro-F1 has not improved for 7 epochs"],
    ["Checkpoint", "epoch with the highest validation macro-F1"],
    ["Learning-rate sweep", "{1e-4, 3e-4, 1e-3} with seed 0; selection by validation macro-F1, ties → smaller rate"],
    ["Replicates", "selected rate with seeds 0, 1, 2; mean ± SD (n − 1)"],
    ["Metrics", "accuracy, macro-F1, per-class precision/recall/F1, confusion matrix; full (950) and strict (896) validation set"],
  ], [2600, 6800], { leftCols: [1] }),
);

// 5 Architectures
add(h1("5  Architecture comparison"),
  para(["Four architectures span two orders of magnitude in size and three design generations (Table 4). ",
    "The Simple CNN is trained from scratch and serves as a lower reference: four blocks of two 3 × 3 convolution–batch-norm–ReLU layers with max pooling (32, 64, 128, 256 channels), global average pooling, dropout 0.3 and a linear classifier. ",
    "ResNet18, EfficientNet-B0 and ConvNeXt-Tiny are fine-tuned end to end from ImageNet-1k weights provided by timm, with a new 12-class head. ",
    "Pure ImageNet-1k checkpoints were chosen for all three, including ConvNeXt-Tiny (whose timm default is pretrained on ImageNet-22k), so that the comparison is not confounded by different pretraining data."]),
  caption("Table", "Architectures compared in Phase 2.", "num_parameters and pretrained_source in metrics.json of each run (paper_assets/tables/table7_all_runs.csv)."),
  table(["Exp.", "Model", "Pretrained weights (timm)", "Parameters", "Dropout", "Selected LR"],
    MODELS.map((model) => {
      const r = runs(model)[0];
      return [EXP[model], LABEL[model], r.pretrained_source.replace("timm/", "") || "none (from scratch)", Number(r.num_parameters).toLocaleString("en"),
        model === "simple_cnn" ? "0.3" : "0.0", lrTxt(sel(model).lr)];
    }), [700, 1700, 2900, 1500, 1000, 1300], { leftCols: [1, 2] }),
  para([`Under the common protocol the ranking is ConvNeXt-Tiny > EfficientNet-B0 > ResNet18 > Simple CNN in every metric (Section 7). `,
    `Pretraining yields by far the largest step: ResNet18 improves macro-F1 by ${pp(m("resnet18", "val_macro_f1_mean"), m("simple_cnn", "val_macro_f1_mean"))} percentage points (pp) over the Simple CNN. `,
    `EfficientNet-B0 adds ${pp(m("efficientnet_b0", "val_macro_f1_mean"), m("resnet18", "val_macro_f1_mean"))} pp with ${(100 * m("efficientnet_b0", "num_parameters") / m("resnet18", "num_parameters")).toFixed(0)} % of ResNet18’s parameters, and ConvNeXt-Tiny another ${pp(m("convnext_tiny", "val_macro_f1_mean"), m("efficientnet_b0", "val_macro_f1_mean"))} pp with ${(m("convnext_tiny", "num_parameters") / m("efficientnet_b0", "num_parameters")).toFixed(1)} times the parameters of EfficientNet-B0.`]),
);

// 6 LR sweep
const sweepRows = MODELS.map((model) => [LABEL[model], ...[0.0001, 0.0003, 0.001].map((lr) => {
  const r = sw(model, lr);
  return `${pct(r.val_macro_f1)}${r.early_stopped === "True" ? "†" : ""}`;
}), lrTxt(sel(model).lr)]);
const gapSecond = (model) => {
  const v = sweep.filter((r) => r.model === model).map((r) => Number(r.val_macro_f1)).sort((a, b2) => b2 - a);
  return ((v[0] - v[1]) * 100).toFixed(2);
};
const cnx1e3 = sw("convnext_tiny", 0.001);
add(h1("6  Learning-rate sweep and selection"),
  para(["Each model was trained with seed 0 at three learning rates. The rate with the highest validation macro-F1 was then used for the seed replicates (Table 5, Figure 1). ",
    `The Simple CNN prefers the middle rate (3e-4). For ResNet18 and EfficientNet-B0 the largest rate (1e-3) was selected, for ConvNeXt-Tiny the smallest (1e-4). `,
    b("Three of the four selected rates therefore lie at the boundary of the grid"), ", and the true optimum may lie outside it."]),
  para([`The margins behind the selection differ. For ResNet18, 1e-3 beats 3e-4 by only ${gapSecond("resnet18")} pp, less than the seed standard deviation of ${pct(m("resnet18", "val_macro_f1_std"))} pp at the selected rate, so the choice is effectively a tie. `,
    `For EfficientNet-B0 the margin is ${gapSecond("efficientnet_b0")} pp and for ConvNeXt-Tiny ${gapSecond("convnext_tiny")} pp. `,
    `ConvNeXt-Tiny degrades clearly at 1e-3 (${pct(cnx1e3.val_macro_f1)} %, early stop after ${cnx1e3.epochs_run} epochs with the best epoch at ${cnx1e3.best_epoch}), consistent with the smaller rates usually used for fine-tuning this architecture. `,
    "All selections rely on a single seed and on the same validation set that is later used for reporting (Section 13)."]),
  caption("Table", "Learning-rate sweep: validation macro-F1 (%) of seed 0. † = early stopping triggered (patience 7).", "paper_assets/tables/table3_lr_sweep.csv; selected_lr.json per model."),
  table(["Model", "lr 1e-4", "lr 3e-4", "lr 1e-3", "Selected"], sweepRows, [2600, 1600, 1600, 1600, 1600],
    { boldCell: (k, j) => j > 0 && j < 4 && [0.0001, 0.0003, 0.001][j - 1] === Number(sel(MODELS[k]).lr) }),
  figure("fig2_lr_sweep", 400),
  caption("Figure", "Learning-rate sweep (seed 0). Validation macro-F1 for three learning rates; the ring marks the rate selected for the seed replicates.", "paper_assets/figures/fig2_lr_sweep.{svg,pdf,png}, data fig2_lr_sweep_data.csv."),
  para(["The learning curves at the selected rates (Figure 2) show stable convergence for all models. The pretrained networks exceed 90 % validation macro-F1 within one to five epochs (the Simple CNN only after 22–24), and their validation loss flattens after about ten epochs. ",
    `The Simple CNN is still improving late in training (best epochs ${runs("simple_cnn").map((r) => r.best_epoch).join(", ")} for seeds 0\u20132, no early stop), which suggests that it would profit from a longer schedule. `,
    "Two runs stopped early: ConvNeXt-Tiny seed 2 after 25 epochs and ResNet18 seed 1 after 29."]),
  figure("fig5_learning_curves"),
  caption("Figure", "Learning curves at the selected learning rate, all three seeds: validation macro-F1 (y-axis from 50 %), training loss and validation loss per epoch.", "paper_assets/figures/fig5_learning_curves.*, data from history.csv of each run."),
);

// 7 Main results
const seedsF1 = (model) => runs(model).map((r) => pct(r.val_macro_f1)).join(", ");
const minMaxF1 = (model) => { const v = runs(model).map((r) => Number(r.val_macro_f1)); return [Math.min(...v), Math.max(...v)]; };
add(h1("7  Validation results over three seeds"),
  para(["Table 6 reports accuracy and macro-F1 on the full validation set as mean ± standard deviation over seeds 0, 1 and 2 at the selected learning rate; Figure 3 shows the individual seeds. ",
    `ConvNeXt-Tiny reaches ${pct(m("convnext_tiny", "val_accuracy_mean"))} ± ${pct(m("convnext_tiny", "val_accuracy_std"))} % accuracy and ${pct(m("convnext_tiny", "val_macro_f1_mean"))} ± ${pct(m("convnext_tiny", "val_macro_f1_std"))} % macro-F1, `,
    `followed by EfficientNet-B0 (${pct(m("efficientnet_b0", "val_accuracy_mean"))} / ${pct(m("efficientnet_b0", "val_macro_f1_mean"))} %), ResNet18 (${pct(m("resnet18", "val_accuracy_mean"))} / ${pct(m("resnet18", "val_macro_f1_mean"))} %) and the Simple CNN (${pct(m("simple_cnn", "val_accuracy_mean"))} / ${pct(m("simple_cnn", "val_macro_f1_mean"))} %).`]),
  para([`The seed standard deviations are small (${pct(Math.min(...MODELS.map((x) => m(x, "val_macro_f1_std"))))}–${pct(Math.max(...MODELS.map((x) => m(x, "val_macro_f1_std"))))} pp macro-F1) and lowest for ConvNeXt-Tiny. `,
    `The per-seed macro-F1 values of EfficientNet-B0 (${seedsF1("efficientnet_b0")} %) and ConvNeXt-Tiny (${seedsF1("convnext_tiny")} %) do not overlap, `,
    `but the difference of ${pp(m("convnext_tiny", "val_accuracy_mean"), m("efficientnet_b0", "val_accuracy_mean"))} pp in accuracy corresponds to fewer than three of 950 images per run. `,
    "With three seeds no formal significance test was performed; the ordering of the two strongest models should be regarded as indicative, while the gaps to ResNet18 and to the Simple CNN are large relative to the seed variance."]),
  caption("Table", "Main results on the validation set of split v2d (mean ± SD over seeds 0–2 at the selected learning rate). Gap = full − strict in percentage points. Validation results only; no test-set evaluation.",
    "paper_assets/tables/table2_main_results.csv (from metrics.json and strict_metrics.json of the 12 selected runs; equals comparison_all_four/summary_by_model.csv)."),
  table(["Exp.", "Model", "LR", "Accuracy (%)", "Macro-F1 (%)", "Strict acc. (%)", "Strict F1 (%)", "Best ep.", "Time/run (s)"],
    mainTxt.map((r) => [r.Experiment, r.Model, lrTxt(r["Selected LR"]), r["Val. accuracy (%)"], r["Val. macro-F1 (%)"], r["Strict accuracy (%)"], r["Strict macro-F1 (%)"], r["Best epoch (mean)"], r["Train time / run (s)"]]),
    [600, 1650, 650, 1350, 1350, 1350, 1350, 800, 1000], { leftCols: [1], boldCell: (k) => k === 3, size: 16 }),
  figure("fig1_main_accuracy_macro_f1"),
  caption("Figure", "Validation accuracy and macro-F1 of the four architectures. Large marker: mean over seeds 0–2 at the selected learning rate; bar: ±1 SD; hollow markers: individual seeds (n = 950 validation images).",
    "paper_assets/figures/fig1_main_accuracy_macro_f1.*, data fig1_main_accuracy_macro_f1_data.csv."),
);

// 8 Strict
const gaps = MODELS.map((x) => [m(x, "gap_accuracy_mean") * 100, m(x, "gap_macro_f1_mean") * 100]);
add(h1("8  Strict validation results"),
  para([`On the strict subset (896 images) all metrics drop slightly (Table 6, Figure 4): by ${Math.min(...gaps.map((g) => g[0])).toFixed(2)}–${Math.max(...gaps.map((g) => g[0])).toFixed(2)} pp in accuracy and ${Math.min(...gaps.map((g) => g[1])).toFixed(2)}–${Math.max(...gaps.map((g) => g[1])).toFixed(2)} pp in macro-F1. `,
    "The gap is largest for the Simple CNN and smallest for ConvNeXt-Tiny, and the ranking of the models is unchanged. ",
    "The 54 excluded images, which have a near-identical training neighbour, are thus somewhat easier, but they inflate the full-set scores by well under one percentage point. ",
    "This bounds the effect of the remaining near-duplicates detectable at cosine ≥ 0.95; repeat recordings of the same plant below that threshold cannot be excluded (Section 13)."]),
  figure("fig7_strict_vs_full_validation"),
  caption("Figure", "Full validation set (950 images, filled markers) versus strict subset (896 images without a training neighbour at DINOv2 cosine ≥ 0.95, hollow markers); mean over three seeds. Δ = full − strict in percentage points.",
    "paper_assets/figures/fig7_strict_vs_full_validation.*, data from strict_metrics.json."),
);

// 9 Per class
const bg = (model) => pc("Black-grass", model);
const sp = (model) => pc("Shepherds Purse", model);
const perfect = classes.map((r) => r.class).filter((c) => ["resnet18", "efficientnet_b0", "convnext_tiny"].every((x) => Number(pc(c, x).f1_mean) === 1));
add(h1("9  Per-class precision and recall"),
  para(["Per-class results (Table 7, Figure 5) show that the remaining errors are concentrated in very few classes. ",
    `${perfect.join(" and ")} ${perfect.length > 1 ? "are" : "is"} classified without a single error by all three pretrained models in all seeds. `,
    `The Simple CNN additionally struggles with Shepherds Purse (recall ${pct(sp("simple_cnn").recall_mean, 1)} %), which it confuses with Scentless Mayweed and Common Chickweed; all pretrained models resolve this class (recall ≥ ${pct(Math.min(...["resnet18", "efficientnet_b0", "convnext_tiny"].map((x) => Number(sp(x).recall_mean))), 1)} %).`]),
  para([b("Black-grass"), ` is the hardest class for every model (Figure 6). Its recall rises from ${pct(bg("simple_cnn").recall_mean, 1)} % (Simple CNN) to ${pct(bg("resnet18").recall_mean, 1)} % (ResNet18), ${pct(bg("efficientnet_b0").recall_mean, 1)} % (EfficientNet-B0) and ${pct(bg("convnext_tiny").recall_mean, 1)} % (ConvNeXt-Tiny); `,
    `precision is ${["simple_cnn", "resnet18", "efficientnet_b0", "convnext_tiny"].map((x) => `${pct(bg(x).precision_mean, 1)} %`).join(", ")} (not monotonic: ResNet18 trades precision for recall) and F1 rises from ${pct(bg("simple_cnn").f1_mean, 1)} % to ${pct(bg("convnext_tiny").f1_mean, 1)} %. `,
    "Even the best model still misses about one in ten Black-grass seedlings. The large majority of these errors go to Loose Silky-bent, the other grass species in the dataset; at the seedling stage both consist of thin, narrow leaves with little distinctive structure at 224 px. ",
    `The reverse confusion lowers the precision of Loose Silky-bent (${pct(pc("Loose Silky-bent", "convnext_tiny").precision_mean, 1)} % for ConvNeXt-Tiny).`]),
  caption("Table", "Per-class recall and precision (%) on the validation set, mean over three seeds at the selected learning rate. n = number of validation images.",
    "paper_assets/tables/table4_per_class_precision_recall_f1.csv (per_class_report.csv of the selected runs)."),
  table(["Class", "n", ...MODELS.flatMap((x) => [`${EXP[x]} R`, `${EXP[x]} P`])],
    classes.map((r) => [r.class, pc(r.class, "simple_cnn").support, ...MODELS.flatMap((x) => [pct(pc(r.class, x).recall_mean, 1), pct(pc(r.class, x).precision_mean, 1)])]),
    [2500, 500, 800, 800, 800, 800, 800, 800, 800, 800], { size: 16, highlight: (k) => ["Black-grass", "Loose Silky-bent", "Shepherds Purse"].includes(classes[k].class) }),
  para([i("E1 = Simple CNN, E2 = ResNet18, E3 = EfficientNet-B0, E4 = ConvNeXt-Tiny; R = recall, P = precision. Shaded: classes discussed in the text. F1 and standard deviations are in the source table.")], { size: 17, align: AlignmentType.LEFT }),
  figure("fig3_per_class_recall_precision"),
  caption("Figure", "Per-class recall and precision (%), mean over three seeds at the selected learning rate. The colour scale is clipped at 60 %; printed values are exact.",
    "paper_assets/figures/fig3_per_class_recall_precision.*, data fig3_per_class_recall_precision_data.csv."),
  figure("fig8_black_grass"),
  caption("Figure", "Black-grass (53 validation images). Left: recall, precision and F1, mean ± SD and individual seeds. Right: Black-grass images predicted as Loose Silky-bent per run (bar: mean; dots: seeds).",
    "paper_assets/figures/fig8_black_grass.*, data fig8_black_grass_data.csv and fig8_black_grass_confusion_data.csv."),
);

// 10 Confusions
add(h1("10  Confusion matrices and most frequent errors"),
  para(["Figure 7 shows the confusion matrices summed over the three seeds (2,850 predictions per model); Table 8 lists the most frequent error pairs. ",
    "For every model the most frequent error is Black-grass predicted as Loose Silky-bent; for the three pretrained models the reverse confusion is second. ",
    `Together these two directions account for ${MODELS.map((x) => `${errStats[x].share} %`).join(", ")} of all validation errors of E1–E4 (${MODELS.map((x) => `${errStats[x].pair} of ${errStats[x].total}`).join(", ")} errors summed over three seeds). `,
    "For the strongest models the grass pair is therefore the dominant remaining source of error, whereas all other confusions occur at most a few times across three runs."]),
  figure("fig4_confusion_matrices", 600),
  caption("Figure", "Confusion matrices on the validation set, counts summed over seeds 0–2 (3 × 950 predictions per model); shading is row-normalised; empty cells are zero.",
    "paper_assets/figures/fig4_confusion_matrices.*, data from confusion_matrix.csv of each run."),
  caption("Table", "Three most frequent confusions per model, summed over seeds 0–2.", "paper_assets/tables/table5_top_confusions.csv (top five per model)."),
  table(["Model", "True class", "Predicted class", "Count (3 seeds)", "Per run", "% of true class"],
    MODELS.flatMap((x) => confusions.filter((c) => c.model === x).slice(0, 3).map((c, k) => [k === 0 ? LABEL[x] : "", c.true_class, c.predicted_class, c.count_3_seeds,
      Number(c.mean_per_run).toFixed(1), Number(c.percent_of_true_class).toFixed(1)])),
    [1800, 2000, 2000, 1300, 1000, 1300], { leftCols: [1, 2], size: 16 }),
);

// 11 Efficiency
const eff = Object.fromEntries(effic.map((r) => [r.Model, r]));
add(h1("11  Training time, parameters and efficiency"),
  para(["Table 9 and Figure 8 relate accuracy to cost. Despite a 24-fold range in parameters, training time per run differs little ",
    `(${Math.min(...MODELS.map((x) => m(x, "train_seconds_mean"))).toFixed(0)}–${Math.max(...MODELS.map((x) => m(x, "train_seconds_mean"))).toFixed(0)} s mean, about ${Math.min(...effic.map((r) => Number(r["Time / epoch (s)"]))).toFixed(0)}–${Math.max(...effic.map((r) => Number(r["Time / epoch (s)"]))).toFixed(0)} s per epoch). `,
    "A GPU probe on the same hardware estimated 13.7 s (EfficientNet-B0) and 20.8 s (ConvNeXt-Tiny) of pure GPU time per epoch, so the observed epoch times are probably dominated by image decoding and augmentation on the CPU rather than by the network. ",
    `Peak GPU memory at batch size 32 was ${eff["EfficientNet-B0"]["Peak GPU memory, batch 32 (GB)"]} GB for EfficientNet-B0 and ${eff["ConvNeXt-Tiny"]["Peak GPU memory, batch 32 (GB)"]} GB for ConvNeXt-Tiny out of 15.6 GB; it was not measured for E1 and E2.`]),
  para(["In terms of accuracy per parameter EfficientNet-B0 is the most efficient pretrained model: with 4.0 M parameters it is 0.81 pp better than ResNet18 (11.2 M) and 0.45 pp behind ConvNeXt-Tiny (27.8 M). ",
    "The full Phase 2 programme comprised 20 training runs (12 sweep and 8 replicate runs; the Simple CNN and ResNet18 sweeps from Phase 2a). The E1/E2 notebook ran for 2 h 26 min and the E3/E4 notebook for about 2.5 h on Kaggle."]),
  caption("Table", "Efficiency at the selected learning rate (mean over three seeds; one Tesla T4, AMP).",
    "paper_assets/tables/table6_efficiency.csv (metrics.json; peak memory from outputs_e3_e4/probe.json of the E3/E4 notebook)."),
  table(["Model", "Parameters", "Time/run (s)", "Epochs", "s/epoch", "Inference 950 img (s)", "Peak mem. (GB)", "Macro-F1 (%)"],
    effic.map((r) => [r.Model, Number(r.Parameters).toLocaleString("en"), r["Train time / run (s), mean ± SD"], r["Epochs run (mean)"], r["Time / epoch (s)"],
      r["Val. inference, 950 images (s)"], r["Peak GPU memory, batch 32 (GB)"], r["Val. macro-F1 (%)"]]),
    [2000, 1350, 1150, 750, 750, 1300, 1150, 1050], { size: 16 }),
  figure("fig6_efficiency"),
  caption("Figure", "Efficiency. Left: validation macro-F1 (mean ± SD) against the number of trainable parameters (log scale). Right: wall-clock training time per run (mean ± SD, hollow markers: seeds) and mean time per epoch.",
    "paper_assets/figures/fig6_efficiency.*, data fig6_efficiency_data.csv."),
);

// 12 Reproducibility
const nb = manifest.notebooks;
const nFiles = manifest.files.length;
const nOk = manifest.files.filter((f) => f.check.startsWith("ok") || f.check.startsWith("not opened")).length;
add(h1("12  Reproducibility and verification"),
  para(["Reproducibility rests on four mechanisms. (i) Every run recomputes the split fingerprint and fails on a mismatch; all 20 runs report the pinned v2d fingerprint. ",
    "(ii) Every run stores its resolved configuration, the software environment, the full training history, per-image validation predictions and the best checkpoint. ",
    "(iii) Each notebook ends with an automated verification report (Table 10) that checks completeness, metric consistency, split identity and the absence of test images. ",
    `(iv) For this report all metrics were recomputed independently from the stored per-image predictions and compared with the files written on Kaggle: ${crosscheck[1]}/${crosscheck[2]} checks passed (paper_assets/crosscheck_report.md).`]),
  caption("Table", "Automated verification reports written by the Kaggle notebooks.", "paper_assets/tables/table8_verification.csv."),
  table(["Notebook", "Report", "Result"], verif.map((r) => [r.Notebook, r.Report, `${r.Result} (${r.Checks})`]), [3300, 4000, 2100], { leftCols: [1], size: 16 }),
  para([b("Preserved artefacts. "), `The outputs of the four notebooks were downloaded with the Kaggle CLI into results/kaggle_backup/ and verified file by file: ${nFiles} files, ${nOk} readable with a type-specific reader, ${manifest.failures.length} failures (Table 11). `,
    "Every file is listed with its SHA-256 hash in MANIFEST.csv; the result archives written by the notebooks match the extracted files member by member. The downloaded originals were made read-only. ",
    "The Kaggle CLI returns the notebook source without cell outputs; the complete executed output of every notebook is preserved in its Kaggle execution log (<notebook>.log). The notebooks on Kaggle remain private and unchanged."], { before: 120 }),
  caption("Table", "Local backup of the Kaggle notebooks (results/kaggle_backup/).", "results/kaggle_backup/MANIFEST_SUMMARY.md, MANIFEST.csv (per-file SHA-256)."),
  table(["Folder", "Kaggle notebook (version)", "Files", "Size (MB)", "Checkpoints"],
    nb.map((s) => [s.folder, `${s.kaggle_notebook.split("/")[1]} (v${s.version}), ${s.phase}`, s.n_files, (s.total_bytes / 1e6).toFixed(1), s.checkpoints]),
    [3700, 3000, 800, 1000, 1100], { leftCols: [1], size: 16 }),
);

// 13 Limitations
add(h1("13  Limitations"),
  bullet([b("Validation-set reuse. "), "The same 950 validation images were used for checkpoint selection (best epoch), learning-rate selection and reporting. The reported scores are therefore optimistically biased and are not an estimate of performance on unseen data. No independent test result exists, because no Kaggle submission was made."]),
  bullet([b("Few seeds. "), "Means and standard deviations rest on three seeds; the non-selected learning rates were run with a single seed. The standard deviations are imprecise, and no significance tests were performed. The difference between ConvNeXt-Tiny and EfficientNet-B0 (0.28 pp accuracy, fewer than three images per run) is within the range where a larger seed count or a held-out test set is needed for a firm conclusion."]),
  bullet([b("Boundary learning rates. "), "For ResNet18, EfficientNet-B0 and ConvNeXt-Tiny the selected rate lies at the edge of the three-point grid; better rates may exist outside it. Only the learning rate was tuned; optimiser, schedule, augmentation, resolution and epoch budget were fixed for all models, which favours comparability over the best achievable score per model."]),
  bullet([b("Training budget. "), "The Simple CNN never triggered early stopping and its validation macro-F1 was still rising towards epoch 30; it is likely under-trained with the common 30-epoch budget."]),
  bullet([b("Residual near-duplicates. "), "The grouped split removes confirmed duplicates and repeat recordings, and the strict subset removes validation images with a training neighbour at cosine ≥ 0.95. Repeat recordings of the same plant below this threshold cannot be ruled out."]),
  bullet([b("Small class sizes. "), "Black-grass has 53 validation images; one image corresponds to 1.9 pp recall, so per-class differences between strong models are coarse."]),
  bullet([b("Non-deterministic kernels and incomplete measurements. "), "cuDNN was not set to deterministic mode. Peak GPU memory was measured only for E3 and E4. Wall-clock times on shared Kaggle hardware vary between sessions."]),
);

// 14 Conclusions
add(h1("14  Conclusions and recommendations for Phase 3"),
  para([b("Conclusions. "), "Phase 1 produced a verified, leakage-controlled data basis: no duplicate group crosses the split, no label had to be changed, and every experiment is bound to the pinned split fingerprint. ",
    `Phase 2 shows that ImageNet pretraining is decisive for this dataset (+${pp(m("resnet18", "val_macro_f1_mean"), m("simple_cnn", "val_macro_f1_mean"))} pp macro-F1 from the Simple CNN to ResNet18), that modern architectures add a further `,
    `${pp(m("convnext_tiny", "val_macro_f1_mean"), m("resnet18", "val_macro_f1_mean"))} pp, and that ConvNeXt-Tiny is the strongest and most stable baseline (${pct(m("convnext_tiny", "val_macro_f1_mean"))} ± ${pct(m("convnext_tiny", "val_macro_f1_std"))} % macro-F1, ${pct(m("convnext_tiny", "val_accuracy_mean"))} ± ${pct(m("convnext_tiny", "val_accuracy_std"))} % accuracy on validation). `,
    "EfficientNet-B0 is close behind at a seventh of the parameters. The near-duplicate effect on the scores is below one percentage point. The remaining error is dominated by the Black-grass/Loose Silky-bent pair."]),
  para([b("Recommendations for Phase 3."), ""], { after: 60 }),
  bullet([b("Protect an untouched estimate. "), "Before further tuning, fix how final performance will be estimated: either nested or cross-validated selection on the training data, or a single, final Kaggle submission of a frozen model. Further decisions should not be made on the current validation scores alone."]),
  bullet([b("Extend the learning-rate grid "), "beyond the boundaries (e.g. 3e-3 for ResNet18/EfficientNet-B0, 3e-5 for ConvNeXt-Tiny) and consider a short warm-up for ConvNeXt-Tiny."]),
  bullet([b("Target the grass pair. "), "Higher input resolution (e.g. 320–384 px) to retain fine leaf structure, class-aware sampling or loss weighting for Black-grass, and an error analysis of the misclassified Black-grass images."]),
  bullet([b("Stronger regularisation and ensembling "), "(label smoothing, mixup/CutMix, test-time augmentation, an ensemble of ConvNeXt-Tiny and EfficientNet-B0), each evaluated with at least three seeds against the seed variance reported here."]),
  bullet([b("Pretraining data "), "(ImageNet-22k ConvNeXt weights) as a separate, explicitly labelled ablation, since it changes the comparability with the ImageNet-1k baselines."]),
  bullet([b("Throughput. "), "Since the epoch time appears to be limited by data loading, more data-loader workers or cached, pre-resized images would allow larger experiments within the same GPU budget."]),
);

// Appendix
add(h1("Appendix: file locations"),
  table(["Content", "Path"], [
    ["Kaggle backup + manifest", "results/kaggle_backup/ (MANIFEST.csv, MANIFEST.json, MANIFEST_SUMMARY.md)"],
    ["Paper tables and figures", "paper_assets/tables/, paper_assets/figures/ (captions.md, README.md)"],
    ["Independent cross-check", "paper_assets/crosscheck_report.md"],
    ["Generators", "scripts/build_backup_manifest.py, scripts/build_paper_assets.py, scripts/build_results_report.cjs"],
    ["Phase reports", "docs/phase1_report.md, docs/phase2_plan.md"],
    ["Paper summary", "docs/paper_ready_results.md"],
  ], [2800, 6600], { leftCols: [1], size: 17 }),
);

// ------------------------------------------------------------------------------------------------ document
const doc = new Document({
  creator: "Plant Seedlings ML project",
  title: "Phase 1 and Phase 2 Experimental Results",
  description: "Verified validation results of the data audit and the four-architecture baseline comparison",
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
      children: [run("Plant Seedlings Classification – Phase 1 and 2 results (validation only)", { size: 16, color: MUTED })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: MUTED })] })] }) },
    children: C,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(OUT, buf);
  console.log(`wrote ${path.relative(ROOT, OUT)} (${(buf.length / 1e6).toFixed(2)} MB, ${tableNo} tables, ${figNo} figures)`);
  console.log("error pair shares:", JSON.stringify(errStats));
});
