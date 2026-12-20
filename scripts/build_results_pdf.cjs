/*
 * Render docs/Phase_1_2_Experimental_Results.docx to docs/Phase_1_2_Experimental_Results.pdf without Word or
 * LibreOffice: DOCX -> HTML (mammoth) -> PDF (headless Google Chrome via puppeteer-core).
 *
 *   NODE_PATH=<dir with node_modules/{mammoth,puppeteer-core}> node scripts/build_results_pdf.cjs
 *
 * The content is exactly the content of the .docx (same text, tables and embedded figures); only the typesetting
 * differs. The table of contents is generated from the section headings because the Word TOC field is computed by Word.
 * Tested with mammoth 1.8.0, puppeteer-core 23.11.1 and the locally installed Google Chrome.
 */
"use strict";
const fs = require("fs");
const path = require("path");
const mammoth = require("mammoth");
const puppeteer = require("puppeteer-core");

const ROOT = path.resolve(__dirname, "..");
const DOCX = path.join(ROOT, "docs", "Phase_1_2_Experimental_Results.docx");
const PDF = path.join(ROOT, "docs", "Phase_1_2_Experimental_Results.pdf");
const CHROME = process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";

const CSS = `
@page { size: A4; margin: 22mm 21mm 20mm 21mm; }
body { font-family: Calibri, Carlito, "Helvetica Neue", Arial, sans-serif; font-size: 10.5pt; line-height: 1.38; color: #1F2933; }
p { margin: 0 0 6pt; text-align: justify; hyphens: auto; }
h1 { font-size: 15pt; color: #1B4F8A; margin: 18pt 0 7pt; break-after: avoid; }
h2 { font-size: 12pt; margin: 12pt 0 5pt; break-after: avoid; }
.title { font-size: 26pt; font-weight: bold; margin-top: 70mm; text-align: left; }
.subtitle { font-size: 15pt; color: #52606D; margin-bottom: 18mm; text-align: left; }
.meta { text-align: left; margin-bottom: 3pt; }
.note { background: #F3F6F9; border-left: 4px solid #2A78D6; padding: 7pt 9pt; margin: 14mm 0 0; }
.pagebreak { break-after: page; }
.toc h1 { margin-top: 0; }
.toc ol { list-style: none; padding: 0; margin: 0; }
.toc li { display: flex; margin: 3pt 0; }
.toc li a { color: #1F2933; text-decoration: none; }
.caption { font-size: 9.5pt; text-align: left; margin: 8pt 0 4pt; break-after: avoid; }
.caption.fig { margin: 2pt 0 12pt; break-after: auto; }
.caption em, .src { color: #52606D; font-size: 8.5pt; }
.figure { text-align: center; margin: 8pt 0 2pt; break-inside: avoid; break-after: avoid; }
.figure img { max-width: 100%; height: auto; }
.figure.narrow img { width: 62%; }
table { border-collapse: collapse; width: 100%; font-size: 8.4pt; margin: 0 0 10pt; break-inside: auto; }
tr { break-inside: avoid; }
th { background: #E8EEF5; border-top: 0.6pt solid #BFC5CC; }
th, td { border-bottom: 0.6pt solid #BFC5CC; padding: 2.5pt 4pt; vertical-align: top; }
td p, th p { margin: 0; text-align: inherit; }
th, td { text-align: right; }
th:first-child, td:first-child, td.l, th.l { text-align: left; }
td:first-child { white-space: nowrap; }
tr.shade td { background: #FBEFD9; }
ul { margin: 2pt 0 6pt 14pt; padding-left: 8pt; }
li { margin-bottom: 3pt; text-align: left; }
`;

async function main() {
  const { value: body, messages } = await mammoth.convertToHtml({ path: DOCX });
  const warnings = messages.filter((x) => x.type !== "info");
  let html = body;

  // title page: the first three unstyled paragraphs, the meta lines and the scope note
  let k = 0;
  html = html.replace(/<p>/g, (m) => {
    k += 1;
    if (k === 1) return '<p class="title">';
    if (k === 2) return '<p class="subtitle">';
    if (k <= 5) return '<p class="meta">';
    return m;
  });
  html = html.replace(/<p>(<strong>Scope of the reported numbers\.)/, '<p class="note">$1');
  // drop Word's (empty) TOC field and its hint; insert a generated table of contents
  html = html.replace(/<p><strong>Contents<\/strong><\/p>/, "").replace(/<p><em>If the table of contents is empty[^<]*<\/em><\/p>/, "");
  const heads = [];
  html = html.replace(/<h1>(?:<a id="[^"]*"><\/a>)*([^<]+)<\/h1>/g, (_, t) => {
    const id = `s${heads.length + 1}`;
    heads.push({ id, t: t.trim() });
    return `<h1 id="${id}">${t.trim()}</h1>`;
  });
  const toc = `<div class="pagebreak"></div><div class="toc pagebreak"><h1>Contents</h1><ol>${heads.map((h) => `<li><a href="#${h.id}">${h.t}</a></li>`).join("")}</ol></div>`;
  html = html.replace(/(<p class="note">[\s\S]*?<\/p>)/, `$1${toc}`);

  // captions and figures
  html = html.replace(/<p>(<strong>(Table|Figure) \d+\. <\/strong>)/g, (_, s, kind) => `<p class="caption${kind === "Figure" ? " fig" : ""}">${s}`);
  html = html.replace(/<p>(<img [^>]*alt="([^"]*)"[^>]*\/>)<\/p>/g, (_, img, alt) => `<div class="figure${/fig2_lr_sweep/.test(alt) ? " narrow" : ""}">${img}</div>`);
  // text columns that are left-aligned in the .docx (second column of descriptive tables)
  html = html.replace(/<table>([\s\S]*?)<\/table>/g, (tbl) => {
    const first = (tbl.match(/<tr>([\s\S]*?)<\/tr>/) || ["", ""])[1];
    const heads2 = [...first.matchAll(/<t[hd][^>]*>([\s\S]*?)<\/t[hd]>/g)].map((x) => x[1].replace(/<[^>]+>/g, ""));
    const leftCols = heads2.map((h, j) => (/^(Setting|Result|Path|True class|Predicted class|Report|Kaggle notebook|Model|Pretrained weights)/.test(h) && j > 0 ? j : -1)).filter((j) => j > 0);
    let out = tbl;
    if (leftCols.length) {
      out = out.replace(/<tr>([\s\S]*?)<\/tr>/g, (row) => {
        let j = -1;
        return row.replace(/<(t[hd])>/g, (m2, tag) => { j += 1; return leftCols.includes(j) ? `<${tag} class="l">` : m2; });
      });
    }
    if (/R<\/p><\/th><th><p>E1 P/.test(tbl) || /E1 R/.test(heads2.join("|"))) {
      out = out.replace(/<tr><td><p>(Black-grass|Loose Silky-bent|Shepherds Purse)<\/p>/g, '<tr class="shade"><td><p>$1</p>');
    }
    return out;
  });
  // the final section ends the document; keep the appendix on the same flow
  const doc = `<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Phase 1 and Phase 2 Experimental Results</title><style>${CSS}</style></head><body>${html}</body></html>`;
  fs.writeFileSync(path.join(path.dirname(PDF), ".report_render.html"), doc);

  const browser = await puppeteer.launch({ executablePath: CHROME, headless: true, args: ["--no-first-run", "--disable-extensions"] });
  try {
    const page = await browser.newPage();
    await page.setContent(doc, { waitUntil: "load" });
    await page.pdf({
      path: PDF, format: "A4", printBackground: true, displayHeaderFooter: true, preferCSSPageSize: true,
      headerTemplate: '<div style="font-size:7pt;color:#52606D;width:100%;text-align:right;margin:0 21mm;font-family:Calibri,Arial">Plant Seedlings Classification – Phase 1 and 2 results (validation only)</div>',
      footerTemplate: '<div style="font-size:7.5pt;color:#52606D;width:100%;text-align:center;font-family:Calibri,Arial"><span class="pageNumber"></span> / <span class="totalPages"></span></div>',
      tagged: true, outline: true,
    });
  } finally {
    await browser.close();
  }
  fs.unlinkSync(path.join(path.dirname(PDF), ".report_render.html"));
  console.log(`wrote ${path.relative(ROOT, PDF)} (${(fs.statSync(PDF).size / 1e6).toFixed(2)} MB); sections ${heads.length}; mammoth warnings ${warnings.length}`);
  for (const w of warnings) console.log("  warning:", w.message);
}

main().catch((e) => { console.error(e); process.exit(1); });
