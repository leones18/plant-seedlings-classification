"""Verify the exported review originals and build a local review page (no server needed).

    python scripts/build_review_page.py --originals results/phase1_run3/raw/review_originals \
        [--review-pairs configs/review_pairs.csv] \
        [--review-table results/phase1_run2/analysis/duplicate_review_table.csv] \
        [--sheet-crops results/phase1_run2/analysis/review/img]

Input is the folder written by render_review_originals.py on Kaggle. The script checks that every
pinned pair is complete and correctly assigned (see plant_seedlings.data.review_export), writes
verification.json/.md, aligned difference images (diff/) and index.html into that folder. The
page shows the original files side by side (full resolution with synchronised scrolling) and
exports only the user's own decisions as CSV. Exit code 1 if any check fails. Nothing is pinned,
no label is changed.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd
from PIL import Image

from plant_seedlings.data.dataset import load_rgb
from plant_seedlings.data.duplicate_review import MANUAL_VERDICTS, align_to
from plant_seedlings.data.review_export import load_review_pairs, sha256_file, verify_review_originals

E = html.escape
CATEGORIES = {
    "bestätigtes Duplikat": ("dup", "Gleiches Foto bzw. Re-Crop: identisches Kiesmuster und identische Pflanzenlage."),
    "wahrscheinliche Wiederholungsaufnahme": ("rep", "Dieselbe Stelle/Pflanze zu anderem Zeitpunkt: gleicher Kies, Rahmen oder Etikett; Pflanze verändert."),
    "bloße visuelle Ähnlichkeit": ("sim", "Nur Hintergrund, Rahmen, Barcode oder Blattform ähnlich; Kiesmuster bzw. Szene verschieden."),
    "unklar": ("unc", "Auch in Originalauflösung nicht entscheidbar."),
}
KIND_DE = {"duplicate_candidate": "Duplikatkandidat", "embedding_neighbor": "DINOv2-Paar", "scene_check": "Szenenprüfung"}
VERDICT_DE = {"duplicate": "duplicate – gleiches Foto / gleiche Pflanze", "same_scene": "same_scene – gleiche Stelle, bleibt gruppiert",
              "unsure": "unsure – bleibt gruppiert", "not_duplicate": "not_duplicate – Kante wird entfernt"}


def write_diffs(pairs: pd.DataFrame, imgs: pd.DataFrame, folder: Path) -> dict:
    """|A - aligned B| at <= 768 px for duplicate candidates (A's aspect ratio)."""
    (folder / "diff").mkdir(exist_ok=True)
    meta = imgs.set_index(["review_id", "role"])
    out = {}
    for r in pairs[pairs.kind == "duplicate_candidate"].itertuples():
        try:
            a = load_rgb(folder / meta.loc[(r.review_id, "a"), "file"])
            b = load_rgb(folder / meta.loc[(r.review_id, "b"), "file"])
        except (KeyError, FileNotFoundError):
            continue
        scale = min(1.0, 768 / max(a.size))
        size = (max(1, round(a.width * scale)), max(1, round(a.height * scale)))
        d = np.abs(np.asarray(a.resize(size), dtype=np.int16) - np.asarray(align_to(a, b).resize(size), dtype=np.int16))
        Image.fromarray(d.astype(np.uint8)).save(folder / "diff" / f"{r.review_id}.png")
        out[r.review_id] = f"diff/{r.review_id}.png"
    return out


def badge(cat: str) -> str:
    cls = CATEGORIES.get(cat, ("unc", ""))[0] if cat in CATEGORIES else "none"
    return f'<span class="badge {cls}">{E(cat)}</span>'


def page(pairs, imgs, prs, diffs, ver, review_table, digest) -> str:
    meta = imgs.set_index(["review_id", "role"])
    prs = prs.set_index("review_id")
    cards = []
    for r in pairs.itertuples():
        checks = ver["pairs"].get(r.review_id, [])
        n_fail = sum(c["status"] == "FAIL" for c in checks)
        vchip = (f'<span class="badge {"bad" if n_fail else "ok"}">{"✗ " + str(n_fail) + " Prüfung(en) fehlgeschlagen" if n_fail else "✓ Zuordnung geprüft"}</span>')
        figs = []
        for role, side in (("a", "A"), ("b", "B")):
            fp, lab = getattr(r, f"filepath_{role}"), getattr(r, f"label_{role}")
            split = f"v1 {getattr(r, f'split_v1_{role}')} → v2b {getattr(r, f'split_v2b_{role}')}"
            if (r.review_id, role) in meta.index:
                m = meta.loc[(r.review_id, role)]
                src, dims = m["file"], f"{m['width']}×{m['height']} px · {int(m['bytes']) / 1024:.0f} KB · sha {m['sha256'][:10]}"
                img = f'<img src="{E(src)}" alt="{side}: {E(fp)}" loading="lazy">'
            else:
                src, dims, img = "", "fehlt", '<div class="missing">Bild fehlt</div>'
            figs.append(f'<figure>{img}<figcaption><b>{side}</b> {E(Path(fp).name)}<br>{E(lab)} · {split}'
                        f'<br><span class="muted">{dims}</span></figcaption></figure>')
        if r.review_id in diffs:
            figs.append(f'<figure><img src="{diffs[r.review_id]}" alt="Differenz" loading="lazy"><figcaption>|A − ausgerichtetes B|'
                        f'<br><span class="muted">schwarz = gleich</span></figcaption></figure>')
        metrics = []
        if r.kind == "duplicate_candidate":
            metrics += [("dHash-Distanz", r.hamming), ("ncc (Lauf 2)", f"{float(r.ncc):.3f}"), ("mae (Lauf 2)", f"{float(r.mae):.3f}"),
                        ("auto_verdict", r.auto_verdict)]
            if r.review_id in prs.index and str(prs.loc[r.review_id, "ncc_this_run"]) not in ("", "nan"):
                metrics.append(("ncc (dieser Lauf)", f"{float(prs.loc[r.review_id, 'ncc_this_run']):.3f}"))
        if str(r.cosine):
            metrics.append(("DINOv2-cos (Lauf 2)", f"{float(r.cosine):.4f}"))
            if r.review_id in prs.index and str(prs.loc[r.review_id, "cosine_this_run"]) not in ("", "nan"):
                metrics.append(("cos (dieser Lauf)", f"{float(prs.loc[r.review_id, 'cosine_this_run']):.4f}"))
        mhtml = "".join(f"<div><dt>{E(k)}</dt><dd>{E(str(v))}</dd></div>" for k, v in metrics)
        cross = r.split_v2b_a != r.split_v2b_b
        chips = [KIND_DE[r.kind], "Label-Konflikt" if r.label_a != r.label_b else "gleiche Klasse",
                 "über Train/Val (v2b)" if cross else "gleiche Seite (v2b)"]
        if r.kind == "duplicate_candidate":
            opts = "".join(f'<option value="{v}">{E(VERDICT_DE[v])}</option>' for v in MANUAL_VERDICTS)
            decide = (f'<label>Deine Entscheidung <select class="mv"><option value="">– offen –</option>{opts}</select></label>'
                      '<label>Label <select class="la"><option value="">– offen –</option><option value="keep">keep – Label behalten</option>'
                      '<option value="check">check – Label fraglich, nur dokumentieren</option></select></label>')
            suggest = (f'<p class="suggest"><b>Vorschlag (290-px-Review):</b> <code>{E(r.suggested_verdict)}</code>, Labels '
                       f'<code>{E(r.suggested_label_action)}</code> – {E(r.reasoning)}</p>')
        else:
            opts = "".join(f'<option value="{E(c)}">{E(c)}</option>' for c in CATEGORIES)
            decide = f'<label>Deine Einstufung <select class="cat"><option value="">– offen –</option>{opts}</select></label>'
            suggest = ""
        vlist = "".join(f'<li class="{c["status"].lower()}">{E(c["status"])} · {E(c["check"])} <span class="muted">{E(c["detail"])}</span></li>'
                        for c in checks)
        cards.append(f"""
<article class="card" id="{r.review_id}" data-id="{r.review_id}" data-kind="{r.kind}">
 <header><h3>{r.review_id}</h3>{"".join(f'<span class="chip">{E(c)}</span>' for c in chips)}{vchip}</header>
 <div class="imgs n{len(figs)}">{"".join(figs)}</div>
 <dl class="metrics">{mhtml}</dl>
 <p><b>Bisherige Einschätzung (290 px):</b> {badge(r.prior_category)} {E(r.prior_finding)}</p>{suggest}
 <details class="ver"><summary>Zuordnungsprüfung ({len(checks) - n_fail}/{len(checks)} bestanden)</summary><ul>{vlist}</ul></details>
 <div class="decide">{decide}<label class="grow">Notiz <input class="nt" type="text" placeholder="optional"></label>
  <button type="button" class="zoom">Originale vergleichen</button>
  {f'<button type="button" class="take" data-mv="{E(r.suggested_verdict)}" data-la="{E(r.suggested_label_action)}">Vorschlag übernehmen</button>' if r.kind == "duplicate_candidate" else ""}</div>
</article>""")
    gl = "".join(f'<tr class="{c["status"].lower()}"><td>{E(c["status"])}</td><td>{E(c["check"])}</td><td>{E(c["detail"])}</td></tr>'
                 for c in ver["global"])
    n_fail_pairs = sum(any(c["status"] == "FAIL" for c in cs) for cs in ver["pairs"].values())
    images_js = {rid: {role: (meta.loc[(rid, role), "file"] if (rid, role) in meta.index else "") for role in ("a", "b")}
                 for rid in pairs.review_id}
    data = json.dumps({"digest": digest[:16], "images": images_js, "diffs": diffs,
                       "table": None if review_table is None else {"columns": list(review_table.columns),
                                                                   "rows": review_table.astype(str).to_dict(orient="records")},
                       "pairs": pairs[["review_id", "kind", "candidate_pair_id", "filepath_a", "label_a", "filepath_b", "label_b",
                                       "prior_category"]].astype(str).to_dict(orient="records")}, ensure_ascii=False)
    legend = "".join(f'<div>{badge(c)}<p>{E(t)}</p></div>' for c, (_, t) in CATEGORIES.items())
    n_kind = pairs.kind.value_counts()
    return f"""<!doctype html>
<html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Review Originalbilder</title>
<style>
:root {{ --bg:#f7f7f5; --panel:#fff; --ink:#1d1d1b; --muted:#6b6b66; --line:#e2e1dc; --accent:#2f5d8a; --ok:#2e6b3a; --ok-bg:#e6f2e8;
 --bad:#b3261e; --bad-bg:#fbe9e7; --dup:#b3261e; --dup-bg:#fbe9e7; --rep:#9a5b00; --rep-bg:#fdf1dc; --sim:#2e6b3a; --sim-bg:#e6f2e8; --unc:#5b4b8a; --unc-bg:#ecebf7; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#161615; --panel:#20201e; --ink:#ecebe6; --muted:#a3a29b; --line:#34332f;
 --accent:#8db6e0; --ok:#8fd19e; --ok-bg:#1d3022; --bad:#ff8a80; --bad-bg:#3a1f1d; --dup:#ff8a80; --dup-bg:#3a1f1d; --rep:#f0b75e; --rep-bg:#3a2e17;
 --sim:#8fd19e; --sim-bg:#1d3022; --unc:#b8aef0; --unc-bg:#2a2640; }} }}
:root[data-theme="dark"] {{ --bg:#161615; --panel:#20201e; --ink:#ecebe6; --muted:#a3a29b; --line:#34332f; --accent:#8db6e0; --ok:#8fd19e; --ok-bg:#1d3022;
 --bad:#ff8a80; --bad-bg:#3a1f1d; --dup:#ff8a80; --dup-bg:#3a1f1d; --rep:#f0b75e; --rep-bg:#3a2e17; --sim:#8fd19e; --sim-bg:#1d3022; --unc:#b8aef0; --unc-bg:#2a2640; }}
* {{ box-sizing:border-box; }} body {{ margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 -apple-system, system-ui, "Segoe UI", sans-serif; }}
main {{ max-width:1240px; margin:0 auto; padding:24px 16px 80px; }} h1 {{ font-size:26px; margin:0 0 4px; }}
h2 {{ font-size:20px; margin:32px 0 8px; padding-top:8px; border-top:1px solid var(--line); }} h3 {{ font-size:16px; margin:0; }}
.muted {{ color:var(--muted); }} code {{ font-size:13px; }}
.banner {{ padding:10px 14px; border-radius:6px; border-left:4px solid; }} .banner.pass {{ background:var(--ok-bg); border-color:var(--ok); }}
.banner.fail {{ background:var(--bad-bg); border-color:var(--bad); }}
.legend {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:10px; }}
.legend div {{ background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:10px; font-size:14px; }}
.badge {{ display:inline-block; padding:1px 8px; border-radius:99px; font-size:12px; font-weight:600; white-space:nowrap; }}
.badge.dup {{ color:var(--dup); background:var(--dup-bg); }} .badge.rep {{ color:var(--rep); background:var(--rep-bg); }}
.badge.sim {{ color:var(--sim); background:var(--sim-bg); }} .badge.unc, .badge.none {{ color:var(--unc); background:var(--unc-bg); }}
.badge.ok {{ color:var(--ok); background:var(--ok-bg); }} .badge.bad {{ color:var(--bad); background:var(--bad-bg); }}
.chip {{ font-size:12px; color:var(--muted); border:1px solid var(--line); border-radius:99px; padding:0 8px; white-space:nowrap; }}
.toolbar {{ position:sticky; top:0; z-index:5; background:var(--bg); padding:10px 0; display:flex; flex-wrap:wrap; gap:8px; align-items:center; border-bottom:1px solid var(--line); }}
button, select, input {{ font:inherit; color:var(--ink); background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:5px 10px; }}
button {{ cursor:pointer; }} button.primary {{ background:var(--accent); color:var(--bg); border-color:var(--accent); font-weight:600; }}
button[aria-pressed="true"] {{ border-color:var(--accent); color:var(--accent); font-weight:600; }}
.card {{ background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:14px; margin:14px 0; }} .card.done {{ border-color:var(--accent); }}
.card header {{ display:flex; flex-wrap:wrap; gap:6px; align-items:center; margin-bottom:10px; }}
.imgs {{ display:grid; gap:10px; grid-template-columns:1fr 1fr; }} .imgs.n3 {{ grid-template-columns:1fr 1fr 0.75fr; }}
figure {{ margin:0; }} figure img {{ width:100%; height:auto; display:block; border-radius:4px; background:var(--line); cursor:zoom-in; }}
figcaption {{ font-size:12.5px; margin-top:4px; overflow-wrap:anywhere; }} .missing {{ aspect-ratio:1; display:grid; place-items:center; background:var(--bad-bg); color:var(--bad); border-radius:4px; }}
.metrics {{ display:flex; flex-wrap:wrap; gap:4px 18px; margin:10px 0 0; font-size:13px; }} .metrics div {{ display:flex; gap:6px; }}
.metrics dt {{ color:var(--muted); }} .metrics dd {{ margin:0; font-variant-numeric:tabular-nums; }}
.suggest {{ color:var(--muted); font-size:14px; }} details.ver {{ font-size:13px; }} details.ver li.fail {{ color:var(--bad); }}
.decide {{ display:flex; flex-wrap:wrap; gap:10px; align-items:end; margin-top:10px; padding-top:10px; border-top:1px dashed var(--line); }}
.decide label {{ display:flex; flex-direction:column; font-size:12px; color:var(--muted); gap:2px; }} .decide .grow {{ flex:1; min-width:180px; }}
table {{ border-collapse:collapse; width:100%; font-size:13.5px; background:var(--panel); }} th, td {{ border-bottom:1px solid var(--line); padding:5px 8px; text-align:left; vertical-align:top; }}
tr.fail td {{ color:var(--bad); }} .tablewrap {{ overflow-x:auto; }}
dialog {{ width:min(98vw,1800px); height:94vh; max-width:none; max-height:none; padding:0; border:1px solid var(--line); border-radius:8px; background:var(--bg); color:var(--ink); }}
dialog::backdrop {{ background:rgba(0,0,0,.6); }} .lb-head {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; padding:8px 12px; border-bottom:1px solid var(--line); }}
.lb-body {{ display:grid; grid-template-columns:1fr 1fr; gap:4px; height:calc(94vh - 52px); }} .lb-body.diff {{ grid-template-columns:1fr 1fr 1fr; }}
.pane {{ overflow:auto; background:#000; position:relative; }} .pane img {{ display:block; max-width:none; transform-origin:0 0; image-rendering:auto; }}
.pane span {{ position:sticky; top:0; left:0; z-index:1; display:inline-block; background:rgba(0,0,0,.65); color:#fff; font-size:12px; padding:2px 6px; }}
@media (max-width:700px) {{ .imgs.n3 {{ grid-template-columns:1fr 1fr; }} .lb-body, .lb-body.diff {{ grid-template-columns:1fr; grid-auto-rows:1fr; }} }}
</style></head><body><main>
<h1>Review in Originalauflösung</h1>
<p class="muted">{n_kind.get("duplicate_candidate", 0)} priorisierte Duplikatpaare · {n_kind.get("embedding_neighbor", 0)} bisher ungeprüfte DINOv2-Paare ·
{n_kind.get("scene_check", 0)} Szenenprüfung · Bilder byte-identisch aus den Kaggle-Daten kopiert · kein Pin, keine Labeländerung</p>
<div class="banner {ver["overall"].lower()}"><b>Zuordnungsprüfung: {ver["overall"]}</b> –
{"alle Paare vollständig und eindeutig zugeordnet." if ver["overall"] == "PASS" else f"{n_fail_pairs} Paar(e) mit Fehlern, Details unten bzw. in verification.md. Bitte nicht auf dieser Grundlage entscheiden."}
<details><summary>Globale Prüfungen</summary><div class="tablewrap"><table><thead><tr><th>Status</th><th>Prüfung</th><th>Detail</th></tr></thead><tbody>{gl}</tbody></table></div></details></div>
<h2>Kategorien</h2><div class="legend">{legend}</div>
<p class="muted">Kriterium: das Kiesmuster um die Pflanze (Kies bewegt sich zwischen Aufnahmen nicht). Hohe Ähnlichkeitswerte allein sind kein Beweis.
„Originale vergleichen“ öffnet beide Bilder in voller Auflösung mit gekoppeltem Scrollen.</p>
<div class="toolbar" role="toolbar"><span>Zeigen:</span>
 <button type="button" class="flt" data-f="all" aria-pressed="true">alle</button>
 <button type="button" class="flt" data-f="duplicate_candidate" aria-pressed="false">Duplikatpaare</button>
 <button type="button" class="flt" data-f="embedding_neighbor" aria-pressed="false">DINOv2-Paare</button>
 <button type="button" class="flt" data-f="scene_check" aria-pressed="false">Szenenprüfung</button>
 <button type="button" class="flt" data-f="open" aria-pressed="false">nur offene</button>
 <span id="progress" class="chip" aria-live="polite"></span>
 <button type="button" class="primary" id="exp-dup" {"disabled" if review_table is None else ""}>Duplikat-Entscheidungen (CSV)</button>
 <button type="button" class="primary" id="exp-cat">Einstufungen DINOv2/Szene (CSV)</button></div>
<div id="cards">{"".join(cards)}</div>
<h2>Freigabe</h2><ol><li>Alle Paare entscheiden bzw. einstufen.</li>
<li>Beide CSV-Dateien herunterladen und nach <code>results/phase1_run2/analysis/</code> legen.</li>
<li>Freigabe im Chat geben. Erst danach: Verdikte übernehmen, Split neu berechnen, Pin-Probelauf.</li></ol>
<p class="muted">Entwürfe bleiben nur in diesem Browser (localStorage). Nichts wird hochgeladen.</p>
</main>
<dialog id="lb"><div class="lb-head"><b id="lb-title"></b>
 <label>Zoom <select id="lb-zoom"><option value="0.25">25 %</option><option value="0.5">50 %</option><option value="1" selected>100 %</option><option value="2">200 %</option></select></label>
 <label><input type="checkbox" id="lb-sync" checked> Scrollen koppeln</label><span class="muted">Esc schließt</span>
 <button type="button" id="lb-close" style="margin-left:auto">Schließen</button></div><div class="lb-body" id="lb-body"></div></dialog>
<script>
const DATA = {data};
const KEY = "phase1-review-originals-" + DATA.digest;
const cards = [...document.querySelectorAll("#cards .card")];
function load() {{ try {{ return JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{ return {{}}; }} }}
function save(s) {{ try {{ localStorage.setItem(KEY, JSON.stringify(s)); }} catch (e) {{}} }}
const state = load();
const q = (c, s) => c.querySelector(s);
function isDone(c) {{ return c.dataset.kind === "duplicate_candidate" ? !!(q(c, ".mv").value && q(c, ".la").value) : !!q(c, ".cat").value; }}
function sync() {{
  let done = 0;
  for (const c of cards) {{
    const s = {{ nt: q(c, ".nt").value }};
    if (c.dataset.kind === "duplicate_candidate") {{ s.mv = q(c, ".mv").value; s.la = q(c, ".la").value; }} else s.cat = q(c, ".cat").value;
    state[c.dataset.id] = s; c.classList.toggle("done", isDone(c)); if (isDone(c)) done++;
  }}
  document.getElementById("progress").textContent = done + " / " + cards.length + " entschieden"; save(state);
}}
for (const c of cards) {{
  const s = state[c.dataset.id] || {{}};
  for (const [k, sel] of [["mv", ".mv"], ["la", ".la"], ["cat", ".cat"], ["nt", ".nt"]]) if (q(c, sel) && s[k]) q(c, sel).value = s[k];
  c.addEventListener("change", sync); c.addEventListener("input", sync);
  const t = q(c, ".take"); if (t) t.addEventListener("click", () => {{ q(c, ".mv").value = t.dataset.mv; q(c, ".la").value = t.dataset.la; sync(); }});
  q(c, ".zoom").addEventListener("click", () => openLb(c.dataset.id));
  for (const img of c.querySelectorAll("figure img")) img.addEventListener("click", () => openLb(c.dataset.id));
}}
sync();
let filter = "all";
function applyFilter() {{ for (const c of cards) c.hidden = !(filter === "all" || (filter === "open" ? !isDone(c) : c.dataset.kind === filter)); }}
for (const b of document.querySelectorAll(".flt")) b.addEventListener("click", () => {{
  filter = b.dataset.f; for (const o of document.querySelectorAll(".flt")) o.setAttribute("aria-pressed", o === b); applyFilter(); }});
const lb = document.getElementById("lb"), body = document.getElementById("lb-body");
function setZoom() {{ const z = +document.getElementById("lb-zoom").value;
  for (const img of body.querySelectorAll("img")) {{ img.style.width = (img.naturalWidth * z) + "px"; }} }}
function openLb(id) {{
  const im = DATA.images[id], d = DATA.diffs[id];
  document.getElementById("lb-title").textContent = id;
  body.className = "lb-body" + (d ? " diff" : "");
  body.innerHTML = "";
  for (const [lab, src] of [["A", im.a], ["B", im.b], ...(d ? [["Differenz", d]] : [])]) {{
    if (!src) continue;
    const p = document.createElement("div"); p.className = "pane";
    const tag = document.createElement("span"); tag.textContent = lab; p.appendChild(tag);
    const img = new Image(); img.src = src; img.alt = id + " " + lab; img.onload = setZoom; p.appendChild(img); body.appendChild(p);
  }}
  const panes = [...body.querySelectorAll(".pane")];
  for (const p of panes) p.addEventListener("scroll", () => {{
    if (!document.getElementById("lb-sync").checked || p.dataset.lock) return;
    const fx = p.scrollLeft / Math.max(1, p.scrollWidth - p.clientWidth), fy = p.scrollTop / Math.max(1, p.scrollHeight - p.clientHeight);
    for (const o of panes) if (o !== p) {{ o.dataset.lock = 1; o.scrollLeft = fx * (o.scrollWidth - o.clientWidth);
      o.scrollTop = fy * (o.scrollHeight - o.clientHeight); requestAnimationFrame(() => delete o.dataset.lock); }}
  }});
  lb.showModal();
}}
document.getElementById("lb-zoom").addEventListener("change", setZoom);
document.getElementById("lb-close").addEventListener("click", () => lb.close());
function cell(v) {{ v = String(v ?? ""); return /[",\\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }}
function download(name, lines) {{
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([lines.join("\\n") + "\\n"], {{ type: "text/csv" }}));
  a.download = name; document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}}
function openCount(kindTest) {{ return cards.filter(c => kindTest(c.dataset.kind) && !isDone(c)).length; }}
document.getElementById("exp-dup").addEventListener("click", () => {{
  sync(); const n = openCount(k => k === "duplicate_candidate");
  if (n && !confirm(n + " Duplikatpaare sind noch offen. Trotzdem exportieren? Offene bleiben leer (= gruppiert).")) return;
  const byPid = {{}}; for (const p of DATA.pairs) if (p.kind === "duplicate_candidate") byPid[p.candidate_pair_id] = state[p.review_id] || {{}};
  const cols = DATA.table.columns, lines = [cols.map(cell).join(",")];
  for (const r of DATA.table.rows) {{ const row = {{ ...r }}, s = byPid[r.pair_id];
    if (s) {{ row.manual_verdict = s.mv || ""; row.manual_label_action = s.la || ""; row.notes = s.nt || ""; }}
    lines.push(cols.map(k => cell(row[k])).join(",")); }}
  download("duplicate_review_table_reviewed.csv", lines);
}});
document.getElementById("exp-cat").addEventListener("click", () => {{
  sync(); const n = openCount(k => k !== "duplicate_candidate");
  if (n && !confirm(n + " DINOv2-/Szenenpaare sind noch offen. Trotzdem exportieren?")) return;
  const cols = ["review_id", "kind", "filepath_a", "label_a", "filepath_b", "label_b", "prior_category", "manual_category", "notes"];
  const lines = [cols.join(",")];
  for (const p of DATA.pairs) if (p.kind !== "duplicate_candidate") {{ const s = state[p.review_id] || {{}};
    lines.push(cols.map(k => cell(k === "manual_category" ? s.cat : k === "notes" ? s.nt : p[k])).join(",")); }}
  download("embedding_pairs_reviewed.csv", lines);
}});
</script></body></html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--originals", required=True, help="folder written by render_review_originals.py")
    ap.add_argument("--review-pairs", default=str(_bootstrap.REPO_ROOT / "configs" / "review_pairs.csv"))
    ap.add_argument("--review-table", default=None, help="duplicate_review_table.csv (enables the 68-pair export)")
    ap.add_argument("--sheet-crops", default=None, help="folder with pairNN_a/b.png crops of the earlier review")
    ap.add_argument("--out", default=None, help="default: <originals>/index.html")
    args = ap.parse_args()

    folder = Path(args.originals)
    pairs = load_review_pairs(args.review_pairs)
    digest = sha256_file(args.review_pairs)
    ver = verify_review_originals(pairs, folder, digest, args.sheet_crops)
    (folder / "verification.json").write_text(json.dumps(ver, indent=2, ensure_ascii=False))
    lines = [f"# Review-Export: Zuordnungsprüfung {ver['overall']}", "", "| Status | Prüfung | Detail |", "|---|---|---|"]
    lines += [f"| {c['status']} | {c['check']} | {c['detail'].replace('|', '/')} |" for c in ver["global"]]
    lines += ["", "| Paar | Status | Prüfung | Detail |", "|---|---|---|---|"]
    lines += [f"| {rid} | {c['status']} | {c['check']} | {c['detail'].replace('|', '/')} |"
              for rid, cs in ver["pairs"].items() for c in cs]
    (folder / "verification.md").write_text("\n".join(lines) + "\n")
    try:
        imgs = pd.read_csv(folder / "manifest_images.csv", keep_default_na=False)
        prs = pd.read_csv(folder / "manifest_pairs.csv", keep_default_na=False)
    except FileNotFoundError:
        imgs = pd.DataFrame(columns=["review_id", "role", "file", "width", "height", "bytes", "sha256"])
        prs = pd.DataFrame(columns=["review_id", "ncc_this_run", "cosine_this_run"])
    diffs = write_diffs(pairs, imgs, folder)
    table = pd.read_csv(args.review_table, keep_default_na=False) if args.review_table else None
    out = Path(args.out) if args.out else folder / "index.html"
    out.write_text(page(pairs, imgs, prs, diffs, ver, table, digest), encoding="utf-8")
    n_checks = sum(len(cs) for cs in ver["pairs"].values()) + len(ver["global"])
    n_fail = sum(c["status"] == "FAIL" for cs in [ver["global"], *ver["pairs"].values()] for c in cs)
    print(f"verification: {ver['overall']} ({n_checks - n_fail}/{n_checks} checks passed)")
    for c in ver["global"]:
        print(f"  [{c['status']}] {c['check']}: {c['detail']}")
    for rid, cs in ver["pairs"].items():
        for c in cs:
            if c["status"] == "FAIL":
                print(f"  [FAIL] {rid}: {c['check']}: {c['detail']}")
    print(f"[saved] {out}")
    return 0 if ver["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
