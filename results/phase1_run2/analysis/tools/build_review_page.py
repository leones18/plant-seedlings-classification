"""Build the local visual review page (results/phase1_run2/analysis/review/index.html).

Run from the repository root:  python -I results/phase1_run2/analysis/tools/build_review_page.py
Inputs are the analysis CSVs of this run and the image crops in review/img (or originals
rendered on Kaggle with scripts/render_review_originals.py, same file names). Nothing is
decided here: the page only shows suggestions and exports the user's own decisions.
"""
import base64
import html
import io
import json
import re
from pathlib import Path

import pandas as pd
from PIL import Image

R = Path("results/phase1_run2")
A = R / "analysis"
OUT = A / "review" / "index.html"
IMG = "img"
SOURCE_NOTE = ("Bildausschnitte (~290 px) aus den Kaggle-Bildbögen des 2. Laufs, nicht in Originalauflösung. "
               "Originale: <code>scripts/render_review_originals.py</code> auf Kaggle ausführen und die Dateien nach "
               "<code>review/img/</code> kopieren und diese Seite mit <code>tools/build_review_page.py</code> neu erzeugen.")

e = html.escape
table = pd.read_csv(A / "duplicate_review_table.csv", keep_default_na=False)
top = pd.read_csv(A / "embedding_neighbors_top48.csv", keep_default_na=False)
moved = pd.read_csv(A / "v2_vs_v2b_moved.csv", keep_default_na=False)
hi = pd.read_csv(A / "v2b_val_train_pairs_cos095.csv", keep_default_na=False)
summ = json.loads((A / "v2_vs_v2b_summary.json").read_text())
strict = {n: pd.read_csv(R / "candidates" / d / "val_strict.csv") for n, d in (("v2", "v2_strict"), ("v2b", "v2b"))}
cat_rev = dict(zip(top.val_filepath, top.category))
hi["category"] = hi.val_filepath.map(cat_rev).fillna("nicht gesichtet")

CAT_STYLE = {
    "bestätigtes Duplikat": ("dup", "Bestätigtes Duplikat"),
    "wahrscheinliche Wiederholungsaufnahme": ("rep", "Wahrscheinliche Wiederholungsaufnahme"),
    "bloße visuelle Ähnlichkeit": ("sim", "Bloße visuelle Ähnlichkeit"),
    "unklar": ("unc", "Unklar"),
}
NN_CAT = {"1_confirmed_duplicate": "bestätigtes Duplikat", "2_likely_repeat_recording": "wahrscheinliche Wiederholungsaufnahme",
          "3_similar_plants_only": "bloße visuelle Ähnlichkeit", "4_unclear": "unklar"}
VERDICT_DE = {"duplicate": "duplicate – gleiches Foto / gleiche Pflanze", "same_scene": "same_scene – gleiche Kistenstelle, bleibt gruppiert",
              "unsure": "unsure – bleibt gruppiert", "not_duplicate": "not_duplicate – Kante wird entfernt"}


def de(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


def badge(cat):
    cls, label = CAT_STYLE[cat]
    return f'<span class="badge {cls}">{e(label)}</span>'


def short(fp):
    return fp.split("/")[1]


def data_uri(src):
    """Embed the image (JPEG q90) so the page works when opened directly from disk in any browser."""
    buf = io.BytesIO()
    path = A / "review" / IMG / src
    if path.with_suffix(".jpg").exists():  # originals rendered on Kaggle take precedence over sheet crops
        path = path.with_suffix(".jpg")
    Image.open(path).convert("RGB").save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def fig(src, cap):
    alt = re.sub(r"<[^>]+>", " ", cap)
    return (f'<figure><img src="{data_uri(src)}" alt="{e(alt)}" loading="lazy" title="{e(src)}">'
            f"<figcaption>{cap}</figcaption></figure>")


# ---------------------------------------------------------------- section 1: 28 pairs
prio = table[table.priority <= 3]
cards = []
for r in prio.itertuples():
    kind = "Label-Konflikt" if r.label_conflict in (True, "True") else "gleiche Klasse"
    cross = "über Train/Val verteilt (v1)" if r.cross_split_v1 in (True, "True") else "gleiche Seite (v1)"
    cat = r.visual_category
    cap_a = (f"<b>A</b> {e(short(r.filepath_a))}<br>{e(r.label_a)} · v1 {r.split_v1_a} → v2b {r.split_v2b_a}"
             f"<br><span class=muted>{r.size_a} px</span>")
    cap_b = (f"<b>B</b> {e(short(r.filepath_b))}<br>{e(r.label_b)} · v1 {r.split_v1_b} → v2b {r.split_v2b_b}"
             f"<br><span class=muted>{r.size_b} px</span>")
    opts = "".join(f'<option value="{v}">{e(VERDICT_DE[v])}</option>' for v in VERDICT_DE)
    cards.append(f"""
<article class="card" data-pair="{r.pair_id}" data-cat="{CAT_STYLE[cat][0]}">
  <header><h3>Paar {r.pair_id}</h3><span class="chip">P{r.priority}</span><span class="chip">{kind}</span>
    <span class="chip">{cross}</span>{badge(cat)}</header>
  <div class="imgs three">{fig(f"pair{r.pair_id:02d}_a.png", cap_a)}{fig(f"pair{r.pair_id:02d}_b.png", cap_b)}
    {fig(f"pair{r.pair_id:02d}_d.png", "Differenz |A − ausgerichtetes B|<br><span class=muted>schwarz = gleich</span>")}</div>
  <dl class="metrics"><div><dt>dHash-Distanz</dt><dd>{r.hamming}</dd></div><div><dt>ncc</dt><dd>{float(r.ncc):.3f}</dd></div>
    <div><dt>mae</dt><dd>{float(r.mae):.3f}</dd></div><div><dt>auto_verdict</dt><dd>{e(r.auto_verdict)}</dd></div>
    <div><dt>Gruppe v2</dt><dd>{e(short(r.group_v2))} ({r.group_size_v2} Bilder)</dd></div></dl>
  <p><b>Befund:</b> {e(r.visual_finding)}</p>
  <p class="suggest"><b>Vorschlag:</b> <code>{e(r.suggested_verdict)}</code>, Labels: <code>{e(r.suggested_label_action)}</code> – {e(r.reasoning)}</p>
  <div class="decide">
    <label>Deine Entscheidung <select class="mv"><option value="">– offen –</option>{opts}</select></label>
    <label>Label <select class="la"><option value="">– offen –</option><option value="keep">keep – Label behalten</option>
      <option value="check">check – Label fraglich, nur dokumentieren</option></select></label>
    <label class="grow">Notiz <input class="nt" type="text" placeholder="optional"></label>
    <button type="button" class="take" data-mv="{e(r.suggested_verdict)}" data-la="{e(r.suggested_label_action)}">Vorschlag übernehmen</button>
  </div>
</article>""")
counts = prio.visual_category.value_counts()

# ---------------------------------------------------------------- section 2: v2 vs v2b
mv_rows = "".join(
    f"<tr><td>{e(short(m.filepath))}</td><td>{e(m.label)}</td><td>{m.v1}</td><td>{m.v2}</td><td>{m.v2b}</td>"
    f"<td>{e(m.role)}</td><td class=num>{float(m.v2_max_cos_other_side):.3f}</td><td class=num>{float(m.v2b_max_cos_other_side):.3f}</td>"
    f"<td>{e(NN_CAT.get(m.top48_category, '–'))}</td></tr>" for m in moved.itertuples())


def nn_card(r, note=""):
    cat = NN_CAT[r.category]
    return f"""<article class="card small" data-cat="{CAT_STYLE[cat][0]}">
  <header><h3>#{r.no}</h3><span class="chip">cos {float(r.cosine):.3f}</span><span class="chip">Abstand 2. Nachbar {float(r.margin_to_2nd):.3f}</span>{badge(cat)}</header>
  <div class="imgs two">{fig(f"nn{r.no:02d}_val.png", f"<b>Val</b> {e(short(r.val_filepath))}<br>{e(r.val_label)}")}
  {fig(f"nn{r.no:02d}_train.png", f"<b>Train</b> {e(short(r.train_filepath))}<br>{e(r.train_label)}")}</div>
  <p><b>Befund:</b> {e(r.visual_finding)}</p>{note}
</article>"""


first = top[top.no == 1].iloc[0]
cross_rep = top[(top.category == "2_likely_repeat_recording") & (top.pair_crosses_in_v2b.astype(str) == "True")]
cross_unc = top[(top.category == "4_unclear") & (top.pair_crosses_in_v2b.astype(str) == "True")]
sim = top[top.category == "3_similar_plants_only"]
sim_rows = "".join(f"<tr><td>#{r.no}</td><td>{e(short(r.val_filepath))}</td><td>{e(r.val_label)}</td><td>{e(short(r.train_filepath))}</td>"
                   f"<td>{e(r.train_label)}</td><td class=num>{float(r.cosine):.3f}</td><td>{e(r.visual_finding)}</td></tr>" for r in sim.itertuples())
unseen = hi[hi.category == "nicht gesichtet"]
unseen_rows = "".join(f"<tr><td>{e(short(r.val_filepath))}</td><td>{e(r.label)}</td><td>{e(short(r.nn_train))}</td>"
                      f"<td class=num>{float(r.cos):.3f}</td><td>{'ja' if r.same_label in (True, 'True') else 'nein'}</td></tr>"
                      for r in unseen.itertuples())

# ---------------------------------------------------------------- section 3: evaluation impact
val_n = summ["v2b_val_per_class"]
rows = []
for cls in sorted(val_n):
    h = hi[hi.label == cls]
    n_rep = int((h.category == "2_likely_repeat_recording").sum())
    n_hi = len(h)
    s2, s2b = (int(strict[k][(strict[k].label == cls) & strict[k].strict].shape[0]) for k in ("v2", "v2b"))
    rows.append((cls, val_n[cls], n_hi, n_rep, s2, s2b, 100 * n_hi / val_n[cls], 100 * n_rep / val_n[cls]))
rows.sort(key=lambda x: -x[6])
eval_rows = "".join(f"<tr><td>{e(c)}</td><td class=num>{n}</td><td class=num>{h}</td><td class=num>{rp}</td><td class=num>{s2}</td>"
                    f"<td class=num>{s2b}</td><td class=num>{de(bh)}</td><td class=num>{de(br)}</td></tr>"
                    for c, n, h, rp, s2, s2b, bh, br in rows)
tot_hi, tot_rep = len(hi), int((hi.category == "2_likely_repeat_recording").sum())

# ---------------------------------------------------------------- export payload
export_cols = list(table.columns)
payload = json.dumps({"columns": export_cols, "rows": table.astype(str).to_dict(orient="records"),
                      "priority_ids": [int(x) for x in prio.pair_id]}, ensure_ascii=False)

page = f"""<!doctype html>
<html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Duplikat-Review Phase 1</title>
<style>
:root {{ --bg:#f7f7f5; --panel:#ffffff; --ink:#1d1d1b; --muted:#6b6b66; --line:#e2e1dc; --accent:#2f5d8a;
  --dup:#b3261e; --dup-bg:#fbe9e7; --rep:#9a5b00; --rep-bg:#fdf1dc; --sim:#2e6b3a; --sim-bg:#e6f2e8; --unc:#5b4b8a; --unc-bg:#ecebf7; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#161615; --panel:#20201e; --ink:#ecebe6; --muted:#a3a29b;
  --line:#34332f; --accent:#8db6e0; --dup:#ff8a80; --dup-bg:#3a1f1d; --rep:#f0b75e; --rep-bg:#3a2e17; --sim:#8fd19e; --sim-bg:#1d3022;
  --unc:#b8aef0; --unc-bg:#2a2640; }} }}
:root[data-theme="dark"] {{ --bg:#161615; --panel:#20201e; --ink:#ecebe6; --muted:#a3a29b; --line:#34332f; --accent:#8db6e0;
  --dup:#ff8a80; --dup-bg:#3a1f1d; --rep:#f0b75e; --rep-bg:#3a2e17; --sim:#8fd19e; --sim-bg:#1d3022; --unc:#b8aef0; --unc-bg:#2a2640; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 -apple-system, system-ui, "Segoe UI", sans-serif; }}
main {{ max-width:1180px; margin:0 auto; padding:24px 16px 80px; }}
h1 {{ font-size:26px; margin:0 0 4px; }} h2 {{ font-size:20px; margin:40px 0 8px; padding-top:8px; border-top:1px solid var(--line); }}
h3 {{ font-size:16px; margin:0; }} p {{ margin:8px 0; }} code {{ font-size:13px; }}
.muted {{ color:var(--muted); }} .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
.note {{ background:var(--panel); border:1px solid var(--line); border-left:4px solid var(--accent); padding:10px 14px; border-radius:6px; }}
.status {{ display:inline-block; padding:2px 10px; border-radius:99px; background:var(--rep-bg); color:var(--rep); font-weight:600; font-size:13px; }}
.legend {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:10px; margin:12px 0; }}
.legend div {{ background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:10px; font-size:14px; }}
.badge {{ display:inline-block; padding:1px 8px; border-radius:99px; font-size:12px; font-weight:600; white-space:nowrap; }}
.badge.dup {{ color:var(--dup); background:var(--dup-bg); }} .badge.rep {{ color:var(--rep); background:var(--rep-bg); }}
.badge.sim {{ color:var(--sim); background:var(--sim-bg); }} .badge.unc {{ color:var(--unc); background:var(--unc-bg); }}
.chip {{ font-size:12px; color:var(--muted); border:1px solid var(--line); border-radius:99px; padding:0 8px; white-space:nowrap; }}
.toolbar {{ position:sticky; top:0; z-index:5; background:var(--bg); padding:10px 0; display:flex; flex-wrap:wrap; gap:8px; align-items:center; border-bottom:1px solid var(--line); }}
button, select, input {{ font:inherit; color:var(--ink); background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:5px 10px; }}
button {{ cursor:pointer; }} button.primary {{ background:var(--accent); color:var(--bg); border-color:var(--accent); font-weight:600; }}
button[aria-pressed="true"] {{ border-color:var(--accent); color:var(--accent); font-weight:600; }}
.card {{ background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:14px; margin:14px 0; }}
.card.done {{ border-color:var(--accent); }}
.card header {{ display:flex; flex-wrap:wrap; gap:6px; align-items:center; margin-bottom:10px; }}
.imgs {{ display:grid; gap:10px; }} .imgs.three {{ grid-template-columns:1fr 1fr 0.8fr; }} .imgs.two {{ grid-template-columns:1fr 1fr; }}
figure {{ margin:0; }} figure img {{ width:100%; height:auto; display:block; border-radius:4px; background:var(--line); image-rendering:auto; }}
figcaption {{ font-size:12.5px; margin-top:4px; overflow-wrap:anywhere; }}
.metrics {{ display:flex; flex-wrap:wrap; gap:6px 18px; margin:10px 0 0; font-size:13px; }} .metrics div {{ display:flex; gap:6px; }}
.metrics dt {{ color:var(--muted); }} .metrics dd {{ margin:0; font-variant-numeric:tabular-nums; }}
.suggest {{ color:var(--muted); font-size:14px; }}
.decide {{ display:flex; flex-wrap:wrap; gap:10px; align-items:end; margin-top:10px; padding-top:10px; border-top:1px dashed var(--line); }}
.decide label {{ display:flex; flex-direction:column; font-size:12px; color:var(--muted); gap:2px; }} .decide .grow {{ flex:1; min-width:180px; }}
.grid2 {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(340px,1fr)); gap:0 14px; }}
.card.small .imgs.two {{ grid-template-columns:1fr 1fr; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:10px; margin:12px 0; }}
.kpi {{ background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:10px 12px; }}
.kpi b {{ display:block; font-size:22px; font-variant-numeric:tabular-nums; }} .kpi span {{ font-size:13px; color:var(--muted); }}
.tablewrap {{ overflow-x:auto; }} table {{ border-collapse:collapse; width:100%; font-size:13.5px; background:var(--panel); }}
th, td {{ border-bottom:1px solid var(--line); padding:5px 8px; text-align:left; vertical-align:top; }} th {{ color:var(--muted); font-weight:600; }}
details {{ margin:10px 0; }} summary {{ cursor:pointer; font-weight:600; }}
.callout {{ background:var(--dup-bg); border-left:4px solid var(--dup); padding:10px 14px; border-radius:6px; }}
@media (max-width:640px) {{ .imgs.three {{ grid-template-columns:1fr 1fr; }} .imgs.three figure:last-child {{ grid-column:span 2; max-width:60%; }} }}
</style></head><body><main>
<h1>Duplikat-Review Phase 1</h1>
<p><span class="status">Entwurf – noch nicht freigegeben</span> <span class="muted">Lauf 2 (Kaggle, 2× T4) · Stand 2026-11-08 · kein Pin, kein Training, keine Labeländerung</span></p>
<p class="note">{SOURCE_NOTE}</p>

<h2>Kategorien</h2>
<div class="legend">
 <div>{badge("bestätigtes Duplikat")}<p>Gleiches Foto bzw. Re-Crop: identisches Kiesmuster <i>und</i> identische Pflanzenlage, Differenzbild fast schwarz.</p></div>
 <div>{badge("wahrscheinliche Wiederholungsaufnahme")}<p>Dieselbe Kistenstelle bzw. Pflanze zu anderem Zeitpunkt: gleiche Umgebung (Kies, Kiesel, Rahmen, Etikett), Pflanze verändert.</p></div>
 <div>{badge("bloße visuelle Ähnlichkeit")}<p>Ähnlich wirkt nur Hintergrund, Rahmen, Barcode oder Blattform; Kiesmuster bzw. Szene verschieden.</p></div>
 <div>{badge("unklar")}<p>Bei dieser Auflösung nicht entscheidbar. Konservativ: gruppiert lassen bzw. am Original prüfen.</p></div>
</div>
<p class="muted">Hohe Ähnlichkeit (ncc, Kosinus) allein gilt nie als Beweis für dieselbe Pflanze. Das Kiesmuster um die Pflanze ist das stärkste Kriterium, weil sich der Kies zwischen zwei Aufnahmen nicht bewegt.</p>

<h2>1 · Die 28 priorisierten Duplikatpaare</h2>
<p>Priorität 1: Label-Konflikt und über Train/Val verteilt (3) · Priorität 2: weitere Label-Konflikte (11) · Priorität 3: gleiche Klasse, über Train/Val verteilt (14).
Ergebnis der Sichtprüfung: {counts.get("bestätigtes Duplikat", 0)} bestätigte Duplikate, {counts.get("bloße visuelle Ähnlichkeit", 0)} bloße visuelle Ähnlichkeit, {counts.get("unklar", 0)} unklar, 0 wahrscheinliche Wiederholungsaufnahmen.</p>
<section id="s1">
<div class="toolbar" role="toolbar">
  <span>Filter:</span>
  <button type="button" class="flt" data-f="all" aria-pressed="true">alle</button>
  <button type="button" class="flt" data-f="dup" aria-pressed="false">bestätigte Duplikate</button>
  <button type="button" class="flt" data-f="sim" aria-pressed="false">bloße Ähnlichkeit</button>
  <button type="button" class="flt" data-f="unc" aria-pressed="false">unklar</button>
  <span id="progress" class="chip" aria-live="polite"></span>
  <button type="button" class="primary" id="export">Review-CSV herunterladen</button>
</div>
<div id="pairs">{"".join(cards)}</div>
</section>

<h2>2 · Vergleich v2 ↔ v2b</h2>
<div class="kpis">
 <div class="kpi"><b>16</b><span>Bilder liegen in v2 und v2b auf verschiedenen Seiten (nur Ausgleichstausch; Gruppenbewegungen identisch)</span></div>
 <div class="kpi"><b>1 → 0</b><span>bestätigtes Duplikat über Train/Val (v1: 10, alle Chickweed)</span></div>
 <div class="kpi"><b>{summ["v2"][">=0.95"]} → {summ["v2b"][">=0.95"]}</b><span>Val-Bilder mit Train-Nachbar cos ≥ 0,95</span></div>
 <div class="kpi"><b>{summ["v2"][">=0.98"]} → {summ["v2b"][">=0.98"]}</b><span>Val-Bilder mit Train-Nachbar cos ≥ 0,98</span></div>
 <div class="kpi"><b>{int(strict["v2"].strict.sum())} → {int(strict["v2b"].strict.sum())}</b><span>Bilder in der strikten Val-Teilmenge (von 950)</span></div>
</div>
<div class="callout"><p><b>Wichtigster Unterschied:</b> In v2 hat der zufällige Ausgleichstausch <code>Common Chickweed/10c956c81.png</code> ins Val-Set verschoben.
Sein Train-Partner <code>b0b543038</code> ist nach der Sichtprüfung <b>dasselbe Foto</b> (gleiches Kiesmuster, cos {float(first.cosine):.3f}); dHash hat das Paar nicht erkannt.
v2 enthält damit ein bestätigtes Duplikat über Train/Val, v2b nicht.</p></div>
<div class="grid2">{nn_card(first, '<p class="muted">v2: Val ↔ Train · v2b: beide Train</p>')}</div>

<h3 style="margin-top:20px">Alle 16 unterschiedlich zugeordneten Bilder</h3>
<p class="muted">„max cos andere Seite“ = höchster DINOv2-Kosinus zu einem Bild auf der jeweils anderen Seite des Splits. Der Tausch in v2b wählt nur Bilder ohne Partner ≥ 0,95.</p>
<div class="tablewrap"><table><thead><tr><th>Bild</th><th>Klasse</th><th>v1</th><th>v2</th><th>v2b</th><th>Rolle</th><th class=num>max cos andere Seite v2</th><th class=num>… v2b</th><th>Kategorie (Top-48)</th></tr></thead><tbody>{mv_rows}</tbody></table></div>

<h3 style="margin-top:20px">Was in v2b weiterhin über Train/Val verteilt ist</h3>
<p>{tot_hi} Val-Bilder haben in v2b einen Train-Nachbarn mit cos ≥ 0,95. Davon gesichtet (Top-48, 2. Durchgang für Kategorie 2 und 4):
<b>0 bestätigte Duplikate</b>, <b>{len(cross_rep)} wahrscheinliche Wiederholungsaufnahmen</b>, <b>{len(cross_unc)} unklar</b>, {len(sim)} bloße visuelle Ähnlichkeit;
{len(unseen)} nicht gesichtet (keine Bilder in den Bögen). Diese Paare sind keine Pixel-Duplikate und werden durch keinen bildbasierten Split sicher erfasst.</p>
<h3>Wahrscheinliche Wiederholungsaufnahmen über Train/Val (v2b)</h3>
<div class="grid2">{"".join(nn_card(r) for r in cross_rep.itertuples())}</div>
<h3>Unklare Paare über Train/Val (v2b)</h3>
<div class="grid2">{"".join(nn_card(r) for r in cross_unc.itertuples())}</div>
<h3>Zusammengehalten durch die konservative Gruppierung</h3>
<div class="grid2"><article class="card small" data-cat="rep"><header><h3>LSB-Szene</h3><span class="chip">cos 0,891</span>{badge("wahrscheinliche Wiederholungsaufnahme")}</header>
<div class="imgs two">{fig("lsb_1c0f5cdf6.png", "<b>1c0f5cdf6</b><br>Loose Silky-bent · v1 val → v2/v2b val")}{fig("pair61_a.png", "<b>30512e18a</b><br>Loose Silky-bent · v1 train → v2/v2b val")}</div>
<p><b>Befund:</b> Gleicher Rahmen, horizontaler Barcode, diagonaler Halm – sehr wahrscheinlich dieselbe Kistenstelle. Die beiden sind nur über die Kanten 60/61 zum Bild 5684aa726 verbunden; deshalb Paar 61 nicht als <code>not_duplicate</code> markieren, sonst trennt der Split sie.</p></article></div>
<details><summary>{len(sim)} Top-48-Paare mit bloßer visueller Ähnlichkeit (Tabelle)</summary><div class="tablewrap"><table><thead><tr><th>#</th><th>Val</th><th>Klasse</th><th>Train</th><th>Klasse</th><th class=num>cos</th><th>Befund</th></tr></thead><tbody>{sim_rows}</tbody></table></div></details>
<details><summary>{len(unseen)} Val-Bilder mit cos ≥ 0,95, die noch nicht gesichtet sind</summary><p class="muted">Diese liegen nicht unter den Top-48 (Kosinus 0,950–0,952, oder ihr 1-NN ist ein bekanntes Duplikatpaar). Mit <code>render_review_originals.py --files</code> auf Kaggle sichtbar machen.</p><div class="tablewrap"><table><thead><tr><th>Val</th><th>Klasse</th><th>Train-Nachbar</th><th class=num>cos</th><th>gleiches Label</th></tr></thead><tbody>{unseen_rows}</tbody></table></div></details>

<h2>3 · Auswirkungen auf die Evaluation</h2>
<p><b>Bestätigte Duplikate:</b> in v2b keine mehr über Train/Val (v1: 10, v2: 1). Ihr Effekt auf die Metriken ist damit beseitigt.</p>
<p><b>Wiederholungsaufnahmen:</b> nicht beseitigbar ohne Pflanzen-IDs. Die Tabelle gibt <b>Obergrenzen</b>, keine Schätzungen:
Würde ein Modell genau die Val-Bilder mit sehr ähnlichem Train-Bild nur durch Wiedererkennung richtig klassifizieren, wäre der Recall der Klasse höchstens um diesen Anteil zu hoch.
Über alle Klassen: höchstens {de(100 * tot_hi / 950)} Prozentpunkte Accuracy (cos ≥ 0,95), bzw. {de(100 * tot_rep / 950)} Prozentpunkte für die gesichteten wahrscheinlichen Wiederholungsaufnahmen.
Der echte Effekt ist kleiner, weil die meisten dieser Bilder auch ohne Wiedererkennung richtig klassifiziert werden dürften – das misst erst der Vergleich voll ↔ strikt in Phase 2.</p>
<div class="tablewrap"><table><thead><tr><th>Klasse</th><th class=num>Val (v2b)</th><th class=num>cos ≥ 0,95</th><th class=num>davon wahrsch. Wiederholung</th>
<th class=num>strikt v2</th><th class=num>strikt v2b</th><th class=num>Obergrenze Recall-Effekt (pp, cos ≥ 0,95)</th><th class=num>… nur wahrsch. Wiederholung</th></tr></thead><tbody>{eval_rows}</tbody></table></div>
<p><b>Folgerungen:</b></p>
<ul>
 <li>v2b ist für den Modellvergleich geeignet: Das Restrisiko trifft alle Modelle gleich, die Rangfolge bleibt aussagekräftig.</li>
 <li>Loose Silky-bent (und damit die Verwechslung mit Black-grass) und Small-flowered Cranesbill sind am stärksten betroffen; ihre Recall-Werte und der Macro-F1 sind am ehesten optimistisch.</li>
 <li>Jede Metrik wird zusätzlich auf der strikten Teilmenge ({int(strict["v2b"].strict.sum())} Bilder) berichtet; eine deutliche Lücke voll ↔ strikt ist ein Hinweis auf Wiedererkennung.</li>
 <li>Absolute Aussagen zur Generalisierung auf neue Pflanzen bleiben eine Limitation im Bericht.</li>
</ul>

<h2>4 · Deine Freigabe</h2>
<ol>
 <li>Für jedes der 28 Paare Entscheidung und Label-Aktion wählen (Vorschläge sind nur Vorschläge).</li>
 <li>„Review-CSV herunterladen“ – die Datei enthält alle 68 Paare; Paare außerhalb der 28 bleiben leer (= konservativ gruppiert).</li>
 <li>Datei nach <code>results/phase1_run2/analysis/</code> legen und mir die Freigabe geben. Erst dann: <code>apply_review.py</code> → Split neu berechnen → <code>pin_split.py</code> (Probelauf) → nach deinem OK <code>--apply</code>.</li>
</ol>
<p class="muted">Entwürfe werden nur in diesem Browser gespeichert (localStorage). Nichts wird hochgeladen.</p>
</main>
<script>
const DATA = {payload};
const KEY = "phase1-dup-review-v1";
const cards = [...document.querySelectorAll("#pairs .card")];
function load() {{ try {{ return JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{ return {{}}; }} }}
function save(s) {{ try {{ localStorage.setItem(KEY, JSON.stringify(s)); }} catch (e) {{}} }}
const state = load();
function sync() {{
  let done = 0;
  for (const c of cards) {{
    const id = c.dataset.pair, mv = c.querySelector(".mv").value, la = c.querySelector(".la").value;
    state[id] = {{ mv, la, nt: c.querySelector(".nt").value }};
    const ok = mv && la; c.classList.toggle("done", !!ok); if (ok) done++;
  }}
  document.getElementById("progress").textContent = done + " / " + cards.length + " entschieden";
  save(state);
}}
for (const c of cards) {{
  const s = state[c.dataset.pair];
  if (s) {{ c.querySelector(".mv").value = s.mv || ""; c.querySelector(".la").value = s.la || ""; c.querySelector(".nt").value = s.nt || ""; }}
  c.addEventListener("input", sync); c.addEventListener("change", sync);
  c.querySelector(".take").addEventListener("click", ev => {{
    c.querySelector(".mv").value = ev.target.dataset.mv; c.querySelector(".la").value = ev.target.dataset.la; sync(); }});
}}
sync();
for (const b of document.querySelectorAll(".flt")) b.addEventListener("click", () => {{
  for (const o of document.querySelectorAll(".flt")) o.setAttribute("aria-pressed", o === b);
  for (const c of cards) c.hidden = !(b.dataset.f === "all" || c.dataset.cat === b.dataset.f);
}});
function csvCell(v) {{ v = String(v ?? ""); return /[",\\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }}
document.getElementById("export").addEventListener("click", () => {{
  sync();
  const open = cards.filter(c => !c.classList.contains("done")).length;
  if (open && !confirm(open + " der 28 Paare sind noch offen. Trotzdem exportieren? Offene Paare bleiben leer (= gruppiert).")) return;
  const lines = [DATA.columns.map(csvCell).join(",")];
  for (const r of DATA.rows) {{
    const row = {{ ...r }}, s = state[r.pair_id];
    if (s) {{ row.manual_verdict = s.mv; row.manual_label_action = s.la; row.notes = s.nt; }}
    lines.push(DATA.columns.map(k => csvCell(row[k])).join(","));
  }}
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\\n") + "\\n"], {{ type: "text/csv" }}));
  a.download = "duplicate_review_table_reviewed.csv"; a.click(); URL.revokeObjectURL(a.href);
}});
</script></body></html>
"""
OUT.write_text(page, encoding="utf-8")
print(f"[saved] {OUT} ({len(cards)} pair cards, {len(cross_rep) + len(cross_unc) + 1} neighbour cards)")
