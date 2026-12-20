import sys
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).parent))
from crop_sheets import panels

R = Path("results/phase1_run2")
OUT = R / "analysis" / "review" / "img"
OUT.mkdir(parents=True, exist_ok=True)
S = Path(sys.argv[1])
pairs = pd.read_csv(R / "raw/duplicate_review/candidate_pairs.csv", keep_default_na=False)
pairs["pair_id"] = range(len(pairs))
for c in ("cross_split", "label_conflict"):
    pairs[c] = pairs[c].astype(str) == "True"
src = {}
for name, sel in (("label_conflicts.png", pairs[pairs.label_conflict]), ("cross_split_pairs.png", pairs[pairs.cross_split])):
    rows = panels(R / "raw/duplicate_review" / name)
    assert len(rows) == len(sel), name
    for pid, (row, title) in zip(sel.pair_id, rows):
        src.setdefault(pid, (row, title, name))
table = pd.read_csv(R / "analysis/duplicate_review_table.csv", keep_default_na=False)
top = table[table.priority <= 3]
assert len(top) == 28 and set(top.pair_id) <= set(src)
check = []
for pid in top.pair_id:
    row, title, name = src[pid]
    for tag, im in zip("abd", row):
        im.save(OUT / f"pair{pid:02d}_{tag}.png")
    check.append(title)
# montage of the title strips to verify the mapping by eye
w = max(t.size[0] for t in check); h = sum(t.size[1] + 18 for t in check)
m = Image.new("RGB", (w, h), "white"); d = ImageDraw.Draw(m); y = 0
for pid, t in zip(top.pair_id, check):
    r = pairs.loc[pid]
    d.text((4, y), f"pair {pid}: {Path(r.filepath_a).name} ~ {Path(r.filepath_b).name}", fill="blue")
    m.paste(t, (0, y + 14)); y += t.size[1] + 18
m.save(S / "title_check.png")
print("saved", len(top) * 3, "crops")
