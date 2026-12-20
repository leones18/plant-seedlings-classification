import sys
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).parent))
from crop_sheets import panels

R = Path("results/phase1_run2"); OUT = R / "analysis/review/img"; S = Path(sys.argv[1])
top = pd.read_csv(R / "analysis/embedding_neighbors_top48.csv")
titles = []
for k in range(6):
    rows = panels(R / f"raw/leakage/top_val_train_neighbors_{k:02d}.png", ncols=2)
    assert len(rows) == 8, (k, len(rows))
    for i, (row, title) in enumerate(rows):
        no = k * 8 + i + 1
        row[0].save(OUT / f"nn{no:02d}_val.png"); row[1].save(OUT / f"nn{no:02d}_train.png")
        titles.append((no, title))
# pair 60 = 1c0f5cdf6 ~ 5684aa726 in all_pairs_07 (pairs 56-63 -> row 4)
rows = panels(R / "raw/duplicate_review/all_pairs_07.png")
rows[4][0][0].save(OUT / "lsb_1c0f5cdf6.png"); titles.append(("p60", rows[4][1]))
m = Image.new("RGB", (900, 52 * len(titles)), "white"); d = ImageDraw.Draw(m)
for i, (no, t) in enumerate(titles):
    exp = top[top.no == no].iloc[0] if no != "p60" else None
    d.text((2, i * 52), f"#{no}: " + (f"{Path(exp.val_filepath).name} ~ {Path(exp.train_filepath).name} {exp.cosine}" if exp is not None else "1c0f5cdf6"), fill="blue")
    m.paste(t.resize((min(880, t.size[0]), 38)), (0, i * 52 + 12))
m.save(S / "nn_title_check.png"); print("ok", len(titles))
