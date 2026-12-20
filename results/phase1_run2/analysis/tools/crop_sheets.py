"""Cut the A / B / diff panels (and the title strip above them) out of review_duplicates.py pair sheets."""
import sys
import numpy as np
from PIL import Image


def runs(mask, min_len):
    out, start = [], None
    for i, on in enumerate(list(mask) + [False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    return out


def panels(path, ncols=3):
    img = Image.open(path).convert("RGB")
    a = np.asarray(img).astype(int)
    nonwhite = a.sum(2) < 745
    bands = runs(nonwhite.sum(1) > 120, 60)
    result = []
    for y0, y1 in bands:
        cols = runs(nonwhite[y0:y1].sum(0) > 0.6 * (y1 - y0), 40)
        if len(cols) != ncols:
            raise RuntimeError(f"{path}: band {y0}-{y1} has {len(cols)} panels")
        row = []
        for x0, x1 in cols:
            # tight bbox inside the band
            sub = nonwhite[y0:y1, x0:x1]
            ys = np.where(sub.any(1))[0]
            row.append(img.crop((x0, y0 + ys[0], x1, y0 + ys[-1] + 1)))
        title = img.crop((cols[0][0] - 20, max(0, y0 - 40), cols[-1][1] + 20, y0))
        result.append((row, title))
    return result


if __name__ == "__main__":
    for p in sys.argv[1:]:
        r = panels(p)
        print(p, len(r), [tuple(x.size for x in row) for row, _ in r[:3]])
