"""Export review pairs as original files (Kaggle) and verify the export locally.

The pairs to review are pinned in `configs/review_pairs.csv` (one row per pair, image A and B).
On Kaggle, `export_review_originals` copies every source PNG byte-for-byte - no resizing, no
re-encoding - and writes a manifest with SHA-256, size and dimensions per image plus pair-level
similarity values recomputed in that run. Locally, `verify_review_originals` checks that

* every pinned pair has exactly one image A and one image B, and no image is missing or extra,
* each image comes from the pinned file path (no swapped or mis-assigned images),
* the copied bytes are unchanged (SHA-256) and the same source always has the same hash,
* duplicate candidates have the run-2 image sizes and reproduce the run-2 ncc/mae from the
  originals, embedding pairs reproduce the run-2 cosine (if embeddings were computed),
* optionally, each original matches the ~290 px sheet crop that was reviewed before.

Read-only with respect to the data set: labels and image files are never changed.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .dataset import load_rgb
from .duplicate_review import pixel_similarity

ROLES = ("a", "b")
IMAGES_DIR = "images"
NCC_TOL, MAE_TOL, COS_TOL, CROP_MIN_CORR = 0.005, 0.005, 0.01, 0.90


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def image_name(review_id: str, role: str, filepath: str) -> str:
    """Self-describing, unique file name, e.g. D09_A__Black-grass__bac2710a2.png."""
    p = Path(filepath)
    return f"{review_id}_{role.upper()}__{p.parent.name.replace(' ', '-')}__{p.name}"


def load_review_pairs(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    if not df["review_id"].is_unique:
        raise ValueError(f"{path}: review_id is not unique")
    return df


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def export_review_originals(pairs: pd.DataFrame, root: str | Path, out: str | Path, config_digest: str,
                            emb: np.ndarray | None = None, emb_files=None) -> dict:
    """Copy the source files of all pairs to out/images and write manifest_images.csv,
    manifest_pairs.csv and summary.json. Returns the summary; `missing` lists absent sources."""
    root, out = Path(root), Path(out)
    (out / IMAGES_DIR).mkdir(parents=True, exist_ok=True)
    pos = {str(f): i for i, f in enumerate(emb_files)} if emb is not None else {}
    images, pair_rows, missing = [], [], []
    for r in pairs.itertuples():
        files = {}
        for role in ROLES:
            fp = getattr(r, f"filepath_{role}")
            src = root / fp
            if not src.is_file():
                missing.append(fp)
                continue
            name = image_name(r.review_id, role, fp)
            shutil.copyfile(src, out / IMAGES_DIR / name)
            with Image.open(src) as im:
                w, h, mode = im.width, im.height, im.mode
            images.append({"review_id": r.review_id, "role": role, "filepath": fp, "label": Path(fp).parent.name,
                           "file": f"{IMAGES_DIR}/{name}", "sha256": sha256_file(src), "bytes": src.stat().st_size,
                           "width": w, "height": h, "mode": mode})
            files[role] = src
        row = {"review_id": r.review_id, "kind": r.kind, "ncc_this_run": None, "mae_this_run": None,
               "cosine_this_run": None}
        if len(files) == 2:
            if r.kind == "duplicate_candidate":
                s = pixel_similarity(load_rgb(files["a"]), load_rgb(files["b"]))
                row.update(ncc_this_run=round(s["ncc"], 6), mae_this_run=round(s["mae"], 6))
            if r.filepath_a in pos and r.filepath_b in pos:
                row["cosine_this_run"] = round(float(emb[pos[r.filepath_a]] @ emb[pos[r.filepath_b]]), 6)
        pair_rows.append(row)
    pd.DataFrame(images).to_csv(out / "manifest_images.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(out / "manifest_pairs.csv", index=False)
    summary = {"review_pairs_digest_sha256": config_digest, "n_pairs": int(len(pairs)),
               "n_images_written": len(images), "n_unique_sources": len({i["filepath"] for i in images}),
               "bytes_total": int(sum(i["bytes"] for i in images)), "embeddings_used": emb is not None,
               "missing": sorted(set(missing))}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _crop_corr(original: Image.Image, crop_path: Path) -> float | None:
    if not crop_path.exists():
        return None
    crop = Image.open(crop_path).convert("L")
    a = np.asarray(original.convert("L").resize(crop.size, Image.Resampling.BILINEAR), dtype=np.float32).ravel()
    b = np.asarray(crop, dtype=np.float32).ravel()
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-6 and b.std() > 1e-6 else None


def verify_review_originals(pairs: pd.DataFrame, originals: str | Path, config_digest: str,
                            sheet_crops: str | Path | None = None) -> dict:
    """Return {"overall": PASS|FAIL, "global": [...], "pairs": {review_id: [...]}}; every entry is
    {"check", "status" (PASS/FAIL/INFO), "detail"}. Nothing is modified."""
    originals = Path(originals)
    glob_checks, per_pair = [], {rid: [] for rid in pairs["review_id"]}

    def g(check, ok, detail="", info=False):
        glob_checks.append({"check": check, "status": "INFO" if info else ("PASS" if ok else "FAIL"),
                            "detail": str(detail)})

    def p(rid, check, ok, detail="", info=False):
        per_pair[rid].append({"check": check, "status": "INFO" if info else ("PASS" if ok else "FAIL"),
                              "detail": str(detail)})

    try:
        summary = json.loads((originals / "summary.json").read_text())
        imgs = pd.read_csv(originals / "manifest_images.csv", keep_default_na=False)
        prs = pd.read_csv(originals / "manifest_pairs.csv", keep_default_na=False)
    except FileNotFoundError as exc:
        g("Export vorhanden", False, exc)
        return {"overall": "FAIL", "global": glob_checks, "pairs": per_pair}

    g("Gleiche Paarliste wie lokal (Digest)", summary.get("review_pairs_digest_sha256") == config_digest,
      summary.get("review_pairs_digest_sha256"))
    g("Keine fehlenden Quelldateien auf Kaggle", not summary.get("missing"), summary.get("missing") or "keine")
    expected = {(rid, role) for rid in pairs["review_id"] for role in ROLES}
    got = list(zip(imgs["review_id"], imgs["role"]))
    g("Jedes Paar hat genau ein Bild A und ein Bild B", set(got) == expected and len(got) == len(expected),
      f"erwartet {len(expected)}, im Manifest {len(got)}, fehlend {sorted(expected - set(got))[:6]}, "
      f"zusätzlich {sorted(set(got) - expected)[:6]}")
    g("Dateinamen eindeutig", imgs["file"].is_unique, f"{imgs['file'].nunique()} / {len(imgs)}")
    same_src = imgs.groupby("filepath")["sha256"].nunique()
    g("Gleiche Quelldatei hat überall denselben Hash", bool((same_src == 1).all()),
      f"{len(same_src)} verschiedene Quellbilder, {int((imgs.groupby('filepath').size() > 1).sum())} mehrfach verwendet")
    one_hash = imgs.groupby("sha256")["filepath"].nunique()
    g("Verschiedene Quelldateien haben verschiedene Hashes", bool((one_hash == 1).all()),
      "byte-identische Dateien unter verschiedenen Pfaden: "
      + (", ".join(sorted(imgs[imgs.sha256.isin(one_hash[one_hash > 1].index)].filepath.unique())) or "keine"),
      info=bool((one_hash > 1).any()))

    meta = imgs.set_index(["review_id", "role"])
    prs = prs.set_index("review_id") if len(prs) else prs
    crops = Path(sheet_crops) if sheet_crops else None
    for r in pairs.itertuples():
        loaded = {}
        for role in ROLES:
            fp = getattr(r, f"filepath_{role}")
            if (r.review_id, role) not in meta.index:
                p(r.review_id, f"Bild {role.upper()} vorhanden", False, "fehlt im Manifest")
                continue
            m = meta.loc[(r.review_id, role)]
            path = originals / m["file"]
            p(r.review_id, f"Bild {role.upper()}: Quelle = {fp}", m["filepath"] == fp, m["filepath"])
            p(r.review_id, f"Bild {role.upper()}: Klasse = {getattr(r, f'label_{role}')}",
              Path(m["filepath"]).parent.name == getattr(r, f"label_{role}"), Path(m["filepath"]).parent.name)
            if not path.is_file():
                p(r.review_id, f"Bild {role.upper()}: Datei vorhanden", False, m["file"])
                continue
            p(r.review_id, f"Bild {role.upper()}: SHA-256 unverändert", sha256_file(path) == m["sha256"],
              m["sha256"][:16])
            size = getattr(r, f"size_{role}")
            if size:
                p(r.review_id, f"Bild {role.upper()}: Größe wie in Lauf 2 ({size})", f"{m['width']}x{m['height']}" == size,
                  f"{m['width']}x{m['height']}")
            loaded[role] = load_rgb(path)
            if crops is not None and r.kind == "duplicate_candidate":
                c = _crop_corr(loaded[role], crops / f"pair{int(r.candidate_pair_id):02d}_{role}.png")
                if c is not None:
                    p(r.review_id, f"Bild {role.upper()}: entspricht dem gesichteten Bogenausschnitt",
                      c >= CROP_MIN_CORR, f"Korrelation {c:.3f}")
        if len(loaded) == 2 and r.kind == "duplicate_candidate":
            s = pixel_similarity(loaded["a"], loaded["b"])
            ok = abs(s["ncc"] - float(r.ncc)) <= NCC_TOL and abs(s["mae"] - float(r.mae)) <= MAE_TOL
            p(r.review_id, "ncc/mae aus den Originalen = Lauf 2", ok,
              f"ncc {s['ncc']:.3f} (Lauf 2 {float(r.ncc):.3f}), mae {s['mae']:.3f} (Lauf 2 {float(r.mae):.3f})")
        cos_new = _num(prs.loc[r.review_id, "cosine_this_run"]) if r.review_id in prs.index else None
        if _num(r.cosine) is not None:
            if cos_new is None:
                p(r.review_id, "DINOv2-Kosinus nachgerechnet", True, "keine Embeddings in diesem Lauf", info=True)
            else:
                p(r.review_id, "DINOv2-Kosinus = Lauf 2", abs(cos_new - float(r.cosine)) <= COS_TOL,
                  f"{cos_new:.4f} (Lauf 2 {float(r.cosine):.4f})")
    statuses = [c["status"] for c in glob_checks] + [c["status"] for cs in per_pair.values() for c in cs]
    return {"overall": "FAIL" if "FAIL" in statuses else "PASS", "global": glob_checks, "pairs": per_pair}
