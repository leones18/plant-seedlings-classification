"""Group the atomic, source-checked literature claims of Phase 4c (docs/literature_claims_phase4c.json) into the claims cited in the
Phase-4c report (docs/literature_claims_phase4c_report.json).

    .venv/bin/python -I scripts/make_phase4do_literature_file.py [--atoms FILE] [--out FILE]

A report claim is 'verified' only if every atomic claim behind it is 'verified'. Two atomic claims are 'not_found' questions (4c: does the
ConvNeXt recipe use head dropout; 6b: does the CutMix paper combine CutMix with standard dropout). Their search found the ABSENCE of any
such statement in the full paper text; they are turned into ABSENCE claims ("the paper lists no dropout" / "reports no combination"),
marked basis = "absence check" and verified only if the atomic note records the full-text search. Nothing else is inferred from them;
in particular the report never writes "ConvNeXt uses no head dropout".
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "srivastava_definition": ["1a", "1b"], "srivastava_coadaptation": ["1c", "1d"], "srivastava_rates": ["1e", "1f"],
    "srivastava_training_time": ["1g"], "srivastava_underfitting": ["1h"], "srivastava_width": ["1i"], "hinton_precursor": ["2a"],
    "tan_dropout": ["3a"], "tan_stochastic_depth": ["3b"], "tan_recipe": ["3c"],
    "liu_recipe": ["4a"], "liu_stochastic_depth": ["4b"],
    "huang_stochastic_depth": ["5a", "5c"], "huang_linear_decay": ["5b"], "huang_test_time": ["5d"],
    "yun_regional_dropout": ["6a"],
    "timm_efficientnet": ["7a", "7b"], "timm_convnext": ["8a", "8b"], "timm_convnext_drop_path": ["8c"],
    "torchvision_efficientnet": ["9a"], "torchvision_convnext": ["9b"],
}
ABSENCE = {  # id -> (atomic id, claim written as an absence statement, words the atomic note must contain to show the full-text search)
    "liu_no_dropout": ("4c", "The ConvNeXt paper's training recipe lists no dropout (the word does not occur in the paper text; Table 5 has no dropout row).",
                       ("does not occur", "Table 5")),
    "yun_no_dropout_combination": ("6b", "The CutMix paper reports no experiment combining CutMix with standard dropout.", ("No experiment",)),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--atoms", default=str(ROOT / "docs/literature_claims_phase4c.json"))
    ap.add_argument("--out", default=str(ROOT / "docs/literature_claims_phase4c_report.json"))
    args = ap.parse_args()
    raw = json.loads(Path(args.atoms).read_text())
    atoms = {c["id"]: c for c in raw["claims"]}
    used = {p for parts in GROUPS.values() for p in parts} | {a for a, _, _ in ABSENCE.values()}
    assert used == set(atoms), f"atomic claims not grouped: {sorted(set(atoms) - used)}; unknown: {sorted(used - set(atoms))}"
    out = []
    for gid, parts in GROUPS.items():
        cs = [atoms[p] for p in parts]
        out.append({"id": gid, "claim": "; ".join(c["claim"] for c in cs), "source": cs[0]["source"],
                    "location": "; ".join(dict.fromkeys(c["location"] for c in cs)),
                    "status": "verified" if all(c["status"] == "verified" for c in cs) else "unverified", "atomic_ids": parts, "basis": "statement in the source"})
    for gid, (aid, claim, words) in ABSENCE.items():
        c = atoms[aid]
        ok = c["status"] == "not_found" and all(w in c.get("note", "") for w in words)
        out.append({"id": gid, "claim": claim, "source": c["source"], "location": c["location"], "status": "verified" if ok else "unverified",
                    "atomic_ids": [aid], "basis": "absence check (full text searched, no such statement found)"})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(len(out), "report claims,", sum(c["status"] == "verified" for c in out), "verified;", len(atoms), "atomic claims; method:", str(raw.get("method", ""))[:100])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
