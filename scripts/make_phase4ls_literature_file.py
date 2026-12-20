"""Group the atomic, source-checked literature claims (docs/literature_claims_phase4b.json) into the claims cited in the Phase-4b
report (docs/literature_claims_phase4b_report.json). A report claim is 'verified' only if every atomic claim behind it is
'verified'. Atomic claims that were contradicted (MNIST teacher error 0.74 vs 0.67) or not found (how smoothing is applied to
mixed targets in the ConvNeXt/DeiT recipes) are not used by the report text."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
raw = json.loads((ROOT / "docs/literature_claims_phase4b.json").read_text())
atoms = {c["id"]: c for c in raw["claims"]}
GROUPS = {
    "szegedy_definition": ["1a", "1b"], "szegedy_eps": ["1c"],
    "mueller_calibration": ["2d", "2e", "2f"], "mueller_clusters": ["2b", "2c"], "mueller_distill": ["2g"],
    "guo_ece": ["5a", "5b"], "thulasidasan_mixup": ["6d"], "thulasidasan_ls": ["6b", "6c"],
    "zhang_mixup": ["4a", "4b", "4c"], "yun_cutmix": ["3a", "3b", "3c", "3d"], "yun_no_ls": ["3e", "3f"],
    "liu_recipe": ["7a"], "touvron_recipe": ["7b"],
}
out = []
for gid, parts in GROUPS.items():
    cs = [atoms[p] for p in parts]
    out.append({"id": gid, "claim": "; ".join(c["claim"] for c in cs), "source": cs[0]["source"],
                "location": "; ".join(dict.fromkeys(c["location"] for c in cs)),
                "status": "verified" if all(c["status"] == "verified" for c in cs) else "unverified",
                "atomic_ids": parts})
(ROOT / "docs/literature_claims_phase4b_report.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
print(len(out), "report claims,", sum(c["status"] == "verified" for c in out), "verified; method:", raw.get("method", "")[:120])
