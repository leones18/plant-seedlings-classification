"""Group the atomic, source-checked literature claims of Phase 4d (docs/literature_claims_phase4d.json) into the claims cited in the
Phase-4d report (docs/literature_claims_phase4d_report.json).

    .venv/bin/python -I scripts/make_phase4wd_literature_file.py [--atoms FILE] [--out FILE]

A report claim is 'verified' only if every atomic claim behind it is 'verified'. The claim texts are written here in the NARROWED form that
the notes of the atomic file support (scope: optimiser, data, training from scratch or fine-tuning), not in the broader form first searched.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLAIMS = {  # id -> (atomic ids, short source as cited, claim as supported by the notes)
    "loshchilov_decoupled": (["1a", "1b"], "Loshchilov and Hutter, 2019", "L2 regularisation and weight decay are equivalent for plain SGD after rescaling, but not for adaptive methods such as Adam, where L2 regularises weights with large gradients less than decoupled weight decay does."),
    "loshchilov_convention": (["1c"], "Loshchilov and Hutter, 2019", "In the AdamW algorithm of the paper the decay is multiplied by the schedule multiplier but not by the learning rate."),
    "loshchilov_normalised": (["1d", "1e"], "Loshchilov and Hutter, 2019", "Normalised weight decay: lambda = lambda_norm * sqrt(b / (B T)); 0.025 and 0.05 are named as examples of optimal lambda_norm for training from scratch on CIFAR-10 and ImageNet32x32."),
    "loshchilov_budget": (["1f"], "Loshchilov and Hutter, 2019", "The optimal weight decay depends on the number of batch passes; longer training had a smaller optimal decay (from scratch)."),
    "pytorch_adamw": (["2a"], "PyTorch source code", "PyTorch's AdamW multiplies every parameter by 1 - lr * weight_decay before the Adam step; lr is the scheduled rate and the default weight decay is 0.01."),
    "liu_pretraining": (["3a"], "Liu et al., 2022", "ConvNeXt is trained on ImageNet with AdamW, weight decay 0.05, base learning rate 4e-3 and batch size 4096."),
    "liu_finetuning": (["3b"], "Liu et al., 2022", "ConvNeXt is fine-tuned on ImageNet with weight decay 1e-8 and base learning rate 5e-5, i.e. practically without weight decay; no ablation is reported."),
    "convnext_code": (["3c"], "ConvNeXt source code", "The official ConvNeXt code excludes biases and one-dimensional parameters, including layer scale, from weight decay; the paper does not mention this."),
    "tan_recipe": (["4a", "4b"], "Tan and Le, 2019", "EfficientNet is trained on ImageNet with RMSProp and weight decay 1e-5; no weight decay is given for fine-tuning."),
    "li_l2sp": (["5a", "5b"], "Li et al., 2018", "For fine-tuning, decay toward the pretrained weights (L2-SP) was more accurate than decay toward zero on four target data sets (ResNet, SGD); decay toward zero is argued to be an inadequate reference in transfer learning."),
    "li_hyperparameters": (["6a", "6b"], "Li et al., 2020", "In fine-tuning with SGD the optimal weight decay is inversely related to the optimal learning rate, and the optimal effective weight decay was larger when source and target are similar."),
    "van_laarhoven": (["7a"], "van Laarhoven, 2017", "For scale-invariant (normalised) weights L2 regularisation does not restrict the function but changes the effective learning rate through the weight norm."),
    "zhang_mechanisms": (["8a"], "Zhang et al., 2019", "Of three identified mechanisms of weight decay, the one shown for first-order optimisers with batch normalisation is a higher effective learning rate."),
    "krogh_hertz": (["9a"], "Krogh and Hertz, 1991", "In linear networks weight decay selects the smallest weight vector that solves the learning problem and, if its size is well chosen, suppresses part of the effect of static noise on the targets."),
    "kornblith_grid": (["10a"], "Kornblith et al., 2019", "The fine-tuning grid used the ratio of weight decay to learning rate, because the optimal decay varied inversely with the learning rate (SGD with Nesterov momentum)."),
    "timm_param_groups": (["11a"], "timm source code", "timm's optimiser factory puts biases and one-dimensional parameters into a group without weight decay by default; AdamW built directly on all parameters does not."),
    "yun_weight_decay": (["12a"], "Yun et al., 2019", "The CutMix paper states a weight decay (1e-4, SGD) only for its localisation experiments; none is stated for the main classification experiments."),
    "dangelo_role": (["13a"], "D'Angelo et al., 2024", "Weight decay is seldom valuable as an explicit regulariser in modern deep learning; the vision evidence uses SGD and training from scratch, and no claim is made about fine-tuning with AdamW."),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--atoms", default=str(ROOT / "docs/literature_claims_phase4d.json"))
    ap.add_argument("--out", default=str(ROOT / "docs/literature_claims_phase4d_report.json"))
    args = ap.parse_args()
    atoms = {c["id"]: c for c in json.loads(Path(args.atoms).read_text())["claims"]}
    used = [p for parts, _, _ in CLAIMS.values() for p in parts]
    assert sorted(used) == sorted(atoms), f"atomic claims not grouped exactly once: {sorted(set(atoms) ^ set(used))}"
    out = [{"id": gid, "claim": claim, "source": source, "location": "; ".join(dict.fromkeys(atoms[p]["location"] for p in parts)),
            "status": "verified" if all(atoms[p]["status"] == "verified" for p in parts) else "unverified", "atomic_ids": parts, "basis": "statement in the source"}
           for gid, (parts, source, claim) in CLAIMS.items()]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(len(out), "report claims,", sum(c["status"] == "verified" for c in out), "verified;", len(atoms), "atomic claims")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
