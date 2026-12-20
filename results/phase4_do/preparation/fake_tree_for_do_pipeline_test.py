"""PIPELINE TEST ONLY: stand-in for the Phase-4c backup, built from the verified Phase-4b label-smoothing runs (L1-L4 -> D1-D4) with
the label smoothing removed from their records and consistent classifier-dropout records (config, metrics, checkpoint config, completion
marker). The validation logits are the real logits of those runs; the reference logits are NOT faked: the real Phase-4b backup
(results/kaggle_backup_phase4ls) is used as the reference-logit source. The results are NOT Phase-4c results and never leave the scratch folder.
Usage: python fake_tree_for_do_pipeline_test.py <repo> <scratch dir>"""
import json
import shutil
import sys
from pathlib import Path

import yaml

repo, S = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / "src"))
from plant_seedlings import extension as ext, phase4do as do  # noqa: E402

LS = repo / "results/kaggle_backup_phase4ls"
SOURCE = {"D1": "L1", "D2": "L2", "D3": "L3", "D4": "L4"}
TAG = {"efficientnet_b0": "efficientnet_b0_do_v1", "convnext_tiny": "convnext_tiny_do_v1"}
shutil.rmtree(S, ignore_errors=True)
for model in TAG:
    src_root = LS / f"{model}_ls_v1/kaggle_output/outputs_p4ls/runs"
    out = S / TAG[model] / "kaggle_output/outputs_p4do"
    for arm in do.arms_of(model):
        for src in sorted((src_root / SOURCE[arm] / model).glob("lr*_seed*")):
            seed = int(src.name.rsplit("seed", 1)[1])
            dst = out / "runs" / arm / model / src.name
            shutil.copytree(src, dst, copy_function=shutil.copyfile, ignore=shutil.ignore_patterns("run_complete.json"))
            cfg = yaml.safe_load((dst / "config.yaml").read_text())
            cfg["experiment_name"] = Path(do.ARMS[arm][1]).stem
            cfg["train"]["label_smoothing"] = 0.0
            cfg["model"]["dropout"] = do.DROPOUT[arm]
            (dst / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            m = json.loads((dst / "metrics.json").read_text())
            m.pop("label_smoothing", None)
            m["dropout"] = do.DROPOUT[arm]
            (dst / "metrics.json").write_text(json.dumps(m))
            if (dst / "mixing.json").is_file():
                mix = json.loads((dst / "mixing.json").read_text())
                mix.pop("label_smoothing", None)
                (dst / "mixing.json").write_text(json.dumps(mix))
            import torch  # the checkpoint embeds the configuration of its run
            ck = torch.load(dst / "best.pt", map_location="cpu", weights_only=True)
            ck["config"] = cfg
            torch.save(ck, dst / "best.pt")
            ext.write_marker(dst, {"model": model, "arm": arm, "seed": seed, "started_at": 0, "wall_seconds": 1, "libraries": {}})
print("stand-in tree written to", S)
