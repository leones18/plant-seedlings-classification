"""PIPELINE TEST ONLY: stand-in for the Phase-4d backup, built from the verified Phase-4c dropout runs (D1-D4 -> W1-W4) with the dropout
removed from their records, consistent weight-decay records (config, checkpoint config, completion marker) and all trainable weights of the
checkpoint multiplied by 0.95 (so that the treatment check has something to find). The validation logits are the real logits of those runs;
the reference logits are NOT faked: the real Phase-4b backup is used as their source. The results are NOT Phase-4d results and never
leave the scratch folder.  Usage: python fake_tree_for_wd_pipeline_test.py <repo> <scratch dir>"""
import json
import shutil
import sys
from pathlib import Path

import torch
import yaml

repo, S = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / "src"))
from plant_seedlings import extension as ext, phase4wd as wd  # noqa: E402

SRC = repo / "results/kaggle_backup_phase4do"
SOURCE = {"W1": "D1", "W2": "D2", "W3": "D3", "W4": "D4"}
TAG = {"efficientnet_b0": "efficientnet_b0_wd_v1", "convnext_tiny": "convnext_tiny_wd_v1"}
shutil.rmtree(S, ignore_errors=True)
for model in TAG:
    src_root = SRC / f"{model}_do_v1/kaggle_output/outputs_p4do/runs"
    out = S / TAG[model] / "kaggle_output/outputs_p4wd"
    for arm in wd.arms_of(model):
        for src in sorted((src_root / SOURCE[arm] / model).glob("lr*_seed*")):
            seed = int(src.name.rsplit("seed", 1)[1])
            dst = out / "runs" / arm / model / src.name
            shutil.copytree(src, dst, copy_function=shutil.copyfile, ignore=shutil.ignore_patterns("run_complete.json"))
            cfg = yaml.safe_load((dst / "config.yaml").read_text())
            cfg["experiment_name"] = Path(wd.ARMS[arm][1]).stem
            cfg["model"]["dropout"] = 0.0
            cfg["train"]["weight_decay"] = wd.WEIGHT_DECAY[arm]
            (dst / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            m = json.loads((dst / "metrics.json").read_text())
            m.pop("dropout", None)
            m["experiment_name"] = cfg["experiment_name"]
            (dst / "metrics.json").write_text(json.dumps(m))
            ck = torch.load(dst / "best.pt", map_location="cpu", weights_only=True)
            ck["config"] = cfg
            for k, v in ck["model_state"].items():
                if not k.endswith(("running_mean", "running_var", "num_batches_tracked")):
                    v.mul_(0.95)
            torch.save(ck, dst / "best.pt")
            ext.write_marker(dst, {"model": model, "arm": arm, "seed": seed, "started_at": 0, "wall_seconds": 1, "libraries": {}})
print("stand-in tree written to", S)
