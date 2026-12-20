"""Runtime estimate for the two Phase-4b notebooks from the REAL timings of the reference runs (A1/A2 of the Phase-4 EfficientNet-B0
notebook, C0 seeds 3-9 of the Phase-3 extension, A3/A4 of the Phase-4 ConvNeXt-Tiny notebook), the fixed session costs seen in the Phase-4 sessions
(gates passed after 411 s) plus the new stages. Usage: python runtime_estimate_script.py <repo> <out.json>"""
import glob, json, statistics as st, sys
from pathlib import Path
repo, out = Path(sys.argv[1]), Path(sys.argv[2])
def stats(patterns):
    wall, tr, ep, es = [], [], [], []
    for pattern in patterns:
        for m in glob.glob(str(repo / pattern)):
            d = Path(m).parent
            j = json.loads(Path(m).read_text())
            if (d / "run_complete.json").is_file():
                wall.append(json.loads((d / "run_complete.json").read_text())["wall_seconds"])
            tr.append(j["train_seconds"]); ep.append(j["epochs_run"]); es.append(j["mean_epoch_seconds"])
    return {"n": len(tr), "wall_mean_s": st.mean(wall), "wall_max_s": max(wall), "epochs_mean": st.mean(ep), "epochs_max": max(ep),
            "epoch_s_mean": st.mean(es), "epoch_s_max": max(es), "overhead_s": st.mean(wall) - st.mean(tr)}
B = "results/kaggle_backup_phase4"
basis = {"efficientnet_b0": stats([f"{B}/efficientnet_b0_v3/kaggle_output/outputs_p4/runs/A*/efficientnet_b0/*/metrics.json"]),
         "convnext_tiny": stats([f"{B}/convnext_tiny_v3/kaggle_output/outputs_p4/runs/A*/convnext_tiny/*/metrics.json",
                                 "results/kaggle_backup_phase3_extension/convnext_tiny_v1/kaggle_output/outputs_p3ext/runs/C0/convnext_tiny/*/metrics.json"])}
# fixed session costs (minutes): Phase-4 sessions needed ~7 min until training started (setup, tests, gates, pre-flight); Phase 4b adds the
# notebook tests of label smoothing / calibration / phase4ls (CPU-bound, about 5 min measured locally on a laptop, 8 conservatively),
# the recovery of the reference logits (ten checkpoints, data loading + one validation pass each: ~0.5 min each, 1 min conservatively)
# and the wider pre-flight (real-data loss comparisons on both arms: +1 min, +2 conservatively)
fixed = {"expected_min": 7 + 5 + 5 + 1, "conservative_min": 10 + 8 + 10 + 2}
res = {}
for model, b in basis.items():
    # label smoothing may delay early stopping: expect the mean number of epochs of the reference runs +1 (max 30), conservative: 30 epochs at the largest epoch time
    exp_epochs = min(30, round(b["epochs_mean"] + 1))
    exp_run = exp_epochs * b["epoch_s_mean"] + b["overhead_s"]
    con_run = 30 * b["epoch_s_max"] * 1.03 + b["overhead_s"] * 1.3
    res[model] = {"runs": 20, "expected_run_minutes": round(exp_run / 60, 1), "conservative_run_minutes": round(con_run / 60, 1),
                  "expected_session_hours": round((20 * exp_run / 60 + fixed["expected_min"]) / 60, 2),
                  "conservative_session_hours": round((20 * con_run / 60 + fixed["conservative_min"]) / 60, 2),
                  "basis": {k: round(v, 1) for k, v in b.items()}, "assumed_expected_epochs": exp_epochs}
tot = {k: round(sum(r[k] for r in res.values()), 2) for k in ("expected_session_hours", "conservative_session_hours")}
res["fixed_session_cost_minutes"] = fixed
res["gpu_hours_needed"] = tot
res["kaggle_limits_checked_read_only"] = {"command": ".venv/bin/kaggle quota", "gpu_used_h": 0.0, "gpu_remaining_h": 30.0, "gpu_total_h": 30.0,
                                         "reset": "2026-12-26T00:00:00+00:00", "session_limit_h": 12, "output_limit_gb": 20, "concurrent_batch_gpu_sessions": 2,
                                         "tpu_remaining_h": 20.0}
res["margin_against_quota"] = {"expected_h": round(30 - tot["expected_session_hours"], 1), "conservative_h": round(30 - tot["conservative_session_hours"], 1)}
res["margin_against_12h_session_limit"] = {m: {"expected_h": round(12 - res[m]["expected_session_hours"], 2), "conservative_h": round(12 - res[m]["conservative_session_hours"], 2)} for m in basis}
# wall-clock: two sessions may run in parallel (Kaggle: 2 concurrent batch GPU sessions). Queue waits are the dominant risk: in Phase 4
# the second session sat in the queue for up to ~4.5 h, in Phase 3 sessions started within minutes.
res["wall_clock_hours_including_queue"] = {
    "parallel_expected": round(max(res[m]["expected_session_hours"] for m in basis) + 0.5, 1),
    "parallel_conservative_incl_queue_4_5h": round(max(res[m]["conservative_session_hours"] for m in basis) + 4.5, 1),
    "sequential_expected": round(tot["expected_session_hours"] + 1.0, 1),
    "sequential_conservative_incl_queue_4_5h_each": round(tot["conservative_session_hours"] + 9.0, 1),
    "assumptions": "expected: queue 0.25 h per session; conservative: 4.5 h queue per session (worst case seen in Phase 4)"}
res["note"] = ("The 12 h limit is per session, the notebooks stop starting new runs 11 h after the start; a session that does not finish is resumed from "
               "its saved output (verified runs are copied). Two parallel sessions use 2 of the max. 2 concurrent GPU sessions.")
out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
