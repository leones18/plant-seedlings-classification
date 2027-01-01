"""Runtime estimate for the two Phase-4d notebooks from the REAL timings of the most recent sessions with the same notebook structure, models,
data pipeline and mixing: the 40 Phase-4c runs (D1/D2 EfficientNet-B0 + CutMix, D3/D4 ConvNeXt-Tiny; results/kaggle_backup_phase4do). The value of the
weight decay does not change the compute per step. Usage: runtime_estimate_script.py <repo> <out.json>"""
import glob, json, statistics as st, sys
from pathlib import Path
repo, out = Path(sys.argv[1]), Path(sys.argv[2])
def stats(pattern):
    wall, tr, ep, es = [], [], [], []
    for m in glob.glob(str(repo / pattern)):
        d, j = Path(m).parent, json.loads(Path(m).read_text())
        wall.append(json.loads((d / "run_complete.json").read_text())["wall_seconds"])
        tr.append(j["train_seconds"]); ep.append(j["epochs_run"]); es.append(j["mean_epoch_seconds"])
    return {"n": len(tr), "wall_mean_s": st.mean(wall), "wall_max_s": max(wall), "epochs_mean": st.mean(ep), "epochs_max": max(ep),
            "epoch_s_mean": st.mean(es), "epoch_s_max": max(es), "overhead_s": st.mean(wall) - st.mean(tr)}
B = "results/kaggle_backup_phase4do"
basis = {"efficientnet_b0": stats(f"{B}/efficientnet_b0_do_v1/kaggle_output/outputs_p4do/runs/D*/efficientnet_b0/*/metrics.json"),
         "convnext_tiny": stats(f"{B}/convnext_tiny_do_v1/kaggle_output/outputs_p4do/runs/D*/convnext_tiny/*/metrics.json")}
observed_phase4c_session_h = {"efficientnet_b0": 5.62, "convnext_tiny": 4.91}
# fixed session costs (minutes) until training starts, as observed in Phase 4c; conservative: 16 min
fixed = {"expected_min": 10.4 + 1, "conservative_min": 16}
res = {}
for model, b in basis.items():
    # expected mean epochs of the Phase-4c runs + 1 (max 30); conservative: all 30 epochs at the largest epoch time + 3 %
    exp_epochs = min(30, round(b["epochs_mean"] + 1))
    exp_run = exp_epochs * b["epoch_s_mean"] + b["overhead_s"]
    con_run = 30 * b["epoch_s_max"] * 1.03 + b["overhead_s"] * 1.3
    res[model] = {"runs": 20, "expected_run_minutes": round(exp_run / 60, 1), "conservative_run_minutes": round(con_run / 60, 1),
                  "expected_session_hours": round((20 * exp_run / 60 + fixed["expected_min"]) / 60, 2),
                  "conservative_session_hours": round((20 * con_run / 60 + fixed["conservative_min"]) / 60, 2),
                  "observed_phase4c_session_hours": observed_phase4c_session_h[model],
                  "basis": {k: round(v, 1) for k, v in b.items()}, "assumed_expected_epochs": exp_epochs}
tot = {k: round(sum(r[k] for r in res.values()), 2) for k in ("expected_session_hours", "conservative_session_hours")}
res["fixed_session_cost_minutes"] = fixed
res["gpu_hours_needed"] = tot
res["margin_against_12h_session_limit"] = {m: {"expected_h": round(12 - res[m]["expected_session_hours"], 2), "conservative_h": round(12 - res[m]["conservative_session_hours"], 2)} for m in basis}
res["kaggle_quota"] = "2027-01-01 (Kaggle CLI): 0.00 h used, 30 h available, refresh 2027-01-02 00:00 UTC"
res["wall_clock_hours_including_queue"] = {
    "parallel_expected": round(max(res[m]["expected_session_hours"] for m in basis) + 0.25, 1),
    "parallel_conservative_incl_queue_4_5h": round(max(res[m]["conservative_session_hours"] for m in basis) + 4.5, 1),
    "sequential_expected": round(tot["expected_session_hours"] + 0.5, 1),
    "sequential_conservative_incl_queue_4_5h_each": round(tot["conservative_session_hours"] + 9.0, 1),
    "assumptions": "expected: queue 0.25 h per session; conservative: 4.5 h queue per session (worst case seen in Phase 4)"}
res["note"] = ("The 12 h limit is per session; the notebooks start no new run after 11 h; an unfinished session is resumed from its saved output "
               "(verified runs are copied). Two parallel sessions use both of Kaggle's 2 concurrent batch GPU sessions.")
out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
