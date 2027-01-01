"""Mutation test of the Phase-4d code: every mutant changes one rule (the optimiser and scheduler construction of the trainer, the fixed values and plan, the
helper formulas, the configuration gate, the run checks, the analysis order, the locked criteria); the relevant tests must fail. The mutants are applied to a
THROW-AWAY COPY of src/, tests/, configs/ and scripts/ (the repository itself is never touched); the copy is verified against the repository by SHA-256 at the
start and after every mutant is reverted.
Usage: python mutation_test.py <repo> <out.json>"""
import hashlib, json, os, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
repo, out = Path(sys.argv[1]), Path(sys.argv[2])
TRA, P4D, ENG = "src/plant_seedlings/training/trainer.py", "src/plant_seedlings/phase4wd.py", "src/plant_seedlings/training/engine.py"
CRIT = "configs/phase4_wd/selection_criteria.yaml"
WT = lambda k: ["tests/test_weight_decay.py", "-k", k]
P4T = lambda k: ["tests/test_phase4wd.py", "-m", "not slow", "-k", k]
ADAMW = 'torch.optim.AdamW(params, lr=train_cfg["lr"], weight_decay=train_cfg.get("weight_decay", 0.0))'
GEN = "generic or decay_problems("
M = [  # (name, file, old, new, tests)
 ("optimiser ignores weight_decay", TRA, ADAMW, 'torch.optim.AdamW(params, lr=train_cfg["lr"], weight_decay=1e-4)', WT("one_group or zero_gradient")),
 ("optimiser silently uses the PyTorch default", TRA, ADAMW, 'torch.optim.AdamW(params, lr=train_cfg["lr"])', WT("one_group or missing_weight")),
 ("default 0.01 when the key is missing", TRA, ADAMW, ADAMW.replace("0.0)", "0.01)"), WT("missing_weight")),
 ("coupled L2 (Adam) instead of AdamW", TRA, ADAMW, ADAMW.replace("AdamW", "Adam"), WT("one_group or decoupled")),
 ("bias and normalisation parameters excluded from the decay", TRA, ADAMW,
  'torch.optim.AdamW([{"params": [p for p in params if p.ndim > 1]}, {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0}], lr=train_cfg["lr"], weight_decay=train_cfg.get("weight_decay", 0.0))', WT("one_group or zero_gradient")),
 ("1-D parameters not trained at all", TRA, "if p.requires_grad]", "if p.requires_grad and p.ndim > 1]", WT("one_group")),
 ("decay not scaled by the learning rate", TRA, ADAMW, ADAMW.replace('weight_decay=train_cfg.get("weight_decay", 0.0)', 'weight_decay=train_cfg.get("weight_decay", 0.0) / train_cfg["lr"]'), WT("zero_gradient")),
 ("scheduler with another horizon", TRA, 'T_max=max(1, train_cfg["epochs"])', 'T_max=max(1, train_cfg["epochs"] - 1)', WT("cosine_schedule")),
 ("gradient scaler bypassed", ENG, "scaler.step(optimizer)", "optimizer.step()", WT("scaler_path")),
 ("fixed value of W2 changed", P4D, '"W2": 0.5,', '"W2": 0.3,', P4T("matrix or everything_else or config_gate")),
 ("fixed value of W4 changed", P4D, '"W4": 5.0}', '"W4": 0.5}', P4T("matrix or everything_else or config_gate")),
 ("reference value of ConvNeXt assumed 0.05", P4D, '"convnext_tiny": 1e-4}  # what A2', '"convnext_tiny": 0.05}  # what A2', P4T("matrix or config_gate")),
 ("cosine formula shifted by one epoch", P4D, "math.pi * (epoch - 1) / epochs", "math.pi * epoch / epochs", WT("cosine_schedule")),
 ("shrinkage formula ignores the steps", P4D, "-steps_per_epoch * sum(", "-1 * sum(", WT("cosine_schedule or cumulative")),
 ("optimiser check: number of groups not checked", P4D, "if len(optimizer.param_groups) != 1:", "if False:", WT("single_group_is_required")),
 ("optimiser check: group settings not checked", P4D, 'if got != {"weight_decay"', 'if False and got != {"weight_decay"', WT("detects_every")),
 ("optimiser check: optimiser class not checked", P4D, "if type(optimizer) is not torch.optim.AdamW:", "if False:", WT("detects_every")),
 ("optimiser check: missing parameters not detected", P4D, "if sorted(have) != sorted(want) or len(set(have)) != len(have):", "if False:", WT("detects_every")),
 ("plan not interleaved by seed", P4D, "for seed in p4.check_seeds(seeds) for arm in arms_of(model)]", "for arm in arms_of(model) for seed in p4.check_seeds(seeds)]", P4T("matrix")),
 ("config gate: seed difference not expected", P4D, '        want["seed"] = (seed, 0)\n', "        pass\n", P4T("config_gate")),
 ("config gate: differences ignored", P4D, "if diff != want or not valid:", "if not valid:", P4T("config_gate")),
 ("config gate: validity of the value not checked", P4D, 'valid = type(value) is float and math.isfinite(value) and value == WEIGHT_DECAY[arm] and cfg["train"]["optimizer"] == "adamw"', "valid = True", P4T("type_of_the_value")),
 ("run check: weight decay not checked", P4D, 'if cfg["train"].get("weight_decay") != wd or expected_config["train"].get("weight_decay") != wd:', "if False:", P4T("themselves or w1_run_is_not")),
 ("run check: optimiser / scheduler not checked", P4D, 'if cfg["train"].get("optimizer") != "adamw" or cfg["train"].get("scheduler") != "cosine":', "if False:", P4T("themselves")),
 ("run check: learning-rate history not checked", P4D, 'if len(h) != m["epochs_run"] or not np.allclose(', "if False and not np.allclose(", P4T("damaged_or_inconsistent")),
 ("run check: dropout / drop path not checked", P4D, 'if cfg["model"].get("dropout", 0.0) != 0.0 or any("drop_path" in k for k in cfg["model"]):', "if False:", P4T("themselves")),
 ("run check: label smoothing in config not checked", P4D, 'cfg["train"].get("label_smoothing", 0.0) != 0.0 or "label_smoothing" in m', '"label_smoothing" in m', P4T("themselves")),
 ("run check: logits flag not checked", P4D, 'if not cfg["output"].get("save_val_logits"):', "if False:", P4T("themselves")),
 ("run check: mixing of the reference not checked", P4D, "problems += p4.mixing_problems(path, \"A2\", expected_config, n_train)", "pass", P4T("damaged_or_inconsistent")),
 ("run check: decay checks skipped entirely", P4D, "return " + GEN, "return generic or [] or (", P4T("damaged_or_inconsistent")),
 ("run check: logits NLL tolerance disabled", P4D, '- m["val_loss"]) > 1e-4:', '- m["val_loss"]) > 1e9:', P4T("damaged_or_inconsistent")),
 ("run check: logits argmax not compared", P4D, 'if not np.array_equal(logits.argmax(1), [classes.index(p) for p in pred["pred"]]):', "if False:", P4T("damaged_or_inconsistent")),
 ("run check: logits dtype not checked", P4D, "if logits.dtype != np.float32 or logits.shape", "if logits.shape", P4T("damaged_or_inconsistent")),
 ("analysis: preference order reversed", P4D, '"preference": arms_of(model)}', '"preference": arms_of(model)[::-1]}', P4T("tie_between")),
 ("analysis: fragile flag never set", P4D, 'v["fragile"] = bool(v["qualifies"] and s["leave_one_out_min"] < criteria["min_mean_gain"])', 'v["fragile"] = False', P4T("fragile")),
 ("selection criteria: positive-seed threshold lowered", CRIT, "min_positive_seeds: 7 ", "min_positive_seeds: 6 ", P4T("criteria")),
]
WORKERS = 3  # independent throw-away copies, each mutant is applied to exactly one of them
tmp = Path(tempfile.mkdtemp(prefix="p4wd_mut_"))
DIRS = ("src", "tests", "configs", "scripts")
def digest(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for d in DIRS for p in sorted((root / d).rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
base = digest(repo)
copies = []
for w in range(WORKERS):
    copy = tmp / f"repo{w}"
    for d in DIRS:
        shutil.copytree(repo / d, copy / d, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", ".pytest_cache"))
    for f in ("pyproject.toml", "pytest.ini", "setup.cfg", "conftest.py"):
        if (repo / f).is_file():
            shutil.copy2(repo / f, copy / f)
    assert digest(copy) == base
    copies.append(copy)
def pytest_(copy, tests):
    return subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *tests], cwd=copy, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(copy / "src")})
def work(w):
    copy, rows = copies[w], {}
    for i, (name, rel, old, new, tests) in list(enumerate(M))[w::WORKERS]:
        f = copy / rel
        src = f.read_text()
        if src.count(old) != 1:
            rows[i] = {"mutant": name, "file": rel, "result": f"NOT APPLIED ({src.count(old)} matches)"}; print(i, name, rows[i]["result"], flush=True); continue
        f.write_text(src.replace(old, new))
        p = pytest_(copy, tests)
        f.write_text(src)
        failed = [l for l in p.stdout.splitlines() if l.startswith("FAILED") or l.startswith("ERROR")]
        # exit code 1 = tests failed; 5 = no test selected would be a mistake of this script, not a detection
        rows[i] = {"mutant": name, "file": rel, "tests": " ".join(tests), "result": "DETECTED" if p.returncode == 1 else "SURVIVED" if p.returncode == 0 else f"ERROR (pytest exit {p.returncode})",
                   "first_failing_test": failed[0][:150] if failed else (p.stdout.strip().splitlines()[-1][:150] if p.returncode else "")}
        print(i, rows[i]["result"], name, "|", rows[i]["first_failing_test"], flush=True)
    return rows
# the unmutated copy must pass every selected test, otherwise a "detection" would mean nothing
clean = pytest_(copies[0], ["tests/test_weight_decay.py", "tests/test_phase4wd.py", "-m", "not slow"])
print("unmutated copy:", clean.stdout.strip().splitlines()[-1], flush=True)
assert clean.returncode == 0, clean.stdout[-3000:]
with ThreadPoolExecutor(WORKERS) as pool:
    merged = {k: v for rows in pool.map(work, range(WORKERS)) for k, v in rows.items()}
results = [merged[i] for i in range(len(M))]
copy_restored = all(digest(c) == base for c in copies)
repo_unchanged_by_the_test = digest(repo) == base  # False only if someone else edited the repository while the test ran
summary = {"mutants": len(M), "applied": sum(not r["result"].startswith("NOT APPLIED") for r in results), "detected": sum(r["result"] == "DETECTED" for r in results),
           "survived": [r["mutant"] for r in results if r["result"] == "SURVIVED"], "not_applied_or_error": [r["mutant"] for r in results if r["result"].startswith(("NOT APPLIED", "ERROR"))],
           "unmutated_copy_passes": clean.stdout.strip().splitlines()[-1], "mutation_copies_restored_to_the_start_state_by_sha256": copy_restored,
           "repository_files_equal_to_the_start_state": repo_unchanged_by_the_test, "mutants_were_applied_to_copies_only": True, "results": results}
out.write_text(json.dumps(summary, indent=1))
shutil.rmtree(tmp, ignore_errors=True)
print("detected", summary["detected"], "of", summary["mutants"], "| survived:", summary["survived"], "| not applied / error:", summary["not_applied_or_error"], "| copies restored:", copy_restored, "| repo unchanged:", repo_unchanged_by_the_test)
