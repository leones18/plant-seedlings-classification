"""Mutation test of the Phase-4b code: every mutant changes one rule of the implementation (label smoothing, its integration into the
trainer / engine, the calibration metrics, the run checks, the reference-logit recovery, the fixed settings); the relevant tests must fail.
The mutants are applied to a THROW-AWAY COPY of src/, tests/, configs/ and scripts/ (the repository itself is never touched); the copy is
verified against the repository by SHA-256 at the start and after every mutant is reverted.  Usage: python mutation_test.py <repo> <out.json>"""
import hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path
repo, out = Path(sys.argv[1]), Path(sys.argv[2])
MIX, ENG, TRN = "src/plant_seedlings/training/mixing.py", "src/plant_seedlings/training/engine.py", "src/plant_seedlings/training/trainer.py"
CAL, P4L, REF = "src/plant_seedlings/calibration.py", "src/plant_seedlings/phase4ls.py", "src/plant_seedlings/phase4ls_reference.py"
CRIT = "configs/phase4_ls/selection_criteria.yaml"
LS = ["tests/test_label_smoothing.py"]
CALT = ["tests/test_calibration.py"]
P4T = lambda k: ["tests/test_phase4ls.py", "-m", "not slow", "-k", k]
M = [  # (name, file, old, new, tests)
 ("smoothing prior 1/(K-1) instead of 1/K", MIX, "(1.0 - epsilon) * targets + epsilon / num_classes", "(1.0 - epsilon) * targets + epsilon / (num_classes - 1)", LS),
 ("smoothing without the (1 - epsilon) factor", MIX, "(1.0 - epsilon) * targets + epsilon / num_classes", "targets + epsilon / num_classes", LS),
 ("smoothing applied twice to the mixed target", MIX, "smooth_targets(t, self.label_smoothing, self.num_classes))", "smooth_targets(smooth_targets(t, self.label_smoothing, self.num_classes), self.label_smoothing, self.num_classes))", LS),
 ("mixer ignores epsilon", MIX, "smooth_targets(t, self.label_smoothing, self.num_classes))", "t)", LS),
 ("mixer stores no epsilon", MIX, "self.label_smoothing = float(label_smoothing)", "self.label_smoothing = 0.0", LS),
 ("epsilon = 1 accepted", MIX, "math.isfinite(eps) and 0.0 <= eps < 1.0", "math.isfinite(eps) and 0.0 <= eps <= 1.0", LS),
 ("negative epsilon accepted", MIX, "math.isfinite(eps) and 0.0 <= eps < 1.0", "math.isfinite(eps) and eps < 1.0", LS),
 ("NaN epsilon accepted", MIX, "math.isfinite(eps) and 0.0 <= eps < 1.0", "0.0 <= eps < 1.0 or eps != eps", LS),
 ("boolean epsilon accepted", MIX, "if isinstance(value, bool) or value is None:", "if value is None:", LS),
 ("mixing still refuses label smoothing", MIX, "    get_label_smoothing(cfg)  # validated here as well; combining it with MixUp / CutMix is allowed since Phase 4b\n",
  "    if get_label_smoothing(cfg):\n        raise ValueError('MixUp / CutMix is not combined with label smoothing')\n", LS),
 ("trainer criterion ignores epsilon", TRN, 'label_smoothing=get_label_smoothing({"train": train_cfg}))', "label_smoothing=0.0)", LS),
 ("trainer builds the mixer without epsilon", TRN, 'num_classes, cfg["seed"], get_label_smoothing(cfg))', 'num_classes, cfg["seed"])', LS),
 ("validation criterion smoothed", TRN, "    eval_criterion = nn.CrossEntropyLoss()  # val loss always unsmoothed", "    eval_criterion = build_criterion(cfg['train'], None).to(device)  # val loss always unsmoothed", LS),
 ("metrics.json does not record epsilon", TRN, '        metrics["label_smoothing"] = get_label_smoothing(cfg)\n', "        pass\n", LS),
 ("validation logits never requested", TRN, '{"return_logits": True} if save_logits else {}', "{}", P4T("real_runs")),
 ("stored logits are not the model's logits (scaled)", ENG, "raw.append(logits.cpu().numpy())", "raw.append(logits.cpu().numpy() * 1.01)", LS + P4T("real_runs or recovered")),
 ("calibration: 10 bins instead of 15", CAL, "N_BINS = 15", "N_BINS = 10", CALT),
 ("calibration: bin edges floor instead of ceil", CAL, "np.ceil(conf * n_bins).astype(int) - 1", "np.floor(conf * n_bins).astype(int)", CALT),
 ("calibration: ECE not weighted by bin size", CAL, 'b["count"] / n * abs(b["accuracy"] - b["mean_confidence"])', 'abs(b["accuracy"] - b["mean_confidence"]) / 15', CALT),
 ("calibration: Brier averaged over classes", CAL, "((p - onehot) ** 2).sum(axis=1).mean()", "((p - onehot) ** 2).mean(axis=1).mean()", CALT),
 ("calibration: NLL with the wrong sign", CAL, "return float(-log_softmax64(logits)[np.arange(len(labels)), labels].mean())", "return float(log_softmax64(logits)[np.arange(len(labels)), labels].mean())", CALT),
 ("calibration: softmax without max subtraction", CAL, "    z = z - z.max(axis=1, keepdims=True)\n    e = np.exp(z)", "    e = np.exp(z)", CALT),
 ("calibration: confidence of wrong predictions over the correct ones", CAL, 'float(conf[~ok].mean()) if (~ok).any()', 'float(conf[ok].mean()) if (~ok).any()', CALT),
 ("run check: wrong epsilon in metrics.json not detected", P4L, ' or m.get("label_smoothing") != eps:', " or False:", P4T("damaged_or_inconsistent")),
 ("run check: logits NLL tolerance disabled", P4L, "- m[\"val_loss\"]) > 1e-4:", "- m[\"val_loss\"]) > 1e9:", P4T("damaged_or_inconsistent")),
 ("run check: logits argmax not compared with the predictions", P4L, "if not np.array_equal(logits.argmax(1), [classes.index(p) for p in pred[\"pred\"]]):", "if False:", P4T("damaged_or_inconsistent")),
 ("run check: dtype of the logits not checked", P4L, "if logits.dtype != np.float32 or logits.shape", "if logits.shape", P4T("damaged_or_inconsistent")),
 ("fixed epsilon of L2 changed", P4L, '"L2": 0.10', '"L2": 0.12', ["tests/test_phase4ls.py", "-m", "not slow", "-k", "matrix or epsilons or config_gate"]),
 ("reference arm of EfficientNet-B0 changed to A1", P4L, 'REFERENCE = {"efficientnet_b0": "A2"', 'REFERENCE = {"efficientnet_b0": "A1"', ["tests/test_phase4ls.py", "-m", "not slow", "-k", "matrix or criteria or config_gate or analysis or decision"]),
 ("selection criteria: positive-seed threshold lowered", CRIT, "min_positive_seeds: 7 ", "min_positive_seeds: 6 ", ["tests/test_phase4ls.py", "-m", "not slow", "-k", "criteria"]),
 ("reference recovery: label flips unlimited", REF, "flips <= ext.REEVAL_MAX_FLIPS", "True", ["tests/test_phase4ls.py", "-m", "not slow", "-k", "recovery_flags"]),
 ("reference recovery: logits written as float64", REF, "logits.astype(np.float32)", "logits.astype(np.float64)", ["tests/test_phase4ls.py", "-m", "not slow", "-k", "recovered_logits"]),
]
tmp = Path(tempfile.mkdtemp(prefix="p4ls_mut_"))
copy = tmp / "repo"
for d in ("src", "tests", "configs", "scripts"):
    shutil.copytree(repo / d, copy / d, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", ".pytest_cache"))
for f in ("pyproject.toml", "pytest.ini", "setup.cfg", "conftest.py"):
    if (repo / f).is_file():
        shutil.copy2(repo / f, copy / f)
def digest(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for d in ("src", "tests", "configs", "scripts") for p in sorted((root / d).rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
base = digest(repo)
assert digest(copy) == base
results = []
for i, (name, rel, old, new, tests) in enumerate(M):
    f = copy / rel
    src = f.read_text()
    if src.count(old) != 1:
        results.append({"mutant": name, "file": rel, "result": f"NOT APPLIED ({src.count(old)} matches)"}); print(i, name, results[-1]["result"], flush=True); continue
    f.write_text(src.replace(old, new))
    p = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *tests], cwd=copy, capture_output=True, text=True,
                       env={**__import__("os").environ, "PYTHONPATH": str(copy / "src")})
    f.write_text(src)
    failed = [l for l in p.stdout.splitlines() if l.startswith("FAILED") or l.startswith("ERROR")]
    results.append({"mutant": name, "file": rel, "tests": " ".join(tests), "result": "DETECTED" if p.returncode != 0 else "SURVIVED",
                    "first_failing_test": failed[0][:150] if failed else (p.stdout.strip().splitlines()[-1][:150] if p.returncode else "")})
    print(i, results[-1]["result"], name, "|", results[-1]["first_failing_test"], flush=True)
copy_restored = digest(copy) == base
repo_unchanged_by_the_test = digest(repo) == base  # False only if someone else edited the repository while the test ran
summary = {"mutants": len(M), "applied": sum(not r["result"].startswith("NOT APPLIED") for r in results), "detected": sum(r["result"] == "DETECTED" for r in results),
           "survived": [r["mutant"] for r in results if r["result"] == "SURVIVED"], "not_applied": [r["mutant"] for r in results if r["result"].startswith("NOT APPLIED")],
           "mutation_copy_restored_to_the_start_state_by_sha256": copy_restored, "repository_files_equal_to_the_start_state": repo_unchanged_by_the_test, "mutants_were_applied_to_a_copy_only": True, "results": results}
out.write_text(json.dumps(summary, indent=1))
shutil.rmtree(tmp, ignore_errors=True)
print("detected", summary["detected"], "of", summary["mutants"], "| survived:", summary["survived"], "| not applied:", summary["not_applied"], "| copy restored:", copy_restored, "| repo unchanged:", repo_unchanged_by_the_test)
