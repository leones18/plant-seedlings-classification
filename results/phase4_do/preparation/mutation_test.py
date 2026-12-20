"""Mutation test of the Phase-4c code: every mutant changes one rule of the implementation (validation and use of the classifier dropout in
the model factory, the fixed probabilities and plan, the configuration gate, the run checks, the analysis order, the locked criteria); the
relevant tests must fail. The mutants are applied to a THROW-AWAY COPY of src/, tests/, configs/ and scripts/ (the repository itself is never
touched); the copy is verified against the repository by SHA-256 at the start and after every mutant is reverted.
Usage: python mutation_test.py <repo> <out.json>"""
import hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path
repo, out = Path(sys.argv[1]), Path(sys.argv[2])
FAC, P4D = "src/plant_seedlings/models/factory.py", "src/plant_seedlings/phase4do.py"
CRIT = "configs/phase4_do/selection_criteria.yaml"
DT = lambda k: ["tests/test_dropout.py", "-k", k]
P4T = lambda k: ["tests/test_phase4do.py", "-m", "not slow", "-k", k]
M = [  # (name, file, old, new, tests)
 ("factory ignores model.dropout", FAC, "drop_rate=get_classifier_dropout(model_cfg)", "drop_rate=0.0", DT("exactly_one or zeroes")),
 ("factory adds stochastic depth", FAC, "drop_rate=get_classifier_dropout(model_cfg)", "drop_rate=get_classifier_dropout(model_cfg), drop_path_rate=0.1", DT("exactly_one or other_dropout")),
 ("factory default 0.2 instead of 0.0", FAC, 'model_cfg.get("dropout", 0.0)', 'model_cfg.get("dropout", 0.2)', DT("valid_probabilities or archived")),
 ("p = 1 accepted", FAC, "not 0.0 <= p < 1.0", "not 0.0 <= p <= 1.0", DT("invalid")),
 ("negative p accepted", FAC, "not 0.0 <= p < 1.0", "not p < 1.0", DT("invalid")),
 ("NaN / infinity accepted", FAC, " or not math.isfinite(p)", "", DT("invalid")),
 ("boolean accepted", FAC, "isinstance(p, bool) or ", "", DT("invalid")),
 ("string accepted (coerced)", FAC, "not isinstance(p, (int, float))", "not isinstance(p, (int, float, str))", DT("invalid")),
 ("returned value not a float", FAC, "return float(p)", "return p", DT("valid_probabilities")),
 ("fixed probability of D2 changed", P4D, '"D2": 0.4', '"D2": 0.3', P4T("matrix or dropout_and or config_gate")),
 ("fixed probability of D3 changed", P4D, '"D3": 0.2', '"D3": 0.25', P4T("matrix or dropout_and or config_gate")),
 ("reference dropout of ConvNeXt assumed 0.1", P4D, '"convnext_tiny": 0.0}  # what A2', '"convnext_tiny": 0.1}  # what A2', P4T("matrix or config_gate")),
 ("plan not interleaved by seed", P4D, "for seed in p4.check_seeds(seeds) for arm in arms_of(model)]", "for arm in arms_of(model) for seed in p4.check_seeds(seeds)]", P4T("matrix")),
 ("config gate: seed difference not expected", P4D, '        want["seed"] = (seed, 0)\n', "        pass\n", P4T("config_gate")),
 ("config gate: probability validity not checked", P4D, 'valid = get_classifier_dropout(cfg["model"]) == DROPOUT[arm]', "valid = True", P4T("invalid_probability")),
 ("run check: dropout value not checked", P4D, 'if cfg["model"].get("dropout") != p or expected_config["model"].get("dropout") != p:', "if False:", P4T("themselves or d1_run_is_not")),
 ("run check: drop path not checked", P4D, 'if any("drop_path" in k for k in cfg["model"]):', "if False:", P4T("themselves")),
 ("run check: label smoothing in config not checked", P4D, 'cfg["train"].get("label_smoothing", 0.0) != 0.0 or "label_smoothing" in m', '"label_smoothing" in m', P4T("themselves")),
 ("run check: logits flag not checked", P4D, 'if not cfg["output"].get("save_val_logits"):', "if False:", P4T("themselves")),
 ("run check: mixing of the reference not checked", P4D, "problems += p4.mixing_problems(path, \"A2\", expected_config, n_train)", "pass", P4T("damaged_or_inconsistent")),
 ("run check: dropout checks skipped entirely", P4D, "return generic or dropout_problems(", "return generic or [] or (", P4T("damaged_or_inconsistent")),
 ("run check: logits NLL tolerance disabled", P4D, '- m["val_loss"]) > 1e-4:', '- m["val_loss"]) > 1e9:', P4T("damaged_or_inconsistent")),
 ("run check: logits argmax not compared", P4D, 'if not np.array_equal(logits.argmax(1), [classes.index(p) for p in pred["pred"]]):', "if False:", P4T("damaged_or_inconsistent")),
 ("run check: logits dtype not checked", P4D, "if logits.dtype != np.float32 or logits.shape", "if logits.shape", P4T("damaged_or_inconsistent")),
 ("analysis: preference order reversed", P4D, '"preference": arms_of(model)}', '"preference": arms_of(model)[::-1]}', P4T("tie_between")),
 ("analysis: fragile flag never set", P4D, 'v["fragile"] = bool(v["qualifies"] and s["leave_one_out_min"] < criteria["min_mean_gain"])', 'v["fragile"] = False', P4T("fragile")),
 ("selection criteria: positive-seed threshold lowered", CRIT, "min_positive_seeds: 7 ", "min_positive_seeds: 6 ", P4T("criteria")),
]
tmp = Path(tempfile.mkdtemp(prefix="p4do_mut_"))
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
