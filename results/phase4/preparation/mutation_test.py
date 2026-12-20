"""Mutation test of the Phase-4 code: every mutant changes one rule of the implementation; the relevant tests must fail.
Sources are restored from a backup after every mutant and at the end. Usage: python mutation_test.py <repo> <out.json>"""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path
repo, out = Path(sys.argv[1]), Path(sys.argv[2])
MIX, ENG, TRN, P4, EXT = "src/plant_seedlings/training/mixing.py", "src/plant_seedlings/training/engine.py", "src/plant_seedlings/training/trainer.py", "src/plant_seedlings/phase4.py", "src/plant_seedlings/extension.py"
FAST = ["tests/test_mixing.py"]
FULL = ["tests/test_mixing.py", "tests/test_phase4.py", "-m", "not slow"]
M = [  # (name, file, old, new, tests)
 ("lambda from Beta(alpha, 1)", MIX, "rng.beta(self.alpha, self.alpha)", "rng.beta(self.alpha, 1.0)", FAST),
 ("MixUp weights swapped", MIX, "mixed = lam * images + (1.0 - lam) * images[order]", "mixed = (1.0 - lam) * images + lam * images[order]", FAST),
 ("MixUp weights do not sum to one", MIX, "mixed = lam * images + (1.0 - lam) * images[order]", "mixed = lam * images + lam * images[order]", FAST),
 ("CutMix keeps the drawn lambda (no area correction)", MIX, "            lam = 1.0 - (y2 - y1) * (x2 - x1) / (images.size(2) * images.size(3))  # exact pixel share of the original\n", "", FAST),
 ("CutMix box side without square root", MIX, "ratio = math.sqrt(1.0 - lam)", "ratio = 1.0 - lam", FAST),
 ("CutMix box not clipped to the image", MIX, "y1, y2 = int(np.clip(cy - cut_h // 2, 0, height)), int(np.clip(cy + cut_h // 2, 0, height))", "y1, y2 = cy - cut_h // 2, cy + cut_h // 2", FAST),
 ("CutMix height and width swapped", MIX, "cut_h, cut_w = int(height * ratio), int(width * ratio)", "cut_h, cut_w = int(width * ratio), int(height * ratio)", FAST),
 ("CutMix pastes from the wrong images", MIX, "mixed[:, :, y1:y2, x1:x2] = images[order][:, :, y1:y2, x1:x2]", "mixed[:, :, y1:y2, x1:x2] = images[:, :, y1:y2, x1:x2].flip(0)", FAST),
 ("mixing decision inverted", MIX, "if not self.rng.random() < self.prob:", "if self.rng.random() < self.prob:", FAST),
 ("partner labels not permuted", MIX, "return mixed, (targets[order], lam)", "return mixed, (targets, lam)", FAST),
 ("soft target uses lambda twice", MIX, "return lam * one_hot(targets_a) + (1.0 - lam) * one_hot(targets_b)", "return lam * one_hot(targets_a) + lam * one_hot(targets_b)", FAST),
 ("loss not computed in float32", MIX, "F.log_softmax(logits.float(), dim=1)", "F.log_softmax(logits, dim=1)", FAST),
 ("training accuracy ignores lambda", MIX, "return lam * (pred == targets).sum().item() + (1.0 - lam) * (pred == partner).sum().item()", "return (pred == targets).sum().item()", FAST),
 ("batch modified in place", MIX, "mixed = images.clone()", "mixed = images", FAST),
 ("global random generator instead of the run seed", MIX, "np.random.default_rng(int(seed) + MIXING_SEED_OFFSET)", "np.random.default_rng()", FAST),
 ("mixing allowed with class balancing", MIX, 'if (cfg.get("balancing") or {}).get("strategy", "none") != "none":', "if False:", FAST),
 ("probability zero accepted", MIX, "if not (0.0 < prob <= 1.0):", "if not (0.0 <= prob <= 1.0):", FAST),
 ("epoch statistics not reset", MIX, "        self._batches, self._lams = 0, []", "        self._batches = getattr(self, '_batches', 0)\n        self._lams = getattr(self, '_lams', [])", FAST),
 ("engine ignores the mixed loss", ENG, "loss = criterion(logits, targets) if mix is None else mixer.loss(logits, targets, *mix)", "loss = criterion(logits, targets)", FAST),
 ("engine does not start a new epoch for the mixer", ENG, "    if mixer is not None:\n        mixer.start_epoch()\n", "", ["tests/test_mixing.py", "tests/test_phase4.py", "-m", "not slow", "-k", "real_runs or runs_write or same_seed"]),
 ("trainer trains without the mixer", TRN, '"grad_clip_norm"), mixer)', '"grad_clip_norm"))', FAST),
 ("trainer does not record the method", TRN, '        metrics["mixing"] = mixing["method"]\n', "", FAST),
 ("fixed alpha of MixUp changed", P4, '"mixup": {"alpha": 0.2, "prob": 1.0}', '"mixup": {"alpha": 0.4, "prob": 1.0}', ["tests/test_phase4.py", "-m", "not slow", "-k", "fixed_parameters or config or gate"]),
 ("run check ignores probability one", P4, 'if prob == 1.0 and mixed != n:', 'if False:', ["tests/test_phase4.py", "-m", "not slow", "-k", "fraction or damaged"]),
 ("run check ignores the mixing method", P4, 'if json.loads((path / "metrics.json").read_text()).get("mixing") != method:', 'if False:', ["tests/test_phase4.py", "-m", "not slow", "-k", "damaged or inconsistent"]),
 ("plan hook ignored by the execution loop", EXT, "    for arm, seed in plan:\n        key", "    for arm, seed in jobs(model, seeds):\n        key", ["tests/test_phase4.py", "-m", "not slow", "-k", "failed_run or wrong_method or real_runs"]),
 ("problems hook ignored by the execution loop", EXT, "or problems_fn(path, model, arm, seed, expected(arm, seed), reference_env,", "or run_problems(path, model, arm, seed, expected(arm, seed), reference_env,", ["tests/test_phase4.py", "-m", "not slow", "-k", "failed_run or wrong_method or real_runs"]),
 ("decision rule: positive seeds threshold lowered", "configs/phase4/selection_criteria.yaml", "min_positive_seeds: 7 ", "min_positive_seeds: 6 ", ["tests/test_phase4.py", "-m", "not slow", "-k", "criteria or thresholds"]),
]
results, backup = [], Path(tempfile.mkdtemp())
originals = {rel: (repo / rel).read_bytes() for rel in {m[1] for m in M}}
try:
    for i, (name, rel, old, new, tests) in enumerate(M):
        f = repo / rel
        shutil.copy2(f, backup / "orig")
        src = f.read_text()
        if src.count(old) != 1:
            results.append({"mutant": name, "result": f"NOT APPLIED ({src.count(old)} matches)"}); print(name, results[-1]["result"], flush=True); continue
        f.write_text(src.replace(old, new))
        p = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *tests], cwd=repo, capture_output=True, text=True)
        shutil.copy2(backup / "orig", f)
        failed = [l for l in p.stdout.splitlines() if l.startswith("FAILED") or l.startswith("ERROR")]
        results.append({"mutant": name, "file": rel, "result": "DETECTED" if p.returncode != 0 else "SURVIVED", "first_failing_test": failed[0][:140] if failed else ""})
        print(i, results[-1]["result"], name, "|", results[-1]["first_failing_test"], flush=True)
finally:
    for rel, data in originals.items():
        (repo / rel).write_bytes(data)
out.write_text(json.dumps(results, indent=1))
print("detected", sum(r["result"] == "DETECTED" for r in results), "of", len(results))
