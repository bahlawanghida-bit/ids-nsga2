"""Extension · step E.4 — correctness tests for the multi-dataset problem, and the time of one evaluation.
(src/sanity_checks.py still checks that the submitted study's single-dataset problem is unchanged.)"""
import time
import numpy as np
from scoring import load_netflow, score, fpr_upper
from problem import IDSProblem, evaluate, columns, run_nsga2

d = load_netflow()
groups, names = d["groups"], list(d["datasets"])
sets = [tuple(d["datasets"][n][k] for k in ("X_fit", "y_fit", "X_val", "y_val")) for n in names]
n_genes = len(groups)
assert n_genes == 47
all_on = {f"f{i}": True for i in range(n_genes)}
x = dict(all_on, max_depth=12, min_leaf=5, criterion="gini", normal_weight=3)

# Test 1: one dataset in a list, old options -> exactly score() on that dataset
out = {}
IDSProblem(groups, [sets[0]], tune=False, fpr_max=1.0)._evaluate(all_on, out)
direct = score(columns(groups, range(n_genes)), {}, *sets[0])
print("Test 1  F1", round(1 - out["F"][0], 6), "direct", round(direct["f1"], 6))
assert abs((1 - out["F"][0]) - direct["f1"]) < 1e-12 and abs(out["G"][1] + 1.0 - direct["fpr"]) < 1e-12

# Test 2: balanced weighting -> with normal_weight = 1 both classes carry the same total weight, per dataset
p = IDSProblem(groups, sets, tune=True, weighting="balanced", bound=True)
for k, (n, s) in enumerate(zip(names, sets)):
    w = p.settings(dict(x, normal_weight=1), k)["class_weight"]
    total_normal, total_attack = w[0] * np.sum(s[1] == 0), w[1] * np.sum(s[1] == 1)
    print(f"Test 2  {n:17s} weight of a normal row {w[0]:8.4f}  total normal {total_normal:9.1f}  "
          f"total attack {total_attack:9.1f}")
    assert abs(total_normal - total_attack) < 1e-6 * total_attack
    assert p.settings(dict(x, normal_weight=7), k)["class_weight"][0] == 7 * w[0]

# Test 3: robust objective = worst dataset's F1; constraint per dataset = 95% bound >= measured FPR
r = evaluate(columns(groups, range(n_genes)), lambda k: p.settings(x, k), sets, bound=True)
print("Test 3  per dataset  F1", [round(q["f1"], 4) for q in r["per_dataset"]],
      " FPR", [round(q["fpr"], 4) for q in r["per_dataset"]], " bound", [round(f, 4) for f in r["fprs"]])
assert r["f1"] == min(q["f1"] for q in r["per_dataset"])
assert all(b >= q["fpr"] for b, q in zip(r["fprs"], r["per_dataset"]))
assert abs(fpr_upper(0, 531) - (1 - 0.05 ** (1 / 531))) < 1e-9        # 0 false alarms: closed form
out = {}
p._evaluate(x, out)
assert len(out["G"]) == 1 + len(sets) and np.allclose(out["G"][1:], np.array(r["fprs"]) - 0.01)

# Test 4: no features -> worst objectives, every constraint violated
out = {}
p._evaluate({f"f{i}": False for i in range(n_genes)}, out)
assert out["F"][0] == 1.0 and all(g > 0 for g in out["G"])

# Timing: one evaluation on all four datasets (all 47 features, and a typical 8-feature subset)
for label, genes in (("47 features", x), ("8 features", dict(x, **{f"f{i}": i < 8 for i in range(n_genes)}))):
    t0 = time.perf_counter()
    for _ in range(5):
        p._evaluate(genes, {})
    sec = (time.perf_counter() - t0) / 5
    print(f"Timing  one 4-dataset evaluation, {label}: {sec:.2f} s  -> 5,000 evaluations ~ {sec * 5000 / 60:.0f} min")

# Tiny robust C run: settings inside their ranges, 5 constraints per solution
res = run_nsga2(groups, sets, tune=True, seed=1, n_gen=3, pop_size=10, weighting="balanced", bound=True)
G = res.pop.get("G")
print("Tiny C  constraints per solution", G.shape[1], "| feasible solutions", 0 if res.X is None else len(res.X))
assert G.shape[1] == 1 + len(sets)
for xx in res.pop.get("X"):
    assert 2 <= xx["max_depth"] <= 30 and 1 <= xx["min_leaf"] <= 50 and 1 <= xx["normal_weight"] <= 50
print("all checks passed")
