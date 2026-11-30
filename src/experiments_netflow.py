"""Extension · step E.5 — run the NetFlow v3 experiments; each run is saved to
results/netflow/<setting>/<method>_seed<seed>.pkl.

Settings (pre-registered run plan, notes/log.md 2026-11-30):
  robust            all four datasets, worst-case F1, FPR bound on each          methods A, B, C, GA
  specialist-<ds>   one dataset alone                                            method C
  pooled            the four samples merged into one dataset                     method C
  lodo-<ds>         the three other datasets (<ds> is held out for transfer)     method C

    python src/experiments_netflow.py 1 10                 # every run; start it in several terminals to run in parallel
    python src/experiments_netflow.py 1 2 --tiny           # dry run with tiny budgets, saved to results/netflow_tiny/

As in experiments.py, each process claims a run with a .claim file, so parallel processes never run the same one.
After a crash, delete leftover .claim files, then start the script again.
"""
import argparse
import pickle
import time
import numpy as np
from scoring import load_netflow, RESULTS
from problem import run_nsga2, nsga2_summary, sequential, run_ga, FPR_MAX

SHORT = {"NF-UNSW-NB15-v3": "unsw", "NF-ToN-IoT-v3": "ton", "NF-BoT-IoT-v3": "bot", "NF-CICIDS2018-v3": "cic"}
EXT = dict(weighting="balanced", bound=True)                       # the extension's rules (balanced weight, 95% bound)


def as_set(ds):
    return ds["X_fit"], ds["y_fit"], ds["X_val"], ds["y_val"]


def settings_plan(datasets):
    """{setting name: (list of dataset tuples, methods)} in run order."""
    sets = {SHORT[n]: as_set(ds) for n, ds in datasets.items()}
    pooled = tuple(np.concatenate([s[i] for s in sets.values()]) for i in range(4))
    plan = {"robust": (list(sets.values()), ["A", "B", "C", "GA"])}
    plan.update({f"specialist-{k}": ([s], ["C"]) for k, s in sets.items()})
    plan["pooled"] = ([pooled], ["C"])
    plan.update({f"lodo-{k}": ([s for j, s in sets.items() if j != k], ["C"]) for k in sets})
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    parser.add_argument("--settings", default="", help="comma-separated setting names (default: all)")
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()

    pop, gen = (10, 3) if args.tiny else (50, 100)                 # budget = pop * gen evaluations
    gen_b = int(0.8 * gen)
    trials_b = pop * (gen - gen_b)
    root = RESULTS / ("netflow_tiny" if args.tiny else "netflow")

    d = load_netflow()
    groups = d["groups"]
    plan = settings_plan(d["datasets"])
    chosen = args.settings.split(",") if args.settings else list(plan)

    def method(name, sets, seed):
        if name == "A":
            return nsga2_summary(run_nsga2(groups, sets, False, seed, gen, 1.0, pop, **EXT), 1.0)
        if name == "C":
            return nsga2_summary(run_nsga2(groups, sets, True, seed, gen, FPR_MAX, pop, **EXT), FPR_MAX)
        if name == "B":
            return sequential(groups, sets, seed, gen_b, trials_b, pop, **EXT)
        return run_ga(groups, sets, seed, gen, pop)

    # robust runs first (the main comparison), then the C-only settings, seed by seed
    runs = [(setting, seed, m) for setting in chosen for seed in range(args.first, args.last + 1)
            for m in plan[setting][1]]
    for setting, seed, name in runs:
        out_dir = root / setting
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{name}_seed{seed}.pkl"
        claim = path.with_suffix(".claim")
        if path.exists():
            continue                                               # finished earlier: skip
        try:
            claim.open("x").close()                                # fails if another process has it
        except FileExistsError:
            continue
        start = time.time()
        result = method(name, plan[setting][0], seed)
        result.update(seconds=time.time() - start, method=name, seed=seed, budget=pop * gen, setting=setting)
        with open(path, "wb") as f:
            pickle.dump(result, f)
        claim.unlink()
        flag = "" if result["evals"] == pop * gen else f"  !! evals {result['evals']} != {pop * gen}"
        print(f"{setting:16} {name:2} seed {seed:2}  {result['seconds'] / 60:5.1f} min  evals {result['evals']}  "
              f"front {len(result['F'])}  feasible-front FPR min {result['fpr'].min() if len(result['fpr']) else float('nan'):.4f}"
              f"{flag}", flush=True)
