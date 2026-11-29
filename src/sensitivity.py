"""Post hoc (added 2026-11-26, after the main results) — GA parameter sensitivity, VALIDATION SET ONLY.
The test set is never loaded here. Results are exploratory and reported as such.

Each run logs every generation's whole population (objectives, constraints, feature bits) and every
evaluation, so the analysis can plot best and average fitness per generation.

    python src/sensitivity.py 1 3            # start it in 4 terminals: they share the work through claim files
    python src/sensitivity.py 1 1 --tiny     # dry run with tiny budgets, saved to results/sensitivity_tiny/

One-at-a-time design: every C configuration differs from "C_base" (the setting of the main study) in ONE parameter.
GA_mut_* runs show mutation on the single-objective GA, whose scalar fitness makes "local optimum" well defined;
they switch duplicate elimination off so that only mutation can keep the population diverse.
"""
import argparse
import pickle
import time
import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2, binary_tournament
from pymoo.algorithms.soo.nonconvex.ga import GA, comp_by_cv_and_fitness
from pymoo.core.callback import Callback
from pymoo.core.duplicate import NoDuplicateElimination
from pymoo.core.mixed import MixedVariableSampling, MixedVariableMating, MixedVariableDuplicateElimination
from pymoo.core.variable import Binary, Integer, Choice, Real
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.crossover.ux import UX
from pymoo.operators.mutation.bitflip import BFM
from pymoo.operators.mutation.pm import PM
from pymoo.operators.mutation.rm import ChoiceRandomMutation
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.selection.rnd import RandomSelection
from pymoo.operators.selection.tournament import TournamentSelection
from pymoo.optimize import minimize
from scoring import load_prepared, RESULTS
from problem import IDSProblem, GAProblem, FPR_MAX

N_FEAT = 42

# name: (algorithm, changes from the main-study setting)
CONFIGS = {
    "C_base":        ("C", {}),
    "C_tournament":  ("C", {"selection": "tournament"}),
    "C_mut0.001":    ("C", {"p_bit": 0.001}),
    "C_mut0.1":      ("C", {"p_bit": 0.1}),
    "C_mut0.3":      ("C", {"p_bit": 0.3}),
    "C_cx0.5":       ("C", {"p_cx": 0.5}),
    "C_cx1.0":       ("C", {"p_cx": 1.0}),
    "C_noelitism":   ("C", {"elitism": False}),
    "C_pop20":       ("C", {"pop": 20, "gen": 250}),          # same 5,000 evaluations
    "C_pop100":      ("C", {"pop": 100, "gen": 50}),          # same 5,000 evaluations
    "C_gen50":       ("C", {"gen": 50}),                      # half the budget
    "C_gen200":      ("C", {"gen": 200}),                     # double the budget
    "GA_mut0.001":   ("GA", {"p_bit": 0.001, "dedup": False}),
    "GA_mut0.024":   ("GA", {"p_bit": 1 / N_FEAT, "dedup": False}),   # pymoo's default 1/42
    "GA_mut0.1":     ("GA", {"p_bit": 0.1, "dedup": False}),
    "GA_mut0.3":     ("GA", {"p_bit": 0.3, "dedup": False}),
}
DEFAULTS = {"selection": "random", "p_bit": None, "p_cx": 0.9, "elitism": True, "pop": 50, "gen": 100, "dedup": True}


def recording(cls):
    """The same problem, but it remembers every evaluation (objectives and constraints) in order."""
    class Recording(cls):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.seen = []

        def _evaluate(self, x, out, *a, **k):
            super()._evaluate(x, out, *a, **k)
            self.seen.append((np.asarray(out["F"], float), np.asarray(out["G"], float)))
    return Recording


class PopLog(Callback):
    """Every generation: the whole population's objectives, constraints, feature bits, and evaluations so far."""

    def __init__(self):
        super().__init__()
        self.F, self.G, self.bits, self.evals = [], [], [], []

    def notify(self, algorithm):
        pop = algorithm.pop
        self.F.append(pop.get("F").astype(np.float64))
        self.G.append(pop.get("G").astype(np.float64))
        self.bits.append(np.array([[bool(x[f"f{i}"]) for i in range(N_FEAT)] for x in pop.get("X")]))
        self.evals.append(algorithm.evaluator.n_eval)


class NSGA2Generational(NSGA2):
    """No elitism: the children replace the parents completely (survival only orders them)."""

    def _advance(self, infills=None, **kwargs):
        if infills is None or len(infills) == 0:
            return super()._advance(infills=infills, **kwargs)
        self.pop = self.survival.do(self.problem, infills, n_survive=self.pop_size, algorithm=self,
                                    random_state=self.random_state, **kwargs)


def mating(kind, s, dedup):
    if s["selection"] == "random":
        sel = RandomSelection()                                         # what the main study used
    else:
        sel = TournamentSelection(func_comp=binary_tournament if kind == "C" else comp_by_cv_and_fitness)
    p = s["p_cx"]
    crossover = {Binary: UX(prob=p), Real: SBX(prob=p),
                 Integer: SBX(prob=p, vtype=float, repair=RoundingRepair()), Choice: UX(prob=p)}
    mutation = {Binary: BFM(prob_var=s["p_bit"]), Real: PM(),       # prob_var=None -> 1/42, the default
                Integer: PM(vtype=float, repair=RoundingRepair()), Choice: ChoiceRandomMutation()}
    return MixedVariableMating(selection=sel, crossover=crossover, mutation=mutation, eliminate_duplicates=dedup)


def run(name, seed, groups, sets, tiny):
    kind, change = CONFIGS[name]
    s = {**DEFAULTS, **change}
    if tiny:
        s["pop"], s["gen"] = 8, 3
    dedup = MixedVariableDuplicateElimination() if s["dedup"] else NoDuplicateElimination()
    if kind == "C":
        problem = recording(IDSProblem)(groups, sets, tune=True, fpr_max=FPR_MAX)
        cls = NSGA2 if s["elitism"] else NSGA2Generational
        algorithm = cls(pop_size=s["pop"], sampling=MixedVariableSampling(), mating=mating(kind, s, dedup),
                        eliminate_duplicates=dedup)
    else:
        problem = recording(GAProblem)(groups, sets)
        algorithm = GA(pop_size=s["pop"], sampling=MixedVariableSampling(), mating=mating(kind, s, dedup),
                       eliminate_duplicates=dedup)
    log = PopLog()
    minimize(problem, algorithm, ("n_gen", s["gen"]), seed=seed, callback=log)
    return {"name": name, "kind": kind, "seed": seed, "settings": s, "change": change,
            "pop_F": log.F, "pop_G": log.G, "pop_bits": log.bits, "evals_by_gen": log.evals,
            "seen_F": np.array([f for f, _ in problem.seen]), "seen_G": np.array([g for _, g in problem.seen]),
            "evals": len(problem.seen)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    parser.add_argument("--only", default=",".join(CONFIGS))
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()

    out_dir = RESULTS / ("sensitivity_tiny" if args.tiny else "sensitivity")
    out_dir.mkdir(parents=True, exist_ok=True)
    d = load_prepared()
    groups, sets = d["groups"], (d["X_fit"], d["y_fit"], d["X_val"], d["y_val"])   # validation only
    del d

    # longest runs first, so the parallel workers finish at about the same time
    names = sorted(args.only.split(","), key=lambda n: -{**DEFAULTS, **CONFIGS[n][1]}["gen"] * {**DEFAULTS, **CONFIGS[n][1]}["pop"])
    for seed in range(args.first, args.last + 1):
        for name in names:
            path = out_dir / f"{name}_seed{seed}.pkl"
            claim = path.with_suffix(".claim")
            if path.exists():
                continue
            try:
                claim.open("x").close()
            except FileExistsError:
                continue
            start = time.time()
            result = run(name, seed, groups, sets, args.tiny)
            result["seconds"] = time.time() - start
            with open(path, "wb") as f:
                pickle.dump(result, f)
            claim.unlink()
            print(f"{name:13} seed {seed}  {result['seconds'] / 60:5.1f} min  evals {result['evals']}", flush=True)
