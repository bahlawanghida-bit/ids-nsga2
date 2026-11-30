"""Extension · step E.6 — validation only, following the analysis rules fixed on 2026-11-30 (notes/log.md):
feasibility of every setting, robust hypervolume of B and C with the one-sided Mann-Whitney U test and A12 (RQ1),
convergence of robust C, the robust fronts, and which features robust C keeps.

    python src/analysis_netflow.py                                          # the 130 main runs
    python src/analysis_netflow.py --results results/netflow_tiny --expect 1   # code check on the dry run
"""
import argparse
import json
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from pymoo.indicators.hv import HV
from scoring import RESULTS, FIGURES, load_netflow
from problem import FPR_MAX

EXPECTED = {"robust": ["A", "B", "C", "GA"], "pooled": ["C"],
            **{f"{kind}-{ds}": ["C"] for kind in ("specialist", "lodo") for ds in ("unsw", "ton", "bot", "cic")}}


def load_all(root):
    """{setting: {method: [run dicts sorted by seed]}}"""
    out = {}
    for setting in EXPECTED:
        runs = {}
        for p in sorted((root / setting).glob("*_seed*.pkl")):
            with open(p, "rb") as f:
                r = pickle.load(f)
            runs.setdefault(r["method"], []).append(r)
        out[setting] = {m: sorted(v, key=lambda r: r["seed"]) for m, v in runs.items()}
    return out


def feasible(r):
    """At least one final solution with the constrained FPR (95% bound, worst dataset) <= 1%."""
    return bool(len(r["fpr"]) and r["fpr"].min() <= FPR_MAX + 1e-12)


def usable(r):
    """... and with worst-case F1 >= 0.5 (the selection rule's threshold)."""
    return bool(len(r["F"]) and np.any((r["fpr"] <= FPR_MAX + 1e-12) & (1 - r["F"][:, 0] >= 0.5)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=RESULTS / "netflow")
    parser.add_argument("--expect", type=int, default=10)
    args = parser.parse_args()
    out_dir = args.results
    fig_dir = FIGURES / "netflow" if args.results == RESULTS / "netflow" else args.results
    fig_dir.mkdir(parents=True, exist_ok=True)

    runs = load_all(args.results)
    for setting, methods in EXPECTED.items():                     # never analyse incomplete results
        for m in methods:
            rs = runs[setting].get(m, [])
            assert len(rs) == args.expect, f"{setting} {m}: {len(rs)} runs, expected {args.expect}"
            assert all(r["evals"] == r["budget"] for r in rs), f"{setting} {m}: a run did not use exactly its budget"

    # Feasibility of every setting and method
    rows = []
    for setting, methods in EXPECTED.items():
        for m in methods:
            rs = runs[setting][m]
            rows.append({"setting": setting, "method": m,
                         "feasible runs": f"{sum(map(feasible, rs))} of {len(rs)}",
                         "feasible, worst-case F1 >= 0.5": f"{sum(map(usable, rs))} of {len(rs)}",
                         "lowest constrained FPR": round(float(min(r["fpr"].min() if len(r["fpr"])
                                                                   else r.get("best_fpr_reached", np.nan) for r in rs)), 4),
                         "best worst-case F1": round(float(max((1 - r["F"][:, 0]).max() for r in rs if len(r["F"]))), 4),
                         "front size, mean": round(float(np.mean([len(r["F"]) for r in rs])), 1),
                         "minutes, mean": round(float(np.mean([r["seconds"] / 60 for r in rs])), 1)})
    feas = pd.DataFrame(rows)
    feas.to_csv(out_dir / "feasibility.csv", index=False)
    print(feas.to_string(index=False))

    # RQ1 — robust hypervolume: ONE normalization over all robust B and C fronts, reference 1.1, empty front -> 0
    REF = 1.1
    robust = runs["robust"]
    every = np.vstack([r["F"] for m in "BC" for r in robust[m] if len(r["F"])])
    lo, hi = every.min(axis=0), every.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    hv = HV(ref_point=np.full(3, REF))

    def hv_of(F):
        if len(F) == 0:
            return 0.0
        Z = (np.asarray(F) - lo) / span
        Z = Z[np.all(Z < REF, axis=1)]                             # points past the reference add nothing
        return float(hv(Z)) if len(Z) else 0.0

    HVs = {m: np.array([hv_of(r["F"]) for r in robust[m]]) for m in "BC"}
    test = mannwhitneyu(HVs["C"], HVs["B"], alternative="greater")
    a12 = test.statistic / (len(HVs["C"]) * len(HVs["B"]))
    wins = int(sum(c > b for c, b in zip(HVs["C"], HVs["B"])))
    sentence = (f"Robust setting: C's hypervolume was higher than B's in {wins} of {len(HVs['C'])} runs "
                f"(one-sided Mann-Whitney U = {test.statistic:.0f}, p = {test.pvalue:.4f}, A12 = {a12:.2f}).")
    print("\n" + sentence)
    table2 = pd.DataFrame([{"method": m, "HV mean": HVs[m].mean(), "HV std": HVs[m].std(ddof=1) if len(HVs[m]) > 1 else 0,
                            "HV median": np.median(HVs[m])} for m in "BC"])
    table2.to_csv(out_dir / "table2_hypervolume_robust.csv", index=False)
    print(table2.round(4).to_string(index=False))

    # Convergence of robust C, with robust B's final mean hypervolume as a line
    curves = np.array([[hv_of(F) for F in r["history"]] for r in robust["C"]])
    evals = np.array(robust["C"][0]["history_evals"])
    mean = curves.mean(axis=0)
    std = curves.std(axis=0, ddof=1) if len(curves) > 1 else np.zeros_like(mean)
    b_mean = HVs["B"].mean()
    reach = np.where(mean >= b_mean)[0]
    cross = None if len(reach) == 0 else {"generation": int(reach[0]) + 1, "evaluations": int(evals[reach[0]])}
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(evals, mean, color="#9b5de5", label=f"C (joint), mean of {len(curves)} runs")
    ax.fill_between(evals, mean - std, mean + std, color="#9b5de5", alpha=0.2, label="C, ±1 std")
    ax.axhline(b_mean, color="#e07a9a", ls="--", label="B (sequential), final mean")
    if cross:
        ax.axvline(cross["evaluations"], color="grey", ls=":", lw=1)
    ax.set_xlabel("Evaluations")
    ax.set_ylabel("Hypervolume (normalized)")
    ax.set_title("Robust setting: convergence of the joint method")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_convergence_robust.png", dpi=200)

    # Robust fronts of B and C (run with hypervolume closest to the median), GA and A best points as markers
    median_run = {m: int(np.argmin(np.abs(HVs[m] - np.median(HVs[m])))) for m in "BC"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (j, xlabel, scale) in zip(axes, [(1, "Features kept", 1), (2, "Mean inference time (µs per connection)", 1000)]):
        for m, color, label in [("B", "#e07a9a", "B (sequential)"), ("C", "#9b5de5", "C (joint)")]:
            F = robust[m][median_run[m]]["F"]
            F = F[1 - F[:, 0] >= 0.5]
            ax.scatter(F[:, j] * scale, 1 - F[:, 0], color=color, s=22, label=f"{label}, FPR bound ≤ 1%", zorder=3)
        ga = np.vstack([r["F"] for r in robust["GA"]])
        ax.scatter(ga[:, j] * scale, 1 - ga[:, 0], marker="+", color="black", s=40, label="GA (no FPR limit)")
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("Worst-case F1 on validation")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.suptitle("Robust setting: fronts of B and C (median-hypervolume run); F1 < 0.5 not shown")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_fronts_robust.png", dpi=200)

    # Which features the robust C fronts keep (solutions with worst-case F1 >= 0.5, pooled over runs)
    names = load_netflow()["features"]
    genes = [[i for i in range(len(names)) if x[f"f{i}"]]
             for r in robust["C"] for F, x in zip(r["F"], r["X"]) if 1 - F[0] >= 0.5]
    freq = pd.Series(0.0, index=names)
    for g in genes:
        freq.iloc[g] += 1
    freq = (freq / max(len(genes), 1)).sort_values(ascending=False).rename("share of robust-C front solutions")
    freq.to_csv(out_dir / "feature_frequency_robust_C.csv")
    print("\nFeatures most often kept by robust C:\n", freq.head(10).round(3).to_string())

    json.dump({"sentence": sentence, "U": float(test.statistic), "p": float(test.pvalue), "A12": float(a12),
               "wins": wins, "HV": {m: v.tolist() for m, v in HVs.items()},
               "normalization": {"lo": lo.tolist(), "hi": hi.tolist(), "ref": REF},
               "convergence_reaches_B": cross, "B_final_mean_HV": float(b_mean), "C_mean_HV_by_generation": mean.tolist(),
               "median_run_seed": {m: robust[m][median_run[m]]["seed"] for m in "BC"},
               "robust_C_front_solutions": len(genes), "top_features_robust_C": freq.head(10).round(3).to_dict(),
               "feasibility": feas.to_dict(orient="records")},
              open(out_dir / "analysis.json", "w"), indent=2)
