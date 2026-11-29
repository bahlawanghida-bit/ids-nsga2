"""Post hoc (added 2026-11-26) — analysis of src/sensitivity.py runs. VALIDATION ONLY; the test set is not used.

Outputs
  results/sensitivity_table.csv    one-at-a-time table for method C (final hypervolume etc.)
  results/sensitivity_ga.csv       mutation-rate table for the single-objective GA
  results/sensitivity.json         every number quoted in the notes
  figures/sens_perf_C.png          best and average per generation, method C (lecturer point 9)
  figures/sens_perf_GA.png         best and average fitness per generation, single-objective GA (point 9)
  figures/sens_mutation_GA.png     mutation rate: stuck vs better optimum, with diversity (point 6)
  figures/sens_oat_C.png           one-at-a-time sensitivity of C (point 8)

Hypervolume uses the MAIN STUDY's normalization (results/analysis.json), so C_base is comparable to 1.123.
"""
import json
import pickle
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pymoo.indicators.hv import HV
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from scoring import RESULTS, FIGURES
from sensitivity import CONFIGS

TINY = "--tiny" in sys.argv                                         # dry run: read and write under results/sensitivity_tiny/
FOLDER = RESULTS / ("sensitivity_tiny" if TINY else "sensitivity")
norm = json.load(open(RESULTS / "analysis.json"))["normalization"]
lo, hi, REF = np.array(norm["lo"]), np.array(norm["hi"]), norm["ref"]
span = np.where(hi > lo, hi - lo, 1.0)
hv = HV(ref_point=np.full(3, REF))


def hv_of(F):
    if len(F) == 0:
        return 0.0
    Z = (np.asarray(F) - lo) / span
    Z = Z[np.all(Z < REF, axis=1)]
    return float(hv(Z)) if len(Z) else 0.0


hv2 = HV(ref_point=np.full(2, REF))


def hv2_of(F):
    """Hypervolume on error and feature count only: does not depend on how fast the laptop was."""
    if len(F) == 0:
        return 0.0
    Z = ((np.asarray(F) - lo) / span)[:, :2]
    Z = Z[np.all(Z < REF, axis=1)]
    return float(hv2(Z)) if len(Z) else 0.0


def feasible_front(F, G):
    ok = np.all(G <= 0, axis=1)
    F = F[ok]
    if len(F) == 0:
        return F
    return F[NonDominatedSorting().do(F, only_non_dominated_front=True)]


def unique_rows(B):
    return len({b.tobytes() for b in B})


def mean_hamming(B):
    B = B.astype(np.int8)
    n = len(B)
    d = (B[:, None, :] != B[None, :, :]).sum(axis=2)
    return float(d.sum() / (n * (n - 1))) if n > 1 else 0.0


runs = {}
for p in sorted(FOLDER.glob("*_seed*.pkl")):
    with open(p, "rb") as f:
        r = pickle.load(f)
    runs.setdefault(r["name"], []).append(r)
for v in runs.values():
    v.sort(key=lambda r: r["seed"])
missing = [n for n in CONFIGS if n not in runs]
print("runs per config:", {n: len(v) for n, v in runs.items()}, "missing:", missing)
fig_dir = FOLDER if TINY else FIGURES
OUT = FOLDER if TINY else RESULTS
out = {"note": "post hoc, exploratory, validation set only; HV uses the main study's normalization"}


# ---------- method C: per-run summaries ----------
def c_summary(r):
    F_last, G_last = r["pop_F"][-1], r["pop_G"][-1]
    final = feasible_front(F_last, G_last)                                    # what the algorithm returns
    archive = feasible_front(r["seen_F"], r["seen_G"])                       # best of everything evaluated
    feas = np.all(G_last <= 0, axis=1)
    return {"hv_final": hv_of(final), "hv_archive": hv_of(archive), "hv2_final": hv2_of(final),
            "best_f1": float(1 - F_last[feas, 0].min()) if feas.any() else 0.0,
            "avg_f1": float(1 - F_last[:, 0].mean()),
            "feasible_share": float(feas.mean()),
            "unique": unique_rows(r["pop_bits"][-1]), "hamming": mean_hamming(r["pop_bits"][-1]),
            "evals": r["evals"], "minutes": r["seconds"] / 60}


def c_curves(r):
    """Per generation: best feasible F1, population average F1, HV of the population's feasible front."""
    best, avg, hvs, nf = [], [], [], []
    for F, G in zip(r["pop_F"], r["pop_G"]):
        feas = np.all(G <= 0, axis=1)
        best.append(1 - F[feas, 0].min() if feas.any() else np.nan)
        avg.append(1 - F[:, 0].mean())
        hvs.append(hv_of(feasible_front(F, G)))
        nf.append(F[:, 1].mean())
    return np.array(best), np.array(avg), np.array(hvs), np.array(nf)


LABEL = {"C_base": ("main setting", "random selection, p_bit 1/42, p_cx 0.9, (μ+λ), pop 50, 100 gen"),
         "C_tournament": ("selection", "binary tournament"), "C_mut0.001": ("mutation p_bit", "0.001"),
         "C_mut0.1": ("mutation p_bit", "0.1"), "C_mut0.3": ("mutation p_bit", "0.3"),
         "C_cx0.5": ("crossover prob", "0.5"), "C_cx1.0": ("crossover prob", "1.0"),
         "C_noelitism": ("insertion", "full replacement, no elitism"),
         "C_pop20": ("population", "20 × 250 gen (same budget)"), "C_pop100": ("population", "100 × 50 gen (same budget)"),
         "C_gen50": ("generations", "50 (half budget)"), "C_gen200": ("generations", "200 (double budget)")}

rows, c_names = [], [n for n in CONFIGS if n.startswith("C_") and n in runs]
summ = {n: [c_summary(r) for r in runs[n]] for n in c_names}
base_hv = np.mean([s["hv_final"] for s in summ.get("C_base", [])]) if "C_base" in summ else np.nan
for n in c_names:
    s = pd.DataFrame(summ[n])
    rows.append({"config": n, "parameter": LABEL[n][0], "value": LABEL[n][1], "seeds": len(s),
                 "HV final mean": s.hv_final.mean(), "HV final std": s.hv_final.std(ddof=1) if len(s) > 1 else np.nan,
                 "delta vs base": s.hv_final.mean() - base_hv, "HV archive mean": s.hv_archive.mean(),
                 "HV no-time mean": s.hv2_final.mean(),
                 "best F1 mean": s.best_f1.mean(), "avg F1 mean": s.avg_f1.mean(),
                 "feasible share": s.feasible_share.mean(), "unique genotypes": s.unique.mean(),
                 "mean Hamming": s.hamming.mean(), "evals": int(s.evals.mean()), "minutes": s.minutes.mean()})
table = pd.DataFrame(rows)
table.to_csv(OUT / "sensitivity_table.csv", index=False)
print(table[["config", "seeds", "HV final mean", "HV final std", "delta vs base", "HV no-time mean",
             "best F1 mean", "unique genotypes"]].round(4).to_string(index=False))
out["C"] = {n: {k: [float(s[k]) for s in summ[n]] for k in summ[n][0]} for n in c_names}

# ---------- point 9: best and average per generation, method C ----------
if "C_base" in runs:
    cur = [c_curves(r) for r in runs["C_base"]]
    best, avg, hvs, nf = (np.array([c[i] for c in cur]) for i in range(4))
    gens = np.arange(1, best.shape[1] + 1)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    ax = axes[0]
    ax.plot(gens, np.nanmean(best, axis=0), color="teal", label="best F1 (feasible, FPR ≤ 1%)")
    ax.plot(gens, avg.mean(axis=0), color="teal", ls="--", label="average F1 of the population")
    ax.fill_between(gens, np.nanmin(best, axis=0), np.nanmax(best, axis=0), color="teal", alpha=0.15)
    ax.fill_between(gens, avg.min(axis=0), avg.max(axis=0), color="teal", alpha=0.08)
    ax.set_xlabel("Generation"); ax.set_ylabel("F1 (validation)"); ax.legend(fontsize=8, loc="center right")
    ax.set_title("Method C: best and average F1")
    ax = axes[1]
    ax.plot(gens, hvs.mean(axis=0), color="purple", label="hypervolume of the population's front")
    ax.fill_between(gens, hvs.min(axis=0), hvs.max(axis=0), color="purple", alpha=0.15)
    ax.set_xlabel("Generation"); ax.set_ylabel("Hypervolume (main-study normalization)")
    ax.set_title("Method C: quality of the whole front"); ax.legend(fontsize=8, loc="lower right")
    ax = axes[2]
    ax.plot(gens, nf.mean(axis=0), color="#d98c2b", label="average features per detector")
    ax.fill_between(gens, nf.min(axis=0), nf.max(axis=0), color="#d98c2b", alpha=0.15)
    ax.set_xlabel("Generation"); ax.set_ylabel("Features kept (of 42)")
    ax.set_title("Why the average F1 falls: smaller detectors"); ax.legend(fontsize=8, loc="upper right")
    fig.suptitle(f"Method C, main setting, mean of {len(cur)} seeds (band = min to max). Validation set.", fontsize=9)
    fig.tight_layout(); fig.savefig(fig_dir / "sens_perf_C.png", dpi=200); plt.close(fig)
    # stopping-rule add-on (point 7): when would |HV_t - HV_t-1| < eps for 10 generations in a row have stopped?
    stop = {}
    for eps in (0.01, 0.005, 0.001):
        gs = []
        for h in hvs:
            d = np.abs(np.diff(h)) < eps
            g = next((i + 10 + 1 for i in range(len(d) - 9) if d[i:i + 10].all()), None)
            gs.append(g)
        stop[str(eps)] = gs
    out["C_base_curves"] = {"best_f1_mean": np.nanmean(best, axis=0).tolist(), "avg_f1_mean": avg.mean(axis=0).tolist(),
                            "hv_mean": hvs.mean(axis=0).tolist(), "avg_features_mean": nf.mean(axis=0).tolist(), "stop_generation_hv_eps_10gens": stop}
    print("stopping rule |HV_t-HV_t-1|<eps for 10 gens, generation per seed:", stop)

# ---------- single-objective GA: points 6 and 9 ----------
def ga_curves(r):
    best, avg, uniq = [], [], []
    for F, B in zip(r["pop_F"], r["pop_bits"]):
        f = F[:, 0][F[:, 0] < 1e5]                                           # skip empty (infeasible) chromosomes
        best.append(f.min()); avg.append(f.mean()); uniq.append(unique_rows(B))
    return np.array(best), np.array(avg), np.array(uniq)


ga_names = [n for n in CONFIGS if n.startswith("GA_") and n in runs]
if ga_names:
    curves = {n: [ga_curves(r) for r in runs[n]] for n in ga_names}
    overall_best = min(c[0].min() for n in ga_names for c in curves[n])
    ga_rows = []
    for n in ga_names:
        fb = np.array([c[0][-1] for c in curves[n]]); fa = np.array([c[1][-1] for c in curves[n]])
        un = np.array([c[2][-1] for c in curves[n]])
        conv = []                                                            # first generation with average ≈ best
        for c in curves[n]:
            close = np.where(c[1] - c[0] < 1e-4)[0]
            conv.append(int(close[0]) + 1 if len(close) else None)
        ga_rows.append({"config": n, "p_bit": CONFIGS[n][1]["p_bit"], "seeds": len(fb),
                        "final best mean": fb.mean(), "final best std": fb.std(ddof=1) if len(fb) > 1 else np.nan,
                        "final average mean": fa.mean(), "gap best-to-overall-best": fb.mean() - overall_best,
                        "unique genotypes at end": un.mean(),
                        "generation average=best": conv})
    ga_table = pd.DataFrame(ga_rows)
    ga_table.to_csv(OUT / "sensitivity_ga.csv", index=False)
    print(ga_table.round(5).to_string(index=False))
    out["GA"] = {"overall_best_weighted_fitness": float(overall_best),
                 "rows": json.loads(ga_table.to_json(orient="records"))}

    colors = dict(zip(ga_names, ["#c44d68", "#3a9370", "#8a73c8", "#d98c2b"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for n in ga_names:
        b = np.array([c[0] for c in curves[n]]).mean(axis=0)
        a = np.array([c[1] for c in curves[n]]).mean(axis=0)
        u = np.array([c[2] for c in curves[n]]).mean(axis=0)
        g = np.arange(1, len(b) + 1)
        rate = CONFIGS[n][1]["p_bit"]
        lab = f"p_bit = {rate:.3g}" + (" (default 1/42)" if abs(rate - 1 / 42) < 1e-9 else "")
        axes[0].plot(g, b, color=colors[n], label=lab)
        axes[0].plot(g, a, color=colors[n], ls="--", lw=1)
        axes[1].plot(g, u, color=colors[n], label=lab)
    axes[0].axhline(overall_best, color="black", lw=0.8, ls=":", label="best found in any run")
    axes[0].set_xlabel("Generation"); axes[0].set_ylabel("Weighted fitness (lower = better)")
    axes[0].set_title("Best (solid) and average (dashed) fitness")
    axes[1].set_xlabel("Generation"); axes[1].set_ylabel("Distinct chromosomes (of 50)")
    axes[1].set_title("Diversity: how many different chromosomes")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8.5, frameon=False)
    fig.suptitle(f"Single-objective GA, mutation rate per feature bit, mean of {len(curves[ga_names[0]])} seeds. "
                 "Duplicate elimination off. Validation set.", fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(fig_dir / "sens_mutation_GA.png", dpi=200); plt.close(fig)

    if "GA_mut0.024" in curves:
        cs = curves["GA_mut0.024"]
        b = np.array([c[0] for c in cs]); a = np.array([c[1] for c in cs]); g = np.arange(1, b.shape[1] + 1)
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.plot(g, b.mean(axis=0), color="#3a9370", label="best fitness")
        ax.plot(g, a.mean(axis=0), color="#3a9370", ls="--", label="average fitness")
        ax.fill_between(g, b.min(axis=0), b.max(axis=0), color="#3a9370", alpha=0.15)
        ax.fill_between(g, a.min(axis=0), a.max(axis=0), color="#3a9370", alpha=0.08)
        ax.set_xlabel("Generation"); ax.set_ylabel("Weighted fitness (lower = better)")
        ax.set_title(f"Single-objective GA, p_bit = 1/42, mean of {len(cs)} seeds"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(fig_dir / "sens_perf_GA.png", dpi=200); plt.close(fig)

# ---------- point 8: one-at-a-time sensitivity of C ----------
if c_names:
    order = [n for n in LABEL if n in summ][::-1]                      # main setting on top
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for i, n in enumerate(order):
        v = [s["hv_final"] for s in summ[n]]
        ax.scatter(v, [i] * len(v), color="#8a73c8", s=24, zorder=3)
        ax.scatter(np.mean(v), i, color="#c44d68", marker="|", s=420, zorder=4)
    if not np.isnan(base_hv):
        ax.axvline(base_hv, color="grey", ls="--", lw=1, label="main setting, mean")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(["main setting" if n == "C_base" else f"{LABEL[n][0]}: {LABEL[n][1]}" for n in order], fontsize=8.5)
    ax.set_xlabel("Final hypervolume (validation; higher = better)")
    ax.set_title("Method C, one parameter changed at a time (dots = seeds, bar = mean)", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(fig_dir / "sens_oat_C.png", dpi=200); plt.close(fig)

with open(OUT / "sensitivity.json", "w") as f:
    json.dump(out, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("saved tables, json and figures")
