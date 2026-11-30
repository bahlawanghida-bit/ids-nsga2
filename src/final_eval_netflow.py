"""Extension · step E.7 — choose detectors on validation only, evaluate each ONCE on the test parts.
Follows the analysis rules fixed on 2026-11-30 (notes/log.md), with the amendment of the same day: NO refit.
Every detector is the exact tree that was validated during the search (same 20,000-row fit sample, same
settings, random_state=0), so the 95% FPR bound found on validation applies to the tree that is tested.
Run it once, alone, after analysis_netflow.py.

    python src/final_eval_netflow.py                    # the real, one-time test-set evaluation
    python src/final_eval_netflow.py --dry              # code check: the validation parts stand in for the test parts
    python src/final_eval_netflow.py --dry --results results/netflow_tiny --expect 1

Which detector is tested where (every tree trained on fit samples from data/prepared_netflow.pkl):
  robust          one tree per dataset (same genes and settings) on that dataset's fit sample, tested on all four
  specialist-<ds> the tree on <ds>'s fit sample, tested on <ds>
  pooled          ONE tree on the four fit samples merged (as in the search), tested on each test part separately
  lodo-<ds>       the configuration trained on the held-out <ds>'s fit sample (never seen in the search, same data
                  as specialist-<ds>), tested on <ds> (transfer, RQ4)
"""
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import mannwhitneyu, fisher_exact
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, f1_score
from scoring import RESULTS, load_netflow, fpr_upper
from results_io import knee
from analysis_netflow import load_all, EXPECTED
from prepare_netflow import RAW, SPLITS, NAMES, clean, take, VAL, TEST

SHORT = {"NF-UNSW-NB15-v3": "unsw", "NF-ToN-IoT-v3": "ton", "NF-BoT-IoT-v3": "bot", "NF-CICIDS2018-v3": "cic"}
N_TIME = 100_000


def tested_on(setting):
    if setting in ("robust", "pooled"):
        return list(SHORT.values())
    return [setting.split("-", 1)[1]]


def tree_settings(x, ratio):
    """Genes -> scikit-learn settings; balanced normal_weight uses the training sample's attack / normal ratio
    (exactly as IDSProblem.settings during the search)."""
    if "max_depth" not in x:
        return {}                                                  # A and GA: default tree
    return dict(max_depth=int(x["max_depth"]), min_samples_leaf=int(x["min_leaf"]), criterion=str(x["criterion"]),
                class_weight={0: int(x["normal_weight"]) * ratio, 1: 1})


def metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"f1": f1_score(y, pred, zero_division=0), "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0, "fpr": fp / (fp + tn), "fpr_bound": fpr_upper(fp, fp + tn),
            "fp": int(fp), "neg": int(fp + tn)}


def holm(pvalues):
    """Holm-adjusted p-values (same order as given)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=RESULTS / "netflow")
    parser.add_argument("--expect", type=int, default=10)
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    out_dir = args.results / "dry" if args.dry else args.results
    out_dir.mkdir(parents=True, exist_ok=True)
    EVAL = VAL if args.dry else TEST                               # --dry: validation stands in for the test parts

    prepared = load_netflow()
    feats = prepared["features"]
    runs = load_all(args.results)
    for setting, methods in EXPECTED.items():
        for m in methods:
            assert len(runs[setting].get(m, [])) == args.expect, f"{setting} {m}: incomplete"

    # 1. Choose on validation only (knee and best F1 of each front; the GA's single best)
    picks = []
    for setting, methods in EXPECTED.items():
        for m in methods:
            for r in runs[setting][m]:
                F = r["F"]
                if m == "GA":
                    choices = [("best", 0)]
                elif len(F) == 0:
                    continue
                else:
                    choices = [("knee", knee(F)), ("best F1", int(np.argmin(F[:, 0])))]
                for pick, i in choices:
                    if i is not None:
                        picks.append({"setting": setting, "method": m, "pick": pick, "seed": r["seed"],
                                      "x": r["X"][i], "val_f1": 1 - F[i, 0], "val_fpr": float(r["fpr"][i])})
    print(f"{len(picks)} detectors chosen on validation")

    # 2. The training data of the validated trees: each dataset's 20,000-row fit sample (pooled: all four merged,
    #    in the runner's order). No refit.
    fitset = {SHORT[n]: (ds["X_fit"], ds["y_fit"]) for n, ds in prepared["datasets"].items()}
    valset = {SHORT[n]: (ds["X_val"], ds["y_val"]) for n, ds in prepared["datasets"].items()}
    pooled_X = np.vstack([fitset[k][0] for k in fitset])
    pooled_y = np.concatenate([fitset[k][1] for k in fitset])
    labels, parts = {}, {}
    for name in NAMES:
        labels[name] = pq.read_table(RAW / f"{name}.parquet", columns=["Label"]).column(0).to_numpy()
        parts[name] = np.load(SPLITS / f"{name}.npy")

    def fit(p, ds):
        """The tree for pick p, as it is tested on dataset ds: the tree the search validated."""
        on = [i for i in range(len(feats)) if p["x"][f"f{i}"]]
        X, y = (pooled_X, pooled_y) if p["setting"] == "pooled" else fitset[ds]
        settings = tree_settings(p["x"], float(np.sum(y == 1) / np.sum(y == 0)))
        return on, settings, DecisionTreeClassifier(random_state=0, **settings).fit(X[:, on], y)

    # Check: the rebuilt trees reproduce the validation F1 the search recorded (worst case over the datasets the
    # search used; lodo excluded, its held-out dataset was not in the search)
    worst = 0.0
    for p in picks:
        if p["setting"].startswith("lodo"):
            continue
        if p["setting"] == "pooled":
            Xv = np.vstack([valset[k][0] for k in valset]); yv = np.concatenate([valset[k][1] for k in valset])
            on, _, tree = fit(p, "unsw")                          # pooled: one tree, whatever the dataset
            f1s = [f1_score(yv, tree.predict(Xv[:, on]), zero_division=0)]
        else:
            used = tested_on(p["setting"])
            f1s = []
            for k in used:
                on, _, tree = fit(p, k)
                f1s.append(f1_score(valset[k][1], tree.predict(valset[k][0][:, on]), zero_division=0))
        worst = max(worst, abs(min(f1s) - p["val_f1"]))
    print(f"rebuilt trees reproduce the search's validation F1: largest difference {worst:.2e}")
    assert worst < 1e-9, "a rebuilt tree differs from the validated one"

    # 3. Evaluate once, dataset by dataset (only one test part in memory at a time)
    rows = []
    for name in NAMES:
        ds = SHORT[name]
        rows_here = [p for p in picks if ds in tested_on(p["setting"])]
        idx = np.flatnonzero(parts[name] == EVAL)
        if args.dry:                                               # code check only: keep it light
            idx = np.sort(np.random.default_rng(0).choice(idx, size=min(200_000, len(idx)), replace=False))
        X_eval = clean(take(RAW / f"{name}.parquet", feats, idx))[feats].to_numpy(dtype=np.float32)
        y_eval = labels[name][idx]
        t_idx = np.sort(np.random.default_rng(0).choice(len(idx), size=min(N_TIME, len(idx)), replace=False))
        print(f"{name}: {len(idx):,} {'validation' if args.dry else 'test'} rows, {len(rows_here)} detectors", flush=True)
        for p in rows_here:
            on, settings, tree = fit(p, ds)
            pred = tree.predict(np.ascontiguousarray(X_eval[:, on]))
            Xt = np.ascontiguousarray(X_eval[t_idx][:, on])
            times = []
            for _ in range(10):                                    # median of 10 predictions of the timing sample
                start = time.perf_counter()
                tree.predict(Xt)
                times.append(time.perf_counter() - start)
            rows.append({"setting": p["setting"], "method": p["method"], "pick": p["pick"], "seed": p["seed"],
                         "dataset": ds, "features": len(on),
                         **{f"test_{k}": v for k, v in metrics(y_eval, pred).items()},
                         "test_us": float(np.median(times)) * 1e6 / len(t_idx),
                         "val_f1": p["val_f1"], "val_fpr": p["val_fpr"],
                         "max_depth": settings.get("max_depth"), "min_leaf": settings.get("min_samples_leaf"),
                         "criterion": settings.get("criterion"),
                         "normal_weight": p["x"].get("normal_weight"), "genes": " ".join(map(str, on))})
        del X_eval
    raw = pd.DataFrame(rows)
    raw.to_csv(out_dir / "test_eval_runs.csv", index=False)
    head = "DRY RUN (validation parts as stand-in)\n" if args.dry else ""

    # Table: mean ± std per setting, method, pick and dataset
    def ms(v):
        return f"{v.mean():.4f} ± {v.std(ddof=1):.4f}" if len(v) > 1 else f"{v.iloc[0]:.4f}"
    table = (raw.groupby(["setting", "method", "pick", "dataset"], sort=False)
             .apply(lambda g: pd.Series({"n": len(g), "test FPR <= 1%": f"{int((g.test_fpr <= 0.01).sum())} of {len(g)}",
                                         "f1": ms(g.test_f1), "precision": ms(g.test_precision),
                                         "recall": ms(g.test_recall), "fpr": ms(g.test_fpr),
                                         "fpr bound": ms(g.test_fpr_bound), "features": ms(g.features),
                                         "µs": ms(g.test_us)}), include_groups=False).reset_index())
    table.to_csv(out_dir / "table1_test_netflow.csv", index=False)
    print(head + table.to_string(index=False))

    knees = raw[(raw.method == "C") & (raw.pick == "knee")]
    rob = knees[knees.setting == "robust"]
    summary = {}

    # Success criterion: robust C knee, seeds with test FPR <= 1% on each dataset
    success = {ds: f"{int((g.test_fpr <= 0.01).sum())} of {len(g)}" for ds, g in rob.groupby("dataset")}
    summary["success_robust_C_knee"] = success
    print("\nSuccess criterion (robust C knee, seeds with test FPR <= 1%):", success)

    # RQ2: price of robustness, robust vs specialist C knee, per dataset; two-sided Mann-Whitney U, Holm
    rq2 = []
    for ds in SHORT.values():
        a = rob[rob.dataset == ds].test_f1.to_numpy()
        b = knees[knees.setting == f"specialist-{ds}"].test_f1.to_numpy()
        if len(a) and len(b):
            rq2.append({"dataset": ds, "robust F1 median": np.median(a), "specialist F1 median": np.median(b),
                        "gap (specialist - robust)": np.median(b) - np.median(a),
                        "p": mannwhitneyu(b, a, alternative="two-sided").pvalue})
    rq2 = pd.DataFrame(rq2)
    if len(rq2):
        rq2["p Holm"] = holm(rq2.p)
    rq2.to_csv(out_dir / "rq2_price_of_robustness.csv", index=False)
    print("\nRQ2 price of robustness:\n", rq2.round(4).to_string(index=False))

    # RQ3: robust vs pooled C knee, seeds with test FPR <= 1% on ALL four datasets; one-sided Fisher exact
    def all_four(g):
        per_seed = g.groupby("seed").apply(lambda s: bool(len(s) == 4 and (s.test_fpr <= 0.01).all()),
                                           include_groups=False)
        return int(per_seed.sum()), len(per_seed)
    rk, rn = all_four(rob)
    pk, pn = all_four(knees[knees.setting == "pooled"])
    rq3_p = fisher_exact([[rk, rn - rk], [pk, pn - pk]], alternative="greater").pvalue if rn and pn else float("nan")
    summary["rq3"] = {"robust": f"{rk} of {rn}", "pooled": f"{pk} of {pn}", "p_fisher_one_sided": float(rq3_p)}
    print(f"\nRQ3 test FPR <= 1% on all four datasets: robust {rk} of {rn}, pooled {pk} of {pn}, "
          f"one-sided Fisher p = {rq3_p:.4f}")

    # RQ4: transfer, leave-one-dataset-out C knee vs specialist C knee on the held-out dataset (descriptive)
    rq4 = []
    for ds in SHORT.values():
        for setting in (f"lodo-{ds}", f"specialist-{ds}"):
            g = knees[(knees.setting == setting) & (knees.dataset == ds)]
            if len(g):
                rq4.append({"dataset": ds, "setting": setting, "F1 median": g.test_f1.median(),
                            "FPR median": g.test_fpr.median(), "test FPR <= 1%": f"{int((g.test_fpr <= 0.01).sum())} of {len(g)}"})
    rq4 = pd.DataFrame(rq4)
    rq4.to_csv(out_dir / "rq4_transfer.csv", index=False)
    print("\nRQ4 transfer (held-out dataset):\n", rq4.round(4).to_string(index=False))

    # The validation-test gap in false alarms (validation FPR = the 95% bound on the worst dataset)
    gap = raw.assign(ratio=raw.test_fpr / raw.val_fpr.where(raw.val_fpr > 0))
    gap = gap.groupby(["setting", "method", "pick", "dataset"], sort=False).agg(
        val_fpr=("val_fpr", "mean"), test_fpr=("test_fpr", "mean"), ratio_median=("ratio", "median"))
    gap.to_csv(out_dir / "val_test_gap_netflow.csv")
    pd.Series(summary).to_json(out_dir / "final_eval_summary.json", indent=2)
