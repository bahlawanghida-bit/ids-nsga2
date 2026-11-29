"""Extension · step E.2 — health checks on the four NetFlow v3 datasets. Reads the Parquet files, changes nothing.

The same five checks as Day 2 (label leak, identifier leaks, duplicates, conflicts, unseen values), adapted to
NetFlow, plus one new check for the pre-registered time split. Usage: python src/health_checks_netflow.py [NAME ...]
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import balanced_accuracy_score

RAW = Path(__file__).resolve().parent.parent / "data" / "raw" / "netflow_v3"
NAMES = ["NF-UNSW-NB15-v3", "NF-ToN-IoT-v3", "NF-BoT-IoT-v3", "NF-CICIDS2018-v3"]
IP = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR"]
TIME = ["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"]
LABELS = ["Label", "Attack"]
SAMPLE = 200_000                     # rows to fit and rows to score in the single-column leak test


def check(name):
    pf = pq.ParquetFile(RAW / f"{name}.parquet")
    cols = pf.schema_arrow.names
    feats = [c for c in cols if c not in IP + TIME + LABELS]         # 49 candidate model features
    n = pf.metadata.num_rows
    print(f"\n=== {name}: {n:,} rows, {len(feats)} candidate features (53 minus 2 IPs, 2 timestamps)")

    # Pass over the file in batches: label leak, bad values, and one 64-bit hash per row of the 49 features
    hashes, bad, mismatch = [], {}, 0
    for b in pf.iter_batches(batch_size=2_000_000, columns=feats + LABELS):
        df = b.to_pandas()
        mismatch += int(((df["Attack"] == "Benign") != (df["Label"] == 0)).sum())
        X = df[feats]
        for c, k in (("missing", X.isna().sum()), ("infinite", np.isinf(X).sum()), ("negative", (X < 0).sum())):
            for col, v in k[k > 0].items():
                bad[(c, col)] = bad.get((c, col), 0) + int(v)
        hashes.append(pd.util.hash_pandas_object(X, index=False).to_numpy())
    h = np.concatenate(hashes)
    meta = pq.read_table(RAW / f"{name}.parquet", columns=TIME[:1] + LABELS).to_pandas()
    y, t, cat = meta["Label"].to_numpy(), meta[TIME[0]].to_numpy(), meta["Attack"].to_numpy()

    # 1. Label leak
    print(f"1. Attack == 'Benign' exactly when Label == 0: {mismatch == 0} ({mismatch:,} mismatches) -> drop Attack")

    # 2. Bad values
    print("2. missing / infinite / negative values:", "none" if not bad else "")
    for (kind, col), v in sorted(bad.items()):
        print(f"     {kind:8s} {col}: {v:,}")

    # 3. Duplicates (49 features + label) and 4. conflicts (same 49 features, different labels)
    key = pd.DataFrame({"h": h, "y": y})
    dup = int(key.duplicated().sum())
    per_h = key.groupby("h")["y"].agg(["nunique", "size"])
    conf = per_h[per_h["nunique"] > 1]
    print(f"3. duplicate rows: {dup:,} ({dup / n:.1%}); unique rows left {n - dup:,}")
    print(f"4. feature patterns with both labels: {len(conf):,}, covering {int(conf['size'].sum()):,} rows "
          f"({conf['size'].sum() / n:.2%})")

    # 5. Identifier leaks: how well does ONE column alone separate normal from attack?
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(n, size=min(2 * SAMPLE, n), replace=False))
    fit_mask = rng.permutation(len(idx)) < len(idx) // 2              # half fits the tree, half scores it
    sample = pd.DataFrame({c: pq.read_table(RAW / f"{name}.parquet", columns=[c]).column(0).take(idx).to_numpy()
                           for c in feats + TIME[:1] + IP + ["Label"]})   # one column at a time: low memory
    ys = sample["Label"].to_numpy()
    scores = {}
    for c in feats + TIME[:1]:
        x = sample[[c]].to_numpy(dtype=float, copy=True)
        x[~np.isfinite(x) | (np.abs(x) > 3e38)] = np.nan            # trees handle NaN, not inf (check 2)
        tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(x[fit_mask], ys[fit_mask])
        scores[c] = balanced_accuracy_score(ys[~fit_mask], tree.predict(x[~fit_mask]))
    for c in IP:                                                     # IPs are text: majority label per address
        lookup = pd.Series(ys[fit_mask]).groupby(sample[c].to_numpy()[fit_mask]).mean().round()
        pred = pd.Series(sample[c].to_numpy()[~fit_mask]).map(lookup).fillna(1).to_numpy()
        scores[c] = balanced_accuracy_score(ys[~fit_mask], pred)
    top = sorted(scores.items(), key=lambda kv: -kv[1])
    print("5. single-column balanced accuracy (0.5 = guessing, 1.0 = perfect), top 8:")
    for c, s in top[:8]:
        flag = "  <- identifier" if c in IP + TIME else ""
        print(f"     {s:.3f}  {c}{flag}")
    print(f"   IPs: src {scores[IP[0]]:.3f}, dst {scores[IP[1]]:.3f}; flow start time {scores[TIME[0]]:.3f}")

    # 6. Time split 60 / 20 / 20 on flow start time
    order = np.argsort(t, kind="stable")
    cuts = [0, int(0.6 * n), int(0.8 * n), n]
    first, last = pd.to_datetime([t.min(), t.max()], unit="ms")
    print(f"6. time range {first} -> {last}; rows sharing a start time with another row: "
          f"{int(pd.Series(t).duplicated(keep=False).sum()):,}")
    train_classes = None
    for part, lo, hi in zip(["train", "valid", "test"], cuts[:-1], cuts[1:]):
        sel = order[lo:hi]
        classes = pd.Series(cat[sel]).value_counts()
        benign = int((y[sel] == 0).sum())
        start, end = pd.to_datetime([t[sel[0]], t[sel[-1]]], unit="ms")
        note = ""
        if train_classes is None:
            train_classes = set(classes.index)
        else:
            missing = sorted(set(classes.index) - train_classes)
            note = f"; classes not in train: {missing}" if missing else ""
        print(f"   {part}: {hi - lo:,} rows, {start:%Y-%m-%d %H:%M} -> {end:%Y-%m-%d %H:%M}, "
              f"attack share {y[sel].mean():.4f}, benign {benign:,}, {len(classes)} classes{note}")


if __name__ == "__main__":
    for name in sys.argv[1:] or NAMES:
        check(name)
