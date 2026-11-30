"""Extension · step E.3 — split, clean and sample the four NetFlow v3 datasets.

Pre-registered rules (notes/log.md, 2026-11-29):
  features   53 minus IPV4_SRC_ADDR/IPV4_DST_ADDR (identifiers), FLOW_START/END_MILLISECONDS (timestamps),
             MIN_TTL/MAX_TTL (UNSW testbed artifact) = 47, kept in raw units (one tree per dataset or one pooled
             tree: a per-dataset scaler would give the same value different meanings across datasets)
  bad values inf / NaN in the two bytes-per-second columns (zero-duration flows) -> -1
  split      per class (benign and each attack type), ordered by flow start time: oldest 60% train,
             next 20% validation, newest 20% test
  duplicates removed from train + validation on 47 features + label, keeping the earliest; test untouched
  samples    fit 20,000 rows from train, validation 50,000 rows from validation, stratified on the label with a
             minimum number of benign rows (5,000 fit / 20,000 validation, or all there are)

Outputs: data/splits_netflow/<name>.npy (one code per row of the Parquet file: 0 train, 1 validation, 2 test,
-1 removed duplicate), read later by final_eval for the refit and the one-time test; and data/prepared_netflow.pkl
with the fit and validation samples. The test rows are NOT in the pickle: only final_eval reads them.
"""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "netflow_v3"
SPLITS = ROOT / "data" / "splits_netflow"
NAMES = ["NF-UNSW-NB15-v3", "NF-ToN-IoT-v3", "NF-BoT-IoT-v3", "NF-CICIDS2018-v3"]
DROP = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS",
        "MIN_TTL", "MAX_TTL", "Label", "Attack"]
RATE = ["SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES"]
N_FIT, N_VAL = 20_000, 50_000
MIN_BENIGN = {"fit": 5_000, "val": 20_000}
TRAIN, VAL, TEST, REMOVED = 0, 1, 2, -1


def clean(df):
    """Bytes-per-second columns: inf / NaN (zero-duration flows) -> -1."""
    for c in RATE:
        v = df[c].to_numpy(dtype=np.float64, copy=True)
        v[~np.isfinite(v)] = -1.0
        df[c] = v
    return df


def per_class_time_split(cls, t):
    """0/1/2 for every row: within each class, oldest 60% train, next 20% validation, newest 20% test."""
    part = np.empty(len(cls), dtype=np.int8)
    for c in np.unique(cls):
        rows = np.flatnonzero(cls == c)
        rows = rows[np.argsort(t[rows], kind="stable")]             # ties keep file order
        a, b = int(0.6 * len(rows)), int(0.8 * len(rows))
        part[rows[:a]], part[rows[a:b]], part[rows[b:]] = TRAIN, VAL, TEST
    return part


def sample(rows, y, n, min_benign, rng):
    """n rows from `rows`, stratified on the label, with at least min_benign benign rows (or all there are)."""
    benign, attack = rows[y[rows] == 0], rows[y[rows] == 1]
    n = min(n, len(rows))
    nb = max(round(n * len(benign) / len(rows)), min(min_benign, len(benign)))
    nb = min(nb, len(benign), n)
    na = min(n - nb, len(attack))
    pick = np.concatenate([rng.choice(benign, nb, replace=False), rng.choice(attack, na, replace=False)])
    return np.sort(pick)


def take(path, cols, idx):
    """Rows `idx` of columns `cols`, read one column at a time (the big files never sit in memory whole)."""
    return pd.DataFrame({c: pq.read_table(path, columns=[c]).column(0).take(idx).to_numpy(zero_copy_only=False)
                         for c in cols})


def prepare(name, rng):
    path = RAW / f"{name}.parquet"
    pf = pq.ParquetFile(path)
    feats = [c for c in pf.schema_arrow.names if c not in DROP]
    assert len(feats) == 47, len(feats)
    meta = pq.read_table(path, columns=["FLOW_START_MILLISECONDS", "Label", "Attack"]).to_pandas()
    t, y, cls = meta["FLOW_START_MILLISECONDS"].to_numpy(), meta["Label"].to_numpy(), meta["Attack"].to_numpy()

    part = per_class_time_split(cls, t)

    # Duplicates in train + validation: hash 47 cleaned features + label per row, keep the earliest
    # (train before validation, then by start time), so no validation row repeats a train row
    h = np.concatenate([pd.util.hash_pandas_object(clean(b.to_pandas()), index=False).to_numpy()
                        for b in pf.iter_batches(batch_size=2_000_000, columns=feats + ["Label"])])
    tv = np.flatnonzero(part != TEST)
    tv = tv[np.lexsort((t[tv], part[tv]))]
    dup = tv[pd.Series(h[tv]).duplicated().to_numpy()]
    part[dup] = REMOVED

    SPLITS.mkdir(parents=True, exist_ok=True)
    np.save(SPLITS / f"{name}.npy", part)

    out = {"features": feats}
    for key, code, n in (("fit", TRAIN, N_FIT), ("val", VAL, N_VAL)):
        idx = sample(np.flatnonzero(part == code), y, n, MIN_BENIGN[key], rng)
        X = clean(take(path, feats, idx))[feats].to_numpy(dtype=np.float64)
        assert np.isfinite(X).all() and np.abs(X).max() < 3.4e38   # safe as float32 in the trees
        out[f"X_{key}"], out[f"y_{key}"], out[f"c_{key}"], out[f"i_{key}"] = X, y[idx], cls[idx], idx

    # Report
    print(f"\n=== {name}: {len(y):,} rows, 47 features")
    print(f"    duplicates removed from train + validation: {len(dup):,} ({len(dup) / len(tv):.1%} of those parts)")
    for label, code in (("train", TRAIN), ("valid", VAL), ("test", TEST)):
        m = part == code
        classes = len(np.unique(cls[m]))
        print(f"    {label}: {m.sum():>11,} rows, attack share {y[m].mean():.4f}, benign {(y[m] == 0).sum():>10,}, "
              f"{classes} classes")
    for key in ("fit", "val"):
        yy = out[f"y_{key}"]
        print(f"    {key} sample: {len(yy):,} rows, benign {(yy == 0).sum():,}, attack share {yy.mean():.4f}, "
              f"{len(np.unique(out[f'c_{key}']))} classes")
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    data = {name: prepare(name, rng) for name in NAMES}
    feats = data[NAMES[0]]["features"]
    assert all(d["features"] == feats for d in data.values())        # same 47 columns, same order, everywhere
    OUT = ROOT / "data" / "prepared_netflow.pkl"
    with open(OUT, "wb") as f:
        pickle.dump({"datasets": data, "features": feats, "groups": [[j] for j in range(len(feats))]}, f)
    print(f"\nsaved {OUT} ({OUT.stat().st_size / 1e6:.0f} MB) and {SPLITS}/<name>.npy")
