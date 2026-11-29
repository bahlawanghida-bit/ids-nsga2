"""Extension · step E.1 — convert each NetFlow v3 zip to one Parquet file, keeping the zip as the original.

The CSV is streamed straight out of the zip (never written to disk), its SHA-1 is checked against the
dataset's own manifest, and the rows are counted. Usage: python src/convert_netflow.py [NAME ...]
"""
from pathlib import Path
import hashlib
import sys
import zipfile
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pv
import pyarrow.parquet as pq

RAW = Path(__file__).resolve().parent.parent / "data" / "raw" / "netflow_v3"
NAMES = ["NF-UNSW-NB15-v3", "NF-ToN-IoT-v3", "NF-BoT-IoT-v3", "NF-CICIDS2018-v3"]

# Explicit types, so every block of the CSV is read the same way (no per-block guessing).
# Features are float64: every integer in these files is below 2^53, so float64 stores it exactly.
TEXT = {"IPV4_SRC_ADDR": pa.string(), "IPV4_DST_ADDR": pa.string(), "Attack": pa.string()}
INT = {"FLOW_START_MILLISECONDS": pa.int64(), "FLOW_END_MILLISECONDS": pa.int64(), "Label": pa.int8()}


class Hashing:
    """File-like wrapper that computes SHA-1 of everything read through it."""

    def __init__(self, f):
        self.f, self.sha1, self.closed = f, hashlib.sha1(), False

    def read(self, n=-1):
        b = self.f.read(n)
        self.sha1.update(b)
        return b


def convert(name):
    zpath, out = RAW / f"{name}.zip", RAW / f"{name}.parquet"
    with zipfile.ZipFile(zpath) as z:
        member = next(m for m in z.namelist() if m.endswith(f"/data/{name}.csv"))
        manifest = z.read(next(m for m in z.namelist() if m.endswith("/manifest-sha1.txt"))).decode()
        expected = next(line.split()[0] for line in manifest.splitlines() if line.endswith(f"{name}.csv"))
        with z.open(member) as raw:
            src = Hashing(raw)
            header = pv.open_csv(Hashing(z.open(member)), read_options=pv.ReadOptions(block_size=1 << 20))
            cols = header.schema.names
            types = {c: TEXT.get(c) or INT.get(c) or pa.float64() for c in cols}
            reader = pv.open_csv(src, read_options=pv.ReadOptions(block_size=64 << 20),
                                 convert_options=pv.ConvertOptions(column_types=types))
            rows, attacks = 0, 0
            with pq.ParquetWriter(out, reader.schema, compression="zstd") as w:
                for batch in reader:
                    w.write_batch(batch)
                    rows += batch.num_rows
                    attacks += pc.sum(batch.column("Label")).as_py() or 0
            while src.read(1 << 24):                        # hash any bytes the CSV reader did not pull
                pass
    ok = src.sha1.hexdigest() == expected
    print(f"{name}: {rows:,} rows, {len(cols)} columns, attack share {attacks / rows:.4f}, "
          f"SHA-1 {'OK' if ok else 'MISMATCH'}, zip {zpath.stat().st_size / 1e6:,.0f} MB -> "
          f"parquet {out.stat().st_size / 1e6:,.0f} MB")
    if not ok:
        out.unlink()
        raise SystemExit(f"{name}: checksum mismatch, parquet removed")


if __name__ == "__main__":
    for name in sys.argv[1:] or NAMES:
        convert(name)
