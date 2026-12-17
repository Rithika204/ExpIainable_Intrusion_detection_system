
import argparse

import numpy as np
import pandas as pd

ID_COLUMNS = ["s", "ts", "Source IP", "Destination IP", "Source Port",
              "Destination Port", "MAC"]
LABEL_COLUMNS = ["label", "subLabel", "subLabelCat"]
CHUNK = 500_000
SEED = 42


def main():
    ap = argparse.ArgumentParser(description="Stratified sample from large CSV files.")
    ap.add_argument("out", help="output CSV name")
    ap.add_argument("label", help="label column to balance on, e.g. label or subLabel")
    ap.add_argument("files", nargs="+", help="one or more large CSV files")
    ap.add_argument("--cap", type=int, default=40000, help="target rows per class")
    a = ap.parse_args()

    # Pass 1: count every class across all files
    counts, total = {}, 0
    for f in a.files:
        for ch in pd.read_csv(f, usecols=[a.label], chunksize=CHUNK):
            for k, v in ch[a.label].astype(str).value_counts().items():
                counts[k] = counts.get(k, 0) + int(v)
            total += len(ch)
    print(f"Total rows in all files: {total:,}")
    print("Class counts:")
    for k in sorted(counts, key=counts.get, reverse=True):
        print(f"  {k}: {counts[k]:,}")

    keep = {k: min(1.0, a.cap / v) for k, v in counts.items()}

    # Pass 2: keep rows with probability cap / class_count
    rng = np.random.default_rng(SEED)
    first, kept = True, 0
    drop_always = [c for c in ID_COLUMNS]
    for f in a.files:
        for ch in pd.read_csv(f, low_memory=False, chunksize=CHUNK):
            p = ch[a.label].astype(str).map(keep).astype(float).to_numpy()
            part = ch[rng.random(len(ch)) < p]
            if part.empty:
                continue
            drop = [c for c in drop_always + LABEL_COLUMNS
                    if c in part.columns and c != a.label]
            part = part.drop(columns=drop)
            part.to_csv(a.out, mode="w" if first else "a", header=first, index=False)
            first = False
            kept += len(part)

    print(f"Saved {kept:,} rows to {a.out}")


if __name__ == "__main__":
    main()
