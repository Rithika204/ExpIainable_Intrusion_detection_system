import argparse
import json
import os
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

import ids_core as core


def stratified_sample(df, label, per_class=40000, seed=42):
    """Keeps every row of rare classes and caps common ones, so small attack types are not lost."""
    parts = [g.sample(min(len(g), per_class), random_state=seed) for _, g in df.groupby(label)]
    return pd.concat(parts).sample(frac=1, random_state=seed)


def external_metrics(bundle, path, label):
    ext = pd.read_csv(path, low_memory=False)
    if label not in ext.columns:
        sys.exit(f"Column '{label}' not found in {path}")
    truth = core.clean_labels(ext[label])
    pred, _ = core.ml_predict(bundle, ext)
    t_att = truth != "Normal"
    p_att = pred != "Normal"
    out = {
        "rows": int(len(truth)),
        "attack vs safe accuracy": round(float(accuracy_score(t_att, p_att)), 4),
        "attack vs safe F1": round(float(f1_score(t_att, p_att, zero_division=0)), 4),
    }
    if t_att.any():
        out["attack type accuracy"] = round(float(accuracy_score(truth[t_att], pred[t_att])), 4)
        out["attack type macro F1"] = round(float(
            f1_score(truth[t_att], pred[t_att], average="macro", zero_division=0)), 4)
    return out


def main():
    ap = argparse.ArgumentParser(description="Standard evaluation of the IDS model.")
    ap.add_argument("dataset", help="labelled CSV the model is trained and tested on")
    ap.add_argument("label", help="label column, e.g. Attack_type")
    ap.add_argument("--external", help="another labelled CSV to test the model on")
    ap.add_argument("--out", default=os.path.join("artifacts", "standard_metrics.json"))
    a = ap.parse_args()

    raw = pd.read_csv(a.dataset, low_memory=False)
    if a.label not in raw.columns:
        sys.exit(f"Column '{a.label}' not found. Columns: {list(raw.columns)[:20]} ...")

    sample = stratified_sample(raw, a.label)
    print(f"Rows in file: {len(raw):,} | rows used for training: {len(sample):,}")

    bundle = core.train_model(sample, a.label)
    standard = dict(bundle["metrics"])

    # Same split as train_model, to get the per-class report and confusion matrix.
    names = core.clean_labels(sample[a.label])
    X = core.encode(sample, bundle["spec"])
    strat = names if pd.Series(names).value_counts().min() >= 2 else None
    _, Xte, _, yte = train_test_split(X, names, test_size=0.2, random_state=42, stratify=strat)
    pred = bundle["clf"].predict(Xte)

    print("\n=== STANDARD METRICS (held-out test split) ===")
    for k, v in standard.items():
        print(f"{k:28s} {v}")

    report = classification_report(yte, pred, zero_division=0, output_dict=True)
    print("\n=== PER-CLASS REPORT ===")
    print(classification_report(yte, pred, zero_division=0))

    labels = sorted(set(yte) | set(pred))
    cm = confusion_matrix(yte, pred, labels=labels)
    print("=== CONFUSION MATRIX (rows = true, columns = predicted) ===")
    print(pd.DataFrame(cm, index=labels, columns=labels).to_string())

    result = {"dataset": os.path.basename(a.dataset), "label": a.label,
              "training_rows": int(len(sample)), "standard": standard,
              "per_class": report,
              "confusion_matrix": {"labels": labels, "matrix": cm.tolist()}}

    if a.external:
        ext = external_metrics(bundle, a.external, a.label)
        result["external"] = {"file": os.path.basename(a.external), **ext}
        print(f"\n=== EXTERNAL FILE: {os.path.basename(a.external)} ===")
        for k, v in ext.items():
            print(f"{k:28s} {v}")


    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {a.out}")


if __name__ == "__main__":
    main()
