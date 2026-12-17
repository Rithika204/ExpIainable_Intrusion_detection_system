import argparse
import json
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, auc
)
from sklearn.model_selection import train_test_split

import ids_core as core


def stratified_sample(df, label, per_class=40000, seed=42):
    parts = [
        group.sample(min(len(group), per_class), random_state=seed)
        for _, group in df.groupby(label)
    ]
    return pd.concat(parts).sample(frac=1, random_state=seed)


def safe_auc_multiclass(y_true, probabilities, classes, average):
    """Return OVR multiclass AUC, or None when the test split cannot support it."""
    try:
        return float(roc_auc_score(
            y_true,
            probabilities,
            labels=list(classes),
            multi_class="ovr",
            average=average
        ))
    except (ValueError, TypeError):
        return None


def save_confusion_matrices(y_true, y_pred, labels, out_dir):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0
    )

    # Counts: exact number of predictions in each actual/predicted class pair.
    size = max(10, min(22, 5 + len(labels) * 0.8))
    plt.figure(figsize=(size, size * 0.78))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        linewidths=0.35, linecolor="white", cbar=True
    )
    plt.title("Confusion Matrix (Counts)", fontsize=15, weight="bold", pad=14)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(out_dir, "confusion_matrix.pdf"), bbox_inches="tight")
    plt.close()

    # Normalized matrix: per-class recall distribution, shown as percentages.
    plt.figure(figsize=(size, size * 0.78))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2%", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        linewidths=0.35, linecolor="white", vmin=0, vmax=1, cbar=True
    )
    plt.title("Normalized Confusion Matrix", fontsize=15, weight="bold", pad=14)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(
        os.path.join(out_dir, "confusion_matrix_normalized.png"),
        dpi=300, bbox_inches="tight"
    )
    plt.savefig(
        os.path.join(out_dir, "confusion_matrix_normalized.pdf"),
        bbox_inches="tight"
    )
    plt.close()

    return cm, cm_norm


def save_binary_roc(y_binary, attack_scores, out_dir):
    if len(np.unique(y_binary)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_binary, attack_scores)
    score = float(auc(fpr, tpr))

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f"Attack vs Normal (AUC = {score:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve: Attack vs Normal")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "binary_roc_curve.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(out_dir, "binary_roc_curve.pdf"), bbox_inches="tight")
    plt.close()
    return score


def main():
    parser = argparse.ArgumentParser(description="Paper-oriented IDS evaluation.")
    parser.add_argument("dataset", help="Labelled CSV used by the IDS project")
    parser.add_argument("label", help="Label column, e.g. Attack_type")
    parser.add_argument("--out-dir", default="artifacts", help="Output directory")
    args = parser.parse_args()

    raw = pd.read_csv(args.dataset, low_memory=False)
    if args.label not in raw.columns:
        sys.exit(f"Column '{args.label}' not found in dataset.")

    os.makedirs(args.out_dir, exist_ok=True)
    sample = stratified_sample(raw, args.label)
    print(f"Rows in file: {len(raw):,} | rows used: {len(sample):,}")

    bundle = core.train_model(sample, args.label)

    # Recreate the same deterministic held-out split used by train_model().
    y_all = core.clean_labels(sample[args.label])
    X_all = core.encode(sample, bundle["spec"])
    stratify = y_all if pd.Series(y_all).value_counts().min() >= 2 else None
    _, X_test, _, y_test = train_test_split(
        X_all, y_all, test_size=0.2, random_state=42, stratify=stratify
    )

    model = bundle["clf"]
    y_pred = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    classes = list(model.classes_)

    # Main multiclass evaluation (all labels, including Normal).
    multi = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_precision": float(precision_score(
            y_test, y_pred, average="macro", zero_division=0
        )),
        "macro_recall": float(recall_score(
            y_test, y_pred, average="macro", zero_division=0
        )),
        "macro_f1": float(f1_score(
            y_test, y_pred, average="macro", zero_division=0
        )),
        "weighted_precision": float(precision_score(
            y_test, y_pred, average="weighted", zero_division=0
        )),
        "weighted_recall": float(recall_score(
            y_test, y_pred, average="weighted", zero_division=0
        )),
        "weighted_f1": float(f1_score(
            y_test, y_pred, average="weighted", zero_division=0
        )),
        "macro_auc_ovr": safe_auc_multiclass(
            y_test, probabilities, classes, "macro"
        ),
        "weighted_auc_ovr": safe_auc_multiclass(
            y_test, probabilities, classes, "weighted"
        ),
    }

    # Binary attack-vs-normal evaluation, separately from attack-type prediction.
    true_attack = np.asarray(y_test) != "Normal"
    pred_attack = np.asarray(y_pred) != "Normal"
    normal_index = classes.index("Normal") if "Normal" in classes else None
    attack_scores = (
        1.0 - probabilities[:, normal_index]
        if normal_index is not None else np.max(probabilities, axis=1)
    )
    binary = {
        "accuracy": float(accuracy_score(true_attack, pred_attack)),
        "precision": float(precision_score(true_attack, pred_attack, zero_division=0)),
        "recall": float(recall_score(true_attack, pred_attack, zero_division=0)),
        "f1": float(f1_score(true_attack, pred_attack, zero_division=0)),
        "auc": (
            float(roc_auc_score(true_attack, attack_scores))
            if len(np.unique(true_attack)) == 2 else None
        ),
    }

    report_dict = classification_report(
        y_test, y_pred, labels=classes, output_dict=True, zero_division=0
    )
    report_frame = pd.DataFrame(report_dict).transpose()
    report_frame.to_csv(os.path.join(args.out_dir, "classification_report.csv"))

    labels = sorted(set(y_test) | set(y_pred))
    cm, cm_norm = save_confusion_matrices(y_test, y_pred, labels, args.out_dir)
    roc_auc = save_binary_roc(true_attack, attack_scores, args.out_dir)

    results = {
        "dataset": os.path.basename(args.dataset),
        "label_column": args.label,
        "training_sample_rows": int(len(sample)),
        "held_out_test_rows": int(len(y_test)),
        "features_used": int(len(bundle["spec"])),
        "binary_attack_vs_normal": binary,
        "multiclass_all_labels": multi,
        "per_class_report": report_dict,
        "confusion_matrix": {"labels": labels, "counts": cm.tolist()},
        "normalized_confusion_matrix": {"labels": labels, "percentages": cm_norm.tolist()},
    }
    with open(os.path.join(args.out_dir, "standard_metrics.json"), "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print("\n=== BINARY EVALUATION: ATTACK vs NORMAL ===")
    for key, value in binary.items():
        print(f"{key:24s}: {value:.4f}" if value is not None else f"{key:24s}: N/A")

    print("\n=== MULTICLASS EVALUATION: ALL CLASSES ===")
    for key, value in multi.items():
        print(f"{key:24s}: {value:.4f}" if value is not None else f"{key:24s}: N/A")

    print("\n=== PER-CLASS CLASSIFICATION REPORT ===")
    print(classification_report(y_test, y_pred, labels=classes, zero_division=0))

    print("\n=== CONFUSION MATRIX ===")
    print(pd.DataFrame(cm, index=labels, columns=labels).to_string())

    print(f"\nSaved evaluation files in: {args.out_dir}/")
    print(" - standard_metrics.json")
    print(" - classification_report.csv")
    print(" - confusion_matrix.png / .pdf")
    print(" - confusion_matrix_normalized.png / .pdf")
    if roc_auc is not None:
        print(" - binary_roc_curve.png / .pdf")


if __name__ == "__main__":
    main()
