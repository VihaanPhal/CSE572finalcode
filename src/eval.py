from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .preprocess import FIG_DIR, RESULTS_DIR


def compute_metrics(y_true, y_pred, y_proba=None):
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_pos": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_neg": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
    }
    if y_proba is not None:
        try:
            out["roc_auc"] = float(roc_auc_score(y_true, y_proba))
            out["pr_auc"] = float(average_precision_score(y_true, y_proba))
        except Exception:
            out["roc_auc"] = float("nan")
            out["pr_auc"] = float("nan")
    return out


def append_result(name, variant, metrics, csv_path=None):
    csv_path = csv_path or (RESULTS_DIR / "final_results.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    row = {"model": name, "variant": variant, **metrics}
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df = df[~((df["model"] == name) & (df["variant"] == variant))]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(csv_path, index=False)


def plot_confusion_matrix(y_true, y_pred, title, out_path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Negative", "Positive"],
                yticklabels=["Negative", "Positive"], ax=ax)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_roc(curves, out_path, title="ROC curves"):
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    for name, (y, p) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_pr(curves, out_path, title="Precision-Recall curves"):
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    for name, (y, p) in curves.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        ax.plot(rec, prec, lw=2, label=f"{name} (AP={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def q_statistic(pred_a, pred_b, y_true):
    a_correct = (pred_a == y_true).astype(int)
    b_correct = (pred_b == y_true).astype(int)
    n11 = int(((a_correct == 1) & (b_correct == 1)).sum())
    n00 = int(((a_correct == 0) & (b_correct == 0)).sum())
    n10 = int(((a_correct == 1) & (b_correct == 0)).sum())
    n01 = int(((a_correct == 0) & (b_correct == 1)).sum())
    num = n11 * n00 - n01 * n10
    den = n11 * n00 + n01 * n10
    return float(num / den) if den != 0 else 0.0


def disagreement_rate(pred_a, pred_b):
    return float((pred_a != pred_b).mean())
