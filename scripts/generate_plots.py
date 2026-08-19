# Build figures from outputs/results/*.csv into outputs/figures/.
# Confusion matrices come from training scripts, not from this file.
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import ensure_dirs, RESULTS_DIR, FIGURES_DIR

BASELINE_CSV = RESULTS_DIR / "baseline_comparison.csv"
TFIDF_CSV = RESULTS_DIR / "tfidf_ablation.csv"
DISTILBERT_SEARCH_CSV = RESULTS_DIR / "distilbert_search.csv"
MODEL_COMPARISON_PNG = FIGURES_DIR / "model_comparison.png"
TFIDF_ABLATION_PNG = FIGURES_DIR / "tfidf_ablation.png"
DISTILBERT_SEARCH_PNG = FIGURES_DIR / "distilbert_search.png"


def plot_model_comparison():
    # Bar chart from baseline_comparison.csv: test accuracy and F1 per model.
    if not BASELINE_CSV.exists():
        print(f"Skip: {BASELINE_CSV} not found. Run compare_baselines.py first.")
        return
    df = pd.read_csv(BASELINE_CSV)
    required = {"model", "test_accuracy", "test_f1"}
    if not required.issubset(df.columns):
        print(f"Skip model plot: {BASELINE_CSV} missing columns {required}.")
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = range(len(df))
    w = 0.35
    acc = df["test_accuracy"].astype(float).values
    f1 = df["test_f1"].astype(float).values
    b1 = ax.bar([i - w / 2 for i in x], acc, width=w, label="Test accuracy")
    b2 = ax.bar([i + w / 2 for i in x], f1, width=w, label="Test F1")
    ax.bar_label(b1, fmt="%.4f", padding=2, fontsize=7)
    ax.bar_label(b2, fmt="%.4f", padding=2, fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], rotation=15, ha="right")
    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    lo = float(min(acc.min(), f1.min()))
    hi = float(max(acc.max(), f1.max()))
    if lo >= 0.82:
        ax.set_ylim(max(0.0, lo - 0.04), min(1.08, hi + 0.07))
    else:
        ax.set_ylim(0, max(1.05, hi + 0.08))
    ax.legend(loc="lower right")
    ax.set_title("Traditional ML baselines (unified TF-IDF, val-tuned hyperparameters)")
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(MODEL_COMPARISON_PNG, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {MODEL_COMPARISON_PNG}")


def plot_tfidf_ablation():
    # Bar chart: mean val F1 per TF-IDF setting (NB + LR + SVC).
    if not TFIDF_CSV.exists():
        print(f"Skip: {TFIDF_CSV} not found. Run tfidf_ablation.py first.")
        return
    df = pd.read_csv(TFIDF_CSV)
    if "aggregate_val_f1" not in df.columns:
        if "test_f1" in df.columns:
            y = df["test_f1"]
            ylabel = "Test F1"
            title = "TF-IDF ablation (legacy CSV: test F1)"
        else:
            print(f"Skip TF-IDF plot: {TFIDF_CSV} has no aggregate_val_f1 or test_f1.")
            return
    else:
        y = df["aggregate_val_f1"]
        ylabel = "Aggregate val F1 (mean NB / LR / LinearSVC)"
        title = "TF-IDF ablation (validation selection for unified stack)"

    labels = df["experiment"] if "experiment" in df.columns else df.index.astype(str)
    y_vals = y.astype(float).values
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = range(len(df))
    colors = []
    if "selected" in df.columns:
        sel = df["selected"]
        if sel.dtype == object:
            sel = sel.astype(str).str.lower().isin(("true", "1", "yes"))
        colors = ["forestgreen" if s else "steelblue" for s in sel]
    else:
        colors = ["steelblue"] * len(df)

    bars = ax.bar(x, y_vals, color=colors, edgecolor="black", linewidth=0.8)
    ax.bar_label(bars, fmt="%.4f", padding=2, fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_xlabel("TF-IDF configuration")
    y_lo = float(y_vals.min())
    y_hi = float(y_vals.max())
    if y_lo >= 0.75:
        ax.set_ylim(max(0.0, y_lo - 0.03), min(1.08, y_hi + 0.07))
    else:
        ax.set_ylim(0, max(1.05, y_hi + 0.08))
    ax.set_title(title)
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(TFIDF_ABLATION_PNG, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {TFIDF_ABLATION_PNG}")


def plot_distilbert_search():
    # Bar chart: val F1 for each search cell; green = selected row in CSV.
    if not DISTILBERT_SEARCH_CSV.exists():
        print(f"Skip: {DISTILBERT_SEARCH_CSV} not found. Run search_distilbert.py first.")
        return
    df = pd.read_csv(DISTILBERT_SEARCH_CSV)
    required = {"learning_rate", "max_length", "val_f1"}
    if not required.issubset(df.columns):
        print(f"Skip DistilBERT search plot: missing columns {required}.")
        return

    labels = [
        f"lr={r['learning_rate']}\nml={int(r['max_length'])}"
        for _, r in df.iterrows()
    ]
    v = df["val_f1"].astype(float).values
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = range(len(df))
    if "selected" in df.columns:
        sel = df["selected"]
        if sel.dtype == object:
            sel = sel.astype(str).str.lower().isin(("true", "1", "yes"))
        colors = ["forestgreen" if s else "steelblue" for s in sel]
    else:
        colors = ["steelblue"] * len(df)

    bars = ax.bar(x, v, color=colors, edgecolor="black", linewidth=0.8)
    ax.bar_label(bars, fmt="%.4f", padding=2, fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=8)
    ax.set_ylabel("Validation F1")
    ax.set_xlabel("DistilBERT configuration")
    y_lo = float(v.min())
    y_hi = float(v.max())
    if y_lo >= 0.75:
        ax.set_ylim(max(0.0, y_lo - 0.03), min(1.08, y_hi + 0.07))
    else:
        ax.set_ylim(0, max(1.05, y_hi + 0.08))
    ax.set_title("DistilBERT search (val F1; green = selected for test)")
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(DISTILBERT_SEARCH_PNG, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {DISTILBERT_SEARCH_PNG}")


def main():
    ensure_dirs()
    plot_model_comparison()
    plot_tfidf_ablation()
    plot_distilbert_search()
    cm_path = FIGURES_DIR / "distilbert_confusion_matrix.png"
    if cm_path.exists():
        print(f"DistilBERT confusion matrix present: {cm_path}")
    else:
        print(f"Run search_distilbert.py or run_distilbert.py to generate {cm_path}")
    baseline_cms = sorted(FIGURES_DIR.glob("baseline_cm_*.png"))
    if baseline_cms:
        print("Traditional ML test confusion matrices (compare_baselines.py):")
        for p in baseline_cms:
            print(f"  {p}")
    print("Done.")


if __name__ == "__main__":
    main()
