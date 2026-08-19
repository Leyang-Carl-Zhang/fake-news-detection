# Metrics, sklearn report strings, confusion matrix PNG, metric dumps.
import json
from pathlib import Path
from typing import Optional, Dict, Any, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)

from .config import RESULTS_DIR


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: str = "binary",
) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
    }


def get_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return confusion_matrix(y_true, y_pred)


def get_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: Optional[list] = None,
    digits: int = 2,
) -> str:
    return classification_report(
        y_true,
        y_pred,
        target_names=target_names or ["fake", "real"],
        digits=digits,
    )


def save_metrics(
    metrics: Dict[str, Any],
    path: Optional[Path] = None,
    name: str = "metrics",
) -> Path:
    path = path or RESULTS_DIR / f"{name}.txt"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                f.write(f"{k}: {v}\n")
            else:
                f.write(f"{k}: {v}\n")
    return path


def save_metrics_json(metrics: Dict[str, Any], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    return path


def save_confusion_matrix_figure(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    path: Path,
    target_names: Optional[List[str]] = None,
) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    target_names = target_names or ["fake", "real"]
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots()
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(target_names)))
    ax.set_yticks(range(len(target_names)))
    ax.set_xticklabels(target_names)
    ax.set_yticklabels(target_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(target_names)):
        for j in range(len(target_names)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.colorbar(im, ax=ax, label="Count")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path
