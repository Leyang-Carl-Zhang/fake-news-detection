# Report exact / normalized text overlap across train-val-test (same split as training scripts).
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ensure_dirs, RAW_DATA_DIR, REPORTS_DIR
from src.data_loader import load_raw, get_X_y
from src.preprocess import preprocess_dataframe
from src.utils import set_seed

TRAIN_CSV = "train.csv"
RANDOM_STATE = 42
TRAIN_RATIO = 0.7


def normalize(s):
    # Lowercase + collapse whitespace for fuzzy overlap.
    if not isinstance(s, str):
        return ""
    return " ".join(s.lower().strip().split())


def main():
    set_seed(RANDOM_STATE)
    ensure_dirs()

    path = RAW_DATA_DIR / TRAIN_CSV
    if not path.exists():
        print(f"Error: {path} not found. Run prepare_dataset.py first.")
        return
    df = load_raw(TRAIN_CSV)
    if "text" not in df.columns or "label" not in df.columns:
        print("Error: need columns 'text' and 'label'.")
        return

    # Same as experiment scripts: preprocess then split
    df = preprocess_dataframe(df)
    X, y = get_X_y(df)
    X, y = X.tolist(), y.tolist()

    # Same split: 70% train, 15% val, 15% test
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=(1 - TRAIN_RATIO), stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=RANDOM_STATE
    )

    n_train, n_val, n_test = len(X_train), len(X_val), len(X_test)
    lines = []
    lines.append("Split overlap report")
    lines.append("=" * 60)
    lines.append("Dataset: data/raw/train.csv")
    lines.append(f"Total samples: {n_train + n_val + n_test}")
    lines.append(f"Train: {n_train}, Val: {n_val}, Test: {n_test}")
    lines.append("")

    # Exact text overlap (identical strings)
    set_train = set(X_train)
    set_val = set(X_val)
    set_test = set(X_test)

    exact_train_val = len(set_train & set_val)
    exact_train_test = len(set_train & set_test)
    exact_val_test = len(set_val & set_test)

    lines.append("Exact text overlap (same string)")
    lines.append("-" * 40)
    lines.append(f"  train vs val:  {exact_train_val}")
    lines.append(f"  train vs test: {exact_train_test}")
    lines.append(f"  val vs test:   {exact_val_test}")
    lines.append("")

    # Normalized overlap (lowercase, collapsed whitespace)
    norm_train = set(normalize(t) for t in X_train)
    norm_val = set(normalize(t) for t in X_val)
    norm_test = set(normalize(t) for t in X_test)

    norm_train_val = len(norm_train & norm_val)
    norm_train_test = len(norm_train & norm_test)
    norm_val_test = len(norm_val & norm_test)

    lines.append("Normalized overlap (lowercase, collapsed whitespace)")
    lines.append("-" * 40)
    lines.append(f"  train vs val:  {norm_train_val}")
    lines.append(f"  train vs test: {norm_train_test}")
    lines.append(f"  val vs test:   {norm_val_test}")
    lines.append("")
    lines.append("=" * 60)

    report_text = "\n".join(lines)
    print(report_text)

    out_path = REPORTS_DIR / "split_overlap_report.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report_text, encoding="utf-8")
    print(f"Report saved: {out_path}")


if __name__ == "__main__":
    main()
