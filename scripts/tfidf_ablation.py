# TF-IDF ablation: NB/LR/SVC on train, val F1; aggregate mean picks unified config (see config.py).
# Same 70/15/15 split as other scripts; test not used here.
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.config import ensure_dirs, RAW_DATA_DIR, RESULTS_DIR
from src.data_loader import load_raw, get_X_y
from src.preprocess import preprocess_dataframe
from src.features import build_tfidf
from src.evaluate import compute_metrics
from src.utils import set_seed, get_logger

TRAIN_CSV = "train.csv"
RANDOM_STATE = 42
TRAIN_RATIO = 0.7

MAX_FEATURES_GRID = (5000, 10_000, 20_000)
NGRAM_GRID = ((1, 1), (1, 2))


def _experiment_label(ngram_range: tuple, max_features: int) -> str:
    return f"ngram{ngram_range} max_feat={max_features}"


def _select_best_row(rows: list) -> int:
    # Index of best row: aggregate_val_f1, then mean val acc, fewer features, (1,1) ngram.

    def key(i: int):
        r = rows[i]
        mean_val_acc = (
            r["nb_val_accuracy"] + r["lr_val_accuracy"] + r["svc_val_accuracy"]
        ) / 3.0
        ngram_pref = 1 if r["_ngram"] == (1, 1) else 0
        return (
            r["aggregate_val_f1"],
            mean_val_acc,
            -r["max_features"],
            ngram_pref,
        )

    return max(range(len(rows)), key=key)


def main():
    set_seed(RANDOM_STATE)
    ensure_dirs()
    logger = get_logger("tfidf_ablation")

    raw_path = RAW_DATA_DIR / TRAIN_CSV
    if not raw_path.exists():
        logger.error("data/raw/train.csv not found. Run prepare_dataset.py first.")
        return

    df = load_raw(TRAIN_CSV)
    if "text" not in df.columns or "label" not in df.columns:
        logger.error("Need columns 'text' and 'label'.")
        return

    df = preprocess_dataframe(df)
    X, y = get_X_y(df)
    logger.info("Dataset size: %d", len(df))

    # 70% train, 15% val, 15% test (test unused here; split kept identical to other scripts)
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=(1 - TRAIN_RATIO), stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=RANDOM_STATE
    )
    del X_test, y_test
    logger.info("Split: train=%d, val=%d", len(X_train), len(X_val))

    models = {
        "nb": MultinomialNB(),
        "lr": LogisticRegression(max_iter=500, random_state=RANDOM_STATE),
        "svc": LinearSVC(max_iter=2000, random_state=RANDOM_STATE),
    }

    rows = []
    for max_features in MAX_FEATURES_GRID:
        for ngram_range in NGRAM_GRID:
            label = _experiment_label(ngram_range, max_features)
            logger.info("TF-IDF config: %s", label)

            vectorizer = build_tfidf(max_features=max_features, ngram_range=ngram_range)
            X_train_tfidf = vectorizer.fit_transform(X_train)
            X_val_tfidf = vectorizer.transform(X_val)

            metrics_by_prefix = {}
            for prefix, clf in models.items():
                clf.fit(X_train_tfidf, y_train)
                m_val = compute_metrics(y_val, clf.predict(X_val_tfidf))
                for k, v in m_val.items():
                    metrics_by_prefix[f"{prefix}_val_{k}"] = v

            aggregate_val_f1 = (
                metrics_by_prefix["nb_val_f1"]
                + metrics_by_prefix["lr_val_f1"]
                + metrics_by_prefix["svc_val_f1"]
            ) / 3.0

            row = {
                "experiment": label,
                "max_features": max_features,
                "ngram_range": str(ngram_range),
                "nb_val_accuracy": metrics_by_prefix["nb_val_accuracy"],
                "nb_val_precision": metrics_by_prefix["nb_val_precision"],
                "nb_val_recall": metrics_by_prefix["nb_val_recall"],
                "nb_val_f1": metrics_by_prefix["nb_val_f1"],
                "lr_val_accuracy": metrics_by_prefix["lr_val_accuracy"],
                "lr_val_precision": metrics_by_prefix["lr_val_precision"],
                "lr_val_recall": metrics_by_prefix["lr_val_recall"],
                "lr_val_f1": metrics_by_prefix["lr_val_f1"],
                "svc_val_accuracy": metrics_by_prefix["svc_val_accuracy"],
                "svc_val_precision": metrics_by_prefix["svc_val_precision"],
                "svc_val_recall": metrics_by_prefix["svc_val_recall"],
                "svc_val_f1": metrics_by_prefix["svc_val_f1"],
                "aggregate_val_f1": aggregate_val_f1,
                "_ngram": ngram_range,
            }
            rows.append(row)

    best_i = _select_best_row(rows)
    for i, row in enumerate(rows):
        row["selected"] = i == best_i
        del row["_ngram"]

    column_order = [
        "experiment",
        "max_features",
        "ngram_range",
        "nb_val_accuracy",
        "nb_val_precision",
        "nb_val_recall",
        "nb_val_f1",
        "lr_val_accuracy",
        "lr_val_precision",
        "lr_val_recall",
        "lr_val_f1",
        "svc_val_accuracy",
        "svc_val_precision",
        "svc_val_recall",
        "svc_val_f1",
        "aggregate_val_f1",
        "selected",
    ]
    results_df = pd.DataFrame(rows)[column_order]
    out_path = RESULTS_DIR / "tfidf_ablation.csv"
    results_df.to_csv(out_path, index=False)
    logger.info("Results saved: %s", out_path)

    summary_cols = [
        "experiment",
        "nb_val_f1",
        "lr_val_f1",
        "svc_val_f1",
        "aggregate_val_f1",
    ]
    summary_df = results_df[summary_cols].copy()
    for c in ("nb_val_f1", "lr_val_f1", "svc_val_f1", "aggregate_val_f1"):
        summary_df[c] = summary_df[c].map(lambda x: f"{x:.4f}")

    chosen_row = results_df.loc[results_df["selected"]].iloc[0]

    print("\n" + "=" * 72)
    print("TF-IDF ablation — validation summary (all 6 configurations)")
    print("=" * 72)
    print(summary_df.to_string(index=False))
    print("=" * 72)
    print("\nSelected unified TF-IDF (aggregate_val_f1 + tie-break rules)")
    print("-" * 72)
    print(f"  max_features      : {int(chosen_row['max_features'])}")
    print(f"  ngram_range       : {chosen_row['ngram_range']}")
    print(f"  aggregate_val_f1  : {chosen_row['aggregate_val_f1']:.4f}")
    print(f"  experiment label  : {chosen_row['experiment']}")
    print("-" * 72)
    print(
        "\nThis TF-IDF configuration is the unified setting for subsequent "
        "traditional-ML baselines (e.g. run_baseline.py, compare_baselines.py)."
    )
    print()


if __name__ == "__main__":
    main()
