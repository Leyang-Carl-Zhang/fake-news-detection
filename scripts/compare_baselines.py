# Compare MultinomialNB, LogisticRegression, LinearSVC on unified TF-IDF.
# GridSearchCV + PredefinedSplit (val score); refit=False; final fit on train only.
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.sparse import vstack as sparse_vstack
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, PredefinedSplit, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.config import (
    ensure_dirs,
    RAW_DATA_DIR,
    RESULTS_DIR,
    FIGURES_DIR,
    TRADITIONAL_ML_UNIFIED_TFIDF_MAX_FEATURES,
    TRADITIONAL_ML_UNIFIED_TFIDF_NGRAM_RANGE,
)
from src.data_loader import load_raw, get_X_y
from src.preprocess import preprocess_dataframe
from src.features import build_tfidf, fit_transform_tfidf
from src.evaluate import (
    compute_metrics,
    get_classification_report,
    save_confusion_matrix_figure,
)
from src.utils import set_seed, get_logger

TRAIN_CSV = "train.csv"
RANDOM_STATE = 42
TRAIN_RATIO = 0.7
TARGET_NAMES = ["fake", "real"]


def main():
    set_seed(RANDOM_STATE)
    ensure_dirs()
    logger = get_logger("compare_baselines")

    raw_path = RAW_DATA_DIR / TRAIN_CSV
    if not raw_path.exists():
        logger.error("data/raw/train.csv not found. Run prepare_dataset.py first.")
        return

    df = load_raw(TRAIN_CSV)
    required = ["text", "label"]
    if not all(c in df.columns for c in required):
        logger.error("Need columns 'text' and 'label'. Found: %s", list(df.columns))
        return

    logger.info("Dataset size: %d", len(df))

    df = preprocess_dataframe(df)
    X, y = get_X_y(df)

    # 70% train, 15% val, 15% test
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=(1 - TRAIN_RATIO), stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=RANDOM_STATE
    )
    logger.info("Split: train=%d, val=%d, test=%d", len(X_train), len(X_val), len(X_test))

    logger.info(
        "TF-IDF (unified traditional ML): max_features=%s, ngram_range=%s",
        TRADITIONAL_ML_UNIFIED_TFIDF_MAX_FEATURES,
        TRADITIONAL_ML_UNIFIED_TFIDF_NGRAM_RANGE,
    )
    vectorizer = build_tfidf(
        max_features=TRADITIONAL_ML_UNIFIED_TFIDF_MAX_FEATURES,
        ngram_range=TRADITIONAL_ML_UNIFIED_TFIDF_NGRAM_RANGE,
    )
    X_train_tfidf, X_val_tfidf, vectorizer = fit_transform_tfidf(
        X_train, X_val, vectorizer=vectorizer
    )
    X_test_tfidf = vectorizer.transform(X_test)
    logger.info("TF-IDF features ready")

    y_train = np.asarray(y_train)
    y_val = np.asarray(y_val)
    y_test = np.asarray(y_test)

    X_tv = sparse_vstack([X_train_tfidf, X_val_tfidf])
    y_tv = np.concatenate([y_train, y_val])
    n_train = X_train_tfidf.shape[0]
    n_val = X_val_tfidf.shape[0]
    test_fold = np.concatenate(
        [np.full(n_train, -1, dtype=np.int64), np.zeros(n_val, dtype=np.int64)]
    )
    cv = PredefinedSplit(test_fold=test_fold)

    model_specs = [
        (
            "MultinomialNB",
            MultinomialNB(),
            {"alpha": [0.5, 1.0, 2.0]},
        ),
        (
            "LogisticRegression",
            LogisticRegression(max_iter=500, random_state=RANDOM_STATE),
            {"C": [0.5, 1.0, 2.0]},
        ),
        (
            "LinearSVC",
            LinearSVC(max_iter=2000, random_state=RANDOM_STATE),
            {"C": [0.5, 1.0, 2.0]},
        ),
    ]

    results = []
    for name, base_estimator, param_grid in model_specs:
        logger.info("GridSearchCV (f1, refit=False): %s", name)
        grid = GridSearchCV(
            estimator=base_estimator,
            param_grid=param_grid,
            cv=cv,
            scoring="f1",
            refit=False,
        )
        grid.fit(X_tv, y_tv)
        best_params = grid.best_params_
        grid_best_val_f1 = float(grid.best_score_)
        logger.info("  best_params=%s, grid_best_val_f1=%.4f", best_params, grid_best_val_f1)

        final_clf = clone(base_estimator)
        final_clf.set_params(**best_params)
        final_clf.fit(X_train_tfidf, y_train)

        y_val_pred = final_clf.predict(X_val_tfidf)
        y_test_pred = final_clf.predict(X_test_tfidf)
        m_val = compute_metrics(y_val, y_val_pred)
        m_test = compute_metrics(y_test, y_test_pred)

        cm_slug = name.lower().replace(" ", "_")
        cm_path = FIGURES_DIR / f"baseline_cm_{cm_slug}.png"
        save_confusion_matrix_figure(
            y_test, y_test_pred, path=cm_path, target_names=TARGET_NAMES
        )
        logger.info("Test confusion matrix saved: %s", cm_path)

        report_str = get_classification_report(
            y_test, y_test_pred, target_names=TARGET_NAMES, digits=4
        )
        report_path = RESULTS_DIR / f"baseline_classification_report_{cm_slug}.txt"
        report_path.write_text(report_str, encoding="utf-8")
        logger.info("Test classification report saved: %s", report_path)

        results.append(
            {
                "model": name,
                "best_params": json.dumps(best_params, sort_keys=True),
                "grid_best_val_f1": grid_best_val_f1,
                "val_accuracy": m_val["accuracy"],
                "val_precision": m_val["precision"],
                "val_recall": m_val["recall"],
                "val_f1": m_val["f1"],
                "test_accuracy": m_test["accuracy"],
                "test_precision": m_test["precision"],
                "test_recall": m_test["recall"],
                "test_f1": m_test["f1"],
            }
        )

    column_order = [
        "model",
        "best_params",
        "grid_best_val_f1",
        "val_accuracy",
        "val_precision",
        "val_recall",
        "val_f1",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
    ]
    results_df = pd.DataFrame(results)[column_order]
    out_path = RESULTS_DIR / "baseline_comparison.csv"
    results_df.to_csv(out_path, index=False)
    logger.info("Results saved: %s", out_path)

    print("\n" + "=" * 70)
    print("Traditional ML baselines (fixed TF-IDF; val-based grid search per model)")
    print(
        "TF-IDF (unified): max_features=%s, ngram_range=%s"
        % (
            TRADITIONAL_ML_UNIFIED_TFIDF_MAX_FEATURES,
            TRADITIONAL_ML_UNIFIED_TFIDF_NGRAM_RANGE,
        )
    )
    print("=" * 70)
    display_df = results_df.copy()
    for c in display_df.columns:
        if c not in ("model", "best_params") and display_df[c].dtype in (
            "float64",
            "float32",
        ):
            display_df[c] = display_df[c].map(lambda x: f"{x:.4f}")
    print(display_df.to_string(index=False))
    print("=" * 70)
    print(
        "\nEach model: GridSearchCV (PredefinedSplit train/val, scoring=f1, refit=False); "
        "final estimator refit on training TF-IDF only; metrics on val and test reported above."
    )
    print("\nTest classification reports (sklearn, same format as baseline_classification_report.txt):")
    for n, _, _ in model_specs:
        slug = n.lower().replace(" ", "_")
        print(f"  {RESULTS_DIR / f'baseline_classification_report_{slug}.txt'}")
    print()


if __name__ == "__main__":
    main()
