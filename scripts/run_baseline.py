# Train TF-IDF + LogisticRegression on train.csv; 70/15/15 split; save joblib and metrics.
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.model_selection import train_test_split

from src.config import (
    ensure_dirs,
    RAW_DATA_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    TRADITIONAL_ML_UNIFIED_TFIDF_MAX_FEATURES,
    TRADITIONAL_ML_UNIFIED_TFIDF_NGRAM_RANGE,
)
from src.data_loader import load_raw, get_X_y
from src.preprocess import preprocess_dataframe
from src.baseline_model import train_baseline, save_baseline
from src.evaluate import (
    compute_metrics,
    get_classification_report,
    save_metrics_json,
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
    logger = get_logger("run_baseline")

    raw_path = RAW_DATA_DIR / TRAIN_CSV
    if not raw_path.exists():
        logger.error("Data file not found: %s. Run prepare_dataset.py first.", raw_path)
        return

    df = load_raw(TRAIN_CSV)
    required = ["text", "label"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        logger.error("Missing columns: %s. Found: %s", missing, list(df.columns))
        return

    logger.info("Dataset size: %d", len(df))

    df = preprocess_dataframe(df)
    X, y = get_X_y(df)

    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=(1 - TRAIN_RATIO), stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=RANDOM_STATE
    )

    logger.info("Train: %d, Val: %d, Test: %d", len(X_train), len(X_val), len(X_test))

    logger.info(
        "TF-IDF (unified): max_features=%s, ngram_range=%s",
        TRADITIONAL_ML_UNIFIED_TFIDF_MAX_FEATURES,
        TRADITIONAL_ML_UNIFIED_TFIDF_NGRAM_RANGE,
    )
    pipeline = train_baseline(
        X_train,
        y_train,
        max_features=TRADITIONAL_ML_UNIFIED_TFIDF_MAX_FEATURES,
        ngram_range=TRADITIONAL_ML_UNIFIED_TFIDF_NGRAM_RANGE,
    )
    logger.info("TF-IDF + Logistic Regression training done")

    y_val_pred = pipeline.predict(X_val)
    y_test_pred = pipeline.predict(X_test)

    metrics_val = compute_metrics(y_val, y_val_pred)
    metrics_test = compute_metrics(y_test, y_test_pred)

    logger.info("Val  - accuracy=%.4f, precision=%.4f, recall=%.4f, f1=%.4f",
                metrics_val["accuracy"], metrics_val["precision"],
                metrics_val["recall"], metrics_val["f1"])
    logger.info("Test - accuracy=%.4f, precision=%.4f, recall=%.4f, f1=%.4f",
                metrics_test["accuracy"], metrics_test["precision"],
                metrics_test["recall"], metrics_test["f1"])

    report_str = get_classification_report(y_test, y_test_pred, target_names=TARGET_NAMES)
    logger.info("Test classification report:\n%s", report_str)

    pipeline_path = MODELS_DIR / "baseline_pipeline.joblib"
    save_baseline(pipeline, path=pipeline_path)
    logger.info("Model saved: %s", pipeline_path)

    metrics_path = RESULTS_DIR / "baseline_metrics.json"
    save_metrics_json(
        {"validation": metrics_val, "test": metrics_test},
        path=metrics_path,
    )
    logger.info("Metrics saved: %s", metrics_path)

    report_path = RESULTS_DIR / "baseline_classification_report.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_str, encoding="utf-8")
    logger.info("Classification report saved: %s", report_path)

    cm_path = FIGURES_DIR / "baseline_confusion_matrix.png"
    save_confusion_matrix_figure(
        y_test, y_test_pred, path=cm_path, target_names=TARGET_NAMES
    )
    logger.info("Confusion matrix saved: %s", cm_path)

    print("\n" + "=" * 50)
    print("Baseline run complete")
    print("=" * 50)
    print(
        "TF-IDF (unified): max_features=%s, ngram_range=%s"
        % (
            TRADITIONAL_ML_UNIFIED_TFIDF_MAX_FEATURES,
            TRADITIONAL_ML_UNIFIED_TFIDF_NGRAM_RANGE,
        )
    )
    print("Dataset size:", len(df))
    print("Train / Val / Test:", len(X_train), "/", len(X_val), "/", len(X_test))
    print("\nValidation: accuracy=%.4f, precision=%.4f, recall=%.4f, f1=%.4f" % (
        metrics_val["accuracy"], metrics_val["precision"],
        metrics_val["recall"], metrics_val["f1"]))
    print("Test:       accuracy=%.4f, precision=%.4f, recall=%.4f, f1=%.4f" % (
        metrics_test["accuracy"], metrics_test["precision"],
        metrics_test["recall"], metrics_test["f1"]))
    print("\nOutputs:")
    print("  Model:", pipeline_path)
    print("  Metrics:", metrics_path)
    print("  Report:", report_path)
    print("  Confusion matrix:", cm_path)


if __name__ == "__main__":
    main()
