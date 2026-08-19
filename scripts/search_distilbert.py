# Grid over learning_rate x max_length; pick best on val F1 (ties: val acc, shorter seq, smaller lr); one test eval.
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

from src.config import ensure_dirs, MODELS_DIR, RESULTS_DIR
from src.evaluate import get_classification_report, save_confusion_matrix_figure
from src.utils import set_seed, get_logger

# Load run_distilbert as a module (sibling script, not a package)
_spec = importlib.util.spec_from_file_location(
    "run_distilbert_mod", ROOT / "scripts" / "run_distilbert.py"
)
rd = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(rd)

LR_GRID = (2e-5, 3e-5, 5e-5)
MAX_LENGTH_GRID = (128, 256)
SEARCH_ROOT = MODELS_DIR / "distilbert_search"
SEARCH_CSV = RESULTS_DIR / "distilbert_search.csv"


def _checkpoint_repo_relative(checkpoint_path: str) -> str:
    """Store paths in CSV relative to repo root for portability (rows keep absolute paths)."""
    if not checkpoint_path:
        return checkpoint_path
    try:
        return Path(checkpoint_path).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return checkpoint_path


def _run_label(lr: float, max_length: int) -> str:
    return f"lr_{lr}_ml_{max_length}"


def _inter_group_selection_key(row: dict):
    # Pick one search run on val only: val_f1, val_acc, shorter max_length, smaller lr.
    return (
        row["val_f1"],
        row["val_accuracy"],
        -int(row["max_length"]),
        -float(row["learning_rate"]),
    )


def _resolve_checkpoint_path(out: dict, run_dir: Path, lr: float, max_length: int, logger) -> str:
    # Prefer Trainer best checkpoint; else warn and use largest checkpoint-* step.
    best_ckpt = (out.get("best_checkpoint") or "").strip()
    if best_ckpt:
        return best_ckpt

    logger.warning(
        "Trainer.state.best_model_checkpoint is empty for run_dir=%s (lr=%s, max_length=%s). "
        "Falling back to the checkpoint-* subdirectory with the largest numeric suffix.",
        run_dir,
        lr,
        max_length,
    )
    checkpoints = sorted(
        run_dir.glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0,
    )
    if checkpoints:
        fallback = str(checkpoints[-1])
        logger.warning("Using fallback checkpoint path: %s", fallback)
        return fallback

    logger.warning(
        "No checkpoint-* subdirectories under %s; using run output_dir as last resort: %s",
        run_dir,
        run_dir,
    )
    return str(run_dir)


def evaluate_from_checkpoint(
    checkpoint_dir: str,
    max_length: int,
    X_val,
    y_val,
    X_test,
    y_test,
    *,
    device: torch.device,
    batch_size: int,
    logger,
):
    # Load checkpoint; compute val/test metrics and collect test preds.
    tokenizer = AutoTokenizer.from_pretrained(rd.MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir, num_labels=2)
    model.to(device)

    val_dataset = rd.TextLabelDataset(X_val, y_val, tokenizer, max_length=max_length)
    test_dataset = rd.TextLabelDataset(X_test, y_test, tokenizer, max_length=max_length)

    eval_out_dir = MODELS_DIR / "distilbert_eval_tmp"
    eval_out_dir.mkdir(parents=True, exist_ok=True)
    eval_args = TrainingArguments(
        output_dir=str(eval_out_dir),
        per_device_eval_batch_size=batch_size,
    )
    trainer = Trainer(
        model=model,
        args=eval_args,
        compute_metrics=rd.compute_metrics,
    )

    val_out = trainer.evaluate(eval_dataset=val_dataset)
    test_out = trainer.evaluate(eval_dataset=test_dataset)
    test_pred = trainer.predict(test_dataset)
    test_pred_labels = test_pred.predictions.argmax(axis=-1)

    val_metrics = rd.flatten_eval_metrics(val_out)
    test_metrics = rd.flatten_eval_metrics(test_out)
    return {
        "trainer": trainer,
        "tokenizer": tokenizer,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_pred_labels": test_pred_labels,
        "test_label_ids": test_pred.label_ids,
    }


def main():
    set_seed(rd.RANDOM_STATE)
    ensure_dirs()
    logger = get_logger("search_distilbert")

    if not rd.ACCELERATE_AVAILABLE:
        raise ImportError(
            "accelerate>=1.1.0 is required. pip install -U \"accelerate>=1.1.0\""
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = (
        rd.BATCH_SIZE_CUDA if device.type == "cuda" else rd.BATCH_SIZE_CPU
    )
    logger.info("Device: %s, batch_size: %d", device, batch_size)

    try:
        X_train, y_train, X_val, y_val, X_test, y_test, _ = rd.load_distilbert_split_from_raw(
            logger
        )
    except (FileNotFoundError, ValueError) as e:
        logger.error("%s", e)
        return

    SEARCH_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []

    for lr in LR_GRID:
        for max_length in MAX_LENGTH_GRID:
            label = _run_label(lr, max_length)
            run_dir = SEARCH_ROOT / label
            logger.info("=== Search run: lr=%s max_length=%d -> %s ===", lr, max_length, run_dir)

            out = rd.train_distilbert_one_run(
                X_train,
                y_train,
                X_val,
                y_val,
                X_test,
                y_test,
                learning_rate=lr,
                max_length=max_length,
                output_dir=run_dir,
                device=device,
                batch_size=batch_size,
                logger=logger,
                run_test=False,
            )

            best_ckpt = _resolve_checkpoint_path(out, run_dir, lr, max_length, logger)
            rows.append(
                {
                    "learning_rate": lr,
                    "max_length": max_length,
                    "best_checkpoint": best_ckpt,
                    "val_f1": out["val_f1"],
                    "val_accuracy": out["val_accuracy"],
                }
            )

            trainer = out["trainer"]
            del trainer, out
            if device.type == "cuda":
                torch.cuda.empty_cache()

    best_i = max(range(len(rows)), key=lambda i: _inter_group_selection_key(rows[i]))
    for i, row in enumerate(rows):
        row["selected"] = i == best_i

    col_order = [
        "learning_rate",
        "max_length",
        "best_checkpoint",
        "val_f1",
        "val_accuracy",
        "selected",
    ]
    df = pd.DataFrame(rows)[col_order].copy()
    df["best_checkpoint"] = df["best_checkpoint"].astype(str).map(_checkpoint_repo_relative)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(SEARCH_CSV, index=False)
    logger.info("Search table saved: %s", SEARCH_CSV)

    chosen = rows[best_i]
    logger.info(
        "Selected config (val_f1, then val_accuracy, then smaller max_length, "
        "then smaller lr): lr=%s, max_length=%s, ckpt=%s",
        chosen["learning_rate"],
        chosen["max_length"],
        chosen["best_checkpoint"],
    )

    fin = evaluate_from_checkpoint(
        chosen["best_checkpoint"],
        int(chosen["max_length"]),
        X_val,
        y_val,
        X_test,
        y_test,
        device=device,
        batch_size=batch_size,
        logger=logger,
    )

    report_str = get_classification_report(
        fin["test_label_ids"],
        fin["test_pred_labels"],
        target_names=rd.TARGET_NAMES,
        digits=4,
    )
    save_confusion_matrix_figure(
        fin["test_label_ids"],
        fin["test_pred_labels"],
        path=rd.DISTILBERT_CM_PNG,
        target_names=rd.TARGET_NAMES,
    )
    logger.info("Confusion matrix saved: %s", rd.DISTILBERT_CM_PNG)

    rd.DISTILBERT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    fin["trainer"].save_model(str(rd.DISTILBERT_MODEL_DIR))
    fin["tokenizer"].save_pretrained(str(rd.DISTILBERT_MODEL_DIR))
    logger.info("Final model saved: %s", rd.DISTILBERT_MODEL_DIR)

    try:
        search_csv_rel = SEARCH_CSV.resolve().relative_to(ROOT.resolve())
        search_csv_saved = search_csv_rel.as_posix()
    except ValueError:
        search_csv_saved = str(SEARCH_CSV)

    metrics_payload = {
        "validation": fin["val_metrics"],
        "test": fin["test_metrics"],
        "selected_learning_rate": chosen["learning_rate"],
        "selected_max_length": int(chosen["max_length"]),
        "search_csv": search_csv_saved,
    }
    with open(rd.METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    rd.REPORT_TXT.write_text(report_str, encoding="utf-8")
    logger.info("Metrics saved: %s", rd.METRICS_JSON)

    print("\n" + "=" * 70)
    print("DistilBERT search complete")
    print("=" * 70)
    print(df.to_string(index=False))
    print("=" * 70)
    print(
        "\nSelected (val_f1; ties: val_acc, then smaller max_length, then smaller lr):",
        chosen["learning_rate"],
        chosen["max_length"],
    )
    print("Test metrics (selected config only):", fin["test_metrics"])
    print("Search CSV:", SEARCH_CSV)
    print("Saved model:", rd.DISTILBERT_MODEL_DIR)
    print("=" * 70)


if __name__ == "__main__":
    main()
