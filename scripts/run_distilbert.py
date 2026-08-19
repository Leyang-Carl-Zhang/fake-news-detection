# Fine-tune DistilBERT (Hugging Face + PyTorch); 70/15/15 stratified split, seed 42.
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
import transformers
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EvalPrediction,
)

TRANSFORMERS_VERSION = getattr(transformers, "__version__", "unknown")
TORCH_VERSION = torch.__version__
CUDA_AVAILABLE = torch.cuda.is_available()
CUDA_DEVICE_NAME = torch.cuda.get_device_name(0) if CUDA_AVAILABLE else None

try:
    import accelerate
    ACCELERATE_VERSION = getattr(accelerate, "__version__", "unknown")
    ACCELERATE_AVAILABLE = True
except ImportError:
    ACCELERATE_VERSION = None
    ACCELERATE_AVAILABLE = False

from src.config import ensure_dirs, RAW_DATA_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR
from src.data_loader import load_raw, get_X_y
from src.preprocess import preprocess_dataframe
from src.evaluate import (
    compute_metrics as sklearn_compute_metrics,
    get_classification_report,
    save_confusion_matrix_figure,
)
from src.utils import set_seed, get_logger

# Training config
TRAIN_CSV = "train.csv"
MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256
EPOCHS = 2
LR = 2e-5
RANDOM_STATE = 42
TRAIN_RATIO = 0.7
TARGET_NAMES = ["fake", "real"]
BATCH_SIZE_CUDA = 16
BATCH_SIZE_CPU = 8

# Output paths
DISTILBERT_MODEL_DIR = MODELS_DIR / "distilbert_model"
METRICS_JSON = RESULTS_DIR / "distilbert_metrics.json"
REPORT_TXT = RESULTS_DIR / "distilbert_classification_report.txt"
DISTILBERT_CM_PNG = FIGURES_DIR / "distilbert_confusion_matrix.png"


# Tokenized text + labels for Hugging Face Trainer.
class TextLabelDataset(Dataset):

    def __init__(self, texts, labels, tokenizer, max_length=256):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        text = self.texts[i] if self.texts[i] else ""
        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[i], dtype=torch.long),
        }


def compute_metrics(eval_pred: EvalPrediction):
    # Trainer callback: binary accuracy, precision, recall, F1.
    preds = eval_pred.predictions.argmax(axis=-1)
    labels = eval_pred.label_ids
    return sklearn_compute_metrics(labels, preds, average="binary")


def _build_distilbert_training_args(base: dict) -> TrainingArguments:
    # Epoch eval + epoch saves + load_best_model_at_end by eval_f1; raise if API missing.
    merged = {
        **base,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_f1",
        "greater_is_better": True,
    }
    try:
        return TrainingArguments(eval_strategy="epoch", **merged)
    except TypeError as err_eval_strategy:
        try:
            return TrainingArguments(evaluation_strategy="epoch", **merged)
        except TypeError as err_evaluation_strategy:
            raise RuntimeError(
                "Cannot construct TrainingArguments with epoch evaluation, epoch "
                "checkpoint saving, and load_best_model_at_end (metric_for_best_model="
                "'eval_f1'). Upgrade transformers (e.g. pip install -U transformers). "
                f"eval_strategy attempt: {err_eval_strategy!r}; "
                f"evaluation_strategy attempt: {err_evaluation_strategy!r}"
            ) from err_evaluation_strategy


def flatten_eval_metrics(d: Dict[str, Any]) -> Dict[str, float]:
    return {
        k.replace("eval_", ""): float(v)
        for k, v in d.items()
        if isinstance(v, (int, float))
    }


def load_distilbert_split_from_raw(
    logger,
) -> Tuple[List, List, List, List, List, List, int]:
    # train.csv -> preprocess -> same 70/15/15 split as baselines; lists for X/y.
    raw_path = RAW_DATA_DIR / TRAIN_CSV
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing {raw_path}; run prepare_dataset.py first.")

    df = load_raw(TRAIN_CSV)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("Need columns 'text' and 'label'.")

    df = preprocess_dataframe(df)
    X, y = get_X_y(df)
    X, y = X.tolist(), y.tolist()
    n = len(X)
    logger.info("Dataset size: %d", n)

    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=(1 - TRAIN_RATIO), stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=RANDOM_STATE
    )
    logger.info("Split: train=%d, val=%d, test=%d", len(X_train), len(X_val), len(X_test))
    return X_train, y_train, X_val, y_val, X_test, y_test, n


def train_distilbert_one_run(
    X_train: List,
    y_train: List,
    X_val: List,
    y_val: List,
    X_test: List,
    y_test: List,
    *,
    learning_rate: float,
    max_length: int,
    output_dir: Path,
    device: torch.device,
    batch_size: int,
    logger,
    run_test: bool,
) -> Dict[str, Any]:
    # One fine-tune: epoch val, reload best checkpoint; optional test eval (not for selection).
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.to(device)

    train_dataset = TextLabelDataset(X_train, y_train, tokenizer, max_length=max_length)
    val_dataset = TextLabelDataset(X_val, y_val, tokenizer, max_length=max_length)
    test_dataset = TextLabelDataset(X_test, y_test, tokenizer, max_length=max_length)

    output_dir.mkdir(parents=True, exist_ok=True)
    base = dict(
        output_dir=str(output_dir),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=EPOCHS,
        learning_rate=learning_rate,
        logging_steps=100,
        seed=RANDOM_STATE,
    )
    training_args = _build_distilbert_training_args(base)
    logger.info(
        "TrainingArguments: lr=%s, max_length=%d, output_dir=%s",
        learning_rate,
        max_length,
        output_dir,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    logger.info("Start training DistilBERT...")
    trainer.train()
    logger.info("Training done (best checkpoint loaded into trainer.model if available)")
    best_ckpt = getattr(trainer.state, "best_model_checkpoint", None)
    if best_ckpt:
        logger.info("Best checkpoint: %s", best_ckpt)

    val_out = trainer.evaluate(eval_dataset=val_dataset)
    val_metrics = flatten_eval_metrics(val_out)

    result: Dict[str, Any] = {
        "val_metrics": val_metrics,
        "val_f1": val_metrics["f1"],
        "val_accuracy": val_metrics["accuracy"],
        "best_checkpoint": str(best_ckpt) if best_ckpt else "",
        "trainer": trainer,
        "tokenizer": tokenizer,
        "test_dataset": test_dataset,
    }

    if run_test:
        test_out = trainer.evaluate(eval_dataset=test_dataset)
        test_metrics = flatten_eval_metrics(test_out)
        test_pred = trainer.predict(test_dataset)
        test_pred_labels = test_pred.predictions.argmax(axis=-1)
        result["test_metrics"] = test_metrics
        result["test_pred_labels"] = test_pred_labels
        result["test_label_ids"] = test_pred.label_ids
    else:
        result["test_metrics"] = None
        result["test_pred_labels"] = None
        result["test_label_ids"] = None

    return result


def main():
    set_seed(RANDOM_STATE)
    ensure_dirs()
    logger = get_logger("run_distilbert")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = BATCH_SIZE_CUDA if (device.type == "cuda") else BATCH_SIZE_CPU

    print("torch version:", TORCH_VERSION)
    print("transformers version:", TRANSFORMERS_VERSION)
    print("accelerate version:", ACCELERATE_VERSION if ACCELERATE_AVAILABLE else "not installed")
    print("torch.cuda.is_available():", CUDA_AVAILABLE)
    if CUDA_AVAILABLE and CUDA_DEVICE_NAME:
        print("CUDA device name:", CUDA_DEVICE_NAME)
    print("selected device:", device)
    print("batch_size:", batch_size)
    logger.info("Using device: %s, batch_size: %d", device, batch_size)

    if not ACCELERATE_AVAILABLE:
        raise ImportError(
            "Using the Trainer with PyTorch requires accelerate>=1.1.0. "
            'Please run: pip install -U "accelerate>=1.1.0"'
        )

    try:
        X_train, y_train, X_val, y_val, X_test, y_test, n = load_distilbert_split_from_raw(
            logger
        )
    except (FileNotFoundError, ValueError) as e:
        logger.error("%s", e)
        return

    logger.info(
        "TrainingArguments: epoch eval/save, load_best_model_at_end=True, "
        "metric_for_best_model=eval_f1"
    )
    out = train_distilbert_one_run(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        learning_rate=LR,
        max_length=MAX_LENGTH,
        output_dir=MODELS_DIR / "distilbert_trainer_run",
        device=device,
        batch_size=batch_size,
        logger=logger,
        run_test=True,
    )

    val_metrics = out["val_metrics"]
    test_metrics = out["test_metrics"]
    test_pred_labels = out["test_pred_labels"]
    test_label_ids = out["test_label_ids"]
    trainer = out["trainer"]
    tokenizer = out["tokenizer"]

    report_str = get_classification_report(
        test_label_ids, test_pred_labels, target_names=TARGET_NAMES, digits=4
    )

    save_confusion_matrix_figure(
        test_label_ids,
        test_pred_labels,
        path=DISTILBERT_CM_PNG,
        target_names=TARGET_NAMES,
    )
    logger.info("Confusion matrix saved: %s", DISTILBERT_CM_PNG)

    DISTILBERT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(DISTILBERT_MODEL_DIR))
    tokenizer.save_pretrained(str(DISTILBERT_MODEL_DIR))
    logger.info("Model saved: %s", DISTILBERT_MODEL_DIR)

    metrics_payload = {"validation": val_metrics, "test": test_metrics}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    REPORT_TXT.write_text(report_str, encoding="utf-8")
    logger.info("Metrics saved: %s", METRICS_JSON)
    logger.info("Report saved: %s", REPORT_TXT)

    print("\n" + "=" * 60)
    print("DistilBERT training complete")
    print("=" * 60)
    print("Validation:", val_metrics)
    print("Test:", test_metrics)
    print("\nTest classification report:\n", report_str)
    print("Model:", DISTILBERT_MODEL_DIR)
    print("Metrics:", METRICS_JSON)
    print("Report:", REPORT_TXT)
    print("Confusion matrix:", DISTILBERT_CM_PNG)
    print("=" * 60)


if __name__ == "__main__":
    main()
