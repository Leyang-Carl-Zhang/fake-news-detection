# Summarize train.csv: duplicates, length stats, sample rows -> outputs/reports/.
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import RAW_DATA_DIR, REPORTS_DIR, ensure_dirs

TRAIN_CSV = "train.csv"
NUM_SAMPLE_ROWS = 3


def main():
    ensure_dirs()
    path = RAW_DATA_DIR / TRAIN_CSV
    if not path.exists():
        print(f"Error: {path} not found. Run prepare_dataset.py first.")
        return

    df = pd.read_csv(path)
    if "text" not in df.columns or "label" not in df.columns:
        print("Error: need columns 'text' and 'label'.")
        return

    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    n_total = len(df)
    log("=" * 60)
    log("Dataset quality report")
    log("=" * 60)
    log()
    log("1. Basic stats")
    log(f"   Total samples: {n_total}")
    log("   Label distribution:")
    label_counts = df["label"].value_counts().sort_index()
    for label, count in label_counts.items():
        name = "fake" if label == 0 else "real"
        pct = 100 * count / n_total
        log(f"      label={label} ({name}): {count} ({pct:.1f}%)")
    log()

    log("2. Exact duplicate text")
    n_unique_texts = df["text"].nunique()
    n_dup_rows_total = n_total - n_unique_texts
    log(f"   Unique texts: {n_unique_texts}")
    log(f"   Duplicate rows (removable): {n_dup_rows_total}")
    dup_all = df.duplicated(subset=["text"], keep=False)
    n_rows_in_dup = dup_all.sum()
    n_unique_dup_texts = df.loc[dup_all, "text"].nunique()
    log(f"   Rows in any duplicate: {n_rows_in_dup}, distinct texts: {n_unique_dup_texts}")
    df_fake = df[df["label"] == 0]
    df_real = df[df["label"] == 1]
    dup_fake = df_fake.duplicated(subset=["text"], keep=False).sum()
    dup_real = df_real.duplicated(subset=["text"], keep=False).sum()
    log(f"   Within fake (label=0): {dup_fake}")
    log(f"   Within real (label=1): {dup_real}")
    text_to_labels = df.groupby("text")["label"].nunique()
    n_cross_texts = int((text_to_labels > 1).sum())
    log(f"   Texts with both labels (conflict): {n_cross_texts}")
    log()

    log("3. Text length (word count by space) by label")
    def word_count(s):
        if pd.isna(s) or not isinstance(s, str):
            return 0
        return len(s.split())
    df["word_count"] = df["text"].apply(word_count)
    for label in [0, 1]:
        name = "fake" if label == 0 else "real"
        w = df.loc[df["label"] == label, "word_count"]
        log(f"   label={label} ({name}): mean={w.mean():.0f}, median={w.median():.0f}, min={w.min()}, max={w.max()}")
    log()

    log("4. Sample rows per class")
    for label in [0, 1]:
        name = "fake" if label == 0 else "real"
        sub = df[df["label"] == label].head(NUM_SAMPLE_ROWS)
        log(f"   --- label={label} ({name}) ---")
        for idx, row in sub.iterrows():
            text_preview = (row["text"] or "")[:120].replace("\n", " ")
            if len(str(row["text"])) > 120:
                text_preview += "..."
            log(f"   [{idx}] {text_preview}")
        log()

    report_path = REPORTS_DIR / "dataset_quality_report.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Report saved: {report_path}")


if __name__ == "__main__":
    main()
