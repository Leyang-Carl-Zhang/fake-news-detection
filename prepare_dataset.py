# Merge Fake.csv + True.csv into train.csv (title+text, labels, dedupe, shuffle).

import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
FAKE_CSV = RAW_DIR / "Fake.csv"
TRUE_CSV = RAW_DIR / "True.csv"
OUTPUT_CSV = RAW_DIR / "train.csv"

RANDOM_STATE = 42


def main():
    print("Loading data...")
    df_fake = pd.read_csv(FAKE_CSV)
    df_true = pd.read_csv(TRUE_CSV)

    def combine_title_text(row):
        title = row["title"] if pd.notna(row["title"]) else ""
        text = row["text"] if pd.notna(row["text"]) else ""
        return f"{title} {text}".strip()

    df_fake["text"] = df_fake.apply(combine_title_text, axis=1)
    df_true["text"] = df_true.apply(combine_title_text, axis=1)

    df_fake["label"] = 0
    df_true["label"] = 1

    df_fake = df_fake[["text", "label"]]
    df_true = df_true[["text", "label"]]

    df = pd.concat([df_fake, df_true], ignore_index=True)

    n_before = len(df)
    df = df.drop_duplicates(subset="text")
    n_removed = n_before - len(df)
    print(f"Deduplicated by text: removed {n_removed} rows ({n_before} -> {len(df)})")

    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved to: {OUTPUT_CSV}")

    n_fake = (df["label"] == 0).sum()
    n_real = (df["label"] == 1).sum()
    print("\n--- Dataset stats after dedup ---")
    print(f"Total samples: {len(df)}")
    print(f"Fake (label=0): {n_fake} ({100 * n_fake / len(df):.1f}%)")
    print(f"Real (label=1): {n_real} ({100 * n_real / len(df):.1f}%)")
    print("Done.")


if __name__ == "__main__":
    main()
