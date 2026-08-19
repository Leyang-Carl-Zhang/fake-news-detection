# Download Kaggle dataset via kagglehub; copy Fake.csv / True.csv into data/raw/.

import shutil
from pathlib import Path

import kagglehub

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

DATASET_HANDLE = "clmentbisaillon/fake-and-real-news-dataset"
FILES_TO_COPY = ["Fake.csv", "True.csv"]


def main():
    print("Downloading dataset...")
    download_path = kagglehub.dataset_download(DATASET_HANDLE)
    print(f"Dataset downloaded to: {download_path}")

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    download_dir = Path(download_path)
    copied = []
    for filename in FILES_TO_COPY:
        src = download_dir / filename
        if not src.exists():
            print(f"Warning: file not found {src}, skipping")
            continue
        dst = RAW_DATA_DIR / filename
        shutil.copy2(src, dst)
        copied.append(filename)
        print(f"  Copied: {filename} -> {dst}")

    if copied:
        print(f"\nDone. Files copied to {RAW_DATA_DIR}:")
        for name in copied:
            print(f"  - {name}")
    else:
        print("\nNo files copied. Check that the dataset contains Fake.csv and True.csv.")


if __name__ == "__main__":
    main()
