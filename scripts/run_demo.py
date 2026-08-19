# Load baseline_pipeline.joblib and print a few hard-coded sample predictions.
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR
from src.preprocess import clean_text

BASELINE_PATH = MODELS_DIR / "baseline_pipeline.joblib"


def main():
    if not BASELINE_PATH.exists():
        print(f"Model not found: {BASELINE_PATH}")
        print("Run the baseline first: python scripts/run_baseline.py")
        return

    import joblib
    pipeline = joblib.load(BASELINE_PATH)

    # One fake-like (clickbait), one real-like (Reuters-style), one ambiguous
    samples = [
        ("fake-like (clickbait)", "BREAKING: Secret government plan finally exposed! Doctors hate this shocking discovery and officials do not want you to know the truth."),
        ("real-like (Reuters-style)", "WASHINGTON (Reuters) - U.S. officials said on Tuesday that the administration would review the new policy after meeting with congressional leaders."),
        ("ambiguous", "The company announced a major update to its product line on Monday, saying the new version would improve performance and reduce cost for users."),
    ]

    print("=" * 60)
    print("Fake News Detection – Demo (baseline: TF-IDF + Logistic Regression)")
    print("=" * 60)
    print("Label: 0 = fake, 1 = real\n")

    for i, (kind, text) in enumerate(samples, 1):
        cleaned = clean_text(text)
        pred = pipeline.predict([cleaned])[0]
        label_str = "real" if pred == 1 else "fake"
        print(f"Example {i} ({kind}):")
        print(f"  Input:  {text[:70]}{'...' if len(text) > 70 else ''}")
        print(f"  Output: {pred} ({label_str})")
        print()

    print("=" * 60)
    print("Demo complete.")


if __name__ == "__main__":
    main()
