# Clean and normalize the text column before train/val/test splits.
import re
from typing import Optional

import pandas as pd

from .config import DEFAULT_TEXT_COL, DEFAULT_LABEL_COL


def clean_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def preprocess_corpus(
    texts: pd.Series,
    clean_fn=None,
) -> pd.Series:
    clean_fn = clean_fn or clean_text
    return texts.apply(clean_fn)


def preprocess_dataframe(
    df: pd.DataFrame,
    text_col: str = DEFAULT_TEXT_COL,
    label_col: Optional[str] = DEFAULT_LABEL_COL,
    inplace: bool = False,
) -> pd.DataFrame:
    if not inplace:
        df = df.copy()
    df[text_col] = preprocess_corpus(df[text_col])
    return df
