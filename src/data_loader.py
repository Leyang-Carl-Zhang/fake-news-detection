# Load CSVs from data/raw or data/processed.
import pandas as pd
from pathlib import Path
from typing import Optional, Tuple

from .config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    DEFAULT_TEXT_COL,
    DEFAULT_LABEL_COL,
)


def load_raw(
    filename: str,
    text_col: str = DEFAULT_TEXT_COL,
    label_col: str = DEFAULT_LABEL_COL,
    data_dir: Optional[Path] = None,
) -> pd.DataFrame:
    data_dir = data_dir or RAW_DATA_DIR
    path = Path(data_dir) / filename
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_csv(path)
    if text_col not in df.columns:
        raise ValueError(f"Text column not found: {text_col}. Columns: {list(df.columns)}")
    return df


def load_processed(
    filename: str,
    data_dir: Optional[Path] = None,
) -> pd.DataFrame:
    data_dir = data_dir or PROCESSED_DATA_DIR
    path = Path(data_dir) / filename
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path)


def get_X_y(
    df: pd.DataFrame,
    text_col: str = DEFAULT_TEXT_COL,
    label_col: str = DEFAULT_LABEL_COL,
) -> Tuple[pd.Series, pd.Series]:
    if label_col not in df.columns:
        raise ValueError(f"Label column not found: {label_col}. Columns: {list(df.columns)}")
    X = df[text_col].astype(str)
    y = df[label_col]
    return X, y
