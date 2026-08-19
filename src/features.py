# TF-IDF feature helpers for classical baselines.
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import BASELINE_MAX_FEATURES, BASELINE_NGRAM_RANGE


def build_tfidf(
    max_features: int = BASELINE_MAX_FEATURES,
    ngram_range: Tuple[int, int] = BASELINE_NGRAM_RANGE,
) -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        stop_words="english",
        sublinear_tf=True,
    )


def fit_transform_tfidf(
    X_train: pd.Series,
    X_val_or_test: Optional[pd.Series] = None,
    vectorizer: Optional[TfidfVectorizer] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], TfidfVectorizer]:
    vectorizer = vectorizer or build_tfidf()
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf = vectorizer.transform(X_val_or_test) if (X_val_or_test is not None and len(X_val_or_test) > 0) else None
    return X_train_tfidf, X_val_tfidf, vectorizer
