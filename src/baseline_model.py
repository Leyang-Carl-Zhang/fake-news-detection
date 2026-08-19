# TF-IDF + LogisticRegression pipeline: build, train, save, load.
from pathlib import Path
from typing import Optional, Union

import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .config import (
    BASELINE_RANDOM_STATE,
    MODELS_DIR,
    TRADITIONAL_ML_UNIFIED_TFIDF_MAX_FEATURES,
    TRADITIONAL_ML_UNIFIED_TFIDF_NGRAM_RANGE,
)
from .features import build_tfidf


def create_baseline_pipeline(
    max_features: int = TRADITIONAL_ML_UNIFIED_TFIDF_MAX_FEATURES,
    ngram_range=TRADITIONAL_ML_UNIFIED_TFIDF_NGRAM_RANGE,
    random_state: int = BASELINE_RANDOM_STATE,
    C: float = 1.0,
) -> Pipeline:
    vectorizer = build_tfidf(
        max_features=max_features,
        ngram_range=ngram_range,
    )
    clf = LogisticRegression(
        max_iter=500,
        random_state=random_state,
        C=C,
    )
    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def train_baseline(
    X_train,
    y_train,
    pipeline: Optional[Pipeline] = None,
    **pipeline_kwargs,
) -> Pipeline:
    if pipeline is None:
        pipeline = create_baseline_pipeline(**pipeline_kwargs)
    pipeline.fit(X_train, y_train)
    return pipeline


def predict_baseline(pipeline: Pipeline, X) -> np.ndarray:
    return pipeline.predict(X)


def save_baseline(pipeline: Pipeline, path: Optional[Union[str, Path]] = None) -> Path:
    path = path or MODELS_DIR / "baseline_pipeline.joblib"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def load_baseline(path: Optional[Union[str, Path]] = None) -> Pipeline:
    path = path or MODELS_DIR / "baseline_pipeline.joblib"
    return joblib.load(path)
