# Logging, random seed, small helpers.
import logging
import random
import sys
from pathlib import Path

import numpy as np

from .config import LOGS_DIR, ensure_dirs


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_logger(
    name: str = "fake_news",
    log_file: bool = True,
    level: int = logging.INFO,
) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(level)
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(fmt))
    logger.addHandler(handler)

    if log_file:
        ensure_dirs()
        path = LOGS_DIR / f"{name}.log"
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter(fmt))
        logger.addHandler(file_handler)

    return logger


def safe_divide(a: float, b: float, default: float = 0.0) -> float:
    return a / b if b != 0 else default
