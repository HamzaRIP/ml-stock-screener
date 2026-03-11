"""
screener/utils.py
-----------------
Shared utility functions used across the project.
"""

import os
import logging
from pathlib import Path

import pandas as pd
import numpy as np


# ── Logging ────────────────────────────────────────────────────────────────────

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a consistently formatted logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ── Paths ──────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR     = PROJECT_ROOT / "data"


def ensure_dirs() -> None:
    """Create all required project directories if they don't exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def data_path(filename: str) -> Path:
    """Return the full path for a file inside DATA_DIR."""
    return DATA_DIR / filename


# ── DataFrame helpers ──────────────────────────────────────────────────────────

def save_parquet(df: pd.DataFrame, filename: str) -> Path:
    """Save a DataFrame to DATA_DIR as parquet and return the path."""
    ensure_dirs()
    path = data_path(filename)
    df.to_parquet(path)
    return path


def load_parquet(filename: str) -> pd.DataFrame:
    """Load a parquet file from DATA_DIR."""
    path = data_path(filename)
    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {path}\n"
            f"Have you run the data download step yet?"
        )
    return pd.read_parquet(path)


def load_csv(filename: str, **kwargs) -> pd.DataFrame:
    """Load a CSV file from DATA_DIR."""
    path = data_path(filename)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path, **kwargs)


# ── Financial helpers ──────────────────────────────────────────────────────────

def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns from a price DataFrame."""
    return np.log(prices / prices.shift(1)).dropna(how="all")


def compute_monthly_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Resample prices to month-end and compute simple returns."""
    return prices.resample("ME").last().pct_change().dropna(how="all")


def cross_sectional_rank(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rank each column cross-sectionally (per row) on a 0–1 scale.
    Removes market-wide effects so features are comparable across time.
    """
    return df.rank(axis=1, pct=True)


def winsorize(df: pd.DataFrame, lower: float = 0.01, upper: float = 0.99) -> pd.DataFrame:
    """
    Clip extreme values at the given quantiles (per column).
    Prevents outliers from dominating the model.
    """
    return df.clip(
        lower=df.quantile(lower),
        upper=df.quantile(upper),
        axis=1,
    )
