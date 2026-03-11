"""
screener/features.py
--------------------
Feature engineering for the ML stock screener.

Every feature is computed using ONLY past data — no lookahead bias.
All features are computed at month-end, aligned with the prediction target.

Feature Groups
--------------
    1. Momentum       — how strongly has the stock been trending?
    2. Mean Reversion — is the stock overextended vs its recent average?
    3. Volatility     — how risky/stable has the stock been?
    4. Volume         — is volume confirming the price trend?

Public API
----------
    compute_features(prices, daily_returns) → pd.DataFrame
    normalize_features(features)            → pd.DataFrame
    run_feature_pipeline(data)              → pd.DataFrame
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import (
    get_logger,
    save_parquet,
    load_parquet,
    data_path,
    cross_sectional_rank,
    winsorize,
)

logger = get_logger(__name__)

_F_FEATURES      = "features.parquet"
_F_FEATURES_NORM = "features_normalized.parquet"


# ── Helper ─────────────────────────────────────────────────────────────────────

def _monthly_snapshot(daily: pd.DataFrame) -> pd.DataFrame:
    """Resample a daily DataFrame to month-end by taking the last value."""
    return daily.resample("ME").last()


# ── 1. Momentum Features ───────────────────────────────────────────────────────

def momentum_features(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Momentum = how strongly has the stock been trending upward?

    The core idea: stocks that have been going up tend to keep going up
    over the next 1-12 months. This is one of the most well-documented
    anomalies in finance (Jegadeesh & Titman, 1993).

    Features
    --------
    mom_1m       : 1-month return
    mom_3m       : 3-month return
    mom_6m       : 6-month return
    mom_12m      : 12-month return
    mom_12m_skip : 12M return skipping the most recent month
                   (avoids short-term reversal contaminating signal)
    high_52w_ratio : price / 52-week high (how close to yearly high?)
    """
    logger.info("Computing momentum features...")

    mp = _monthly_snapshot(prices)

    feats_dict = {}
    feats_dict["mom_1m"]         = mp.pct_change(1)
    feats_dict["mom_3m"]         = mp.pct_change(3)
    feats_dict["mom_6m"]         = mp.pct_change(6)
    feats_dict["mom_12m"]        = mp.pct_change(12)
    feats_dict["mom_12m_skip"]   = mp.pct_change(12).shift(1)

    rolling_max = prices.rolling(252, min_periods=200).max()
    feats_dict["high_52w_ratio"] = _monthly_snapshot(prices / rolling_max)

    return pd.concat(feats_dict, axis=1)


# ── 2. Mean Reversion Features ─────────────────────────────────────────────────

def mean_reversion_features(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Mean reversion = is the stock overextended vs its recent average?

    Features
    --------
    rsi_14      : Relative Strength Index (overbought/oversold)
    dist_ma_50  : % distance from 50-day moving average
    dist_ma_200 : % distance from 200-day moving average
    bb_position : position within Bollinger Bands (0=lower, 1=upper)
    """
    logger.info("Computing mean reversion features...")

    feats_dict = {}

    # RSI
    delta = prices.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, np.nan)
    rsi   = 100 - (100 / (1 + rs))
    feats_dict["rsi_14"] = _monthly_snapshot(rsi)

    # Distance from moving averages
    ma_50  = prices.rolling(50,  min_periods=40).mean()
    ma_200 = prices.rolling(200, min_periods=150).mean()
    feats_dict["dist_ma_50"]  = _monthly_snapshot((prices - ma_50)  / ma_50)
    feats_dict["dist_ma_200"] = _monthly_snapshot((prices - ma_200) / ma_200)

    # Bollinger Band position
    rolling_mean = prices.rolling(20).mean()
    rolling_std  = prices.rolling(20).std()
    upper        = rolling_mean + 2 * rolling_std
    lower        = rolling_mean - 2 * rolling_std
    bb_pos       = (prices - lower) / (upper - lower).replace(0, np.nan)
    feats_dict["bb_position"] = _monthly_snapshot(bb_pos)

    return pd.concat(feats_dict, axis=1)


# ── 3. Volatility Features ─────────────────────────────────────────────────────

def volatility_features(daily_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Volatility = how risky/stable has the stock been?

    Features
    --------
    vol_1m    : 1-month realized volatility (annualized)
    vol_3m    : 3-month realized volatility (annualized)
    vol_6m    : 6-month realized volatility (annualized)
    vol_ratio : vol_1m / vol_6m  (is risk expanding or contracting?)
    """
    logger.info("Computing volatility features...")

    feats_dict = {}
    feats_dict["vol_1m"] = _monthly_snapshot(
        daily_returns.rolling(21,  min_periods=15).std() * np.sqrt(252)
    )
    feats_dict["vol_3m"] = _monthly_snapshot(
        daily_returns.rolling(63,  min_periods=50).std() * np.sqrt(252)
    )
    feats_dict["vol_6m"] = _monthly_snapshot(
        daily_returns.rolling(126, min_periods=100).std() * np.sqrt(252)
    )

    vol_1m = daily_returns.rolling(21,  min_periods=15).std()
    vol_6m = daily_returns.rolling(126, min_periods=100).std()
    feats_dict["vol_ratio"] = _monthly_snapshot(vol_1m / vol_6m.replace(0, np.nan))

    return pd.concat(feats_dict, axis=1)


# ── Master feature builder ─────────────────────────────────────────────────────

def compute_features(
    prices: pd.DataFrame,
    daily_returns: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute all features and combine into a single DataFrame.

    Parameters
    ----------
    prices        : daily adjusted close prices  (days x tickers)
    daily_returns : daily log returns            (days x tickers)

    Returns
    -------
    pd.DataFrame with MultiIndex columns: (feature_name, ticker)
    """
    logger.info("--- Feature Engineering Start -----------------")

    parts = []
    parts.append(momentum_features(prices))
    parts.append(mean_reversion_features(prices))
    parts.append(volatility_features(daily_returns))

    features = pd.concat(parts, axis=1)

    feature_names = features.columns.get_level_values(0).unique().tolist()
    logger.info("Features computed: %s", feature_names)
    logger.info("Feature matrix shape: %s", features.shape)

    save_parquet(features, _F_FEATURES)
    return features


# ── Normalization ──────────────────────────────────────────────────────────────

def normalize_features(features: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize features using cross-sectional ranking.

    Steps
    -----
    1. Winsorize: clip extreme outliers at 1st/99th percentile
    2. Cross-sectional rank: rank each stock within each month (0 to 1 scale)

    Returns
    -------
    pd.DataFrame - same shape as input, values now in [0, 1]
    """
    logger.info("Normalizing features...")

    normalized_parts = {}
    for feat_name in features.columns.get_level_values(0).unique():
        feat_df = features[feat_name]
        feat_df = winsorize(feat_df)
        feat_df = cross_sectional_rank(feat_df)
        normalized_parts[feat_name] = feat_df

    normalized = pd.concat(normalized_parts, axis=1)
    save_parquet(normalized, _F_FEATURES_NORM)
    logger.info("Normalized features shape: %s", normalized.shape)
    return normalized


# ── Align features with target ─────────────────────────────────────────────────

def align_features_target(
    features_norm: pd.DataFrame,
    target: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Convert wide feature matrix into ML-ready format.

    Returns
    -------
    X : pd.DataFrame  shape (n_samples, n_features)  one row per stock-month
    y : pd.Series     shape (n_samples,)              binary label
    """
    logger.info("Aligning features with target...")

    feat_stack = features_norm.stack(level=1, future_stack=True)
    feat_stack.index.names = ["date", "ticker"]

    tgt_stack = target.stack(future_stack=True)
    tgt_stack.index.names = ["date", "ticker"]

    common_idx = feat_stack.index.intersection(tgt_stack.index)
    X = feat_stack.loc[common_idx].dropna()
    y = tgt_stack.loc[X.index]

    logger.info(
        "ML dataset ready - X: %s, y: %s, positive rate: %.1f%%",
        X.shape, y.shape, y.mean() * 100,
    )
    return X, y


# ── Master pipeline ────────────────────────────────────────────────────────────

def run_feature_pipeline(
    data: dict,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Run the full feature engineering pipeline.

    Parameters
    ----------
    data      : dict from screener.data.run_pipeline() or load_all()
    use_cache : load from disk if available

    Returns
    -------
    features_norm : normalized feature matrix (wide format)
    X             : ML-ready features (long format, one row per stock-month)
    y             : ML-ready target labels
    """
    if use_cache and data_path(_F_FEATURES_NORM).exists():
        logger.info("Loading features from cache...")
        features_norm = load_parquet(_F_FEATURES_NORM)
    else:
        features      = compute_features(
            prices        = data["prices"],
            daily_returns = data["daily_returns"],
        )
        features_norm = normalize_features(features)

    X, y = align_features_target(features_norm, data["target"])

    logger.info("--- Feature Pipeline Complete -----------------")
    logger.info("  Features : %s", list(features_norm.columns.get_level_values(0).unique()))
    logger.info("  X shape  : %s", X.shape)
    logger.info("  y shape  : %s", y.shape)

    return features_norm, X, y
