"""
screener/data.py
----------------
Everything related to downloading, cleaning, and saving
S&P 500 price data.

Public API
----------
    get_sp500_tickers()        → pd.DataFrame
    download_prices(tickers)   → pd.DataFrame
    clean_prices(prices)       → pd.DataFrame
    build_targets(prices)      → tuple[pd.DataFrame, pd.DataFrame]
    load_all()                 → dict[str, pd.DataFrame]
    run_pipeline()             → dict[str, pd.DataFrame]   ← do everything at once

Example
-------
    from screener.data import run_pipeline
    data = run_pipeline()         # downloads + cleans + saves
    prices = data["prices"]
    target = data["target"]
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

from .utils import (
    get_logger,
    save_parquet,
    load_parquet,
    load_csv,
    data_path,
    compute_log_returns,
    compute_monthly_returns,
)

logger = get_logger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────

DEFAULT_START       = "2019-01-01"
DEFAULT_END         = "2024-12-31"
MIN_COVERAGE        = 0.80   # drop tickers with <80% of dates present
MAX_GAP_FILL        = 5      # forward-fill gaps up to 5 consecutive days
MIN_ROW_COVERAGE    = 0.50   # drop dates where >50% of stocks are missing

# Filenames used on disk
_F_TICKERS          = "sp500_tickers.csv"
_F_PRICES_RAW       = "sp500_prices_raw.parquet"
_F_PRICES_CLEAN     = "sp500_prices_clean.parquet"
_F_DAILY_RETURNS    = "daily_returns.parquet"
_F_MONTHLY_RETURNS  = "monthly_returns.parquet"
_F_FWD_RETURNS      = "fwd_returns.parquet"
_F_TARGET           = "target.parquet"


# ── Step 1 — Ticker list ───────────────────────────────────────────────────────

def get_sp500_tickers(use_cache: bool = True) -> pd.DataFrame:
    """
    Return the current S&P 500 constituent list from Wikipedia.

    Columns: ticker, name, sector, sub_industry

    Parameters
    ----------
    use_cache : bool
        If True and the CSV already exists on disk, load it instead
        of re-scraping Wikipedia.

    Returns
    -------
    pd.DataFrame
    """
    cache_path = data_path(_F_TICKERS)

    if use_cache and cache_path.exists():
        logger.info("Loading ticker list from cache: %s", cache_path)
        return load_csv(_F_TICKERS)

    logger.info("Scraping S&P 500 ticker list from Wikipedia…")
    import requests
    url     = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}
    resp    = requests.get(url, headers=headers)
    tables  = pd.read_html(resp.text)
    df      = tables[0][["Symbol", "Security", "GICS Sector", "GICS Sub-Industry"]].copy()

    df.columns = ["ticker", "name", "sector", "sub_industry"]

    # yfinance uses '-' instead of '.' (e.g. BRK-B not BRK.B)
    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)

    df.to_csv(cache_path, index=False)
    logger.info("Saved %d tickers → %s", len(df), cache_path)
    return df


# ── Step 2 — Price download ────────────────────────────────────────────────────

def download_prices(
    tickers: list[str],
    start: str = DEFAULT_START,
    end:   str = DEFAULT_END,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Download adjusted daily close prices for a list of tickers.

    Uses a local cache (parquet) so you only hit the network once.

    Parameters
    ----------
    tickers   : list of ticker strings
    start     : start date string 'YYYY-MM-DD'
    end       : end date string   'YYYY-MM-DD'
    use_cache : load from disk if available

    Returns
    -------
    pd.DataFrame  shape (trading_days, n_tickers)
    """
    cache_path = data_path(_F_PRICES_RAW)

    if use_cache and cache_path.exists():
        logger.info("Loading raw prices from cache: %s", cache_path)
        return load_parquet(_F_PRICES_RAW)

    logger.info(
        "Downloading %d tickers from %s to %s — this takes ~3 min…",
        len(tickers), start, end,
    )

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,   # returns split/dividend-adjusted prices
        progress=True,
        threads=True,
    )

    prices = raw["Close"]
    save_parquet(prices, _F_PRICES_RAW)
    logger.info("Saved raw prices %s → %s", prices.shape, cache_path)
    return prices


# ── Step 3 — Cleaning ──────────────────────────────────────────────────────────

def clean_prices(
    prices: pd.DataFrame,
    min_coverage: float = MIN_COVERAGE,
    max_gap_fill: int   = MAX_GAP_FILL,
    min_row_cov:  float = MIN_ROW_COVERAGE,
) -> pd.DataFrame:
    """
    Clean a raw price DataFrame:

    1. Drop tickers whose history is shorter than `min_coverage`
       (e.g. recently IPO'd stocks that weren't in the index the whole time)
    2. Forward-fill small gaps up to `max_gap_fill` consecutive days
    3. Drop dates where more than (1 - min_row_cov) of stocks are missing

    Parameters
    ----------
    prices       : raw price DataFrame (dates × tickers)
    min_coverage : minimum fraction of dates a ticker must have (default 0.80)
    max_gap_fill : max consecutive NaN days to forward-fill (default 5)
    min_row_cov  : minimum fraction of tickers present per date (default 0.50)

    Returns
    -------
    pd.DataFrame  cleaned prices
    """
    df = prices.copy()
    n_orig = df.shape[1]

    # 1. Drop low-coverage tickers
    coverage     = df.notna().mean()
    good_tickers = coverage[coverage >= min_coverage].index
    df           = df[good_tickers]
    logger.info(
        "Coverage filter: dropped %d tickers, kept %d",
        n_orig - len(good_tickers), len(good_tickers),
    )

    # 2. Forward-fill small gaps
    df = df.ffill(limit=max_gap_fill)

    # 3. Drop sparse dates
    row_coverage = df.notna().mean(axis=1)
    n_before     = len(df)
    df           = df[row_coverage >= min_row_cov]
    logger.info("Dropped %d sparse dates", n_before - len(df))

    logger.info("Clean prices shape: %s", df.shape)
    save_parquet(df, _F_PRICES_CLEAN)
    return df


# ── Step 4 — Returns & Targets ─────────────────────────────────────────────────

def build_returns(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute daily log returns and monthly simple returns.

    Returns
    -------
    (daily_returns, monthly_returns)
    """
    daily   = compute_log_returns(prices)
    monthly = compute_monthly_returns(prices)

    save_parquet(daily,   _F_DAILY_RETURNS)
    save_parquet(monthly, _F_MONTHLY_RETURNS)
    logger.info(
        "Returns computed — daily: %s, monthly: %s",
        daily.shape, monthly.shape,
    )
    return daily, monthly


def build_targets(monthly_returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build the ML prediction target from monthly returns.

    Target definition
    -----------------
    For each stock in each month, label = 1 if its *next-month* return
    exceeds the cross-sectional median, else 0.

    This is a market-neutral binary classification target — it asks
    "which stocks will be RELATIVE winners?" not "will the market go up?"

    ⚠️  The forward shift is critical: features at month T predict
    returns at month T+1. Never use T+1 data to build T features.

    Parameters
    ----------
    monthly_returns : pd.DataFrame  (month-end dates × tickers)

    Returns
    -------
    fwd_returns : pd.DataFrame  actual forward returns (useful for PnL calc)
    target      : pd.DataFrame  binary labels  (1 = outperform, 0 = underperform)
    """
    # Forward return = next month's return
    fwd = monthly_returns.shift(-1)

    # Cross-sectional median each month
    monthly_median = fwd.median(axis=1)

    # Beat the median → 1, else → 0
    target = fwd.gt(monthly_median, axis=0).astype(int)

    save_parquet(fwd,    _F_FWD_RETURNS)
    save_parquet(target, _F_TARGET)

    balance = target.stack().dropna().mean()
    logger.info(
        "Target built — shape: %s, positive rate: %.1f%%",
        target.shape, balance * 100,
    )
    return fwd, target


# ── Convenience loaders ────────────────────────────────────────────────────────

def load_all() -> dict[str, pd.DataFrame]:
    """
    Load all processed data files from disk into a dict.

    Keys: tickers, prices, daily_returns, monthly_returns,
          fwd_returns, target

    Raises FileNotFoundError if any file is missing
    (i.e. run_pipeline() hasn't been called yet).
    """
    return {
        "tickers":         load_csv(_F_TICKERS),
        "prices":          load_parquet(_F_PRICES_CLEAN),
        "daily_returns":   load_parquet(_F_DAILY_RETURNS),
        "monthly_returns": load_parquet(_F_MONTHLY_RETURNS),
        "fwd_returns":     load_parquet(_F_FWD_RETURNS),
        "target":          load_parquet(_F_TARGET),
    }


# ── Master pipeline ────────────────────────────────────────────────────────────

def run_pipeline(
    start: str = DEFAULT_START,
    end:   str = DEFAULT_END,
    use_cache: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Run the full data pipeline end-to-end:

        1. Fetch S&P 500 ticker list
        2. Download adjusted prices
        3. Clean prices
        4. Compute returns
        5. Build ML targets

    All intermediate files are cached to /data — subsequent calls
    with use_cache=True are instant.

    Parameters
    ----------
    start     : data start date 'YYYY-MM-DD'
    end       : data end date   'YYYY-MM-DD'
    use_cache : skip steps where output already exists on disk

    Returns
    -------
    dict with keys: tickers, prices, daily_returns,
                    monthly_returns, fwd_returns, target
    """
    logger.info("─── Data Pipeline Start ───────────────────────")

    # 1. Tickers
    tickers_df = get_sp500_tickers(use_cache=use_cache)
    tickers    = tickers_df["ticker"].tolist()
    logger.info("Universe: %d tickers across %d sectors",
                len(tickers), tickers_df["sector"].nunique())

    # 2. Prices
    prices_raw = download_prices(tickers, start=start, end=end, use_cache=use_cache)

    # 3. Clean
    if use_cache and data_path(_F_PRICES_CLEAN).exists():
        logger.info("Loading clean prices from cache")
        prices = load_parquet(_F_PRICES_CLEAN)
    else:
        prices = clean_prices(prices_raw)

    # 4. Returns
    if use_cache and data_path(_F_MONTHLY_RETURNS).exists():
        logger.info("Loading returns from cache")
        daily_ret   = load_parquet(_F_DAILY_RETURNS)
        monthly_ret = load_parquet(_F_MONTHLY_RETURNS)
    else:
        daily_ret, monthly_ret = build_returns(prices)

    # 5. Targets
    if use_cache and data_path(_F_TARGET).exists():
        logger.info("Loading targets from cache")
        fwd_ret = load_parquet(_F_FWD_RETURNS)
        target  = load_parquet(_F_TARGET)
    else:
        fwd_ret, target = build_targets(monthly_ret)

    logger.info("─── Data Pipeline Complete ────────────────────")
    logger.info("  Prices       : %s", prices.shape)
    logger.info("  Monthly rets : %s", monthly_ret.shape)
    logger.info("  Target       : %s (%.1f%% positive)",
                target.shape, target.stack().dropna().mean() * 100)

    return {
        "tickers":         tickers_df,
        "prices":          prices,
        "daily_returns":   daily_ret,
        "monthly_returns": monthly_ret,
        "fwd_returns":     fwd_ret,
        "target":          target,
    }
