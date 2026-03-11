"""
screener/model.py
-----------------
ML model training, walk-forward evaluation, and stock scoring.

Improvements over v1
--------------------
- 3-month forward return target (stronger momentum signal)
- Sector-neutral portfolio construction (max 3 stocks per sector)
- 36-month minimum training window (more stable early predictions)
- SPY benchmark comparison (more realistic than equal-weight)

Public API
----------
    walk_forward_predict(X, y, min_train_months) -> pd.DataFrame
    evaluate_scores(scores, fwd_returns, tickers_df) -> dict
    get_feature_importance(X, y) -> pd.Series
    run_model_pipeline(X, y, fwd_returns, tickers_df) -> dict
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score

from .utils import get_logger, save_parquet, load_parquet, data_path

logger = get_logger(__name__)

_F_SCORES     = "scores.parquet"
_F_IMPORTANCE = "feature_importance.parquet"
_F_SPY        = "spy_returns.parquet"


# ── Model ──────────────────────────────────────────────────────────────────────

def _build_model() -> XGBClassifier:
    return XGBClassifier(
        n_estimators     = 200,
        max_depth        = 4,
        learning_rate    = 0.05,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        min_child_weight = 20,
        eval_metric      = "auc",
        random_state     = 42,
        verbosity        = 0,
        n_jobs           = -1,
    )


# ── SPY benchmark ──────────────────────────────────────────────────────────────

def get_spy_returns(start: str, end: str, use_cache: bool = True) -> pd.Series:
    """
    Download SPY monthly returns as the market benchmark.
    SPY tracks the S&P 500 cap-weighted index — the real benchmark
    that professional managers are measured against.
    """
    cache = data_path(_F_SPY)
    if use_cache and cache.exists():
        return load_parquet(_F_SPY)["spy"]

    logger.info("Downloading SPY benchmark data...")
    spy = yf.download("SPY", start=start, end=end,
                      auto_adjust=True, progress=False)["Close"]
    spy_monthly = spy.resample("ME").last().pct_change().dropna()
    spy_monthly.name = "spy"
    save_parquet(spy_monthly.to_frame(), _F_SPY)
    return spy_monthly


# ── Walk-forward ───────────────────────────────────────────────────────────────

def walk_forward_predict(
    X: pd.DataFrame,
    y: pd.Series,
    min_train_months: int = 36,       # FIX 1: increased from 24 → 36
) -> tuple[pd.DataFrame, float]:
    """
    Generate out-of-sample predictions using walk-forward validation.

    For each month T in the test period:
        Train  : all data before T
        Predict: ML score for every stock at T
        Never  : use any data from T onwards during training

    Parameters
    ----------
    X                : feature matrix, MultiIndex (date, ticker)
    y                : binary target,  MultiIndex (date, ticker)
    min_train_months : warmup period before first prediction (default 36)

    Returns
    -------
    scores_df : DataFrame [score, actual] indexed by (date, ticker)
    mean_auc  : average out-of-sample AUC across all test months
    """
    dates = X.index.get_level_values("date").unique().sort_values()

    if len(dates) < min_train_months + 1:
        raise ValueError(
            f"Need at least {min_train_months + 1} months, got {len(dates)}. "
            f"Try extending your data start date."
        )

    all_scores = []
    auc_scores = []

    logger.info(
        "Walk-forward: %d months total, first prediction at month %d",
        len(dates), min_train_months,
    )

    for i, test_date in enumerate(dates[min_train_months:], start=min_train_months):
        train_dates = dates[:i]

        X_train = X.loc[train_dates]
        y_train = y.loc[train_dates]
        X_test  = X.loc[[test_date]]
        y_test  = y.loc[[test_date]]

        # Drop NaN rows
        train_mask = X_train.notna().all(axis=1) & y_train.notna()
        X_train, y_train = X_train[train_mask], y_train[train_mask]

        test_mask = X_test.notna().all(axis=1)
        X_test, y_test = X_test[test_mask], y_test[test_mask]

        if len(X_train) < 200 or len(X_test) < 10:
            continue

        model = _build_model()
        model.fit(X_train, y_train)
        scores = model.predict_proba(X_test)[:, 1]

        if len(y_test.unique()) > 1:
            auc_scores.append(roc_auc_score(y_test, scores))

        result = pd.DataFrame(
            {"score": scores, "actual": y_test.values},
            index=X_test.index,
        )
        all_scores.append(result)

        if (i - min_train_months) % 6 == 0:
            logger.info(
                "  Month %d/%d (%s) | train: %d samples | AUC: %.3f",
                i - min_train_months + 1,
                len(dates) - min_train_months,
                test_date.strftime("%Y-%m"),
                len(X_train),
                auc_scores[-1] if auc_scores else 0,
            )

    scores_df = pd.concat(all_scores)
    mean_auc  = float(np.mean(auc_scores))
    logger.info(
        "Walk-forward complete — %d predictions | mean AUC: %.4f",
        len(scores_df), mean_auc,
    )
    save_parquet(scores_df, _F_SCORES)
    return scores_df, mean_auc


# ── Portfolio evaluation ───────────────────────────────────────────────────────

def evaluate_scores(
    scores_df:   pd.DataFrame,
    fwd_returns: pd.DataFrame,
    tickers_df:  pd.DataFrame,
    spy_returns: pd.Series,
    top_n:       int = 20,
    max_per_sector: int = 3,          # FIX 2: sector-neutral construction
) -> dict:
    """
    Simulate a monthly rebalanced long-only portfolio.

    Each month:
        1. Rank all stocks by ML score
        2. Apply sector cap: max `max_per_sector` stocks per GICS sector
        3. Take top `top_n` after sector filter (equal weight)
        4. Record portfolio return vs SPY benchmark

    Parameters
    ----------
    scores_df       : ML scores, MultiIndex (date, ticker)
    fwd_returns     : actual forward returns (dates x tickers)
    tickers_df      : ticker metadata with 'sector' column
    spy_returns     : SPY monthly returns (FIX: real benchmark)
    top_n           : stocks to hold per month
    max_per_sector  : max stocks from any one sector
    """
    sector_map = tickers_df.set_index("ticker")["sector"]
    dates      = scores_df.index.get_level_values("date").unique().sort_values()

    portfolio_rets = []
    spy_rets       = []
    monthly_detail = []

    for date in dates:
        if date not in fwd_returns.index:
            continue

        month_scores = scores_df.loc[date]["score"].sort_values(ascending=False)
        fwd          = fwd_returns.loc[date].dropna()

        # ── Sector-neutral selection ───────────────────────────────────────────
        selected   = []
        sect_count = {}
        for ticker in month_scores.index:
            if ticker not in fwd.index:
                continue
            sector = sector_map.get(ticker, "Unknown")
            count  = sect_count.get(sector, 0)
            if count < max_per_sector:
                selected.append(ticker)
                sect_count[sector] = count + 1
            if len(selected) == top_n:
                break

        if len(selected) == 0:
            continue

        port_ret = fwd[selected].mean()

        # SPY return for this month
        spy_ret = spy_returns.get(date, np.nan)

        portfolio_rets.append({"date": date, "return": port_ret})
        spy_rets.append({"date": date, "return": spy_ret})
        monthly_detail.append({
            "date"        : date,
            "port_return" : port_ret,
            "spy_return"  : spy_ret,
            "n_stocks"    : len(selected),
            "sectors"     : dict(sect_count),
        })

    port_series = pd.Series(
        [r["return"] for r in portfolio_rets],
        index=pd.DatetimeIndex([r["date"] for r in portfolio_rets]),
        name="portfolio",
    ).dropna()

    spy_series = pd.Series(
        [r["return"] for r in spy_rets],
        index=pd.DatetimeIndex([r["date"] for r in spy_rets]),
        name="SPY",
    ).dropna()

    # Align on common dates
    common = port_series.index.intersection(spy_series.index)
    port_series = port_series[common]
    spy_series  = spy_series[common]

    # ── Metrics ───────────────────────────────────────────────────────────────
    def sharpe(r, periods=12):
        return np.sqrt(periods) * r.mean() / r.std() if r.std() > 0 else 0

    def max_dd(r):
        cum = (1 + r).cumprod()
        return ((cum - cum.cummax()) / cum.cummax()).min()

    def ann_return(r, periods=12):
        total = (1 + r).prod()
        n     = len(r) / periods
        return total ** (1 / n) - 1 if n > 0 else 0

    metrics = {
        "portfolio": {
            "annualized_return" : ann_return(port_series),
            "sharpe_ratio"      : sharpe(port_series),
            "max_drawdown"      : max_dd(port_series),
            "win_rate"          : (port_series > 0).mean(),
            "avg_monthly_return": port_series.mean(),
        },
        "spy": {
            "annualized_return" : ann_return(spy_series),
            "sharpe_ratio"      : sharpe(spy_series),
            "max_drawdown"      : max_dd(spy_series),
            "win_rate"          : (spy_series > 0).mean(),
            "avg_monthly_return": spy_series.mean(),
        },
    }
    metrics["alpha"] = (
        metrics["portfolio"]["annualized_return"] -
        metrics["spy"]["annualized_return"]
    )

    return {
        "portfolio_returns": port_series,
        "spy_returns"      : spy_series,
        "metrics"          : metrics,
        "monthly_details"  : pd.DataFrame(monthly_detail).set_index("date"),
    }


# ── Feature importance ─────────────────────────────────────────────────────────

def get_feature_importance(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """Train on all data and return XGBoost feature importances."""
    mask    = X.notna().all(axis=1) & y.notna()
    model   = _build_model()
    model.fit(X[mask], y[mask])
    imp = pd.Series(
        model.feature_importances_,
        index=X.columns,
        name="importance",
    ).sort_values(ascending=False)
    save_parquet(imp.to_frame(), _F_IMPORTANCE)
    return imp


# ── Current picks ──────────────────────────────────────────────────────────────

def get_current_picks(
    X:            pd.DataFrame,
    y:            pd.Series,
    features_norm: pd.DataFrame,
    tickers_df:   pd.DataFrame,
    top_n:        int = 20,
    max_per_sector: int = 3,
) -> pd.DataFrame:
    """
    Train on all available data and score stocks for the current month.

    Returns top_n picks with ML score, name, and sector.
    """
    mask  = X.notna().all(axis=1) & y.notna()
    model = _build_model()
    model.fit(X[mask], y[mask])

    latest_date = features_norm.index.max()
    feat_names  = features_norm.columns.get_level_values(0).unique()

    latest_dict = {f: features_norm[f].loc[latest_date] for f in feat_names}
    latest_df   = pd.DataFrame(latest_dict).dropna()
    latest_df.columns = X.columns
    latest_df.index.name = "ticker"

    scores = pd.Series(
        model.predict_proba(latest_df)[:, 1],
        index=latest_df.index,
        name="ml_score",
    ).sort_values(ascending=False)

    # Apply sector cap
    sector_map = tickers_df.set_index("ticker")["sector"]
    selected, sect_count = [], {}
    for ticker in scores.index:
        sector = sector_map.get(ticker, "Unknown")
        if sect_count.get(sector, 0) < max_per_sector:
            selected.append(ticker)
            sect_count[sector] = sect_count.get(sector, 0) + 1
        if len(selected) == top_n:
            break

    top_df = (
        scores[selected]
        .to_frame()
        .join(tickers_df.set_index("ticker")[["name", "sector"]])
    )
    return top_df


# ── Master pipeline ────────────────────────────────────────────────────────────

def run_model_pipeline(
    X:             pd.DataFrame,
    y:             pd.Series,
    fwd_returns:   pd.DataFrame,
    tickers_df:    pd.DataFrame,
    spy_returns:   pd.Series,
    top_n:         int  = 20,
    use_cache:     bool = True,
) -> dict:
    """
    Run the full model pipeline end-to-end.

    Steps
    -----
    1. Walk-forward predictions (or load from cache)
    2. Sector-neutral portfolio evaluation vs SPY
    3. Feature importance analysis
    """
    logger.info("=== Model Pipeline Start ===")

    if use_cache and data_path(_F_SCORES).exists():
        logger.info("Loading cached scores...")
        scores_df = load_parquet(_F_SCORES)
        mean_auc  = None
    else:
        scores_df, mean_auc = walk_forward_predict(X, y)

    results    = evaluate_scores(scores_df, fwd_returns, tickers_df, spy_returns, top_n)
    importance = get_feature_importance(X, y)

    m = results["metrics"]
    logger.info("=== Pipeline Complete ===")
    logger.info("  Portfolio : %.1f%% ann. | Sharpe %.2f | MaxDD %.1f%%",
                m["portfolio"]["annualized_return"] * 100,
                m["portfolio"]["sharpe_ratio"],
                m["portfolio"]["max_drawdown"] * 100)
    logger.info("  SPY       : %.1f%% ann. | Sharpe %.2f | MaxDD %.1f%%",
                m["spy"]["annualized_return"] * 100,
                m["spy"]["sharpe_ratio"],
                m["spy"]["max_drawdown"] * 100)
    logger.info("  Alpha     : %.1f%%", m["alpha"] * 100)

    return {
        "scores"    : scores_df,
        "results"   : results,
        "importance": importance,
        "mean_auc"  : mean_auc,
    }