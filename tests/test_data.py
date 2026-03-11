"""
tests/test_data.py
------------------
Unit tests for screener/data.py

Run with:
    pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest

from screener.data import clean_prices, build_targets
from screener.utils import (
    compute_log_returns,
    compute_monthly_returns,
    cross_sectional_rank,
    winsorize,
)


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_prices() -> pd.DataFrame:
    """Small synthetic price DataFrame for testing."""
    dates   = pd.date_range("2020-01-01", periods=300, freq="B")  # business days
    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]
    rng     = np.random.default_rng(42)

    # Random walk prices starting at 100
    returns = rng.normal(0.0005, 0.015, size=(300, 5))
    prices  = 100 * np.exp(np.cumsum(returns, axis=0))

    return pd.DataFrame(prices, index=dates, columns=tickers)


@pytest.fixture
def prices_with_missing(sample_prices) -> pd.DataFrame:
    """Prices with some NaN values injected."""
    df = sample_prices.copy()
    # Add ~5% random NaNs
    mask = np.random.default_rng(0).random(df.shape) < 0.05
    df[mask] = np.nan
    # Make one ticker almost entirely NaN (should be dropped)
    df.iloc[:, 0] = np.nan
    return df


# ── Tests: clean_prices ────────────────────────────────────────────────────────

class TestCleanPrices:

    def test_drops_low_coverage_tickers(self, prices_with_missing):
        """Tickers with insufficient history should be dropped."""
        cleaned = clean_prices(prices_with_missing, min_coverage=0.80)
        # The column we blanked should be gone
        assert "AAPL" not in cleaned.columns

    def test_keeps_good_tickers(self, sample_prices):
        """Tickers with full coverage should be kept."""
        cleaned = clean_prices(sample_prices, min_coverage=0.80)
        assert len(cleaned.columns) == len(sample_prices.columns)

    def test_no_large_gaps_after_cleaning(self, prices_with_missing):
        """After cleaning, no column should have long consecutive NaN runs."""
        cleaned = clean_prices(prices_with_missing, min_coverage=0.50, max_gap_fill=5)
        for col in cleaned.columns:
            # Count max consecutive NaNs
            null_streak = cleaned[col].isna().astype(int)
            streak = null_streak.groupby(
                (null_streak != null_streak.shift()).cumsum()
            ).sum().max()
            assert streak <= 5, f"{col} has a gap longer than 5 days after cleaning"

    def test_returns_dataframe(self, sample_prices):
        result = clean_prices(sample_prices)
        assert isinstance(result, pd.DataFrame)

    def test_index_is_datetime(self, sample_prices):
        result = clean_prices(sample_prices)
        assert isinstance(result.index, pd.DatetimeIndex)


# ── Tests: build_targets ───────────────────────────────────────────────────────

class TestBuildTargets:

    def test_target_is_binary(self, sample_prices):
        """Target should only contain 0 and 1 (plus NaN at edges)."""
        monthly = compute_monthly_returns(sample_prices)
        _, target = build_targets(monthly)
        unique_vals = target.stack().dropna().unique()
        assert set(unique_vals).issubset({0, 1})

    def test_target_roughly_balanced(self, sample_prices):
        """Cross-sectional median split should give ~50% positive labels."""
        monthly = compute_monthly_returns(sample_prices)
        _, target = build_targets(monthly)
        positive_rate = target.stack().dropna().mean()
        # With a small synthetic universe (5 stocks, ~13 months) the median
        # split can deviate more — loosen bounds for unit test stability
        assert 0.25 < positive_rate < 0.75, (
            f"Target imbalance: {positive_rate:.1%} — severely unbalanced"
        )

    def test_fwd_returns_shifted(self, sample_prices):
        """Forward returns should be the monthly returns shifted by 1."""
        monthly = compute_monthly_returns(sample_prices)
        fwd, _  = build_targets(monthly)
        # fwd at index i should equal monthly at index i+1
        pd.testing.assert_frame_equal(
            fwd.iloc[:-1].reset_index(drop=True),
            monthly.shift(-1).iloc[:-1].reset_index(drop=True),
        )

    def test_shapes_match(self, sample_prices):
        monthly       = compute_monthly_returns(sample_prices)
        fwd, target   = build_targets(monthly)
        assert fwd.shape    == monthly.shape
        assert target.shape == monthly.shape


# ── Tests: utils ──────────────────────────────────────────────────────────────

class TestUtils:

    def test_log_returns_shape(self, sample_prices):
        ret = compute_log_returns(sample_prices)
        # Should have one fewer row (first row is NaN, then dropped)
        assert len(ret) == len(sample_prices) - 1

    def test_log_returns_no_inf(self, sample_prices):
        ret = compute_log_returns(sample_prices)
        assert not np.isinf(ret.values).any()

    def test_cross_sectional_rank_range(self, sample_prices):
        ranked = cross_sectional_rank(sample_prices)
        # All values should be in [0, 1]
        assert ranked.min().min() >= 0.0
        assert ranked.max().max() <= 1.0

    def test_winsorize_clips_extremes(self, sample_prices):
        # Inject an extreme outlier
        df           = sample_prices.copy()
        df.iloc[0, 0] = 1_000_000
        winsorized   = winsorize(df)
        assert winsorized.iloc[0, 0] < 1_000_000

    def test_monthly_returns_frequency(self, sample_prices):
        monthly = compute_monthly_returns(sample_prices)
        # Index should be month-end
        assert monthly.index.freq is not None or len(monthly) < len(sample_prices) / 20
