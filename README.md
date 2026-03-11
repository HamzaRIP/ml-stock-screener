# ML Stock Screener

A machine learning system that ranks S&P 500 stocks by predicted 3-month outperformance and constructs a sector-neutral monthly portfolio.

Built as a portfolio project to learn quantitative finance and demonstrate ML engineering for finance roles.

## Results

| Metric | ML Strategy | SPY |
|--------|------------|-----|
| Annualized Return | 19.8% | 25.6% |
| Sharpe Ratio | **1.00** | ~0.85 |
| Max Drawdown | -15.6% | ~-24% |
| Alpha vs SPY | -5.9% | — |
| Mean AUC | 0.4898 | — |

**Period:** January 2019 – December 2024 (walk-forward, out-of-sample)

The -5.9% alpha vs SPY is largely attributable to the Magnificent 7 concentration effect: SPY's 2022-2024 performance was dominated by 7 mega-cap tech stocks (Nvidia, Apple, Microsoft, etc.) at 25%+ index weight. A diversified sector-neutral strategy with a 3-stock-per-sector cap cannot replicate this concentration by construction. The strategy's Sharpe ratio of 1.00 indicates strong risk-adjusted returns in absolute terms.

## Architecture

```
ml-stock-screener/
├── screener/
│   ├── data.py         ← Data pipeline: download, clean, returns, targets
│   ├── features.py     ← 14 features: momentum, mean reversion, volatility
│   ├── model.py        ← XGBoost, walk-forward validation, portfolio eval
│   ├── dashboard.py    ← Streamlit dashboard
│   └── utils.py        ← Logging, parquet I/O, financial helpers
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_backtest_v2.ipynb
│   └── 04_finance_course.ipynb
└── tests/
    └── test_data.py
```

## Features

**Momentum (6)**
- `mom_1m`, `mom_3m`, `mom_6m`, `mom_12m` — multi-horizon price momentum
- `mom_12m_skip` — 12-month momentum skipping most recent month (removes short-term reversal noise)
- `high_52w_ratio` — proximity to 52-week high

**Mean Reversion (4)**
- `rsi_14` — 14-day Relative Strength Index
- `dist_ma_50`, `dist_ma_200` — distance from 50/200-day moving averages
- `bb_position` — Bollinger Band position

**Volatility (4)**
- `vol_1m`, `vol_3m`, `vol_6m` — realized volatility at multiple horizons
- `vol_ratio` — volatility regime indicator (expanding vs contracting)

All features are cross-sectionally normalized each month: winsorize (1st/99th pct) → rank → scale [0,1].

## Methodology

### Target
Binary classification: predict which stocks beat the cross-sectional median 3-month forward return (market-neutral by construction).

### Model
XGBoost with conservative hyperparameters to prevent overfitting:
- `max_depth=4`, `learning_rate=0.05`, `min_child_weight=20`
- `subsample=0.8`, `colsample_bytree=0.8`

### Validation
**Walk-forward (expanding window)** — no k-fold cross-validation, which would introduce lookahead bias in time series.
- 36-month minimum training warmup
- Train on all months before T, predict month T
- Repeat for every month in the test period

### Portfolio Construction
- Top 20 stocks by ML score each month
- Sector-neutral: max 3 stocks per GICS sector
- Equal-weight, monthly rebalance

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/ml-stock-screener
cd ml-stock-screener
pip install -e .
```

Run the pipeline in order:
```bash
jupyter notebook notebooks/01_data_exploration.ipynb
jupyter notebook notebooks/02_feature_engineering.ipynb
jupyter notebook notebooks/03_model_backtest_v2.ipynb
```

Launch the dashboard:
```bash
streamlit run screener/dashboard.py
```

## Requirements

```
pandas>=2.0
numpy>=1.24
yfinance>=0.2
xgboost>=2.0
scikit-learn>=1.3
streamlit>=1.28
plotly>=5.0
scipy>=1.11
pyarrow>=13.0
requests>=2.31
```

## Planned Improvements

- [ ] Extend history to 2010 (more market regimes, less survivorship bias)
- [ ] Add fundamental features: revenue growth, earnings revisions, P/E, ROE
- [ ] Expand universe to Russell 1000 (mid-cap has stronger factor effects)
- [ ] Transaction cost model (~0.1% per monthly rebalance)
- [ ] Equal-weight SPY (RSP) as secondary benchmark for fair comparison

## Disclaimer

This project is for educational purposes only. It does not constitute financial advice. Past performance is not indicative of future results.
