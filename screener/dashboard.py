"""
screener/dashboard.py
---------------------
Streamlit dashboard for the ML Stock Screener.

Run with:
    streamlit run screener/dashboard.py

Pages
-----
1. Overview    — portfolio performance vs SPY, key metrics
2. Top Picks   — current month ML picks with sector breakdown
3. Backtest    — detailed monthly returns, drawdown, rolling Sharpe
4. Features    — IC analysis and XGBoost feature importance
5. About       — methodology, data sources, disclaimer
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os, sys

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title  = "ML Stock Screener",
    page_icon   = "📈",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── Theme ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: #080a0e;
    color: #d8dfe8;
}
.stApp { background-color: #080a0e; }

/* Metric cards */
[data-testid="metric-container"] {
    background: #0f1218;
    border: 1px solid #1e2530;
    border-radius: 8px;
    padding: 16px 20px;
}
[data-testid="metric-container"] label {
    color: #5a6478 !important;
    font-size: 11px !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    font-family: 'IBM Plex Mono', monospace !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 28px !important;
    font-weight: 600;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #0c0f14;
    border-right: 1px solid #1e2530;
}

/* Headers */
h1, h2, h3 { font-family: 'IBM Plex Mono', monospace !important; }
h1 { color: #e8edf2; font-size: 22px !important; letter-spacing: -0.02em; }
h2 { color: #8a95a8; font-size: 14px !important; letter-spacing: 0.08em; text-transform: uppercase; }

/* Dividers */
hr { border-color: #1e2530; }

/* Tables */
[data-testid="stDataFrame"] { border: 1px solid #1e2530; border-radius: 8px; }

/* Tabs */
[data-testid="stTab"] { font-family: 'IBM Plex Mono', monospace; font-size: 13px; }

.pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-family: 'IBM Plex Mono', monospace;
    font-weight: 600;
    letter-spacing: 0.05em;
}
.pill-green  { background: rgba(0,229,160,0.12); color: #00e5a0; border: 1px solid rgba(0,229,160,0.3); }
.pill-red    { background: rgba(255,107,53,0.12); color: #ff6b35; border: 1px solid rgba(255,107,53,0.3); }
.pill-blue   { background: rgba(0,145,255,0.12); color: #0091ff; border: 1px solid rgba(0,145,255,0.3); }
.pill-gray   { background: rgba(90,100,120,0.15); color: #8a95a8; border: 1px solid rgba(90,100,120,0.3); }

.stat-row {
    display: flex; gap: 8px; align-items: center;
    padding: 10px 0; border-bottom: 1px solid #1a1f28;
    font-family: 'IBM Plex Mono', monospace; font-size: 13px;
}
.stat-label { color: #5a6478; flex: 1; }
.stat-value { color: #d8dfe8; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ── Plotly theme ───────────────────────────────────────────────────────────────
PLOTLY_THEME = dict(
    paper_bgcolor = "#080a0e",
    plot_bgcolor  = "#0f1218",
    font          = dict(family="IBM Plex Mono", color="#8a95a8", size=11),
    xaxis         = dict(gridcolor="#1a1f28", linecolor="#1e2530", tickcolor="#1e2530"),
    yaxis         = dict(gridcolor="#1a1f28", linecolor="#1e2530", tickcolor="#1e2530"),
    margin        = dict(l=16, r=16, t=40, b=16),
)
GREEN, BLUE, RED, GRAY = "#00e5a0", "#0091ff", "#ff6b35", "#5a6478"

# ── Data loading ───────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def load_data():
    """Load all pipeline outputs from the data/ directory."""
    try:
        from screener.data     import load_all, build_targets
        from screener.features import run_feature_pipeline
        from screener.model    import (get_spy_returns, walk_forward_predict,
                                       evaluate_scores, get_feature_importance,
                                       get_current_picks)
        from screener.utils    import load_parquet, data_path

        data         = load_all()
        features_norm, X, y = run_feature_pipeline(data, use_cache=True)
        spy_returns  = get_spy_returns("2019-01-01", "2024-12-31", use_cache=True)
        scores_df    = load_parquet("scores.parquet")
        results      = evaluate_scores(scores_df, data["fwd_returns"],
                                       data["tickers"], spy_returns, top_n=20)
        importance   = load_parquet("feature_importance.parquet")["importance"]
        top_picks    = get_current_picks(X, y, features_norm, data["tickers"])

        return {
            "results"   : results,
            "importance": importance,
            "top_picks" : top_picks,
            "tickers"   : data["tickers"],
            "X"         : X,
            "y"         : y,
        }
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.info("Make sure you've run all pipeline notebooks first (01, 02, 03_v2).")
        st.stop()


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 ML Stock Screener")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["Overview", "Top Picks", "Backtest", "Features", "About"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("""
    <div style='font-family: IBM Plex Mono; font-size: 11px; color: #3a4458; line-height: 1.8;'>
    Universe: S&P 500<br>
    Period: 2019 – 2024<br>
    Rebalance: Monthly<br>
    Features: 14<br>
    Model: XGBoost<br>
    Validation: Walk-forward
    </div>
    """, unsafe_allow_html=True)

data = load_data()
results    = data["results"]
importance = data["importance"]
top_picks  = data["top_picks"]
m          = results["metrics"]
port       = results["portfolio_returns"]
spy        = results["spy_returns"]


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ════════════════════════════════════════════════════════════════════════════════
if page == "Overview":
    st.markdown("# ML Stock Screener")
    st.markdown("## Performance Overview")
    st.markdown("---")

    # Key metrics
    alpha = m["alpha"] * 100
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Strategy Return",
                  f"{m['portfolio']['annualized_return']*100:.1f}%",
                  f"{alpha:+.1f}% vs SPY")
    with col2:
        st.metric("SPY Return",
                  f"{m['spy']['annualized_return']*100:.1f}%")
    with col3:
        st.metric("Sharpe Ratio",
                  f"{m['portfolio']['sharpe_ratio']:.2f}",
                  f"SPY: {m['spy']['sharpe_ratio']:.2f}")
    with col4:
        st.metric("Max Drawdown",
                  f"{m['portfolio']['max_drawdown']*100:.1f}%",
                  f"SPY: {m['spy']['max_drawdown']*100:.1f}%")
    with col5:
        st.metric("Win Rate",
                  f"{m['portfolio']['win_rate']*100:.0f}%",
                  f"SPY: {m['spy']['win_rate']*100:.0f}%")

    st.markdown("---")

    # Cumulative returns chart
    cum_port = (1 + port).cumprod()
    cum_spy  = (1 + spy).cumprod()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=cum_port.index, y=cum_port.values,
        name="ML Strategy", line=dict(color=GREEN, width=2),
        fill="tonexty", fillcolor="rgba(0,229,160,0.04)",
    ))
    fig.add_trace(go.Scatter(
        x=cum_spy.index, y=cum_spy.values,
        name="SPY", line=dict(color=BLUE, width=1.5, dash="dot"),
    ))
    fig.update_layout(
        title="Cumulative Returns — ML Strategy vs SPY",
        **PLOTLY_THEME,
        height=380,
        legend=dict(bgcolor="#0f1218", bordercolor="#1e2530", borderwidth=1),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Monthly return distribution
    col_left, col_right = st.columns(2)
    with col_left:
        fig2 = go.Figure()
        fig2.add_trace(go.Histogram(
            x=port.values * 100, name="Strategy",
            marker_color=GREEN, opacity=0.7,
            xbins=dict(size=1),
        ))
        fig2.add_trace(go.Histogram(
            x=spy.values * 100, name="SPY",
            marker_color=BLUE, opacity=0.6,
            xbins=dict(size=1),
        ))
        fig2.update_layout(
            title="Monthly Return Distribution",
            barmode="overlay", **PLOTLY_THEME, height=300,
            xaxis_title="Monthly Return (%)",
        )
        st.plotly_chart(fig2, use_container_width=True)

    with col_right:
        # Rolling 12-month Sharpe
        def rolling_sharpe(r, window=12):
            return r.rolling(window).apply(
                lambda x: np.sqrt(12) * x.mean() / x.std() if x.std() > 0 else 0
            )
        rs = rolling_sharpe(port)
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=rs.index, y=rs.values,
            name="Rolling Sharpe (12M)",
            line=dict(color=GREEN, width=2),
            fill="tozeroy", fillcolor="rgba(0,229,160,0.06)",
        ))
        fig3.add_hline(y=1.0, line_dash="dot", line_color=GRAY,
                       annotation_text="Sharpe = 1.0")
        fig3.add_hline(y=0.0, line_dash="solid", line_color="#1e2530")
        fig3.update_layout(
            title="Rolling 12-Month Sharpe Ratio",
            **PLOTLY_THEME, height=300,
        )
        st.plotly_chart(fig3, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 2 — TOP PICKS
# ════════════════════════════════════════════════════════════════════════════════
elif page == "Top Picks":
    st.markdown("# Top Picks")
    st.markdown("## Current Month ML Selections")
    st.markdown("---")

    st.info("Trained on full dataset through December 2024. Sector-neutral: max 3 stocks per GICS sector.")

    # Sector color map
    sector_colors = {
        "Information Technology": "#0091ff",
        "Health Care"           : "#00e5a0",
        "Financials"            : "#f39c12",
        "Consumer Discretionary": "#9b59b6",
        "Industrials"           : "#e74c3c",
        "Consumer Staples"      : "#1abc9c",
        "Energy"                : "#e67e22",
        "Materials"             : "#2ecc71",
        "Real Estate"           : "#3498db",
        "Utilities"             : "#95a5a6",
        "Communication Services": "#e91e63",
    }

    # Sector breakdown chart
    sector_counts = top_picks["sector"].value_counts()
    col_chart, col_table = st.columns([1, 2])

    with col_chart:
        fig = go.Figure(go.Bar(
            x=sector_counts.values,
            y=sector_counts.index,
            orientation="h",
            marker_color=[sector_colors.get(s, GRAY) for s in sector_counts.index],
            marker_opacity=0.85,
        ))
        fig.update_layout(
            title="Sector Distribution",
            **PLOTLY_THEME, height=380,
            xaxis_title="# Stocks",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_table:
        # Score bar chart per stock
        fig2 = go.Figure(go.Bar(
            x=top_picks["ml_score"].values,
            y=top_picks.index,
            orientation="h",
            marker_color=[sector_colors.get(s, GRAY) for s in top_picks["sector"]],
            marker_opacity=0.85,
            text=[f"{s:.3f}" for s in top_picks["ml_score"]],
            textposition="outside",
            textfont=dict(family="IBM Plex Mono", size=10, color="#8a95a8"),
        ))
        fig2.add_vline(x=0.5, line_dash="dot", line_color=GRAY,
                       annotation_text="Random = 0.5")
        fig2.update_layout(
            title="ML Score by Stock (prob. of outperformance)",
            paper_bgcolor=PLOTLY_THEME["paper_bgcolor"],
            plot_bgcolor=PLOTLY_THEME["plot_bgcolor"],
            font=PLOTLY_THEME["font"],
            margin=PLOTLY_THEME["margin"],
            yaxis=dict(gridcolor="#1a1f28", linecolor="#1e2530", tickcolor="#1e2530"),
            height=600,
            xaxis=dict(range=[0.45, 0.70], gridcolor="#1a1f28", linecolor="#1e2530"),
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    # Full table
    st.markdown("## Full Rankings")
    display_df = top_picks.reset_index()
    display_df["ml_score"] = display_df["ml_score"].round(4)
    display_df["rank"] = range(1, len(display_df) + 1)
    # Use whatever the actual index column is named
    ticker_col = display_df.columns[0]  # first column after reset_index = the index
    display_df = display_df.rename(columns={ticker_col: "Ticker"})
    display_df = display_df[["rank", "Ticker", "name", "sector", "ml_score"]]
    display_df.columns = ["Rank", "Ticker", "Company", "Sector", "ML Score"]
    st.dataframe(display_df, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 3 — BACKTEST
# ════════════════════════════════════════════════════════════════════════════════
elif page == "Backtest":
    st.markdown("# Backtest")
    st.markdown("## Detailed Performance Analysis")
    st.markdown("---")

    # Metrics comparison table
    col1, col2 = st.columns(2)
    metrics_data = {
        "Metric"            : ["Ann. Return", "Sharpe", "Max Drawdown", "Win Rate", "Avg Monthly"],
        "ML Strategy"       : [
            f"{m['portfolio']['annualized_return']*100:.1f}%",
            f"{m['portfolio']['sharpe_ratio']:.2f}",
            f"{m['portfolio']['max_drawdown']*100:.1f}%",
            f"{m['portfolio']['win_rate']*100:.0f}%",
            f"{m['portfolio']['avg_monthly_return']*100:.2f}%",
        ],
        "SPY"               : [
            f"{m['spy']['annualized_return']*100:.1f}%",
            f"{m['spy']['sharpe_ratio']:.2f}",
            f"{m['spy']['max_drawdown']*100:.1f}%",
            f"{m['spy']['win_rate']*100:.0f}%",
            f"{m['spy']['avg_monthly_return']*100:.2f}%",
        ],
    }
    with col1:
        st.dataframe(pd.DataFrame(metrics_data), use_container_width=True, hide_index=True)
    with col2:
        alpha_color = GREEN if m["alpha"] >= 0 else RED
        st.markdown(f"""
        <div style='background:#0f1218; border:1px solid #1e2530; border-radius:8px; padding:24px;'>
            <div style='font-family:IBM Plex Mono; font-size:11px; color:#5a6478; letter-spacing:0.08em; text-transform:uppercase; margin-bottom:8px;'>Alpha vs SPY</div>
            <div style='font-family:IBM Plex Mono; font-size:36px; font-weight:600; color:{alpha_color};'>{m['alpha']*100:+.1f}%</div>
            <div style='font-family:IBM Plex Mono; font-size:11px; color:#3a4458; margin-top:8px;'>annualized excess return</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Three charts
    cum_port = (1 + port).cumprod()
    cum_spy  = (1 + spy).cumprod()

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        row_heights=[0.5, 0.25, 0.25],
                        vertical_spacing=0.04)

    # Cumulative returns
    fig.add_trace(go.Scatter(x=cum_port.index, y=cum_port.values,
                             name="Strategy", line=dict(color=GREEN, width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=cum_spy.index, y=cum_spy.values,
                             name="SPY", line=dict(color=BLUE, width=1.5, dash="dot")), row=1, col=1)

    # Monthly alpha bars
    alpha_monthly = port.values - spy.reindex(port.index).values
    colors = [GREEN if v >= 0 else RED for v in alpha_monthly]
    fig.add_trace(go.Bar(x=port.index, y=alpha_monthly * 100,
                         name="Monthly Alpha", marker_color=colors, opacity=0.8), row=2, col=1)
    fig.add_hline(y=0, line_color="#1e2530", row=2, col=1)

    # Drawdown
    rolling_max = cum_port.cummax()
    drawdown    = (cum_port - rolling_max) / rolling_max
    fig.add_trace(go.Scatter(x=drawdown.index, y=drawdown.values * 100,
                             name="Drawdown", fill="tozeroy",
                             fillcolor="rgba(255,107,53,0.15)",
                             line=dict(color=RED, width=1.5)), row=3, col=1)

    fig.update_layout(
        **PLOTLY_THEME, height=700,
        legend=dict(bgcolor="#0f1218", bordercolor="#1e2530", borderwidth=1),
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="Value ($1)", row=1, col=1)
    fig.update_yaxes(title_text="Alpha (%)", row=2, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=3, col=1)
    st.plotly_chart(fig, use_container_width=True)

    # Monthly returns heatmap
    st.markdown("## Monthly Returns Heatmap")
    port_monthly = port.copy()
    port_monthly.index = pd.to_datetime(port_monthly.index)
    heat_df = port_monthly.to_frame("return")
    heat_df["year"]  = heat_df.index.year
    heat_df["month"] = heat_df.index.month
    pivot = heat_df.pivot(index="year", columns="month", values="return") * 100
    pivot.columns = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

    fig4 = go.Figure(go.Heatmap(
        z=pivot.values, x=pivot.columns, y=pivot.index,
        colorscale=[[0, RED], [0.5, "#0f1218"], [1, GREEN]],
        zmid=0,
        text=np.round(pivot.values, 1),
        texttemplate="%{text}%",
        textfont=dict(family="IBM Plex Mono", size=10),
        colorbar=dict(title="Return %", tickfont=dict(family="IBM Plex Mono")),
    ))
    fig4.update_layout(**PLOTLY_THEME, height=200 + 40 * len(pivot))
    st.plotly_chart(fig4, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 4 — FEATURES
# ════════════════════════════════════════════════════════════════════════════════
elif page == "Features":
    st.markdown("# Features")
    st.markdown("## Signal Analysis")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### XGBoost Feature Importance")
        imp_sorted = importance.sort_values(ascending=True)
        group_colors_map = {
            "vol_6m":"#00e5a0","vol_3m":"#00e5a0","vol_1m":"#00c4a0","vol_ratio":"#009980",
            "mom_6m":"#0091ff","mom_12m":"#0091ff","mom_12m_skip":"#0070cc","mom_3m":"#0050aa",
            "mom_1m":"#003388",
            "rsi_14":"#ff6b35","dist_ma_50":"#ff6b35","dist_ma_200":"#e05520",
            "bb_position":"#cc4410","high_52w_ratio":"#aa3300",
        }
        bar_colors = [group_colors_map.get(f, GRAY) for f in imp_sorted.index]
        fig = go.Figure(go.Bar(
            x=imp_sorted.values, y=imp_sorted.index,
            orientation="h", marker_color=bar_colors, marker_opacity=0.85,
            text=[f"{v:.4f}" for v in imp_sorted.values],
            textposition="outside",
            textfont=dict(family="IBM Plex Mono", size=10, color="#8a95a8"),
        ))
        fig.update_layout(**PLOTLY_THEME, height=480, xaxis_title="Importance (gain)")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### IC Results (v1, 1-month horizon)")
        ic_data = {
            "Feature"    : ["vol_6m","vol_3m","vol_1m","mom_6m","mom_12m","mom_12m_skip",
                            "dist_ma_200","mom_3m","high_52w_ratio","rsi_14","mom_1m",
                            "dist_ma_50","bb_position","vol_ratio"],
            "IC"         : [0.0400,0.0219,0.0175,0.0135,0.0125,0.0075,
                            0.0063,-0.0002,-0.0016,-0.0046,-0.0047,
                           -0.0064,-0.0065,-0.0183],
            "Group"      : ["Volatility","Volatility","Volatility","Momentum","Momentum","Momentum",
                            "Mean Rev","Momentum","Momentum","Mean Rev","Momentum",
                            "Mean Rev","Mean Rev","Volatility"],
        }
        ic_df = pd.DataFrame(ic_data).sort_values("IC")
        ic_colors = {
            "Volatility": "#00e5a0", "Momentum": "#0091ff", "Mean Rev": "#ff6b35"
        }
        fig2 = go.Figure(go.Bar(
            x=ic_df["IC"], y=ic_df["Feature"],
            orientation="h",
            marker_color=[ic_colors[g] for g in ic_df["Group"]],
            marker_opacity=0.85,
        ))
        fig2.add_vline(x=0, line_color="#1e2530")
        fig2.add_vline(x=0.02, line_dash="dot", line_color=GRAY,
                       annotation_text="IC=0.02 threshold")
        fig2.update_layout(**PLOTLY_THEME, height=480, xaxis_title="Information Coefficient")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.markdown("### Feature Descriptions")
    feat_desc = {
        "vol_6m"       : ("Volatility", "6-month realized volatility. Top signal overall — low-vol stocks outperformed."),
        "vol_3m"       : ("Volatility", "3-month realized volatility."),
        "vol_1m"       : ("Volatility", "1-month realized volatility."),
        "vol_ratio"    : ("Volatility", "vol_1m / vol_3m. Expanding volatility predicts underperformance."),
        "mom_6m"       : ("Momentum",  "6-month return. Sweet spot for momentum effect."),
        "mom_12m"      : ("Momentum",  "12-month return. Classic annual momentum."),
        "mom_12m_skip" : ("Momentum",  "12-month return, skip most recent month. Removes short-term reversal noise."),
        "mom_3m"       : ("Momentum",  "3-month return."),
        "mom_1m"       : ("Momentum",  "1-month return. Shows short-term reversal (negative IC)."),
        "high_52w_ratio": ("Momentum", "Price / 52-week high. Measures proximity to annual high."),
        "rsi_14"       : ("Mean Rev",  "14-day RSI. Overbought stocks slightly underperform."),
        "dist_ma_50"   : ("Mean Rev",  "Distance from 50-day moving average."),
        "dist_ma_200"  : ("Mean Rev",  "Distance from 200-day moving average."),
        "bb_position"  : ("Mean Rev",  "Bollinger Band position. Used as contrarian signal by model."),
    }
    group_pill = {"Volatility": "pill-green", "Momentum": "pill-blue", "Mean Rev": "pill-red"}
    for feat, (group, desc) in feat_desc.items():
        imp_val = importance.get(feat, 0)
        st.markdown(f"""
        <div class='stat-row'>
            <span class='stat-label'><code style='font-size:12px;color:#d8dfe8'>{feat}</code></span>
            <span><span class='pill {group_pill[group]}'>{group}</span></span>
            <span style='flex:3; color:#5a6478; font-size:12px; padding: 0 16px;'>{desc}</span>
            <span class='stat-value'>{imp_val:.4f}</span>
        </div>
        """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE 5 — ABOUT
# ════════════════════════════════════════════════════════════════════════════════
elif page == "About":
    st.markdown("# About")
    st.markdown("## Methodology & Data Sources")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Strategy")
        st.markdown("""
        **Universe:** S&P 500 constituents (~484 stocks after cleaning)

        **Signal:** 14 price-based features across three groups — momentum (6 features), mean reversion (4 features), and realized volatility (4 features).

        **Model:** XGBoost binary classifier predicting which stocks will beat the cross-sectional median return over the next 3 months.

        **Portfolio:** Top 20 stocks by ML score, equal-weighted, sector-neutral (max 3 per GICS sector). Rebalanced monthly.

        **Benchmark:** SPY (SPDR S&P 500 ETF) — the cap-weighted S&P 500 index.
        """)

        st.markdown("### Validation")
        st.markdown("""
        **Walk-forward validation** is used exclusively — no k-fold cross-validation that could introduce lookahead bias.

        - Minimum 36 months training before first prediction
        - Each month trains on all prior data, predicts the current month
        - Zero lookahead bias by construction
        """)

    with col2:
        st.markdown("### Data Sources")
        st.markdown("""
        | Source | Data |
        |--------|------|
        | yfinance | Adjusted daily prices (2019-2024) |
        | Wikipedia | S&P 500 constituent list |
        | yfinance | SPY benchmark returns |
        """)

        st.markdown("### Known Limitations")
        st.markdown("""
        1. **Survivorship bias** — uses today's S&P 500 constituents. Companies that failed/were removed during 2019-2024 are underrepresented.

        2. **Transaction costs** — backtest does not account for bid-ask spread, commissions, or slippage (~1-2% annual impact estimated).

        3. **Magnificent 7 effect** — SPY benchmark 2022-2024 was dominated by 7 mega-cap tech stocks. A diversified sector-neutral strategy cannot replicate this concentration.

        4. **Price-only features** — no fundamental data (P/E, revenue growth, earnings revisions). Adding these is the primary planned improvement.

        5. **Short history** — 6 years covers only 2 distinct market regimes. Extending to 2010 is planned.
        """)

    st.markdown("---")
    st.markdown("""
    <div style='font-family: IBM Plex Mono; font-size: 11px; color: #3a4458; line-height: 1.8; padding: 16px; background: #0c0f14; border-radius: 8px; border: 1px solid #1a1f28;'>
    ⚠️ DISCLAIMER: This tool is for educational and research purposes only. 
    It does not constitute financial advice. Past performance is not indicative of future results. 
    All backtests are subject to lookahead bias, survivorship bias, and overfitting risks. 
    Do not make investment decisions based solely on this output.
    </div>
    """, unsafe_allow_html=True)
