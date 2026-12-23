import math
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from catboost import CatBoostError
from lightgbm.basic import LightGBMError
from plotly.subplots import make_subplots
from xgboost.core import XGBoostError
from yfinance.exceptions import YFException

from data_loader import fetch_nse_data
from insights import generate_ai_insights
from model import MODEL_NAMES, compare_all_models, train_and_backtest
from sentiment import fetch_news_sentiment


st.set_page_config(
    page_title="NSE Stock Analysis",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #0e1117;
        color: #f0f2f6;
    }
    [data-testid="stSidebar"] {
        background-color: #151a23;
    }
    div[data-testid="stMetric"] {
        background-color: #171d29;
        border: 1px solid #293244;
        padding: 16px;
        border-radius: 10px;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

TICKERS = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "^NSEI",
]

PRICE_COLUMNS = {
    "Open",
    "High",
    "Low",
    "Close",
    "Volatility",
    "SMA_20",
    "SMA_50",
    "RSI",
    "Rel_Strength",
}


def _price_projection(
    df: pd.DataFrame, horizon: int, direction: str
) -> tuple[float, float, float, float, float, float, float]:
    if len(df) < 2:
        raise ValueError("At least two price rows are required for price comparison.")

    current_price = float(df["Close"].iloc[-1])
    previous_close = float(df["Close"].iloc[-2])
    volatility = float(df["Volatility"].iloc[-1])
    if (
        not all(
            math.isfinite(value)
            for value in (current_price, previous_close, volatility)
        )
        or current_price <= 0
        or previous_close <= 0
        or volatility < 0
    ):
        raise ValueError("Latest price or volatility data is invalid.")

    daily_change = current_price - previous_close
    daily_change_pct = daily_change / previous_close * 100
    expected_move_pct = volatility * math.sqrt(horizon)
    target_low = max(0.0, current_price * (1 - expected_move_pct))
    target_high = current_price * (1 + expected_move_pct)
    projected_price = target_high if direction == "UP" else target_low
    return (
        current_price,
        daily_change,
        daily_change_pct,
        expected_move_pct,
        target_low,
        target_high,
        projected_price,
    )


def _run_analysis(
    ticker: str,
    period: str,
    horizon: int,
    initial_capital: float,
    confidence_threshold: float,
    model_name: str,
) -> dict[str, Any]:
    sentiment_error = None
    try:
        sentiment_score, sentiment_label, news_data = fetch_news_sentiment(ticker)
    except RuntimeError as error:
        sentiment_score = None
        sentiment_label = "Unavailable"
        news_data = pd.DataFrame(
            columns=["Published", "Headline", "Score", "Sentiment", "Link"]
        )
        sentiment_error = str(error)

    data = fetch_nse_data(ticker, period, horizon=horizon)
    if data.empty:
        raise ValueError(
            f"No usable data was returned for {ticker}. Check the ticker and period."
        )

    missing_columns = PRICE_COLUMNS.difference(data.columns)
    if missing_columns:
        raise ValueError(
            "Downloaded data is missing columns: "
            f"{', '.join(sorted(missing_columns))}"
        )

    metrics, backtest, signal, feature_importances = train_and_backtest(
        data,
        initial_capital=initial_capital,
        model_name=model_name,
        confidence_threshold=confidence_threshold,
    )
    model_comparison = compare_all_models(
        data,
        confidence_threshold=confidence_threshold,
    )
    individual_models = model_comparison[
        model_comparison["Model"].isin(MODEL_NAMES[:-1])
    ]
    up_votes = int((individual_models["Latest Signal"] == "UP").sum())
    down_votes = len(individual_models) - up_votes
    individual_model_count = len(MODEL_NAMES) - 1
    if up_votes == individual_model_count:
        consensus = f"{individual_model_count}/{individual_model_count} models agree on UP"
    elif down_votes == individual_model_count:
        consensus = f"{individual_model_count}/{individual_model_count} models agree on DOWN"
    else:
        consensus = (
            f"Split vote: {up_votes}/{individual_model_count} UP, "
            f"{down_votes}/{individual_model_count} DOWN"
        )

    direction = signal.get("signal")
    confidence = signal.get("confidence_pct")
    if (
        not isinstance(direction, str)
        or direction not in {"UP", "DOWN"}
        or not isinstance(confidence, (int, float))
    ):
        raise ValueError("The model returned an invalid signal.")

    (
        current_price,
        daily_change,
        daily_change_pct,
        expected_move_pct,
        target_low,
        target_high,
        projected_price,
    ) = _price_projection(data, horizon, direction)
    insights = generate_ai_insights(
        ticker=ticker,
        df=data,
        metrics=metrics,
        signal=direction,
        confidence=float(confidence),
        sentiment_score=sentiment_score,
        sentiment_label=sentiment_label,
        horizon=horizon,
        projected_low=target_low,
        projected_high=target_high,
    )
    insights.append(f"Consensus: {consensus}")
    return {
        "ticker": ticker,
        "period": period,
        "horizon": horizon,
        "model_name": model_name,
        "confidence_threshold": confidence_threshold,
        "data": data,
        "metrics": metrics,
        "backtest": backtest,
        "signal": signal,
        "feature_importances": feature_importances,
        "model_comparison": model_comparison,
        "consensus": consensus,
        "sentiment_score": sentiment_score,
        "sentiment_label": sentiment_label,
        "sentiment_error": sentiment_error,
        "news_data": news_data,
        "current_price": current_price,
        "daily_change": daily_change,
        "daily_change_pct": daily_change_pct,
        "expected_move_pct": expected_move_pct,
        "target_low": target_low,
        "target_high": target_high,
        "projected_price": projected_price,
        "insights": insights,
    }


def _error_screener_row(ticker: str, error: Exception) -> dict[str, Any]:
    return {
        "Ticker": ticker,
        "Current Price (₹)": "—",
        "Model Signal": "—",
        "Prob UP (%)": "—",
        "Test Accuracy (%)": "—",
        "Naive Baseline (%)": "—",
        "News Sentiment": "Unavailable",
        "Combined Verdict": "MIXED / WAIT",
        "Status": str(error),
    }


def _scan_popular_stocks(
    period: str,
    horizon: int,
    initial_capital: float,
    confidence_threshold: float,
    model_name: str,
) -> pd.DataFrame:
    rows = []
    for ticker in TICKERS:
        try:
            data = fetch_nse_data(ticker, period, horizon=horizon)
            if data.empty:
                raise ValueError("No usable price data.")

            metrics, _, signal, _ = train_and_backtest(
                data,
                initial_capital=initial_capital,
                model_name=model_name,
                confidence_threshold=confidence_threshold,
            )
            try:
                _, sentiment_label, _ = fetch_news_sentiment(ticker)
            except RuntimeError:
                sentiment_label = "Unavailable"

            direction = signal.get("signal")
            confidence = signal.get("confidence_pct")
            if (
                not isinstance(direction, str)
                or direction not in {"UP", "DOWN"}
                or not isinstance(confidence, (int, float))
            ):
                raise ValueError("The model returned an invalid signal.")

            probability_up = (
                float(confidence)
                if direction == "UP"
                else 100.0 - float(confidence)
            )
            if direction == "UP" and sentiment_label == "Bullish":
                verdict = "STRONG UP"
            elif direction == "DOWN" and sentiment_label == "Bearish":
                verdict = "STRONG DOWN"
            else:
                verdict = "MIXED / WAIT"

            rows.append(
                {
                    "Ticker": ticker,
                    "Current Price (₹)": round(float(data["Close"].iloc[-1]), 2),
                    "Model Signal": direction,
                    "Prob UP (%)": round(probability_up, 1),
                    "Test Accuracy (%)": round(metrics["Accuracy"] * 100, 1),
                    "Naive Baseline (%)": round(
                        metrics["Always Up Accuracy"] * 100, 1
                    ),
                    "News Sentiment": sentiment_label,
                    "Combined Verdict": verdict,
                    "Status": "OK",
                }
            )
        except (
            YFException,
            XGBoostError,
            LightGBMError,
            CatBoostError,
            ValueError,
            TypeError,
            KeyError,
            OSError,
            RuntimeError,
        ) as error:
            rows.append(_error_screener_row(ticker, error))

    return pd.DataFrame(rows)


def _style_screener_row(row: pd.Series) -> list[str]:
    verdict = row["Combined Verdict"]
    if verdict == "STRONG UP":
        style = "background-color: rgba(0, 204, 150, 0.20)"
    elif verdict == "STRONG DOWN":
        style = "background-color: rgba(239, 85, 59, 0.20)"
    else:
        style = ""
    return [style] * len(row)


st.sidebar.header("Analysis Settings")
selected_ticker = st.sidebar.selectbox("NSE ticker", TICKERS)
custom_ticker = st.sidebar.text_input(
    "Custom NSE ticker (optional)",
    placeholder="e.g. SBIN.NS",
)
ticker = custom_ticker.strip() or selected_ticker
period = st.sidebar.selectbox("Historical period", ["2y", "5y", "10y"], index=1)
forecast_horizon = st.sidebar.selectbox(
    "Forecast horizon",
    [1, 5],
    index=1,
    format_func=lambda days: f"{days}-day trend",
)
model_name = st.sidebar.selectbox(
    "Model Selector",
    MODEL_NAMES,
    index=MODEL_NAMES.index("Smart Ensemble"),
)
confidence_threshold = st.sidebar.slider(
    "Minimum probability to hold",
    min_value=0.50,
    max_value=0.90,
    value=0.55,
    step=0.01,
)
initial_capital = st.sidebar.number_input(
    "Initial backtest capital (₹)",
    min_value=1000,
    value=10000,
    step=1000,
)
st.sidebar.markdown("---")
st.sidebar.caption(
    "For educational and backtesting purposes only. Not financial advice."
)

st.title("NSE Stock Analysis")
st.caption(
    "Explore historical indicators, model performance, and a horizon-based signal."
)

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "screener_result" not in st.session_state:
    st.session_state.screener_result = None

if st.button("Run Analysis", type="primary", width="stretch"):
    st.session_state.analysis_result = None
    with st.spinner(f"Analyzing {ticker} with {model_name}..."):
        try:
            st.session_state.analysis_result = _run_analysis(
                ticker,
                period,
                forecast_horizon,
                float(initial_capital),
                confidence_threshold,
                model_name,
            )
        except (YFException, XGBoostError, ValueError, TypeError, KeyError, OSError) as error:
            st.error(f"Could not complete the analysis: {error}")
        else:
            if st.session_state.analysis_result["sentiment_error"]:
                st.warning(
                    "News sentiment is unavailable: "
                    f"{st.session_state.analysis_result['sentiment_error']}"
                )

analysis: dict[str, Any] | None = st.session_state.analysis_result
if analysis is not None:
    metrics = analysis["metrics"]
    signal = analysis["signal"]
    backtest = analysis["backtest"]
    data = analysis["data"]
    feature_importances = analysis["feature_importances"]
    signal_text = "UP 📈" if signal["signal"] == "UP" else "DOWN 📉"
    sentiment_detail = (
        f"Average score {analysis['sentiment_score']:+.2f}"
        if analysis["sentiment_score"] is not None
        else "Score unavailable"
    )

    st.caption(
        f"{analysis['ticker']} · {analysis['model_name']} · "
        f"{analysis['horizon']}-day horizon · "
        f"Minimum hold probability: "
        f"{analysis['confidence_threshold']:.0%} · "
        "Strategy trades include 0.1% costs per position change."
    )
    row1 = st.columns(3)
    row1[0].metric(
        "Current Price",
        f"₹{analysis['current_price']:,.2f}",
        f"₹{analysis['daily_change']:+,.2f} "
        f"({analysis['daily_change_pct']:+.2f}%)",
    )
    row1[1].metric(
        "Forecast Signal",
        signal_text,
        f"{signal['confidence_pct']:.2f}% confidence",
    )
    row1[2].metric(
        "News Sentiment",
        analysis["sentiment_label"],
        sentiment_detail,
    )

    row2 = st.columns(3)
    row2[0].metric("Test Accuracy", f"{metrics['Accuracy']:.1%}")
    row2[1].metric(
        "Strategy Final Value",
        f"₹{float(backtest['Strategy_Value'].iloc[-1]):,.2f}",
    )
    row2[2].metric(
        "Buy & Hold Final Value",
        f"₹{float(backtest['BuyHold_Value'].iloc[-1]):,.2f}",
    )

    with st.container(border=True):
        st.markdown("#### AI Summary & Insights")
        for insight in analysis["insights"]:
            st.markdown(f"- {insight}")

        st.markdown(f"#### {analysis['horizon']}-Day Target Price Range")
        comparison_columns = st.columns(3)
        comparison_columns[0].metric(
            "Current Price", f"₹{analysis['current_price']:,.2f}"
        )
        comparison_columns[1].metric(
            "Projected Price", f"₹{analysis['projected_price']:,.2f}"
        )
        comparison_columns[2].metric(
            "Volatility-Based Range",
            f"₹{analysis['target_low']:,.2f} – ₹{analysis['target_high']:,.2f}",
            f"±{analysis['expected_move_pct'] * 100:.2f}%",
        )
else:
    st.info("Run an analysis to view model metrics, charts, and insights.")

(
    backtest_tab,
    indicators_tab,
    insights_tab,
    news_tab,
    screener_tab,
) = st.tabs(
    [
        "Backtest Performance",
        "Price & Indicators",
        "Model Insights",
        "News & Sentiment",
        "Market Screener",
    ]
)

with backtest_tab:
    if analysis is None:
        st.info("Run an analysis to view backtest performance.")
    else:
        backtest = analysis["backtest"]
        performance_figure = go.Figure()
        performance_figure.add_trace(
            go.Scatter(
                x=backtest.index,
                y=backtest["Strategy_Value"],
                mode="lines",
                name="Strategy",
                line={"color": "#00cc96", "width": 2},
            )
        )
        performance_figure.add_trace(
            go.Scatter(
                x=backtest.index,
                y=backtest["BuyHold_Value"],
                mode="lines",
                name="Buy & Hold",
                line={"color": "#636efa", "width": 2},
            )
        )
        performance_figure.update_layout(
            template="plotly_dark",
            title="Test-Period Portfolio Value",
            xaxis_title="Date",
            yaxis_title="Portfolio Value (₹)",
            hovermode="x unified",
            legend_title_text="",
        )
        st.plotly_chart(performance_figure, width="stretch")

with indicators_tab:
    if analysis is None:
        st.info("Run an analysis to view price and technical indicators.")
    else:
        data = analysis["data"]
        indicator_figure = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            row_heights=[0.7, 0.3],
            subplot_titles=("Price and Moving Averages", "RSI"),
        )
        indicator_figure.add_trace(
            go.Candlestick(
                x=data.index,
                open=data["Open"],
                high=data["High"],
                low=data["Low"],
                close=data["Close"],
                name="Price",
            ),
            row=1,
            col=1,
        )
        for column, color in (("SMA_20", "#00cc96"), ("SMA_50", "#ffa15a")):
            indicator_figure.add_trace(
                go.Scatter(
                    x=data.index,
                    y=data[column],
                    mode="lines",
                    name=column,
                    line={"color": color, "width": 1.5},
                ),
                row=1,
                col=1,
            )
        indicator_figure.add_trace(
            go.Scatter(
                x=data.index,
                y=data["RSI"],
                mode="lines",
                name="RSI",
                line={"color": "#ab63fa", "width": 1.5},
            ),
            row=2,
            col=1,
        )
        for level in (30, 70):
            indicator_figure.add_hline(
                y=level,
                line_dash="dash",
                line_color="#888888",
                row=2,
                col=1,
            )
        indicator_figure.update_layout(
            template="plotly_dark",
            height=750,
            xaxis_rangeslider_visible=False,
            hovermode="x unified",
            legend_title_text="",
        )
        indicator_figure.update_yaxes(title_text="Price (₹)", row=1, col=1)
        indicator_figure.update_yaxes(
            title_text="RSI", range=[0, 100], row=2, col=1
        )
        st.plotly_chart(indicator_figure, width="stretch")

with insights_tab:
    if analysis is None:
        st.info("Run an analysis to view model metrics and feature importance.")
    else:
        metrics = analysis["metrics"]
        feature_importances = analysis["feature_importances"]
        metric_columns = st.columns(4)
        metric_columns[0].metric("Accuracy", f"{metrics['Accuracy']:.1%}")
        metric_columns[1].metric("Precision", f"{metrics['Precision']:.1%}")
        metric_columns[2].metric("F1 Score", f"{metrics['F1 Score']:.1%}")
        metric_columns[3].metric(
            "Always Up Baseline",
            f"{metrics['Always Up Accuracy']:.1%}",
        )

        st.markdown("#### All-Model Comparison")
        st.dataframe(
            analysis["model_comparison"],
            hide_index=True,
            width="stretch",
        )

        importance_figure = go.Figure(
            go.Bar(
                x=feature_importances.values,
                y=feature_importances.index,
                orientation="h",
                marker_color="#00cc96",
            )
        )
        importance_figure.update_layout(
            template="plotly_dark",
            title=f"{analysis['model_name']} Feature Importances",
            xaxis_title="Importance",
            yaxis_title="",
            yaxis={"autorange": "reversed"},
        )
        st.plotly_chart(importance_figure, width="stretch")

with news_tab:
    if analysis is None:
        st.info("Run an analysis to view news sentiment.")
    else:
        news_data = analysis["news_data"]
        if news_data.empty:
            news_error = news_data.attrs.get("error")
            if news_error:
                st.warning(f"Could not load news headlines: {news_error}")
            else:
                st.info("No recent news headlines were found.")
        else:
            sentiment_colors = {
                "Bullish": "#00cc96",
                "Bearish": "#ef553b",
                "Neutral": "#636efa",
            }
            sentiment_figure = go.Figure(
                go.Bar(
                    x=news_data["Score"],
                    y=news_data["Headline"],
                    orientation="h",
                    marker_color=[
                        sentiment_colors[label] for label in news_data["Sentiment"]
                    ],
                )
            )
            sentiment_figure.update_layout(
                template="plotly_dark",
                title="Sentiment Across Recent Headlines",
                xaxis_title="VADER compound score",
                yaxis_title="",
                xaxis={"range": [-1, 1]},
                yaxis={"autorange": "reversed"},
            )
            st.plotly_chart(sentiment_figure, width="stretch")
            st.dataframe(
                news_data,
                column_config={
                    "Link": st.column_config.LinkColumn(
                        "Article", display_text="Open article"
                    )
                },
                hide_index=True,
                width="stretch",
            )

with screener_tab:
    st.caption(
        f"Compare popular NSE tickers using {model_name} over the selected "
        f"{forecast_horizon}-day horizon."
    )
    if st.button("Scan Popular NSE Stocks", type="primary"):
        with st.spinner("Scanning popular NSE stocks..."):
            st.session_state.screener_result = _scan_popular_stocks(
                period,
                forecast_horizon,
                float(initial_capital),
                confidence_threshold,
                model_name,
            )

    screener_result = st.session_state.screener_result
    if screener_result is None:
        st.info("Select scan to compare the six popular NSE tickers.")
    elif screener_result.empty:
        st.warning("The screener did not return any results.")
    else:
        st.dataframe(
            screener_result.style.apply(_style_screener_row, axis=1),
            hide_index=True,
            width="stretch",
        )
