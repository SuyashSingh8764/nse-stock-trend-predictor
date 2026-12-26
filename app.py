import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from yfinance.exceptions import YFException

from data_loader import fetch_recent_prices, normalize_price_frame
from insights import generate_ai_insights
from model import (
    DEFAULT_TICKERS,
    FEATURE_COLS,
    MODEL_NAMES,
    load_trained_model,
    predict_with_overlay,
    safe_ticker,
    train_stock_model,
)
from news_sentiment import fetch_stock_news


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

TICKERS = [*DEFAULT_TICKERS, "^NSEI"]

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


def _timed_call(function: Any, *args: Any, **kwargs: Any) -> tuple[Any, float]:
    started = time.perf_counter()
    result = function(*args, **kwargs)
    return result, time.perf_counter() - started


def _add_technical_indicators(prices: pd.DataFrame, ticker: str) -> pd.DataFrame:
    data = normalize_price_frame(prices, ticker)
    required = {"Open", "High", "Low", "Close"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Downloaded data is missing columns: {', '.join(sorted(missing))}")
    data = data.sort_index().dropna(subset=list(required)).copy()
    close = data["Close"].astype(float)
    daily_return = close.pct_change(fill_method=None)
    data["Daily Return"] = daily_return
    data["Return"] = daily_return
    data["SMA_20"] = close.rolling(window=20).mean()
    data["SMA_50"] = close.rolling(window=50).mean()
    data["Volatility"] = daily_return.rolling(window=10).std()
    change = close.diff()
    average_gain = change.clip(lower=0).rolling(window=14).mean()
    average_loss = -change.clip(upper=0).rolling(window=14).mean()
    relative_strength = average_gain / average_loss.replace(0, np.nan)
    data["RSI"] = 100 - 100 / (1 + relative_strength)
    data.loc[(average_loss == 0) & (average_gain > 0), "RSI"] = 100
    data.loc[(average_loss == 0) & (average_gain == 0), "RSI"] = 50
    data["Rel_Strength"] = np.nan
    return data.dropna(subset=["SMA_20", "SMA_50", "Volatility", "RSI"])


def _build_backtest(
    bundle: dict[str, Any],
    initial_capital: float,
    confidence_threshold: float,
) -> pd.DataFrame:
    predictions = bundle.get("holdout_predictions")
    columns = ["Strategy_Value", "BuyHold_Value"]
    if not isinstance(predictions, pd.DataFrame) or predictions.empty:
        return pd.DataFrame(columns=columns)
    required = {"Probability_Up", "Daily Return"}
    if not required.issubset(predictions.columns):
        return pd.DataFrame(columns=columns)

    test_data = predictions.dropna(subset=list(required)).copy()
    if test_data.empty:
        return pd.DataFrame(columns=columns)
    positions = (test_data["Probability_Up"] >= confidence_threshold).astype(float)
    turnover = positions.diff().abs()
    if not turnover.empty:
        turnover.iloc[0] = positions.iloc[0]
    strategy_returns = (
        (1 + test_data["Daily Return"] * positions) * (1 - 0.001 * turnover) - 1
    )
    result = pd.DataFrame(index=test_data.index)
    result["Strategy_Value"] = initial_capital * (1 + strategy_returns).cumprod()
    result["BuyHold_Value"] = (
        initial_capital * (1 + test_data["Daily Return"]).cumprod()
    )
    return result


def _run_analysis(
    ticker: str,
    period: str,
    horizon: int,
    initial_capital: float,
    confidence_threshold: float,
    model_name: str,
) -> dict[str, Any]:
    del model_name
    bundle = load_trained_model(ticker)
    if bundle is None:
        raise FileNotFoundError(
            "Pre-trained model not found. Click 'Update / Retrain Model' in Model Maintenance."
        )
    with ThreadPoolExecutor(max_workers=2) as executor:
        price_future = executor.submit(
            _timed_call, fetch_recent_prices, ticker, "6mo"
        )
        news_future = executor.submit(_timed_call, fetch_stock_news, ticker)
        prices, data_fetch_seconds = price_future.result()
        news_summary, news_seconds = news_future.result()

    indicators_started = time.perf_counter()
    data = _add_technical_indicators(prices, ticker)
    if data.empty:
        raise ValueError(
            f"No usable recent price data was returned for {ticker}."
        )
    indicators_seconds = time.perf_counter() - indicators_started

    inference_started = time.perf_counter()
    forecast = predict_with_overlay(
        bundle,
        prices,
        news_summary,
        horizon_days=horizon,
    )
    metrics = dict(bundle.get("metrics", {}))
    required_metrics = {
        "Accuracy",
        "Precision",
        "F1 Score",
        "Always Up Accuracy",
    }
    required_metrics.update(
        {
            "Naive Persistence Direction Accuracy",
            "MAE",
            "MAPE",
        }
    )
    if not required_metrics.issubset(metrics):
        raise ValueError(
            "This saved model predates the current dashboard metrics. "
            "Update the model in Model Maintenance."
        )
    direction = str(forecast["direction"])
    probability_up = (
        float(forecast["confidence_pct"])
        if direction == "UP"
        else 100 - float(forecast["confidence_pct"])
    )
    actual_model_name = type(bundle["model"]).__name__
    model_comparison = pd.DataFrame(
        [
            {
                "Model": actual_model_name,
                "Walk-Forward Avg (%)": "—",
                "Holdout Accuracy (%)": metrics["Accuracy"] * 100,
                "Edge vs Baseline (%)": (
                    metrics["Accuracy"] - metrics["Naive Persistence Direction Accuracy"]
                )
                * 100,
                "Latest Signal": direction,
                "Prob UP (%)": probability_up,
            },
            {
                "Model": "Naive Persistence",
                "Walk-Forward Avg (%)": "—",
                "Holdout Accuracy (%)": (
                    metrics["Naive Persistence Direction Accuracy"] * 100
                ),
                "Edge vs Baseline (%)": 0.0,
                "Latest Signal": "NEUTRAL",
                "Prob UP (%)": 50.0,
            },
        ]
    )
    feature_importances = pd.Series(
        bundle["model"].feature_importances_,
        index=FEATURE_COLS,
        name="Importance",
    ).sort_values()
    backtest = _build_backtest(
        bundle,
        initial_capital=initial_capital,
        confidence_threshold=confidence_threshold,
    )
    inference_seconds = time.perf_counter() - inference_started

    signal = {
        "signal": direction,
        "confidence_pct": float(forecast["confidence_pct"]),
    }
    (
        current_price,
        daily_change,
        daily_change_pct,
        expected_move_pct,
        target_low,
        target_high,
        projected_price,
    ) = _price_projection(data, horizon, direction)
    sentiment_error = news_summary.get("error")
    sentiment_score = (
        None if sentiment_error else float(news_summary.get("avg_score", 0.0))
    )
    sentiment_label = (
        "Unavailable" if sentiment_error else str(news_summary.get("label", "Neutral"))
    )
    news_data = pd.DataFrame(
        news_summary.get("articles", []),
        columns=["Published", "Headline", "Score", "Sentiment", "Link"],
    )
    if sentiment_error:
        news_data.attrs["error"] = str(sentiment_error)
    consensus = (
        f"Pre-trained model: {forecast['signal']} "
        f"({float(forecast['confidence_pct']):.1f}% tree-vote confidence); "
        "compared with Naive Persistence."
    )
    insights = generate_ai_insights(
        ticker=ticker,
        df=data,
        metrics=metrics,
        signal=direction,
        confidence=float(forecast["confidence_pct"]),
        sentiment_score=sentiment_score,
        sentiment_label=sentiment_label,
        horizon=horizon,
        projected_low=target_low,
        projected_high=target_high,
    )
    insights.append(f"Consensus: {consensus}")
    insights.append(
        f"Combined forecast: price-only model {float(forecast['ml_pct_change']):+.2f}%; "
        f"news adjustment {float(forecast['sentiment_impact']):+.2f} percentage "
        f"points; final change {float(forecast['adjusted_pct_change']):+.2f}% "
        f"(₹{float(forecast['adjusted_predicted_price']):,.2f})."
    )
    insights.append(
        f"Holdout forecast MAE: ₹{metrics['MAE']:,.2f}; "
        f"MAPE: {metrics['MAPE']:.2f}%."
    )
    return {
        "ticker": ticker,
        "period": period,
        "horizon": horizon,
        "model_horizon": forecast["model_horizon_days"],
        "model_name": actual_model_name,
        "confidence_threshold": confidence_threshold,
        "data": data,
        "metrics": metrics,
        "backtest": backtest,
        "signal": signal,
        "forecast": forecast,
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
        "trained_at": bundle["trained_at"],
        "last_price_date": bundle["last_price_date"],
        "timings": {
            "data": data_fetch_seconds,
            "indicators": indicators_seconds,
            "news": news_seconds,
            "inference": inference_seconds,
        },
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
    del period, initial_capital, model_name
    price_results: dict[str, pd.DataFrame] = {}
    news_results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=len(TICKERS) * 2) as executor:
        price_futures = {
            ticker: executor.submit(fetch_recent_prices, ticker, "6mo")
            for ticker in TICKERS
        }
        news_futures = {
            ticker: executor.submit(fetch_stock_news, ticker)
            for ticker in TICKERS
        }
        for ticker in TICKERS:
            try:
                price_results[ticker] = price_futures[ticker].result()
            except (YFException, ValueError, OSError, RuntimeError):
                price_results[ticker] = pd.DataFrame()
            try:
                news_results[ticker] = news_futures[ticker].result()
            except (ValueError, OSError, RuntimeError):
                news_results[ticker] = {
                    "avg_score": 0.0,
                    "label": "Unavailable",
                    "articles": [],
                    "error": "News request failed.",
                }

    rows = []
    for ticker in TICKERS:
        try:
            bundle = load_trained_model(ticker)
            if bundle is None:
                raise FileNotFoundError("No pre-trained model is available.")
            prices = price_results[ticker]
            forecast = predict_with_overlay(
                bundle,
                prices,
                news_results[ticker],
                horizon_days=horizon,
            )
            metrics = bundle["metrics"]
            direction = str(forecast["direction"])
            confidence = float(forecast["confidence_pct"])
            probability_up = confidence if direction == "UP" else 100 - confidence
            sentiment_label = (
                "Unavailable"
                if news_results[ticker].get("error")
                else str(news_results[ticker].get("label", "Neutral"))
            )
            if (
                forecast["signal"] == "BULLISH"
                and sentiment_label == "Bullish"
                and confidence >= confidence_threshold * 100
            ):
                verdict = "STRONG UP"
            elif (
                forecast["signal"] == "BEARISH"
                and sentiment_label == "Bearish"
                and confidence >= confidence_threshold * 100
            ):
                verdict = "STRONG DOWN"
            else:
                verdict = "MIXED / WAIT"

            rows.append(
                {
                    "Ticker": ticker,
                    "Current Price (₹)": round(
                        float(normalize_price_frame(prices, ticker)["Close"].iloc[-1]),
                        2,
                    ),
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
st.sidebar.caption(
    "Run Analysis uses the saved Random Forest bundle, its 5-day horizon, and a "
    "cached 6-month price window; period/model selectors do not change inference, "
    "and this button never trains."
)

with st.sidebar.expander("⚙️ Model Maintenance (Manual Retrain)"):
    current_bundle = load_trained_model(ticker)
    if current_bundle is None:
        st.write("No pre-trained model is available for this ticker.")
    else:
        st.write(f"Trained at: {current_bundle.get('trained_at', 'Unknown')}")
        st.write(f"Last price date: {current_bundle.get('last_price_date', 'Unknown')}")
    st.caption(f"Model file: models/{safe_ticker(ticker)}.joblib")

    if st.button("Update Selected Stock Model"):
        try:
            updated_bundle = train_stock_model(ticker, period="10y")
        except (YFException, ValueError, TypeError, OSError, RuntimeError) as error:
            st.error(f"Model update failed for {ticker}: {error}")
        else:
            st.cache_resource.clear()
            fetch_recent_prices.clear()
            st.success(
                f"Updated {ticker} through {updated_bundle['last_price_date']}. "
                f"Holdout accuracy: {updated_bundle['metrics']['Accuracy']:.1%}."
            )

    if st.button("Update All 5 Models"):
        progress = st.progress(0.0)
        failures = []
        updated_bundles = []
        for index, stock_ticker in enumerate(DEFAULT_TICKERS, start=1):
            try:
                updated_bundles.append(
                    train_stock_model(stock_ticker, period="10y")
                )
            except (YFException, ValueError, TypeError, OSError, RuntimeError) as error:
                failures.append(f"{stock_ticker}: {error}")
            progress.progress(index / len(DEFAULT_TICKERS))
        st.cache_resource.clear()
        fetch_recent_prices.clear()
        if failures:
            st.error("Some model updates failed:\n\n" + "\n".join(failures))
        else:
            st.success(
                "Updated all 5 models through "
                f"{min(bundle['last_price_date'] for bundle in updated_bundles)}."
            )
    st.caption(
        "On Streamlit Community Cloud, updates persist for the active "
        "session/container. To keep them across restarts, run `py train_models.py` "
        "locally and push the `models/` directory to GitHub."
    )
st.sidebar.markdown("---")
st.sidebar.caption(
    "For educational and backtesting purposes only. Not financial advice."
)

st.title("NSE Stock Analysis")
st.caption(
    "Explore historical indicators, model performance, and a horizon-based signal."
)

if "analysis_results" not in st.session_state:
    st.session_state["analysis_results"] = None
if "screener_result" not in st.session_state:
    st.session_state["screener_result"] = None

if st.button("Run Analysis", type="primary", width="stretch"):
    st.session_state["analysis_results"] = None
    with st.status("Running analysis...", expanded=False) as analysis_status:
        try:
            st.session_state["analysis_results"] = _run_analysis(
                ticker,
                period,
                forecast_horizon,
                float(initial_capital),
                confidence_threshold,
                model_name,
            )
        except FileNotFoundError as error:
            st.error(str(error))
            analysis_status.update(label="Analysis stopped", state="error")
        except Exception as e:
            st.exception(e)
            analysis_status.update(label="Analysis failed", state="error")
        else:
            analysis_status.update(label="Analysis complete", state="complete")
            if st.session_state["analysis_results"]["sentiment_error"]:
                st.warning(
                    "News sentiment is unavailable: "
                    f"{st.session_state['analysis_results']['sentiment_error']}"
                )

analysis: dict[str, Any] | None = st.session_state["analysis_results"]
render_started = time.perf_counter()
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
    st.caption(
        f"Model trained: {analysis['trained_at']} · "
        f"Last price date: {analysis['last_price_date']}"
    )
    if analysis["horizon"] != analysis["model_horizon"]:
        st.caption(
            f"The {analysis['horizon']}-day forecast is geometrically scaled from "
            f"the saved {analysis['model_horizon']}-day model; holdout metrics "
            "remain for the saved model horizon."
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
    if backtest.empty:
        row2[1].metric("Strategy Final Value", "Unavailable")
        row2[2].metric("Buy & Hold Final Value", "Unavailable")
    else:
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
    elif analysis["backtest"].empty:
        st.info("Backtest data is unavailable in this saved model bundle.")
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
        f"Compare popular NSE tickers using saved price models over the selected "
        f"{forecast_horizon}-day horizon."
    )
    if st.button("Scan Popular NSE Stocks", type="primary"):
        with st.spinner("Scanning popular NSE stocks..."):
            st.session_state["screener_result"] = _scan_popular_stocks(
                period,
                forecast_horizon,
                float(initial_capital),
                confidence_threshold,
                model_name,
            )

    screener_result = st.session_state["screener_result"]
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

if analysis is not None:
    analysis["timings"]["charting"] = time.perf_counter() - render_started
    timings = analysis["timings"]
    st.caption(
        f"Data: {timings['data']:.2f}s | Indicators: {timings['indicators']:.2f}s | "
        f"News: {timings['news']:.2f}s | Inference: {timings['inference']:.2f}s | "
        f"Charting: {timings['charting']:.2f}s"
    )
