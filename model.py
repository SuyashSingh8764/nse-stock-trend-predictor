import math
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, precision_score

from data_loader import normalize_price_frame


DEFAULT_TICKERS = (
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
)
MODEL_NAMES = (
    "XGBoost",
    "Random Forest",
    "Logistic Regression",
    "LightGBM",
    "CatBoost",
    "Extra Trees",
    "Smart Ensemble",
)
FEATURE_COLS = [
    "ret_1",
    "ret_5",
    "ret_10",
    "ret_20",
    "sma_5_ratio",
    "sma_20_ratio",
    "sma_50_ratio",
    "volatility_10",
    "volatility_20",
    "rsi_14",
    "volume_ret_1",
    "day_of_week",
    "month",
]
MODEL_DIR = Path(__file__).resolve().parent / "models"
SENTIMENT_IMPACT_CAP_PCT = 2.0
SENTIMENT_IMPACT_FRACTION = 0.2
SIGNAL_THRESHOLD_PCT = 0.25


def _normalize_ticker(ticker: str) -> str:
    normalized = ticker.strip().upper()
    if not normalized:
        raise ValueError("ticker must not be empty.")
    if not normalized.endswith(".NS") and not normalized.startswith("^"):
        normalized = f"{normalized}.NS"
    return normalized


def safe_ticker(ticker: str) -> str:
    """Return a filesystem-safe ticker name."""
    safe_name = re.sub(r"[^A-Za-z0-9_]", "_", ticker.strip())
    if not safe_name:
        raise ValueError("ticker must contain at least one alphanumeric character.")
    return safe_name


def _normalize_price_history(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("No price history was returned.")
    prices = df.copy()
    prices.index = pd.to_datetime(prices.index, errors="coerce")
    valid_dates = pd.notna(prices.index)
    prices = prices.loc[valid_dates].sort_index(kind="stable")
    prices = prices.loc[~prices.index.duplicated(keep="last")]
    if "Close" not in prices.columns:
        raise ValueError("Price history is missing a Close column.")
    prices["Close"] = pd.to_numeric(prices["Close"], errors="coerce")
    prices = prices.dropna(subset=["Close"])
    if prices.empty or (prices["Close"] <= 0).any():
        raise ValueError("Price history must contain positive closing prices.")
    return prices


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build price-only features using information available before each row."""
    prices = _normalize_price_history(df)
    close = prices["Close"]
    daily_returns = close.pct_change(fill_method=None)
    prior_close = close.shift(1)
    features = pd.DataFrame(index=prices.index)

    for window in (1, 5, 10, 20):
        features[f"ret_{window}"] = close.pct_change(
            periods=window, fill_method=None
        ).shift(1)
    for window in (5, 20, 50):
        prior_average = close.rolling(window=window, min_periods=window).mean().shift(1)
        features[f"sma_{window}_ratio"] = prior_close / prior_average
    for window in (10, 20):
        features[f"volatility_{window}"] = daily_returns.rolling(
            window=window, min_periods=window
        ).std().shift(1)

    daily_change = close.diff()
    average_gain = daily_change.clip(lower=0).rolling(14, min_periods=14).mean().shift(1)
    average_loss = -daily_change.clip(upper=0).rolling(14, min_periods=14).mean().shift(1)
    relative_strength = average_gain / average_loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + relative_strength)
    rsi = rsi.mask((average_loss == 0) & (average_gain > 0), 100)
    rsi = rsi.mask((average_loss == 0) & (average_gain == 0), 50)
    features["rsi_14"] = rsi

    if "Volume" in prices.columns:
        volume = pd.to_numeric(prices["Volume"], errors="coerce")
        features["volume_ret_1"] = (
            volume.pct_change(fill_method=None)
            .shift(1)
            .replace([np.inf, -np.inf], np.nan)
        )
    else:
        features["volume_ret_1"] = 0.0

    price_dates = pd.DatetimeIndex(prices.index)
    features["day_of_week"] = price_dates.dayofweek
    features["month"] = price_dates.month
    return features.loc[:, FEATURE_COLS]


def _forecast_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    mae = float(np.mean(np.abs(actual - predicted)))
    mape = float(np.mean(np.abs((actual - predicted) / actual)) * 100)
    return {
        "MAE": mae,
        "MAPE": mape,
        "Accuracy (100 - MAPE)": 100.0 - mape,
    }


def train_stock_model(
    ticker: str, period: str = "10y", horizon_days: int = 5
) -> dict[str, Any]:
    """Train a price-return regressor, evaluate it chronologically, and save it."""
    if (
        not isinstance(horizon_days, int)
        or isinstance(horizon_days, bool)
        or horizon_days < 1
    ):
        raise ValueError("horizon_days must be a positive integer.")
    if not period.strip():
        raise ValueError("period must not be empty.")

    normalized_ticker = _normalize_ticker(ticker)
    downloaded = yf.download(
        normalized_ticker,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=True,
        multi_level_index=False,
    )
    prices = _normalize_price_history(
        normalize_price_frame(downloaded, normalized_ticker)
    )
    features = build_features(prices)
    close = prices["Close"]
    target = close.shift(-horizon_days) / close - 1.0
    dataset = features.join(target.rename("target_return")).dropna()
    if dataset.empty:
        raise ValueError(f"Not enough price history to train {normalized_ticker}.")

    split_index = int(len(dataset) * 0.85)
    train_end = split_index - horizon_days
    if train_end < 2 or split_index >= len(dataset):
        raise ValueError(
            f"Not enough rows for the chronological holdout for {normalized_ticker}."
        )
    train_data = dataset.iloc[:train_end]
    test_data = dataset.iloc[split_index:]
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=8,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train_data[FEATURE_COLS], train_data["target_return"])

    test_close = close.loc[test_data.index].to_numpy(dtype=float)
    actual_future_prices = test_close * (1 + test_data["target_return"].to_numpy())
    predicted_returns = model.predict(test_data[FEATURE_COLS])
    predicted_prices = test_close * (1 + predicted_returns)
    naive_prices = test_close
    actual_directions = test_data["target_return"].to_numpy() > 0
    predicted_directions = predicted_returns > 0
    test_features = test_data[FEATURE_COLS].to_numpy()
    tree_predictions = np.stack(
        [estimator.predict(test_features) for estimator in model.estimators_]
    )
    probability_up = np.mean(tree_predictions > 0, axis=0)
    metrics = _forecast_metrics(actual_future_prices, predicted_prices)
    baseline_metrics = _forecast_metrics(actual_future_prices, naive_prices)
    metrics.update(
        {
            f"Naive Persistence {name}": value
            for name, value in baseline_metrics.items()
        }
    )
    metrics.update(
        {
            "Accuracy": float(accuracy_score(actual_directions, predicted_directions)),
            "Precision": float(
                precision_score(actual_directions, predicted_directions, zero_division=0)
            ),
            "F1 Score": float(
                f1_score(actual_directions, predicted_directions, zero_division=0)
            ),
            "Always Up Accuracy": float(np.mean(actual_directions)),
            "Naive Persistence Direction Accuracy": float(
                accuracy_score(actual_directions, np.zeros_like(actual_directions))
            ),
        }
    )
    holdout_predictions = pd.DataFrame(
        {
            "Predicted_Return": predicted_returns,
            "Probability_Up": probability_up,
            "Daily Return": close.pct_change(fill_method=None)
            .shift(-1)
            .reindex(test_data.index),
        },
        index=test_data.index,
    )

    trained_at = datetime.now(timezone.utc).date().isoformat()
    last_price_date = prices.index[-1].date().isoformat()
    bundle = {
        "ticker": normalized_ticker,
        "model": model,
        "features": FEATURE_COLS.copy(),
        "horizon_days": horizon_days,
        "metrics": metrics,
        "trained_at": trained_at,
        "last_price_date": last_price_date,
        "holdout_predictions": holdout_predictions,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"{safe_ticker(normalized_ticker)}.joblib"
    temporary_file = tempfile.NamedTemporaryFile(
        dir=MODEL_DIR,
        prefix=f".{model_path.stem}_",
        suffix=".tmp",
        delete=False,
    )
    temporary_path = Path(temporary_file.name)
    temporary_file.close()
    try:
        joblib.dump(bundle, temporary_path)
        os.replace(temporary_path, model_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    return {
        "ticker": normalized_ticker,
        "features": FEATURE_COLS.copy(),
        "horizon_days": horizon_days,
        "metrics": metrics,
        "trained_at": trained_at,
        "last_price_date": last_price_date,
        "model_path": str(model_path),
    }


@st.cache_resource
def load_trained_model(ticker: str) -> dict[str, Any] | None:
    """Load a saved model bundle once per ticker, or return None if it is absent."""
    normalized_ticker = _normalize_ticker(ticker)
    model_path = MODEL_DIR / f"{safe_ticker(normalized_ticker)}.joblib"
    if not model_path.is_file():
        return None
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or bundle.get("ticker") != normalized_ticker:
        raise ValueError(f"Saved model bundle is invalid for {normalized_ticker}.")
    return bundle


def predict_with_overlay(
    bundle: dict[str, Any],
    recent_df: pd.DataFrame,
    news_summary: dict[str, Any],
    horizon_days: int | None = None,
) -> dict[str, float | int | str]:
    """Forecast the requested horizon and apply a bounded, non-reversing news tilt."""
    model = bundle.get("model")
    feature_names = bundle.get("features")
    if model is None or not isinstance(feature_names, list):
        raise ValueError("The trained model bundle is missing its model or features.")
    if feature_names != FEATURE_COLS:
        raise ValueError("The saved model features do not match the current pipeline.")

    model_horizon = bundle.get("horizon_days")
    if (
        not isinstance(model_horizon, int)
        or isinstance(model_horizon, bool)
        or model_horizon < 1
    ):
        raise ValueError("The saved model bundle has an invalid forecast horizon.")
    requested_horizon = model_horizon if horizon_days is None else horizon_days
    if (
        not isinstance(requested_horizon, int)
        or isinstance(requested_horizon, bool)
        or requested_horizon < 1
    ):
        raise ValueError("horizon_days must be a positive integer.")

    feature_df = build_features(recent_df)
    feature_rows_before_dropna = len(feature_df)
    features = feature_df.dropna(subset=feature_names)
    feature_rows_after_dropna = len(features)
    if features.empty:
        ticker = str(bundle.get("ticker", "the selected stock"))
        raise ValueError(
            f"Not enough recent price history to calculate model features for {ticker}: "
            f"{feature_rows_before_dropna} row(s) before dropna(), "
            f"{feature_rows_after_dropna} row(s) after dropna(). "
            "Fetch at least 6 months of daily prices."
        )
    latest_features = features.loc[:, feature_names].iloc[[-1]]
    model_predicted_return = float(
        np.asarray(model.predict(latest_features)).reshape(-1)[0]
    )
    if not math.isfinite(model_predicted_return) or model_predicted_return <= -1:
        raise ValueError("The model returned an invalid relative price change.")
    predicted_return = float(
        np.expm1(
            np.log1p(model_predicted_return)
            * requested_horizon
            / model_horizon
        )
    )
    if not math.isfinite(predicted_return) or predicted_return <= -1:
        raise ValueError("The horizon-adjusted forecast is invalid.")

    prices = _normalize_price_history(recent_df)
    current_price = float(prices["Close"].iloc[-1])
    ml_pct_change = predicted_return * 100
    sentiment_score = float(news_summary.get("avg_score", 0.0))
    if not math.isfinite(sentiment_score):
        raise ValueError("The news sentiment score must be finite.")
    sentiment_score = min(1.0, max(-1.0, sentiment_score))
    impact_limit = min(
        SENTIMENT_IMPACT_CAP_PCT,
        abs(ml_pct_change) * SENTIMENT_IMPACT_FRACTION,
    )
    sentiment_impact = sentiment_score * impact_limit
    adjusted_pct_change = ml_pct_change + sentiment_impact
    tree_predictions = np.asarray(
        [
            float(estimator.predict(latest_features.to_numpy())[0])
            for estimator in getattr(model, "estimators_", [])
        ],
        dtype=float,
    )
    probability_up = float(np.mean(tree_predictions > 0)) if tree_predictions.size else 0.5
    if adjusted_pct_change > SIGNAL_THRESHOLD_PCT:
        signal = "BULLISH"
    elif adjusted_pct_change < -SIGNAL_THRESHOLD_PCT:
        signal = "BEARISH"
    else:
        signal = "NEUTRAL / HOLD"

    return {
        "ml_predicted_price": current_price * (1 + predicted_return),
        "ml_pct_change": ml_pct_change,
        "adjusted_pct_change": adjusted_pct_change,
        "sentiment_impact": sentiment_impact,
        "adjusted_predicted_price": current_price * (1 + adjusted_pct_change / 100),
        "signal": signal,
        "model_horizon_days": model_horizon,
        "forecast_horizon_days": requested_horizon,
        "direction": "UP" if adjusted_pct_change >= 0 else "DOWN",
        "confidence_pct": (
            probability_up * 100
            if adjusted_pct_change >= 0
            else (1 - probability_up) * 100
        ),
    }
