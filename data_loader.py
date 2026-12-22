import pandas as pd
import yfinance as yf


MODEL_FEATURES = [
    "Close_to_SMA20",
    "SMA20_to_SMA50",
    "Return_lag1",
    "Return_lag2",
    "Return_lag5",
    "Volume_Ratio",
    "Nifty_Return",
    "Rel_Strength",
    "RSI",
    "Volatility",
    "MACD",
]


def fetch_nse_data(
    ticker: str, period: str = "5y", horizon: int = 5
) -> pd.DataFrame:
    """Fetch daily NSE data and calculate features for a future directional trend."""
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("horizon must be a positive integer.")

    symbol = ticker if ticker.endswith(".NS") or ticker.startswith("^") else f"{ticker}.NS"
    data = yf.download(
        symbol,
        period=period,
        interval="1d",
        auto_adjust=True,
        multi_level_index=False,
    )

    if data is None or data.empty:
        return pd.DataFrame()

    nifty_data = yf.download(
        "^NSEI",
        period=period,
        interval="1d",
        auto_adjust=True,
        multi_level_index=False,
    )
    if nifty_data is None or nifty_data.empty:
        return data.iloc[0:0].copy()

    nifty_returns = nifty_data["Close"].pct_change().rename("Nifty_Return")
    data = data.join(nifty_returns, how="inner")
    close = data["Close"]
    data["Daily Return"] = close.pct_change()
    data["Return"] = data["Daily Return"]
    data["SMA_20"] = close.rolling(window=20).mean()
    data["SMA_50"] = close.rolling(window=50).mean()
    data["Volatility"] = data["Daily Return"].rolling(window=10).std()
    data["Close_to_SMA20"] = close / data["SMA_20"]
    data["SMA20_to_SMA50"] = data["SMA_20"] / data["SMA_50"]
    data["Return_lag1"] = data["Daily Return"].shift(1)
    data["Return_lag2"] = data["Daily Return"].shift(2)
    data["Return_lag5"] = data["Daily Return"].shift(5)
    if "Volume" in data.columns:
        volume_average = data["Volume"].rolling(window=20).mean()
        data["Volume_Ratio"] = (
            (data["Volume"] / volume_average)
            .replace([float("inf"), float("-inf")], pd.NA)
            .fillna(1.0)
        )
    else:
        data["Volume_Ratio"] = 1.0
    data["Rel_Strength"] = data["Return"] - data["Nifty_Return"]

    change = close.diff()
    average_gain = change.clip(lower=0).rolling(window=14).mean()
    average_loss = -change.clip(upper=0).rolling(window=14).mean()
    relative_strength = average_gain / average_loss
    data["RSI"] = 100 - (100 / (1 + relative_strength))
    data.loc[(average_loss == 0) & (average_gain > 0), "RSI"] = 100
    data.loc[(average_loss == 0) & (average_gain == 0), "RSI"] = 50

    macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(
        span=26, adjust=False
    ).mean()
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    data["MACD"] = macd_line - signal_line

    future_close = close.shift(-horizon)
    data["Target"] = (future_close > close).where(future_close.notna()).astype("Int64")
    required_features = MODEL_FEATURES + [
        "Daily Return",
        "Open",
        "High",
        "Low",
        "Close",
    ]
    data = data.dropna(subset=required_features)
    data.attrs["horizon"] = horizon
    return data
