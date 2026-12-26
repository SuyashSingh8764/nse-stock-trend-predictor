import pandas as pd
import streamlit as st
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
NIFTY_SYMBOL = "^NSEI"


def _normalize_symbol(ticker: str) -> str:
    return ticker if ticker.endswith(".NS") or ticker.startswith("^") else f"{ticker}.NS"


def normalize_price_frame(
    data: pd.DataFrame | None, ticker: str
) -> pd.DataFrame:
    """Flatten yfinance's single-ticker or grouped columns to OHLCV columns."""
    if data is None or data.empty:
        return pd.DataFrame()

    prices = data
    if isinstance(prices.columns, pd.MultiIndex):
        for level in range(prices.columns.nlevels):
            labels = prices.columns.get_level_values(level)
            if ticker in labels:
                extracted = prices.xs(
                    ticker, axis=1, level=level, drop_level=True
                )
                prices = (
                    extracted
                    if isinstance(extracted, pd.DataFrame)
                    else extracted.to_frame()
                )
                break
        if isinstance(prices.columns, pd.MultiIndex):
            field_names = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
            for level in range(prices.columns.nlevels):
                if field_names.intersection(prices.columns.get_level_values(level)):
                    prices.columns = prices.columns.get_level_values(level)
                    break

    prices = prices.copy()
    column_names = {
        str(column).strip().lower(): column for column in prices.columns
    }
    rename = {
        column_names[name.lower()]: name
        for name in ("Open", "High", "Low", "Close", "Adj Close", "Volume")
        if name.lower() in column_names
    }
    prices = prices.rename(columns=rename)
    if "Close" not in prices.columns and "Adj Close" in prices.columns:
        adjusted_close = prices["Adj Close"]
        if isinstance(adjusted_close, pd.Series):
            prices["Close"] = adjusted_close
    return prices


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_market_data(
    symbols: tuple[str, ...], period: str
) -> dict[str, pd.DataFrame]:
    """Download one batch of daily prices for the requested symbols."""
    if not symbols:
        return {}

    downloaded = yf.download(
        list(symbols),
        period=period,
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        threads=True,
        progress=False,
        multi_level_index=True,
    )
    result: dict[str, pd.DataFrame] = {}
    if downloaded is None or downloaded.empty:
        return {symbol: pd.DataFrame() for symbol in symbols}

    for symbol in symbols:
        prices = downloaded
        if isinstance(downloaded.columns, pd.MultiIndex):
            for level in range(downloaded.columns.nlevels):
                if symbol in downloaded.columns.get_level_values(level):
                    extracted = downloaded.xs(
                        symbol, axis=1, level=level, drop_level=True
                    )
                    prices = (
                        extracted
                        if isinstance(extracted, pd.DataFrame)
                        else extracted.to_frame()
                    )
                    break
            else:
                if len(symbols) > 1:
                    result[symbol] = pd.DataFrame()
                    continue
        result[symbol] = prices.copy()
    return result


@st.cache_data(ttl=1800, show_spinner=False)
def build_nse_features(
    stock_data: pd.DataFrame,
    nifty_data: pd.DataFrame,
    horizon: int = 5,
) -> pd.DataFrame:
    """Calculate indicators and model features from downloaded prices."""
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("horizon must be a positive integer.")
    if stock_data is None or stock_data.empty:
        return pd.DataFrame()
    if nifty_data is None or nifty_data.empty:
        return stock_data.iloc[0:0].copy()

    nifty_returns = nifty_data["Close"].pct_change().rename("Nifty_Return")
    data = stock_data.join(nifty_returns, how="inner")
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


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_nse_data_batch(
    tickers: tuple[str, ...], period: str = "5y", horizon: int = 5
) -> dict[str, pd.DataFrame]:
    """Download and prepare several NSE tickers using a single yfinance request."""
    symbols = tuple(dict.fromkeys(_normalize_symbol(ticker) for ticker in tickers))
    symbols_to_download = tuple(dict.fromkeys((*symbols, NIFTY_SYMBOL)))
    market_data = fetch_market_data(symbols_to_download, period)
    nifty_data = market_data.get(NIFTY_SYMBOL, pd.DataFrame())
    return {
        ticker: build_nse_features(
            market_data.get(symbol, pd.DataFrame()), nifty_data, horizon
        )
        for ticker, symbol in zip(tickers, (_normalize_symbol(t) for t in tickers))
    }


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_nse_data(
    ticker: str, period: str = "5y", horizon: int = 5
) -> pd.DataFrame:
    """Fetch daily NSE data and calculate features for a future directional trend."""
    return fetch_nse_data_batch((ticker,), period, horizon)[ticker]


@st.cache_data(ttl=900, show_spinner=False)
def fetch_recent_prices(ticker: str, period: str = "6mo") -> pd.DataFrame:
    """Fetch recent prices for cached interactive analysis and charting."""
    symbol = _normalize_symbol(ticker)
    downloaded = yf.download(
        symbol,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=True,
        multi_level_index=False,
    )
    return normalize_price_frame(downloaded, symbol)
