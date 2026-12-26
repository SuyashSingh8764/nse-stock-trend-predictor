# NSE Stock Trend & Sentiment Analytics

A Streamlit dashboard for five NSE stocks. It loads locally saved, price-history
regression models for fast inference and applies a small, bounded adjustment
from recent Google News sentiment. It does not execute trades or provide
investment advice.

## Stocks and model behavior

The default models cover `RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`,
and `ICICIBANK.NS`. Each model uses up to ten years of daily OHLCV history and
predicts the relative price change over its configured forecast horizon. The
training features use only lagged price, return, volume, volatility, RSI, and
calendar history; headlines are never part of the training matrix.

The chronological 85/15 holdout reports MAE, MAPE, and `100 - MAPE` for both
the trained model and a naive persistence forecast. Live news can tilt the
predicted return by at most two percentage points and cannot reverse the
model's direction. `100 - MAPE` measures price-level error, not directional
hit rate.

## Setup

```powershell
py -m pip install -r requirements.txt
py train_models.py
py -m streamlit run app.py
```

`train_models.py` downloads up to ten years of data for each default stock,
trains the models, reports holdout metrics, and writes
`models/{safe_ticker}.joblib`. You can also train or refresh one model or all
five from the collapsed **Model Maintenance (Manual Retrain)** sidebar panel.
Normal analysis only downloads a recent price window and headlines, then loads
the saved model and runs inference; it does not train models.

Recent prices are cached for 15 minutes, news for 30 minutes, and loaded model
bundles are shared through Streamlit's resource cache. Updating a model clears
the relevant caches so the saved bundle is used immediately.

On Streamlit Community Cloud, files written by in-app retraining persist only
for the active session/container. To retain updated models across cloud
restarts, run `py train_models.py` locally and push the generated `models/`
directory to GitHub.

## Project layout

```text
.
├── app.py                 # Streamlit inference UI and model maintenance
├── data_loader.py         # Cached recent OHLCV download and normalization
├── model.py               # Price-only features, training, persistence, inference
├── news_sentiment.py      # Cached Google News RSS and VADER sentiment
├── train_models.py        # One-time batch training for all five stocks
├── models/                # Saved per-stock joblib bundles
└── requirements.txt       # Python dependencies
```

Market data comes from Yahoo Finance via `yfinance`; headlines come from Google
News RSS. Data availability and publication dates depend on those services.
