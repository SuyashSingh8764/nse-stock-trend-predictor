# NSE Stock Trend & Sentiment Analytics Platform

**A Streamlit research dashboard for analyzing NSE price trends, comparing machine-learning signals, and putting them in context with market news.**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-classification-189CAB)](https://xgboost.ai/)
[![LightGBM](https://img.shields.io/badge/LightGBM-classification-9ACD32)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-classification-FFCC00)](https://catboost.ai/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-models-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-charts-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)
[![yfinance](https://img.shields.io/badge/yfinance-market%20data-6001D2)](https://github.com/ranaroussi/yfinance)
[![NLTK VADER](https://img.shields.io/badge/NLTK-VADER%20sentiment-154F3C)](https://www.nltk.org/)

## Live Demo & Screenshots

- **Streamlit Cloud:** [Open the live app](https://your-app-name.streamlit.app) <!-- Replace with your deployment URL. -->

<!-- Add screenshots under docs/screenshots/ and update these image paths. -->

| Dashboard | Model comparison and market screener |
|---|---|
| ![Dashboard overview](docs/screenshots/dashboard-overview.png) | ![Model comparison and screener](docs/screenshots/model-comparison-screener.png) |

## Key Features

- **Interactive NSE equity analysis** for `RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`, `ICICIBANK.NS`, and the `^NSEI` index, with custom ticker support.
- **Multi-model benchmarking:** six regularized base models, combined by a top-three validation-selected **Smart Ensemble** as the app's default selection.
- **Market Screener:** scans popular NSE symbols and combines model direction with news mood into `STRONG UP`, `STRONG DOWN`, or `MIXED / WAIT` verdicts.
- **AI Summary & Insights:** readable, rule-based explanations of trend, momentum, Nifty-relative performance, sentiment, model reliability, and model consensus.
- **Interactive Plotly charts:** strategy versus buy-and-hold, candlesticks and moving averages, RSI, feature importance, and headline sentiment.
- **Live news sentiment:** recent Google News RSS headlines scored with NLTK VADER, with Yahoo Finance news as a fallback.
- **Historical paper-style evaluation:** compare a strategy with buy-and-hold using an initial capital amount and transaction costs. The app does **not** currently provide a live price tracker, paper-trading ledger, or order execution.

## Machine Learning & Smart Ensemble

The platform trains **six regularized base models** on scale-free technical ratios and market features:

- **Gradient Boosting:** `XGBoost`, `LightGBM`, `CatBoost`
- **Trees / Bagging:** `Random Forest`, `Extra Trees`
- **Linear Baseline:** `Logistic Regression` with `StandardScaler`

Inputs include `Close_to_SMA20`, `SMA20_to_SMA50`, lagged returns, `Volume_Ratio`, `RSI`, `MACD`, `Volatility`, `Nifty_Return`, and `Rel_Strength` versus the Nifty 50. Raw `SMA_20` and `SMA_50` are retained for charts, but excluded from model features.

The **Smart Ensemble** evaluates all six base models with **5-fold `TimeSeriesSplit` walk-forward validation** on the training data. Each fold is chronological and purges training labels that could overlap its validation window, preventing look-ahead bias. It selects the **top three models by walk-forward accuracy** and soft-votes by averaging their predicted probabilities. This avoids equal-weight voting across all six models and prevents a single model from receiving 100% of the ensemble weight.

## Engineering Highlights

- **Chronological holdout evaluation:** the main model workflow uses an ordered 80/20 train/test split without random shuffling and purges training rows whose forward-horizon labels would overlap the test period.
- **Market context:** compares each stock's daily return with the Nifty 50 to calculate relative strength.
- **Transaction-cost-aware backtesting:** charges 0.1% per strategy position change and compares the strategy's value with buy-and-hold.
- **Resilient news retrieval:** requests Google News RSS with a browser `User-Agent`, uses an IPv4 workaround by disabling urllib3 IPv6 detection, caches results in memory for 30 minutes, and falls back to `yfinance` news when RSS fails or is rate-limited.

## Multi-Stock Validation Results

Historical Smart Ensemble benchmark results across six NIFTY 50 stocks. Walk-forward averages use five chronological folds; holdout metrics are from the corresponding 60-day evaluation windows. These figures describe this sample and are not forecasts.

| Stock | Walk-Forward Avg (%) | Holdout Accuracy (%) | Edge vs Baseline (%) | Latest Signal | Prob UP (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `RELIANCE.NS` | 49.4 | 44.1 | +1.3 | UP | 59.4 |
| `TCS.NS` | 49.0 | 44.1 | +4.2 | UP | 50.6 |
| `INFY.NS` | 51.2 | 44.1 | -2.5 | UP | 56.8 |
| `HDFCBANK.NS` | 52.7 | 36.4 | -6.8 | DOWN | 44.8 |
| `ICICIBANK.NS` | 52.4 | 55.1 | +0.8 | DOWN | 41.9 |
| `SBIN.NS` | 52.9 | 44.5 | -8.9 | UP | 65.1 |
| **Average** | **51.3%** | **44.7%** | **-2.0%** | — | — |

## Key Takeaways & Limitations

- The Smart Ensemble averages **51.3% walk-forward accuracy** across six blue-chip NSE stocks. Four of six exceed 51%: `SBIN.NS` (52.9%), `HDFCBANK.NS` (52.7%), `ICICIBANK.NS` (52.4%), and `INFY.NS` (51.2%).
- Signals are not blindly biased UP: the ensemble issued `DOWN` signals for `HDFCBANK.NS` (44.8% UP probability) and `ICICIBANK.NS` (41.9% UP probability).
- Single 60-day holdout windows show substantial variance, from **-8.9% to +4.2% edge vs. the naive baseline**. This spread illustrates why multi-stock walk-forward evaluation is more informative than cherry-picking one stock.
- These are historical sample results, not evidence of future performance. A small set of stocks and holdout windows cannot establish generalization; model probabilities and backtests are not investment advice.

## Project Architecture

```text
.
├── app.py                 # Streamlit UI, charts, model comparison, and NSE screener
├── data_loader.py         # yfinance prices, Nifty context, indicators, features, and targets
├── model.py               # Chronological evaluation, classifiers, ensemble, and backtest
├── sentiment.py           # Google News RSS, VADER scoring, cache, and Yahoo fallback
├── insights.py            # Rule-based plain-English analysis summary
├── test_last_10_days.py   # Standalone chronological holdout experiment
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

**Data flow:** `data_loader.py` prepares stock and Nifty features → `model.py` evaluates models and backtests signals → `sentiment.py` adds recent news context → `insights.py` creates the explanation → `app.py` presents the analysis.

## Tech Stack

- Python, pandas, and NumPy for data processing
- yfinance for historical market data and fallback headlines
- XGBoost, LightGBM, CatBoost, and scikit-learn for classification, soft voting, and evaluation
- NLTK VADER, feedparser, and requests for news sentiment
- Streamlit and Plotly for the interactive dashboard

## Run Locally

1. Install Python and clone or download this project.
2. Open a terminal in the project directory.
3. Install dependencies:

   ```powershell
   py -m pip install -r requirements.txt
   ```

4. Start the dashboard:

   ```powershell
   py -m streamlit run app.py
   ```

5. Open the local URL printed by Streamlit. An internet connection is required for market data and news. NLTK downloads the VADER lexicon if it is not already available.

## Disclaimer

This is an **educational and portfolio project**, not financial advice or an investment recommendation. Historical results, model probabilities, news sentiment, and backtests do not guarantee future performance. The dashboard does not execute trades; validate any analysis independently and consider real-world costs and risks.
