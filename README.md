# NSE Stock Trend & Sentiment Analytics Platform

**A Streamlit research dashboard for analyzing NSE price trends, comparing machine-learning signals, and putting them in context with market news.**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-classification-189CAB)](https://xgboost.ai/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-models-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

## Live Demo & Screenshots

- **Streamlit Cloud:** [Open the live app](https://your-app-name.streamlit.app) <!-- Replace with your deployment URL. -->

<!-- Add screenshots under docs/screenshots/ and update these image paths. -->

| Dashboard | Model comparison and market screener |
|---|---|
| ![Dashboard overview](docs/screenshots/dashboard-overview.png) | ![Model comparison and screener](docs/screenshots/model-comparison-screener.png) |

## Key Features

- **Interactive NSE equity analysis** for `RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`, `ICICIBANK.NS`, and the `^NSEI` index, with custom ticker support.
- **Multi-model benchmarking:** XGBoost, Random Forest, Logistic Regression, and an **Ensemble (All 3)** using soft voting. The ensemble is the app's default selection.
- **Market Screener:** scans popular NSE symbols and combines model direction with news mood into `STRONG UP`, `STRONG DOWN`, or `MIXED / WAIT` verdicts.
- **AI Summary & Insights:** readable, rule-based explanations of trend, momentum, Nifty-relative performance, sentiment, model reliability, and model consensus.
- **Interactive Plotly charts:** strategy versus buy-and-hold, candlesticks and moving averages, RSI, feature importance, and headline sentiment.
- **Live news sentiment:** recent Google News RSS headlines scored with NLTK VADER, with Yahoo Finance news as a fallback.
- **Historical paper-style evaluation:** compare a strategy with buy-and-hold using an initial capital amount and transaction costs. The app does **not** currently provide a live price tracker, paper-trading ledger, or order execution.

## Engineering Highlights

- **Chronological evaluation:** the main model workflow uses an ordered 80/20 train/test split, without random shuffling. It purges training rows whose forward-horizon labels would overlap the test period.
- **Scale-free features:** uses `Close_to_SMA20`, `SMA20_to_SMA50`, lagged returns, `Volume_Ratio`, `RSI`, `MACD`, `Volatility`, `Nifty_Return`, and `Rel_Strength`. Raw `SMA_20` and `SMA_50` are retained for charts, but excluded from model features.
- **Market context:** compares each stock's daily return with the Nifty 50 to calculate relative strength.
- **Transaction-cost-aware backtesting:** charges 0.1% per strategy position change and compares the strategy's value with buy-and-hold.
- **Resilient news retrieval:** requests Google News RSS with a browser `User-Agent`, uses an IPv4 workaround by disabling urllib3 IPv6 detection, caches results in memory for 30 minutes, and falls back to `yfinance` news when RSS fails or is rate-limited.

## Validation Results

The following `RELIANCE.NS` 60-session result is included as a specific historical experiment, not as a forecast or expected future performance:

| Holdout | Features | Accuracy | Naive "Always UP" baseline | Edge |
|---|---|---:|---:|---:|
| 60 sessions, `RELIANCE.NS` | Scale-free technical ratios and Nifty 50 context; raw `SMA_20` / `SMA_50` removed | **55.0% (33/60)** | **46.7% (28 UP / 32 DOWN)** | **+8.3 percentage points** |

An earlier 10-session diagnostic scored **0/10**. The failure analysis attributed the overconfident UP calls during a sell-off to raw SMA price levels and mean-reversion bias. Replacing raw SMA inputs with scale-free features and adding Nifty-relative context was followed by the stronger 60-session result. These are period-specific observations, not evidence that the models will generalize to future markets.

> **Methodology note:** `test_last_10_days.py` is the standalone script associated with this experiment (despite its filename, it is currently configured for a 60-session holdout). It splits the rows chronologically, but does not purge the final five training labels even though the default target horizon is five sessions. Those labels can overlap the start of the holdout. Therefore, treat the table above as a reported exploratory result—not a fully leakage-free score. The app's main `train_and_backtest` workflow does purge this horizon overlap; use that workflow or purge the standalone split before reporting a rigorous holdout result.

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
- XGBoost and scikit-learn for classification, soft voting, and evaluation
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
