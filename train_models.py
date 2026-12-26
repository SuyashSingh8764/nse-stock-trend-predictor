import time

import requests
from yfinance.exceptions import YFException

from model import DEFAULT_TICKERS, train_stock_model


def main() -> int:
    failures = []
    for index, ticker in enumerate(DEFAULT_TICKERS, start=1):
        started_at = time.perf_counter()
        print(f"[{index}/{len(DEFAULT_TICKERS)}] Training {ticker}...")
        try:
            metadata = train_stock_model(ticker, period="10y")
        except (OSError, requests.RequestException, ValueError, YFException) as error:
            elapsed = time.perf_counter() - started_at
            failures.append(ticker)
            print(f"  FAILED after {elapsed:.1f}s: {error}")
            continue

        elapsed = time.perf_counter() - started_at
        accuracy = metadata["metrics"]["Accuracy (100 - MAPE)"]
        print(
            f"  Accuracy: {accuracy:.2f}% | "
            f"Last data: {metadata['last_price_date']} | "
            f"Elapsed: {elapsed:.1f}s | "
            f"Saved: {metadata['model_path']}"
        )

    if failures:
        print("Training failed for: " + ", ".join(failures))
        return 1
    print("All saved models are up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
