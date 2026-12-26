import pandas as pd


def generate_ai_insights(
    ticker: str,
    df: pd.DataFrame,
    metrics: dict[str, float],
    signal: str,
    confidence: float,
    sentiment_score: float | None,
    sentiment_label: str,
    horizon: int,
    projected_low: float,
    projected_high: float,
) -> list[str]:
    """Create plain-English summaries from the current technical and model data."""
    required_columns = {"Close", "SMA_20", "SMA_50", "RSI", "Rel_Strength"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"DataFrame is missing insight columns: {', '.join(sorted(missing_columns))}"
        )
    if df.empty:
        raise ValueError("DataFrame has no rows for generating insights.")

    latest = df.iloc[-1]
    current_price = float(latest["Close"])
    signal = signal.upper()
    insights = [
        (
            f"{ticker}: at ₹{current_price:,.2f}, the model signals {signal} over "
            f"the next {horizon} trading day(s) with {confidence:.1f}% confidence; "
            f"the volatility-based projected range is ₹{projected_low:,.2f}–"
            f"₹{projected_high:,.2f}."
        )
    ]

    if latest["SMA_20"] > latest["SMA_50"]:
        trend = "a short-term uptrend"
    elif latest["SMA_20"] < latest["SMA_50"]:
        trend = "a short-term downtrend"
    else:
        trend = "a broadly flat short-term trend"

    rsi = float(latest["RSI"])
    if rsi > 70:
        momentum = "overbought or stretched momentum"
    elif rsi < 30:
        momentum = "oversold conditions and a possible, but not guaranteed, bounce"
    else:
        momentum = "neutral momentum within the 30–70 range"
    insights.append(
        f"The moving averages indicate {trend}, while RSI at {rsi:.1f} suggests "
        f"{momentum}."
    )

    relative_strength_value = latest["Rel_Strength"]
    if pd.isna(relative_strength_value):
        market_context = (
            "Relative strength versus the Nifty 50 is not included in this "
            "price-only model analysis."
        )
    else:
        relative_strength = float(relative_strength_value) * 100
        if relative_strength > 0:
            market_context = (
                f"The stock outperformed the Nifty 50 by {relative_strength:.2f} "
                "percentage points in the latest session."
            )
        elif relative_strength < 0:
            market_context = (
                f"The stock lagged the Nifty 50 by {abs(relative_strength):.2f} "
                "percentage points in the latest session."
            )
        else:
            market_context = "The stock matched the Nifty 50 in the latest session."
    insights.append(market_context)

    normalized_sentiment = sentiment_label.title()
    if normalized_sentiment not in {"Bullish", "Bearish", "Neutral"}:
        insights.append("Live news sentiment is unavailable, so it cannot confirm the model signal.")
    else:
        sentiment_text = (
            f"Live news sentiment is {normalized_sentiment.lower()}"
            if sentiment_score is None
            else (
                f"Live news sentiment is {normalized_sentiment.lower()} "
                f"(average score {sentiment_score:+.2f})"
            )
        )
        if normalized_sentiment == "Neutral":
            agreement = "it neither confirms nor conflicts with the model signal."
        elif (normalized_sentiment == "Bullish") == (signal == "UP"):
            agreement = "it agrees with the model's direction."
        else:
            agreement = "it conflicts with the model's direction."
        insights.append(f"{sentiment_text}; {agreement}")

    accuracy = float(metrics["Accuracy"])
    baseline = float(metrics["Always Up Accuracy"])
    difference = (accuracy - baseline) * 100
    if difference > 0:
        reliability = (
            f"On held-out data, model accuracy was {difference:.1f} percentage "
            "points above the Always Up baseline; this historical result does not "
            "guarantee future performance."
        )
    elif difference < 0:
        reliability = (
            f"On held-out data, model accuracy was {abs(difference):.1f} "
            "percentage points below the Always Up baseline, so the signal did "
            "not outperform this simple benchmark."
        )
    else:
        reliability = (
            "On held-out data, model accuracy matched the Always Up baseline, "
            "so it did not outperform this simple benchmark."
        )
    insights.append(reliability)

    return insights
