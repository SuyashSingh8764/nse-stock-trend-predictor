import logging
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlencode

import feedparser
import requests
import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


LOGGER = logging.getLogger(__name__)
GOOGLE_NEWS_RSS_URL = "https://news.google.com/rss/search"
NEWS_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}


@st.cache_resource
def _get_analyzer() -> SentimentIntensityAnalyzer:
    return SentimentIntensityAnalyzer()


def _label_for_score(score: float) -> str:
    if score > 0.05:
        return "Bullish"
    if score < -0.05:
        return "Bearish"
    return "Neutral"


def _article_text(entry: Mapping[str, Any]) -> str:
    return str(entry.get("title") or "").strip()


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_stock_news(ticker: str) -> dict[str, Any]:
    """Fetch and score recent Google News RSS headlines for one stock."""
    normalized_ticker = ticker.strip().upper()
    if not normalized_ticker:
        raise ValueError("ticker must not be empty.")
    company = normalized_ticker.removesuffix(".NS").removeprefix("^")
    query = urlencode(
        {"q": f"{company} NSE stock", "hl": "en-IN", "gl": "IN", "ceid": "IN:en"}
    )

    try:
        response = requests.get(
            f"{GOOGLE_NEWS_RSS_URL}?{query}",
            headers=NEWS_HEADERS,
            timeout=(2, 3),
        )
        response.raise_for_status()
    except requests.RequestException as error:
        LOGGER.warning("Google News RSS request failed for %s: %s", ticker, error)
        return {
            "avg_score": 0.0,
            "label": "Neutral",
            "articles": [],
            "error": str(error),
        }

    feed = feedparser.parse(response.content)
    analyzer = _get_analyzer()
    articles = []
    for entry in feed.entries:
        headline = _article_text(entry)
        if not headline:
            continue
        score = float(analyzer.polarity_scores(headline)["compound"])
        articles.append(
            {
                "Published": str(entry.get("published") or entry.get("updated") or ""),
                "Headline": headline,
                "Score": score,
                "Sentiment": _label_for_score(score),
                "Link": str(entry.get("link") or ""),
            }
        )
        if len(articles) == 10:
            break

    if not articles:
        error_message = "Google News RSS returned no headlines."
        if getattr(feed, "bozo", False):
            error_message = f"Could not parse Google News RSS: {feed.bozo_exception}"
        return {
            "avg_score": 0.0,
            "label": "Neutral",
            "articles": [],
            "error": error_message,
        }

    average_score = sum(article["Score"] for article in articles) / len(articles)
    return {
        "avg_score": float(average_score),
        "label": _label_for_score(float(average_score)),
        "articles": articles,
    }
