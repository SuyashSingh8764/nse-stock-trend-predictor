import logging
import urllib3.util.connection as urllib3_cn

urllib3_cn.HAS_IPV6 = False
from collections.abc import Mapping
from datetime import datetime, timezone
from functools import lru_cache
from http.client import HTTPException
from typing import Any
from urllib.error import URLError
from urllib.parse import urlencode

import feedparser
import nltk
import pandas as pd
import requests
import streamlit as st
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import yfinance as yf
from yfinance.exceptions import YFException


LOGGER = logging.getLogger(__name__)
NEWS_COLUMNS = ["Published", "Headline", "Score", "Sentiment", "Link"]
GOOGLE_NEWS_RSS_URL = "https://news.google.com/rss/search"
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def _empty_news_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=NEWS_COLUMNS)


def _sentiment_label(score: float) -> str:
    if score > 0.05:
        return "Bullish"
    if score < -0.05:
        return "Bearish"
    return "Neutral"


def _read_news_entry(entry: Mapping[str, Any]) -> tuple[str, str, str]:
    content = entry.get("content")
    content = content if isinstance(content, Mapping) else {}

    headline = str(content.get("title") or entry.get("title") or "").strip()
    published = (
        content.get("pubDate")
        or entry.get("published")
        or entry.get("updated")
        or entry.get("providerPublishTime")
        or ""
    )
    if isinstance(published, (int, float)):
        published = datetime.fromtimestamp(published, timezone.utc).isoformat()

    link_value = (
        content.get("canonicalUrl")
        or content.get("clickThroughUrl")
        or entry.get("link")
        or entry.get("url")
        or ""
    )
    if isinstance(link_value, Mapping):
        link_value = link_value.get("url", "")
    return headline, str(published), str(link_value)


def _make_news_frame(
    entries: list[Mapping[str, Any]], max_items: int
) -> pd.DataFrame:
    analyzer: SentimentIntensityAnalyzer | None = None
    rows = []
    for entry in entries:
        headline, published, link = _read_news_entry(entry)
        if not headline:
            continue
        if analyzer is None:
            analyzer = _get_analyzer()
        score = float(analyzer.polarity_scores(headline)["compound"])
        rows.append(
            {
                "Published": published,
                "Headline": headline,
                "Score": score,
                "Sentiment": _sentiment_label(score),
                "Link": link,
            }
        )
        if len(rows) >= max_items:
            break
    return pd.DataFrame(rows, columns=NEWS_COLUMNS)


def _summarize_news(news_df: pd.DataFrame) -> tuple[float, str, pd.DataFrame]:
    if news_df.empty:
        return 0.0, "Neutral", news_df
    average_score = float(news_df["Score"].mean())
    return average_score, _sentiment_label(average_score), news_df


@lru_cache(maxsize=1)
def _get_analyzer() -> SentimentIntensityAnalyzer:
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        try:
            downloaded = nltk.download("vader_lexicon", quiet=True)
        except (HTTPException, URLError, OSError) as error:
            raise RuntimeError("Could not download the NLTK VADER lexicon.") from error
        if not downloaded:
            raise RuntimeError("Could not download the NLTK VADER lexicon.")

    try:
        return SentimentIntensityAnalyzer()
    except LookupError as error:
        raise RuntimeError("Could not load the NLTK VADER lexicon.") from error


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_news_sentiment(
    ticker: str, max_items: int = 10
) -> tuple[float, str, pd.DataFrame]:
    """Fetch and score recent headlines, falling back to Yahoo Finance if needed."""
    if max_items <= 0 or not ticker.strip():
        return 0.0, "Neutral", _empty_news_frame()

    normalized_ticker = ticker.strip().upper()

    if normalized_ticker in {"^NSEI", "NSEI"}:
        query = "Nifty 50 NSE"
    else:
        symbol = normalized_ticker.removesuffix(".NS").removeprefix("^")
        query = f"{symbol} NSE stock"

    query_params = urlencode(
        {"q": query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"}
    )
    url = f"{GOOGLE_NEWS_RSS_URL}?{query_params}"
    headers = {
        "User-Agent": BROWSER_USER_AGENT,
        "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
    }
    rss_error = ""

    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        feed = feedparser.parse(response.text)
        rss_news = _make_news_frame(feed.entries, max_items)
        if not rss_news.empty:
            return _summarize_news(rss_news)
        rss_error = "Google News RSS returned no headlines."
    except (requests.RequestException, AttributeError, TypeError, ValueError) as error:
        rss_error = str(error)
        LOGGER.warning("Google News RSS request failed for %s: %s", ticker, error)

    try:
        yahoo_entries = yf.Ticker(normalized_ticker).news or []
        if isinstance(yahoo_entries, list):
            yahoo_news = _make_news_frame(yahoo_entries, max_items)
        else:
            yahoo_news = _empty_news_frame()
        if not yahoo_news.empty:
            yahoo_news.attrs["source"] = "Yahoo Finance"
            return _summarize_news(yahoo_news)
        fallback_error = "Yahoo Finance returned no headlines."
    except (
        HTTPException,
        OSError,
        AttributeError,
        ValueError,
        TypeError,
        YFException,
        requests.RequestException,
    ) as error:
        fallback_error = str(error)
        LOGGER.warning("Yahoo Finance news fallback failed for %s: %s", ticker, error)

    news_df = _empty_news_frame()
    if rss_error:
        news_df.attrs["error"] = f"{rss_error} {fallback_error}"
    return 0.0, "Neutral", news_df
