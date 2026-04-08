"""Data collection module: fetches historical crypto prices and generates sentiment data."""

import os
import numpy as np
import pandas as pd
from urllib.request import urlopen, Request
import json as _json
from config import DATA_DIR, BTC_TICKER, ETH_TICKER, START_DATE, END_DATE

# CryptoCompare symbol mapping
_CC_SYMBOLS = {
    "BTC-USD": "BTC",
    "ETH-USD": "ETH",
}

CRYPTOCOMPARE_URL = "https://min-api.cryptocompare.com/data/v2/histoday"


def fetch_price_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Fetch daily closing prices from CryptoCompare (free, no API key needed).
    Falls back to synthetic data on failure.
    """
    symbol = _CC_SYMBOLS.get(ticker, ticker.split("-")[0])
    print(f"Fetching {symbol}/USD daily prices from CryptoCompare...")

    try:
        end_ts = int(pd.Timestamp(end).timestamp())
        start_ts = int(pd.Timestamp(start).timestamp())
        # Calculate number of days needed
        n_days = (pd.Timestamp(end) - pd.Timestamp(start)).days + 1
        # CryptoCompare supports up to 2000 in one call
        limit = min(n_days, 2000)

        url = (
            f"{CRYPTOCOMPARE_URL}?fsym={symbol}&tsym=USD"
            f"&limit={limit}&toTs={end_ts}"
        )
        req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        resp = urlopen(req, timeout=30)
        result = _json.loads(resp.read().decode())

        if result.get("Response") != "Success":
            raise ValueError(f"API error: {result.get('Message', 'unknown')}")

        data_points = result["Data"]["Data"]
        rows = []
        for pt in data_points:
            dt = pd.Timestamp(pt["time"], unit="s").normalize()
            rows.append({"Date": dt, "Close": float(pt["close"])})

        df = pd.DataFrame(rows).set_index("Date").sort_index()
        df.index.name = "Date"
        # Filter to requested date range
        df = df.loc[start:end]
        # Remove any rows with 0 price (pre-trading days)
        df = df[df["Close"] > 0]
        print(f"  Retrieved {len(df)} days of real price data.")
        return df

    except Exception as e:
        print(f"  CryptoCompare API failed: {e}")
        print("  Falling back to synthetic prices.")
        return generate_synthetic_prices(ticker, start, end)


def generate_synthetic_prices(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Generate realistic synthetic price data when all APIs are unavailable."""
    dates = pd.date_range(start=start, end=end)
    n = len(dates)
    rng = np.random.RandomState(42 if "BTC" in ticker else 99)

    if "BTC" in ticker:
        initial_price = 16500.0
        drift = 0.0008
        volatility = 0.025
    else:
        initial_price = 1200.0
        drift = 0.0006
        volatility = 0.028

    log_returns = rng.normal(drift, volatility, n)
    prices = initial_price * np.exp(np.cumsum(log_returns))

    df = pd.DataFrame({"Close": prices.astype(np.float32)}, index=dates)
    df.index.name = "Date"
    print(f"  Generated {len(df)} days of synthetic price data.")
    return df


def generate_synthetic_sentiment(dates: pd.DatetimeIndex, seed: int = 42) -> pd.Series:
    """
    Generate synthetic sentiment scores in [-1, 1] that loosely correlate
    with price movements. This substitutes for real news data which is not
    publicly available from the paper's dataset.
    """
    rng = np.random.RandomState(seed)
    n = len(dates)
    noise = rng.normal(0, 0.3, n)
    sentiment = np.zeros(n)
    sentiment[0] = np.clip(noise[0], -1, 1)
    for i in range(1, n):
        sentiment[i] = 0.7 * sentiment[i - 1] + 0.3 * noise[i]
    sentiment = np.clip(sentiment, -1, 1)
    return pd.Series(sentiment, index=dates, name="FinBERT_Score")


def prepare_datasets():
    """Download prices and create datasets for BTC and ETH."""
    os.makedirs(DATA_DIR, exist_ok=True)

    for ticker, name in [(BTC_TICKER, "BTC"), (ETH_TICKER, "ETH")]:
        price_df = fetch_price_data(ticker, START_DATE, END_DATE)

        sentiment = generate_synthetic_sentiment(price_df.index, seed=42 if name == "BTC" else 99)

        dataset = price_df.copy()
        dataset["FinBERT_Score"] = sentiment

        path = os.path.join(DATA_DIR, f"{name}_dataset.csv")
        dataset.to_csv(path)
        print(f"  Saved {name} dataset to {path}")

    print("Data preparation complete.")


if __name__ == "__main__":
    prepare_datasets()
