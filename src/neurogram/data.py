"""Public Binance USDⓈ-M Futures candle loader; no authenticated endpoints."""
from datetime import datetime, timedelta, timezone
import time
import requests
import pandas as pd

BASE_URL = "https://fapi.binance.com/fapi/v1/klines"
ALLOWED_SYMBOL = "GRAMUSDT"
COLUMNS = ["open_time", "open", "high", "low", "close", "volume",
           "close_time", "quote_volume", "trades", "taker_base", "taker_quote", "ignore"]

def download_klines(days: int = 180, interval: str = "15m") -> pd.DataFrame:
    if days < 1 or days > 3650:
        raise ValueError("days must be between 1 and 3650")
    if interval != "15m":
        raise ValueError("NEUROGRAM data collection is locked to the 15m interval")
    start_ms = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)
    rows, cursor = [], start_ms
    while True:
        response = requests.get(BASE_URL, params={
            "symbol": ALLOWED_SYMBOL, "interval": interval,
            "startTime": cursor, "limit": 1000
        }, timeout=20)
        response.raise_for_status()
        batch = response.json()
        if not batch:
            break
        rows.extend(batch)
        cursor = int(batch[-1][0]) + 1
        if len(batch) < 1000:
            break
        time.sleep(0.15)
    if not rows:
        raise RuntimeError("Binance returned no candles for GRAMUSDT")
    frame = pd.DataFrame(rows, columns=COLUMNS)
    for col in ["open", "high", "low", "close", "volume", "quote_volume"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    frame = frame[pd.to_numeric(frame["close_time"], errors="coerce") < now_ms].copy()
    frame["open_time"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True)
    frame = frame.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    return frame[["open_time", "open", "high", "low", "close", "volume", "quote_volume"]]
