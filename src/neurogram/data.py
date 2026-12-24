"""Historical Binance USDⓈ-M Futures candles from the public archive."""
from datetime import date, datetime, timedelta, timezone
from io import BytesIO
from zipfile import ZipFile
import calendar

import pandas as pd
import requests

ARCHIVE_BASE = "https://data.binance.vision/data/futures/um"
ALLOWED_SYMBOL = "GRAMUSDT"
COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades", "taker_base", "taker_quote", "ignore",
]
PRICE_COLUMNS = ["open", "high", "low", "close", "volume", "quote_volume"]


def _month_range(start: date, end: date):
    current = date(start.year, start.month, 1)
    last = date(end.year, end.month, 1)
    while current <= last:
        yield current
        current = date(
            current.year + (current.month == 12),
            1 if current.month == 12 else current.month + 1,
            1,
        )


def _read_archive(url: str) -> pd.DataFrame | None:
    response = requests.get(url, timeout=60)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    with ZipFile(BytesIO(response.content)) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise RuntimeError(f"Unexpected Binance archive contents at {url}")
        with archive.open(csv_names[0]) as csv_file:
            return pd.read_csv(csv_file, header=None, names=COLUMNS)


def download_klines(days: int = 180, interval: str = "15m") -> pd.DataFrame:
    """Load closed GRAMUSDT 15m candles from monthly and daily public archives."""
    if days < 1 or days > 3650:
        raise ValueError("days must be between 1 and 3650")
    if interval != "15m":
        raise ValueError("NEUROGRAM data collection is locked to the 15m interval")

    now = datetime.now(timezone.utc)
    start = now - timedelta(days=days)
    start_date = start.date()
    today = now.date()
    frames = []

    # Completed months use compact monthly archives. The current month is
    # loaded from daily files because its monthly archive is not yet final.
    previous_month_end = date(today.year, today.month, 1) - timedelta(days=1)
    if start_date <= previous_month_end:
        for month in _month_range(start_date, previous_month_end):
            url = (
                f"{ARCHIVE_BASE}/monthly/klines/{ALLOWED_SYMBOL}/{interval}/"
                f"{ALLOWED_SYMBOL}-{interval}-{month:%Y-%m}.zip"
            )
            frame = _read_archive(url)
            if frame is not None and not frame.empty:
                frames.append(frame)

    current_month_start = date(today.year, today.month, 1)
    daily_start = max(start_date, current_month_start)
    day = daily_start
    yesterday = today - timedelta(days=1)
    while day <= yesterday:
        url = (
            f"{ARCHIVE_BASE}/daily/klines/{ALLOWED_SYMBOL}/{interval}/"
            f"{ALLOWED_SYMBOL}-{interval}-{day:%Y-%m-%d}.zip"
        )
        frame = _read_archive(url)
        if frame is not None and not frame.empty:
            frames.append(frame)
        day += timedelta(days=1)

    if not frames:
        raise RuntimeError(
            "Binance public archive returned no GRAMUSDT USD-M Futures candles "
            "for the requested period"
        )

    frame = pd.concat(frames, ignore_index=True)
    for col in PRICE_COLUMNS:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["open_time_ms"] = pd.to_numeric(frame["open_time"], errors="coerce")
    frame["close_time_ms"] = pd.to_numeric(frame["close_time"], errors="coerce")
    start_ms = int(start.timestamp() * 1000)
    now_ms = int(now.timestamp() * 1000)
    frame = frame[
        (frame["open_time_ms"] >= start_ms) & (frame["close_time_ms"] < now_ms)
    ].copy()
    frame["open_time"] = pd.to_datetime(frame["open_time_ms"], unit="ms", utc=True)
    frame = frame.sort_values("open_time").reset_index(drop=True)
    return frame[
        ["open_time", "open", "high", "low", "close", "volume", "quote_volume"]
    ]
