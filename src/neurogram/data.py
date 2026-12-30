"""Historical GRAMUSDT 15m candles from public Binance and OKX market data."""
from datetime import date, datetime, timedelta, timezone
from io import BytesIO
from time import sleep
from zipfile import ZipFile

import pandas as pd
import requests

ARCHIVE_BASE = "https://data.binance.vision/data/futures/um"
OKX_API_BASE = "https://www.okx.com/api/v5/market/history-candles"
ALLOWED_SYMBOL = "GRAMUSDT"
ALLOWED_INTERVALS = ("1m", "5m", "15m", "1H", "4H", "1D", "1W")
OKX_INSTRUMENT = "GRAM-USDT-SWAP"
COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades", "taker_base", "taker_quote", "ignore",
]
PRICE_COLUMNS = ["open", "high", "low", "close", "volume", "quote_volume"]
OUTPUT_COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "quote_volume"]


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


def _finalize_candles(frame: pd.DataFrame, start_ms: int, now_ms: int) -> pd.DataFrame:
    for col in PRICE_COLUMNS:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["open_time_ms"] = pd.to_numeric(frame["open_time_ms"], errors="coerce")
    frame = frame.dropna(subset=["open_time_ms", *PRICE_COLUMNS])
    frame = frame[
        (frame["open_time_ms"] >= start_ms) & (frame["open_time_ms"] < now_ms)
    ].copy()
    frame["open_time"] = pd.to_datetime(frame["open_time_ms"], unit="ms", utc=True)
    frame = frame.sort_values("open_time").drop_duplicates("open_time", keep="last")
    return frame.reset_index(drop=True)[OUTPUT_COLUMNS]


def _download_binance(start: datetime, now: datetime, interval: str) -> pd.DataFrame:
    start_date = start.date()
    today = now.date()
    frames = []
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
    day = max(start_date, current_month_start)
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
    frame["open_time_ms"] = pd.to_numeric(frame["open_time"], errors="coerce")
    return _finalize_candles(frame, int(start.timestamp() * 1000),
                             int(now.timestamp() * 1000))


def _download_okx(start: datetime, now: datetime, interval: str) -> pd.DataFrame:
    """Page backwards through OKX's public historical-candles endpoint.

    OKX swap volume fields are contracts, base currency, and quote currency.
    The model's volume feature receives base-currency volume (volCcy), while
    quote_volume receives quote-currency volume (volCcyQuote), matching the
    economic units used by the Binance dataset as closely as the API allows.
    """
    if interval not in ALLOWED_INTERVALS:
        raise ValueError(f"Unsupported NEUROGRAM interval: {interval}")

    start_ms = int(start.timestamp() * 1000)
    now_ms = int(now.timestamp() * 1000)
    cursor = None
    rows = []
    seen_cursors = set()
    page_count = 0

    while True:
        params = {"instId": OKX_INSTRUMENT, "bar": interval, "limit": "100"}
        if cursor is not None:
            params["after"] = str(cursor)
        response = requests.get(OKX_API_BASE, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()
        if payload.get("code") != "0":
            raise RuntimeError(
                f"OKX history-candles error {payload.get('code')}: "
                f"{payload.get('msg', 'unknown error')}"
            )
        page = payload.get("data") or []
        page_count += 1
        if page_count == 1 or page_count % 100 == 0:
            print(f"OKX {interval}: fetched page {page_count}, closed candles collected={len(rows)}", flush=True)
        if not page:
            break

        page_oldest = None
        for item in page:
            if len(item) < 9:
                raise RuntimeError("Unexpected OKX candle schema; expected 9 fields")
            ts = int(item[0])
            if cursor is not None and ts >= cursor:
                raise RuntimeError(
                    "OKX history pagination page contains a timestamp that did not move strictly backwards"
                )
            page_oldest = ts if page_oldest is None else min(page_oldest, ts)
            if item[8] != "1":
                continue
            # OKX: ts, o, h, l, c, vol(contracts), volCcy(base), volCcyQuote(quote), confirm
            rows.append({
                "open_time_ms": ts,
                "open": item[1],
                "high": item[2],
                "low": item[3],
                "close": item[4],
                "volume": item[6],
                "quote_volume": item[7],
            })

        if page_oldest is None:
            break
        if cursor is not None and page_oldest >= cursor:
            raise RuntimeError("OKX history pagination did not move strictly backwards")
        if page_oldest <= start_ms:
            break
        if page_oldest in seen_cursors:
            raise RuntimeError("OKX history pagination stopped advancing")
        seen_cursors.add(page_oldest)
        cursor = page_oldest
        # Endpoint limit is 20 requests per 2 seconds per IP.
        sleep(0.11)

    if not rows:
        raise RuntimeError(
            f"OKX returned no completed {OKX_INSTRUMENT} {interval} candles "
            "for the requested period"
        )
    finalized = _finalize_candles(pd.DataFrame(rows), start_ms, now_ms)
    print(f"OKX {interval}: complete pages={page_count}, closed candles={len(finalized)}", flush=True)
    return finalized


def download_klines(
    days: int = 190, interval: str = "15m", source: str = "okx"
) -> pd.DataFrame:
    """Load closed GRAMUSDT 15m candles from one exchange, never mix venues."""
    if days < 1 or days > 3650:
        raise ValueError("days must be between 1 and 3650")
    if interval not in ALLOWED_INTERVALS:
        raise ValueError(f"interval must be one of {ALLOWED_INTERVALS}")
    if source not in {"binance", "okx"}:
        raise ValueError("source must be 'binance' or 'okx'")

    now = datetime.now(timezone.utc)
    start = now - timedelta(days=days)
    if source == "okx":
        return _download_okx(start, now, interval)
    return _download_binance(start, now, interval)


def download_multi_timeframe(days: int = 190, source: str = "okx",
                             intervals=ALLOWED_INTERVALS) -> dict[str, pd.DataFrame]:
    """Download each requested GRAMUSDT interval independently from one venue."""
    requested = tuple(intervals)
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("intervals must be a non-empty sequence without duplicates")
    invalid = set(requested).difference(ALLOWED_INTERVALS)
    if invalid:
        raise ValueError(f"Unsupported intervals: {sorted(invalid)}")
    if source != "okx":
        raise ValueError("Multi-timeframe research is locked to OKX")
    return {interval: download_klines(days=days, interval=interval, source=source)
            for interval in requested}
