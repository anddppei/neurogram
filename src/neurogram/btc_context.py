"""Research-only BTC market context for GRAMUSDT; BTC is never a traded instrument.

The downloader reads public OKX BTC-USDT-SWAP 15m candles. Feature construction
requires exact timestamp alignment with GRAM candles and never forward-fills.
"""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import sleep

import numpy as np
import pandas as pd
import requests

from .data import download_klines

OKX_HISTORY_URL = "https://www.okx.com/api/v5/market/history-candles"
BTC_INSTRUMENT = "BTC-USDT-SWAP"
ALLOWED_INTERVAL = "15m"
OUTPUT_COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "quote_volume"]


def download_btc_context(days: int = 190, interval: str = ALLOWED_INTERVAL) -> pd.DataFrame:
    """Download closed BTC-USDT-SWAP candles for exogenous research context only."""
    if not 1 <= days <= 3650:
        raise ValueError("days must be between 1 and 3650")
    if interval != ALLOWED_INTERVAL:
        raise ValueError("BTC context is restricted to 15m")
    now = datetime.now(timezone.utc)
    start_ms = int((now - timedelta(days=days)).timestamp() * 1000)
    now_ms = int(now.timestamp() * 1000)
    cursor = None
    seen = set()
    rows = []
    while True:
        params = {"instId": BTC_INSTRUMENT, "bar": interval, "limit": "100"}
        if cursor is not None:
            params["after"] = str(cursor)
        response = requests.get(OKX_HISTORY_URL, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()
        if payload.get("code") != "0":
            raise RuntimeError(
                f"OKX BTC history error {payload.get('code')}: {payload.get('msg', 'unknown')}"
            )
        page = payload.get("data") or []
        if not page:
            break
        oldest = None
        for item in page:
            if len(item) < 9:
                raise RuntimeError("Unexpected OKX BTC candle schema")
            ts = int(item[0])
            oldest = ts if oldest is None else min(oldest, ts)
            if item[8] != "1" or not start_ms <= ts < now_ms:
                continue
            rows.append({
                "open_time_ms": ts, "open": item[1], "high": item[2],
                "low": item[3], "close": item[4], "volume": item[6],
                "quote_volume": item[7],
            })
        if oldest is None or oldest <= start_ms:
            break
        if oldest in seen:
            raise RuntimeError("OKX BTC pagination stopped advancing")
        seen.add(oldest)
        cursor = oldest
        sleep(0.11)
    if not rows:
        raise RuntimeError("OKX returned no closed BTC-USDT-SWAP 15m candles")
    frame = pd.DataFrame(rows)
    for column in OUTPUT_COLUMNS[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["open_time_ms"] = pd.to_numeric(frame["open_time_ms"], errors="coerce")
    frame = frame.dropna(subset=["open_time_ms", *OUTPUT_COLUMNS[1:]])
    frame = frame[(frame["open_time_ms"] >= start_ms) & (frame["open_time_ms"] < now_ms)]
    frame["open_time"] = pd.to_datetime(frame["open_time_ms"], unit="ms", utc=True)
    return (
        frame.sort_values("open_time")
        .drop_duplicates("open_time", keep="last")
        .reset_index(drop=True)[OUTPUT_COLUMNS]
    )


def build_btc_context_features(
    gram_candles: pd.DataFrame, btc_candles: pd.DataFrame
) -> pd.DataFrame:
    """Build causal BTC context on GRAM timestamps; unmatched timestamps remain NaN."""
    required = {"open_time", "close", "volume"}
    for label, frame in (("GRAM", gram_candles), ("BTC", btc_candles)):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{label} candles missing columns: {sorted(missing)}")
        if frame["open_time"].duplicated().any():
            raise ValueError(f"{label} candle timestamps must be unique")
    gram = gram_candles[["open_time"]].copy()
    gram["open_time"] = pd.to_datetime(gram["open_time"], utc=True)
    if not gram["open_time"].is_monotonic_increasing:
        raise ValueError("GRAM candle timestamps must be chronological")
    if len(gram) > 1 and not gram["open_time"].diff().iloc[1:].eq(
        pd.Timedelta(minutes=15)
    ).all():
        raise ValueError("GRAM candles must be contiguous 15m bars for BTC beta/correlation")
    btc = btc_candles[["open_time", "close", "volume"]].copy()
    btc["open_time"] = pd.to_datetime(btc["open_time"], utc=True)
    btc = btc.sort_values("open_time").set_index("open_time")
    # Restore missing 15m slots before computing returns so a gap is never
    # mistaken for a one-bar move.
    full_index = pd.date_range(
        btc.index.min(), btc.index.max(), freq="15min", tz="UTC", name="open_time"
    )
    btc = btc.reindex(full_index)
    close = pd.to_numeric(btc["close"], errors="coerce")
    volume = pd.to_numeric(btc["volume"], errors="coerce")
    if (close.dropna() <= 0).any() or (volume.dropna() < 0).any():
        raise ValueError("BTC close must be positive and volume non-negative")
    returns = close.pct_change(fill_method=None)
    btc_features = pd.DataFrame(index=btc.index)
    btc_features["btc_return_1"] = returns
    btc_features["btc_return_4"] = close.pct_change(4, fill_method=None)
    btc_features["btc_return_16"] = close.pct_change(16, fill_method=None)
    btc_features["btc_volatility_20"] = returns.rolling(20, min_periods=20).std()
    btc_features["btc_volume_change"] = np.log1p(volume).diff()
    btc_features["btc_drawdown_96"] = close / close.rolling(96, min_periods=96).max() - 1
    for lag in range(1, 5):
        btc_features[f"btc_return_1_lag_{lag}"] = returns.shift(lag)
    for window in (4, 16, 96):
        btc_features[f"btc_gram_corr_{window}"] = np.nan
        btc_features[f"btc_gram_beta_{window}"] = np.nan
    aligned = gram.merge(
        btc_features.reset_index(), on="open_time", how="left", validate="one_to_one"
    )
    gram_close = pd.to_numeric(gram_candles["close"], errors="coerce").to_numpy()
    gram_returns = pd.Series(gram_close, index=gram["open_time"]).pct_change(fill_method=None)
    btc_aligned = pd.Series(aligned["btc_return_1"].to_numpy(), index=gram["open_time"])
    for window in (4, 16, 96):
        corr = gram_returns.rolling(window, min_periods=window).corr(btc_aligned)
        variance = btc_aligned.rolling(window, min_periods=window).var()
        covariance = gram_returns.rolling(window, min_periods=window).cov(btc_aligned)
        aligned[f"btc_gram_corr_{window}"] = corr.to_numpy()
        aligned[f"btc_gram_beta_{window}"] = (covariance / variance.replace(0, np.nan)).to_numpy()
    return aligned.drop(columns=["open_time"]).replace([np.inf, -np.inf], np.nan)



def create_btc_context_snapshot(
    days: int = 190, output_dir: str = "artifacts/datasets/gram-btc-context"
) -> dict:
    """Save immutable paired GRAM/BTC research inputs and their checksums."""
    gram = download_klines(days=days, interval="15m", source="okx")
    btc = download_btc_context(days=days)
    if gram.empty or btc.empty:
        raise RuntimeError("Cannot create paired snapshot from empty market data")
    gram_times = pd.to_datetime(gram["open_time"], utc=True)
    if len(gram) > 1 and not gram_times.diff().iloc[1:].eq(
        pd.Timedelta(minutes=15)
    ).all():
        raise RuntimeError("GRAM source has missing or irregular 15m candles")
    features = build_btc_context_features(gram, btc)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    files = {
        "gram_15m.csv": gram,
        "btc_15m.csv": btc,
        "btc_context_features.csv": features,
    }
    hashes = {}
    for filename, frame in files.items():
        path = output / filename
        frame.to_csv(path, index=False, float_format="%.12g")
        hashes[filename] = sha256(path.read_bytes()).hexdigest()
    gram_set = set(gram_times)
    btc_times = set(pd.to_datetime(btc["open_time"], utc=True))
    common = gram_set.intersection(btc_times)
    manifest = {
        "symbol": "GRAMUSDT",
        "target_instrument": "GRAM-USDT-SWAP",
        "context_instrument": BTC_INSTRUMENT,
        "interval": "15m",
        "source": "OKX",
        "requested_days": days,
        "gram_rows": len(gram),
        "btc_rows": len(btc),
        "exact_timestamp_matches": len(common),
        "gram_only_timestamps": len(gram_set - btc_times),
        "btc_only_timestamps": len(btc_times - gram_set),
        "gram_first_open_time": gram_times.min().isoformat(),
        "gram_last_open_time": gram_times.max().isoformat(),
        "btc_first_open_time": pd.to_datetime(btc["open_time"], utc=True).min().isoformat(),
        "btc_last_open_time": pd.to_datetime(btc["open_time"], utc=True).max().isoformat(),
        "missing_btc_feature_rows": int(features["btc_return_1"].isna().sum()),
        "files_sha256": hashes,
        "research_only": True,
        "btc_is_traded": False,
        "real_orders_enabled": False,
        "model_training_performed": False,
        "holdout_accessed": False,
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_sha256"] = sha256(manifest_path.read_bytes()).hexdigest()
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return manifest
