import numpy as np
import pandas as pd

def build_features(candles: pd.DataFrame) -> pd.DataFrame:
    required = {"open", "high", "low", "close", "volume"}
    missing = required.difference(candles.columns)
    if missing:
        raise ValueError(f"Missing candle columns: {sorted(missing)}")
    close = candles["close"].astype(float)
    high, low = candles["high"].astype(float), candles["low"].astype(float)
    out = pd.DataFrame(index=candles.index)
    out["return_1"] = close.pct_change()
    out["return_4"] = close.pct_change(4)
    out["return_16"] = close.pct_change(16)
    for period in (9, 21, 50):
        ema = close.ewm(span=period, adjust=False).mean()
        out[f"ema_gap_{period}"] = close / ema - 1
    delta = close.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = (100 - 100 / (1 + rs)) / 100
    # Define RSI at degenerate windows: gains-only -> 1, losses-only -> 0,
    # and a completely flat window -> neutral 0.5.
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 1.0)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0.0)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss == 0), 0.5)
    out["rsi_14"] = rsi
    prev_close = close.shift(1)
    tr = pd.concat([(high-low), (high-prev_close).abs(), (low-prev_close).abs()], axis=1).max(axis=1)
    out["atr_pct_14"] = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / close
    out["volatility_20"] = out["return_1"].rolling(20).std()
    out["volume_change"] = candles["volume"].astype(float).pct_change()
    return out.replace([np.inf, -np.inf], np.nan)
