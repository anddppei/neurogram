"""Causal multi-source feature fusion for GRAMUSDT research."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import build_features
from .news import build_news_features

SYMBOL = "GRAMUSDT"
INTERVAL = "15m"
SOURCE_WEIGHTS = {"technical": 0.40, "mathematical": 0.35, "news": 0.25}


def _safe_zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window, min_periods=window).mean()
    std = series.rolling(window, min_periods=window).std(ddof=0).replace(0, np.nan)
    return (series - mean) / std


def build_mathematical_features(candles: pd.DataFrame) -> pd.DataFrame:
    """Causal rolling statistics; no centered windows or future observations."""
    required = {"open", "high", "low", "close", "volume"}
    missing = required.difference(candles.columns)
    if missing:
        raise ValueError(f"Missing candle columns: {sorted(missing)}")
    close = pd.to_numeric(candles["close"], errors="coerce").astype(float)
    high = pd.to_numeric(candles["high"], errors="coerce").astype(float)
    low = pd.to_numeric(candles["low"], errors="coerce").astype(float)
    volume = pd.to_numeric(candles["volume"], errors="coerce").astype(float)
    if not np.isfinite(np.column_stack([close, high, low, volume])).all():
        raise ValueError("Mathematical features require finite OHLCV values")
    returns = close.pct_change()
    out = pd.DataFrame(index=candles.index)
    out["math_log_return_1"] = np.log(close / close.shift(1))
    out["math_realized_vol_16"] = returns.rolling(16, min_periods=16).std(ddof=0)
    out["math_return_zscore_20"] = _safe_zscore(returns, 20)
    displacement = (close - close.shift(16)).abs()
    path = close.diff().abs().rolling(16, min_periods=16).sum()
    out["math_efficiency_ratio_16"] = (displacement / path.replace(0, np.nan)).clip(0, 1)
    rolling_high = high.rolling(16, min_periods=16).max()
    rolling_low = low.rolling(16, min_periods=16).min()
    out["math_range_position_16"] = (
        (close - rolling_low) / (rolling_high - rolling_low).replace(0, np.nan)
    )
    out["math_volume_zscore_20"] = _safe_zscore(volume, 20)
    # Dimensionless trend strength, scaled by realized volatility.
    denominator = out["math_realized_vol_16"] * np.sqrt(16)
    out["math_risk_adjusted_momentum_16"] = (
        close.pct_change(16) / denominator.replace(0, np.nan)
    ).clip(-8, 8)
    return out.replace([np.inf, -np.inf], np.nan)


def _component_scores(features: pd.DataFrame) -> pd.DataFrame:
    technical = (
        0.40 * np.tanh((features["ema_gap_9"] - features["ema_gap_21"]) * 80)
        + 0.30 * np.tanh(features["return_4"] * 35)
        + 0.30 * ((features["rsi_14"] - 0.5) * 2).clip(-1, 1)
    )
    mathematical = (
        0.35 * np.tanh(features["math_return_zscore_20"] / 2)
        + 0.45 * np.tanh(features["math_risk_adjusted_momentum_16"] / 2)
        + 0.20 * ((features["math_efficiency_ratio_16"] - 0.5) * 2).clip(-1, 1)
    )
    news = np.tanh(features["news_sentiment_4h"] / 2)
    return pd.DataFrame({
        "technical_score": technical.clip(-1, 1),
        "mathematical_score": mathematical.clip(-1, 1),
        "news_score": news.clip(-1, 1),
    }, index=features.index)


def build_fusion_features(
    candles: pd.DataFrame,
    news_events=(),
) -> pd.DataFrame:
    """Combine technical, mathematical and point-in-time news features.

    News is neutral and excluded from the weight denominator when no event is
    available in the trailing 24h. This prevents missing news feeds from
    fabricating a directional signal or diluting the other components.
    """
    if "open_time" not in candles:
        raise ValueError("candles must contain open_time")
    technical = build_features(candles)
    mathematical = build_mathematical_features(candles)
    news = build_news_features(candles, news_events)
    merged = pd.concat([technical, mathematical, news], axis=1)
    scores = _component_scores(merged)
    merged = pd.concat([merged, scores], axis=1)

    news_active = merged["news_count_24h"] > 0
    denominator = (
        SOURCE_WEIGHTS["technical"]
        + SOURCE_WEIGHTS["mathematical"]
        + news_active.astype(float) * SOURCE_WEIGHTS["news"]
    )
    merged["fusion_score"] = (
        SOURCE_WEIGHTS["technical"] * merged["technical_score"]
        + SOURCE_WEIGHTS["mathematical"] * merged["mathematical_score"]
        + SOURCE_WEIGHTS["news"] * merged["news_score"] * news_active
    ) / denominator

    component_matrix = np.column_stack([
        merged["technical_score"].to_numpy(),
        merged["mathematical_score"].to_numpy(),
        merged["news_score"].to_numpy(),
    ])
    active_matrix = np.column_stack([
        np.ones(len(merged), dtype=bool),
        np.ones(len(merged), dtype=bool),
        news_active.to_numpy(dtype=bool),
    ])
    signs = np.sign(component_matrix)
    active_count = active_matrix.sum(axis=1)
    agreement = np.divide(
        ((signs == np.sign(merged["fusion_score"].to_numpy())[:, None]) & active_matrix).sum(axis=1),
        active_count,
        out=np.zeros(len(merged), dtype=float),
        where=active_count > 0,
    )
    merged["fusion_agreement"] = agreement
    merged["fusion_confidence"] = (
        np.minimum(1.0, np.abs(merged["fusion_score"]) * 1.5) * agreement
    ).clip(0, 1)
    merged["news_available_24h"] = news_active.astype("int8")
    return merged.replace([np.inf, -np.inf], np.nan)


def classify_fusion_signal(row: pd.Series, score_threshold: float = 0.25,
                            confidence_threshold: float = 0.55) -> dict:
    """Produce a conservative research label; WAIT is the default."""
    score = float(row["fusion_score"])
    confidence = float(row["fusion_confidence"])
    if not -1 <= score <= 1 or not 0 <= confidence <= 1:
        raise ValueError("Fusion score/confidence outside expected bounds")
    if confidence < confidence_threshold or abs(score) < score_threshold:
        direction = "WAIT"
    else:
        direction = "LONG" if score > 0 else "SHORT"
    return {
        "symbol": SYMBOL,
        "interval": INTERVAL,
        "direction": direction,
        "score": score,
        "confidence": confidence,
        "technical_score": float(row["technical_score"]),
        "mathematical_score": float(row["mathematical_score"]),
        "news_score": float(row["news_score"]),
        "news_available_24h": bool(row.get("news_available_24h", 0)),
        "paper_only": True,
    }


TIMEFRAME_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "1H": 60,
                     "4H": 240, "1D": 1440, "1W": 10080}


def build_multi_timeframe_features(
    base_candles: pd.DataFrame,
    timeframe_candles: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Align causal, closed-candle context to each 15m decision close.

    Higher-timeframe values become visible only at their candle close. A backward
    as-of join prevents future candles from entering an earlier 15m decision.
    """
    if "open_time" not in base_candles:
        raise ValueError("base_candles must contain open_time")
    base_open = pd.to_datetime(base_candles["open_time"], utc=True)
    decision_times = base_open + pd.Timedelta(minutes=15)
    result = pd.DataFrame(index=base_candles.index)
    result["decision_time"] = decision_times

    for interval, candles in timeframe_candles.items():
        if interval == "15m":
            continue
        if interval not in TIMEFRAME_MINUTES:
            raise ValueError(f"Unsupported timeframe: {interval}")
        required = {"open_time", "open", "high", "low", "close", "volume"}
        if not required.issubset(candles.columns):
            raise ValueError(f"{interval} candles missing required OHLCV fields")
        frame = candles.copy()
        frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True)
        frame = frame.sort_values("open_time").drop_duplicates("open_time")
        close_time = frame["open_time"] + pd.to_timedelta(
            TIMEFRAME_MINUTES[interval], unit="m"
        )
        close = pd.to_numeric(frame["close"], errors="coerce").astype(float)
        high = pd.to_numeric(frame["high"], errors="coerce").astype(float)
        low = pd.to_numeric(frame["low"], errors="coerce").astype(float)
        open_ = pd.to_numeric(frame["open"], errors="coerce").astype(float)
        volume = pd.to_numeric(frame["volume"], errors="coerce").astype(float)
        feat = pd.DataFrame(index=frame.index)
        feat[f"mtf_{interval}_return_1"] = close.pct_change()
        feat[f"mtf_{interval}_return_3"] = close.pct_change(3)
        feat[f"mtf_{interval}_ema_gap_3"] = close / close.ewm(
            span=3, adjust=False, min_periods=3
        ).mean() - 1
        feat[f"mtf_{interval}_ema_gap_6"] = close / close.ewm(
            span=6, adjust=False, min_periods=6
        ).mean() - 1
        delta = close.diff()
        gain = delta.clip(lower=0).ewm(alpha=1/6, adjust=False, min_periods=6).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1/6, adjust=False, min_periods=6).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 1 - 1 / (1 + rs)
        rsi = rsi.mask((loss == 0) & (gain > 0), 1.0)
        rsi = rsi.mask((gain == 0) & (loss > 0), 0.0)
        rsi = rsi.mask((gain == 0) & (loss == 0), 0.5)
        feat[f"mtf_{interval}_rsi_6"] = rsi
        previous = close.shift(1)
        tr = pd.concat([(high-low), (high-previous).abs(),
                        (low-previous).abs()], axis=1).max(axis=1)
        feat[f"mtf_{interval}_atr_pct_6"] = (
            tr.ewm(alpha=1/6, adjust=False, min_periods=6).mean() / close
        )
        feat[f"mtf_{interval}_volatility_6"] = close.pct_change().rolling(
            6, min_periods=6
        ).std()
        feat[f"mtf_{interval}_candle_body"] = (close - open_) / open_
        feat[f"mtf_{interval}_range_pct"] = (high - low) / close
        feat[f"mtf_{interval}_volume_change"] = volume.pct_change()
        feat = feat.replace([np.inf, -np.inf], np.nan)
        right = feat.reset_index(drop=True)
        right["candle_close_time"] = close_time.reset_index(drop=True)
        right = right.sort_values("candle_close_time")
        left = pd.DataFrame({"decision_time": decision_times}).sort_values("decision_time")
        aligned = pd.merge_asof(
            left, right, left_on="decision_time", right_on="candle_close_time",
            direction="backward", allow_exact_matches=True,
        ).set_axis(left.index)
        aligned.index = decision_times.index
        age = (aligned["decision_time"] - aligned["candle_close_time"]).dt.total_seconds() / 60
        result[f"mtf_{interval}_age_minutes"] = age
        result[f"mtf_{interval}_available"] = aligned["candle_close_time"].notna().astype("int8")
        for column in feat.columns:
            result[column] = aligned[column].to_numpy()

    return result.drop(columns=["decision_time"]).replace([np.inf, -np.inf], np.nan)
