import numpy as np
import pandas as pd
import pytest

from neurogram.fusion import (
    build_fusion_features,
    build_mathematical_features,
    classify_fusion_signal,\n    build_multi_timeframe_features,
)


def _candles(periods=140):
    index = np.arange(periods, dtype=float)
    close = 10 + index * 0.025 + np.sin(index / 5) * 0.03
    return pd.DataFrame({
        "open_time": pd.date_range("2026-01-01", periods=periods, freq="15min", tz="UTC"),
        "open": close - 0.01,
        "high": close + 0.03,
        "low": close - 0.03,
        "close": close,
        "volume": 100 + index * 0.5 + np.cos(index / 7) * 3,
    })


def test_mathematical_features_are_finite_after_warmup():
    result = build_mathematical_features(_candles())
    assert result.iloc[30:].notna().all().all()
    assert result["math_efficiency_ratio_16"].dropna().between(0, 1).all()


def test_fusion_without_news_does_not_invent_news_signal():
    result = build_fusion_features(_candles())
    ready = result.dropna()
    assert not ready.empty
    assert (ready["news_score"] == 0).all()
    assert (ready["news_available_24h"] == 0).all()
    expected = (
        0.40 * ready["technical_score"] + 0.35 * ready["mathematical_score"]
    ) / 0.75
    assert np.allclose(ready["fusion_score"], expected)


def test_news_features_are_point_in_time():
    candles = _candles()
    event = {
        "published_at": "2026-01-02T00:07:00Z",
        "title": "Official exploit disclosure",
        "source": "Project",
        "source_tier": "official",
        "category": "exploit_or_hack",
        "confidence": 1.0,
        "url": "https://example.test/event",
    }
    baseline = build_fusion_features(candles)
    with_event = build_fusion_features(candles, [event])
    before = pd.to_datetime(candles["open_time"], utc=True) + pd.Timedelta(minutes=15)
    event_time = pd.Timestamp(event["published_at"])
    mask = before < event_time
    assert np.allclose(
        baseline.loc[mask, "fusion_score"].fillna(0),
        with_event.loc[mask, "fusion_score"].fillna(0),
    )
    assert with_event["news_count_24h"].sum() > 0


def test_signal_defaults_to_wait_when_confidence_is_low():
    row = pd.Series({
        "fusion_score": 0.8, "fusion_confidence": 0.2,
        "technical_score": 0.9, "mathematical_score": 0.8,
        "news_score": 0.0, "news_available_24h": 0,
    })
    assert classify_fusion_signal(row)["direction"] == "WAIT"


def test_signal_rejects_invalid_scores():
    row = pd.Series({
        "fusion_score": 1.2, "fusion_confidence": 0.8,
        "technical_score": 0.9, "mathematical_score": 0.8,
        "news_score": 0.0, "news_available_24h": 0,
    })
    with pytest.raises(ValueError, match="outside"):
        classify_fusion_signal(row)



def test_multi_timeframe_features_only_use_closed_candles():
    base = _candles(12)
    hourly = pd.DataFrame({
        "open_time": pd.to_datetime([
            "2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z",
            "2026-01-01T02:00:00Z",
        ]),
        "open": [10.0, 11.0, 12.0], "high": [11.0, 12.0, 13.0],
        "low": [9.0, 10.0, 11.0], "close": [10.5, 11.5, 12.5],
        "volume": [100.0, 110.0, 120.0],
    })
    result = build_multi_timeframe_features(base, {"1H": hourly})
    decision = pd.to_datetime(base["open_time"], utc=True) + pd.Timedelta(minutes=15)
    # The 00:00 hourly candle closes at 01:00; 01:00 closes at 02:00.
    before_first_close = decision < pd.Timestamp("2026-01-01T01:00:00Z")
    between_closes = (decision >= pd.Timestamp("2026-01-01T01:00:00Z")) & (decision < pd.Timestamp("2026-01-01T02:00:00Z"))
    after_second_close = decision >= pd.Timestamp("2026-01-01T02:00:00Z")
    assert result.loc[before_first_close, "mtf_1H_available"].eq(0).all()
    assert result.loc[between_closes, "mtf_1H_available"].eq(1).all()
    assert result.loc[after_second_close, "mtf_1H_available"].eq(1).all()
    assert result.loc[before_first_close, "mtf_1H_age_minutes"].isna().all()
    assert result.loc[between_closes, "mtf_1H_age_minutes"].between(0, 45).all()
