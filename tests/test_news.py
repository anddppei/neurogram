import pandas as pd
import pytest

from neurogram.news import build_news_features, deduplicate_news, event_study


def _event(**overrides):
    event = {
        "published_at": "2026-01-01T00:07:00Z",
        "title": "Official network upgrade",
        "source": "TON Foundation",
        "source_tier": "official",
        "category": "network_upgrade",
        "confidence": 1.0,
        "url": "https://example.test/upgrade",
    }
    event.update(overrides)
    return event


def test_news_features_are_causal_and_trailing():
    candles = pd.DataFrame({
        "open_time": pd.date_range("2026-01-01", periods=8, freq="15min", tz="UTC")
    })
    events = [_event(), _event(
        published_at="2026-01-01T01:10:00Z",
        title="Exploit reported",
        category="exploit_or_hack",
        url="https://example.test/hack",
    )]
    features = build_news_features(candles, events)
    assert features.loc[0, "news_count_1h"] == 1
    assert features.loc[0, "news_count_4h"] == 1
    assert features.loc[1, "news_sentiment_1h"] == pytest.approx(0.35)
    assert features.loc[4, "news_count_1h"] == 1
    assert features.loc[5, "news_count_1h"] == 1
    assert features.loc[6, "news_count_1h"] == 1


def test_news_deduplication_is_stable():
    event = _event()
    assert len(deduplicate_news([event, event])) == 1


def test_news_rejects_timezone_naive_publication_time():
    with pytest.raises(ValueError, match="timezone"):
        build_news_features(
            pd.DataFrame({"open_time": pd.date_range(
                "2026-01-01", periods=2, freq="15min", tz="UTC"
            )}),
            [_event(published_at="2026-01-01T00:07:00")],
        )


def test_news_rejects_unsupported_categories():
    with pytest.raises(ValueError, match="Unsupported news category"):
        deduplicate_news([_event(category="moon")])


def test_event_study_uses_only_forward_returns():
    candles = pd.DataFrame({
        "open_time": pd.date_range("2026-01-01", periods=100, freq="15min", tz="UTC"),
        "close": [100.0 + i for i in range(100)],
    })
    result = event_study(candles, [_event()])[0]
    assert result["available_candle_index"] == 0
    assert result["return_1h"] == pytest.approx(104 / 100 - 1)
    assert result["return_4h"] == pytest.approx(116 / 100 - 1)
    assert result["return_24h"] is None
}
