import numpy as np
import pandas as pd
import pytest

from neurogram.btc_context import build_btc_context_features, download_btc_context


def _candles(times, close):
    return pd.DataFrame({
        "open_time": pd.to_datetime(times, utc=True),
        "close": close,
        "volume": np.arange(len(close), dtype=float) + 1,
    })


def test_btc_context_features_align_to_gram_without_forward_fill():
    times = pd.date_range("2026-01-01", periods=110, freq="15min", tz="UTC")
    gram = _candles(times, np.linspace(1.0, 1.2, len(times)))
    btc = _candles(times.delete(50), np.linspace(50000, 52000, len(times) - 1))
    features = build_btc_context_features(gram, btc)
    assert len(features) == len(gram)
    assert features.loc[50, "btc_return_1"] != features.loc[50, "btc_return_1"]
    assert features.loc[51, "btc_return_1"] != features.loc[51, "btc_return_1"]
    assert features.loc[52, "btc_return_1"] == pytest.approx(
        btc["close"].pct_change().iloc[51]
    )
    assert "btc_return_1_lag_1" in features
    assert "btc_gram_corr_96" in features


def test_btc_context_rejects_duplicate_timestamps():
    times = pd.date_range("2026-01-01", periods=3, freq="15min", tz="UTC")
    gram = _candles(times, [1.0, 1.1, 1.2])
    btc = _candles([times[0], times[0], times[2]], [50000, 50100, 50200])
    with pytest.raises(ValueError, match="unique"):
        build_btc_context_features(gram, btc)


def test_btc_context_rejects_invalid_price_or_volume():
    times = pd.date_range("2026-01-01", periods=3, freq="15min", tz="UTC")
    gram = _candles(times, [1.0, 1.1, 1.2])
    btc = _candles(times, [50000, 0, 50200])
    with pytest.raises(ValueError, match="positive"):
        build_btc_context_features(gram, btc)


def test_btc_download_is_locked_to_15m():
    with pytest.raises(ValueError, match="15m"):
        download_btc_context(days=10, interval="1h")


def test_btc_context_rejects_non_contiguous_gram_bars():
    times = pd.date_range("2026-01-01", periods=4, freq="15min", tz="UTC")
    gram = _candles(times.delete(2), [1.0, 1.1, 1.2])
    btc = _candles(times, [50000, 50100, 50200, 50300])
    with pytest.raises(ValueError, match="contiguous 15m"):
        build_btc_context_features(gram, btc)


def test_btc_context_snapshot_writes_hash_manifest(monkeypatch, tmp_path):
    import json
    from hashlib import sha256

    import neurogram.btc_context as module

    times = pd.date_range("2026-01-01", periods=110, freq="15min", tz="UTC")
    gram = _candles(times, np.linspace(1.0, 1.2, len(times)))
    btc = _candles(times, np.linspace(50000, 52000, len(times)))
    monkeypatch.setattr(module, "download_klines", lambda **kwargs: gram)
    monkeypatch.setattr(module, "download_btc_context", lambda **kwargs: btc)
    manifest = module.create_btc_context_snapshot(days=1, output_dir=str(tmp_path))
    saved = json.loads((tmp_path / "manifest.json").read_text())
    assert saved["symbol"] == "GRAMUSDT"
    assert saved["context_instrument"] == "BTC-USDT-SWAP"
    assert saved["model_training_performed"] is False
    assert saved["real_orders_enabled"] is False
    for filename, digest in manifest["files_sha256"].items():
        assert sha256((tmp_path / filename).read_bytes()).hexdigest() == digest
