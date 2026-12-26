import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from neurogram.btc_regime import build_btc_regime_signals, run_btc_regime_study


def _candles(times, close):
    return pd.DataFrame({
        "open_time": times,
        "open": close,
        "high": close * 1.001,
        "low": close * 0.999,
        "close": close,
        "volume": 100.0,
        "quote_volume": close * 100.0,
    })


def _write_snapshot(root, rows=6000):
    times = pd.date_range("2026-01-01", periods=rows, freq="15min", tz="UTC")
    rng = np.random.default_rng(20261226)
    gram_close = 1.5 * np.exp(np.cumsum(rng.normal(0, 0.002, rows)))
    btc_close = 60000 * np.exp(np.cumsum(rng.normal(0, 0.0015, rows)))
    gram = _candles(times, gram_close)
    btc = _candles(times, btc_close)
    hashes = {}
    for filename, frame in (("gram_15m.csv", gram), ("btc_15m.csv", btc)):
        path = root / filename
        frame.to_csv(path, index=False)
        hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "symbol": "GRAMUSDT",
        "target_instrument": "GRAM-USDT-SWAP",
        "context_instrument": "BTC-USDT-SWAP",
        "interval": "15m",
        "source": "OKX",
        "requested_days": 63,
        "gram_rows": rows,
        "btc_rows": rows,
        "exact_timestamp_matches": rows,
        "files_sha256": hashes,
        "research_only": True,
        "btc_is_traded": False,
        "real_orders_enabled": False,
        "model_training_performed": False,
        "holdout_accessed": False,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return gram, btc


def test_btc_regime_volatility_threshold_is_strictly_prior_only():
    rows = 1600
    times = pd.date_range("2026-01-01", periods=rows, freq="15min", tz="UTC")
    rng = np.random.default_rng(9)
    btc_close = 60000 * np.exp(np.cumsum(rng.normal(0, 0.001, rows)))
    gram_close = 1.5 * np.exp(np.cumsum(rng.normal(0, 0.002, rows)))
    gram = _candles(times, gram_close)
    btc = _candles(times, btc_close)

    original = build_btc_regime_signals(gram, btc)
    assert original.loc[1000, "gram_next_open"] == pytest.approx(gram.loc[1001, "open"])
    changed_btc = btc.copy()
    changed_btc.loc[1000, "close"] *= 1.15
    changed = build_btc_regime_signals(gram, changed_btc)

    assert original.loc[1000, "btc_volatility_threshold_90p"] == pytest.approx(
        changed.loc[1000, "btc_volatility_threshold_90p"]
    )
    assert original.loc[1000, "btc_volatility_20"] != pytest.approx(
        changed.loc[1000, "btc_volatility_20"]
    )


def test_btc_regime_signals_reject_misaligned_or_gapped_candles():
    times = pd.date_range("2026-01-01", periods=100, freq="15min", tz="UTC")
    close = np.linspace(100, 110, len(times))
    gram = _candles(times, close)
    btc = _candles(times, close * 500)
    btc.loc[50, "open_time"] += pd.Timedelta(minutes=5)
    with pytest.raises(ValueError, match="exact one-to-one"):
        build_btc_regime_signals(gram, btc)


def test_btc_regime_study_uses_only_pre_holdout_and_is_paper_only(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    _write_snapshot(dataset, rows=6000)

    result = run_btc_regime_study(
        dataset_dir=str(dataset), output_dir=str(tmp_path / "out"),
    )

    assert result["symbol"] == "GRAMUSDT"
    assert result["paper_only"] is True
    assert result["btc_is_traded"] is False
    assert result["real_orders_enabled"] is False
    assert result["champion_activated"] is False
    assert result["historical_holdout_accessed"] is False
    assert result["original_validation_and_holdout_excluded_before_feature_engineering"] is True
    assert result["data"]["pre_holdout_rows_before_features"] == 4200
    assert result["data"]["total_source_rows"] == 6000
    assert result["protocol"]["threshold_tuning"] is False
    assert result["protocol"]["model_training"] is False
    diagnostic = result["non_overlapping_hourly_paper_diagnostic"]
    assert diagnostic["decision_bars"] > 100
    assert len(diagnostic["chronological_folds"]) == 3
    assert (tmp_path / "out" / "btc_regime_study.json").is_file()


def test_btc_regime_study_rejects_modified_snapshot(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    _write_snapshot(dataset, rows=6000)
    with (dataset / "btc_15m.csv").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        run_btc_regime_study(dataset_dir=str(dataset), output_dir=str(tmp_path / "out"))
