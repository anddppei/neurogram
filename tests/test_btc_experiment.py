import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from neurogram.btc_context import build_btc_context_features
from neurogram.btc_experiment import run_btc_context_comparison


def _write_snapshot(root, rows=3000):
    times = pd.date_range("2026-01-01", periods=rows, freq="15min", tz="UTC")
    rng = np.random.default_rng(2026)
    gram_close = 1.5 * np.exp(np.cumsum(rng.normal(0, 0.002, rows)))
    btc_close = 60000 * np.exp(np.cumsum(rng.normal(0, 0.0015, rows)))

    def candles(close, volume):
        return pd.DataFrame({
            "open_time": times,
            "open": close * (1 - 0.0002),
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": volume,
            "quote_volume": close * volume,
        })

    gram = candles(gram_close, rng.uniform(100, 1000, rows))
    btc = candles(btc_close, rng.uniform(1, 10, rows))
    features = build_btc_context_features(gram, btc)
    files = {
        "gram_15m.csv": gram,
        "btc_15m.csv": btc,
        "btc_context_features.csv": features,
    }
    hashes = {}
    for name, frame in files.items():
        path = root / name
        frame.to_csv(path, index=False)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "symbol": "GRAMUSDT",
        "target_instrument": "GRAM-USDT-SWAP",
        "context_instrument": "BTC-USDT-SWAP",
        "interval": "15m",
        "source": "OKX",
        "requested_days": 32,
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


def test_btc_context_comparison_uses_only_original_train_partition(tmp_path, monkeypatch):
    import neurogram.btc_experiment as experiment

    dataset = tmp_path / "dataset"
    dataset.mkdir()
    _write_snapshot(dataset)

    calls = []

    def fake_walk_forward(x_raw, y, closes, train_end, seq_len, horizon,
                          cfg, fee, slippage, feature_names):
        calls.append({
            "rows": len(x_raw),
            "columns": x_raw.shape[1],
            "train_end": train_end,
            "last_close": float(closes[-1]),
            "features": list(feature_names),
            "seed": cfg["training"]["seed"],
            "threshold": cfg["evaluation"]["probability_threshold"],
        })
        paper = {
            "trades": 20, "win_rate": 0.55, "net_return": 0.01,
            "profit_factor": 1.1, "max_drawdown": 0.03,
        }
        fold = {
            "gru": {"paper_fixed_threshold": paper},
            "logistic_baseline": {"paper_fixed_threshold": paper},
        }
        return {"status": "completed", "fold_count": 3, "folds": [fold, fold, fold]}

    monkeypatch.setattr(experiment, "_run_walk_forward_research", fake_walk_forward)
    result = run_btc_context_comparison(
        dataset_dir=str(dataset), output_dir=str(tmp_path / "out"), seed=17,
    )

    assert len(calls) == 2
    assert calls[0]["rows"] == calls[1]["rows"]
    assert calls[0]["rows"] < int(3000 * 0.70)
    assert calls[0]["train_end"] == calls[0]["rows"]
    assert calls[0]["columns"] == 17
    assert calls[1]["columns"] == 33
    assert calls[0]["seed"] == calls[1]["seed"] == 17
    assert calls[0]["threshold"] == calls[1]["threshold"] == 0.60
    assert result["historical_holdout_accessed"] is False
    assert result["original_validation_and_holdout_excluded_before_feature_engineering"] is True
    assert result["protocol"]["baseline_feature_count"] == 17
    assert result["protocol"]["enhanced_feature_count"] == 33


def test_btc_context_comparison_rejects_modified_snapshot_file(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    _write_snapshot(dataset)
    with (dataset / "btc_15m.csv").open("a", encoding="utf-8") as handle:
        handle.write("\\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        run_btc_context_comparison(
            dataset_dir=str(dataset), output_dir=str(tmp_path / "out"),
        )
