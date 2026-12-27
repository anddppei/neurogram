import json
import os

import pandas as pd
import pytest

from neurogram import research


def test_research_run_is_versioned_and_never_promotes(monkeypatch, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("test-config", encoding="utf-8")
    monkeypatch.setattr(research, "load_config", lambda _path: {
        "market": {"symbol": "GRAMUSDT", "interval": "15m"},
        "training": {"seed": 42},
        "evaluation": {"paper_only": True},
    })
    candles = pd.DataFrame({
        "open_time": pd.date_range("2026-01-01", periods=1000, freq="15min", tz="UTC"),
        "open": [1.0] * 1000, "high": [1.1] * 1000, "low": [0.9] * 1000,
        "close": [1.0] * 1000, "volume": [10.0] * 1000,
    })
    monkeypatch.setattr(research, "download_multi_timeframe", lambda **_kwargs: {
        "15m": candles, "1H": candles.iloc[::4].reset_index(drop=True)
    })

    def fake_train(_data, _config, output, **_kwargs):
        (tmp_path / output / "model.pt").write_bytes(b"model")
        report = {"validation": {"paper": {"trades": 1}},
                  "test": {"paper": {"trades": 1}}}
        (tmp_path / output / "experiment.json").write_text(json.dumps(report))
        return report

    monkeypatch.setattr(research, "train_experiment", fake_train)
    result = research.run_research(
        days=365, data_dir=str(tmp_path / "data"),
        runs_dir=str(tmp_path / "runs"), config_path=str(config),
    )
    run_dir = tmp_path / "runs" / result["run_id"]
    saved = json.loads((run_dir / "run_manifest.json").read_text())
    assert result["symbol"] == "GRAMUSDT"
    assert result["interval"] == "15m"
    assert result["candle_count"] == 1000
    assert result["history_coverage"]["status"] == "partial"
    assert result["history_coverage"]["requested_days"] == 365
    assert result["history_coverage"]["actual_days"] < 11
    saved_report = json.loads((run_dir / "experiment.json").read_text())
    assert saved_report["history_coverage"] == result["history_coverage"]
    assert saved["history_coverage"] == result["history_coverage"]
    assert len(result["data_sha256"]) == 64
    assert result["data_retained"] is True
    assert set(result["data_files"]) == {"15m", "1H"}
    for interval, item in result["data_files"].items():
        saved_data = run_dir / item["path"]
        assert saved_data.exists()
        assert len(item["sha256"]) == 64
        assert item["sha256"] == research._sha256(saved_data)
        expected_frame = candles if interval == "15m" else candles.iloc[::4]
        assert item["candle_count"] == len(expected_frame)
    assert saved["timeframes"]["15m"]["data_file"] == result["data_files"]["15m"]["path"]
    assert result["champion_activated"] is False
    assert saved["git_sha"] == os.getenv("GITHUB_SHA")
    assert (run_dir / "model.pt").exists()
    assert not list((tmp_path / "data").glob("*.csv"))


def test_dataset_snapshot_round_trip_and_hash_validation(monkeypatch, tmp_path):
    from neurogram.data import ALLOWED_INTERVALS

    base = pd.DataFrame({
        "open_time": pd.date_range("2026-01-01", periods=1000, freq="15min", tz="UTC"),
        "open": [1.0] * 1000, "high": [1.1] * 1000, "low": [0.9] * 1000,
        "close": [1.0] * 1000, "volume": [10.0] * 1000,
    })
    frames = {interval: base.copy() for interval in ALLOWED_INTERVALS}
    monkeypatch.setattr(research, "download_multi_timeframe", lambda **_kwargs: frames)
    snapshot_dir = tmp_path / "snapshot"
    manifest = research.create_dataset_snapshot(days=190, dataset_dir=str(snapshot_dir))
    loaded_manifest, loaded = research._load_dataset_snapshot(str(snapshot_dir), "okx")
    assert loaded_manifest["snapshot_sha256"] == manifest["snapshot_sha256"]
    assert set(loaded) == set(ALLOWED_INTERVALS)
    assert all(len(frame) == 1000 for frame in loaded.values())
    with (snapshot_dir / "15m.csv").open("a", encoding="utf-8") as handle:
        handle.write("tampered\\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        research._load_dataset_snapshot(str(snapshot_dir), "okx")


def test_dataset_snapshot_rejects_missing_timeframe(monkeypatch, tmp_path):
    frame = pd.DataFrame({
        "open_time": pd.date_range("2026-01-01", periods=1000, freq="15min", tz="UTC"),
        "open": [1.0] * 1000, "high": [1.1] * 1000, "low": [0.9] * 1000,
        "close": [1.0] * 1000, "volume": [10.0] * 1000,
    })
    monkeypatch.setattr(research, "download_multi_timeframe", lambda **_kwargs: {"15m": frame})
    with pytest.raises(ValueError, match="all seven"):
        research.create_dataset_snapshot(days=190, dataset_dir=str(tmp_path / "bad"))


def test_seed_comparison_summary_reports_validation_metrics_only():
    snapshot = {"snapshot_sha256": "a" * 64}
    results = [
        {
            "run_id": f"run-{seed}",
            "training_seed": seed,
            "dataset_snapshot_sha256": "a" * 64,
            "data_sha256": f"{seed:064x}",
            "effective_config_sha256": f"{seed + 1:064x}",
            "history_coverage": {"status": "complete", "coverage_ratio": 0.99},
            "validation": {
                "classification": {
                    "accuracy": accuracy,
                    "brier_score": brier,
                    "log_loss": 0.69 + seed / 10000,
                },
                "paper": {
                    "trades": 100 + seed,
                    "win_rate": 0.51,
                    "net_return": net_return,
                    "profit_factor": 1.02,
                    "max_drawdown": 0.04,
                },
            },
            "test": {"status": "not_evaluated_consumed"},
            "champion_activated": False,
        }
        for seed, accuracy, brier, net_return in [
            (42, 0.54, 0.25, 0.003),
            (123, 0.52, 0.26, -0.001),
            (2026, 0.56, 0.24, 0.005),
        ]
    ]
    summary = research.build_seed_comparison_summary(snapshot, results, [42, 123, 2026])
    assert summary["snapshot_sha256"] == "a" * 64
    assert summary["metrics_scope"] == "validation_only"
    assert summary["historical_holdout_reused"] is False
    assert summary["champion_activated"] is False
    assert summary["real_orders_enabled"] is False
    assert len(summary["runs"]) == 3
    assert [row["dataset_sha256"] for row in summary["runs"]] == [f"{seed:064x}" for seed in [42, 123, 2026]]
    assert summary["validation_aggregate"]["accuracy"]["median"] == pytest.approx(0.54)
    assert summary["validation_aggregate"]["accuracy"]["minimum"] == pytest.approx(0.52)
    assert summary["validation_aggregate"]["accuracy"]["maximum"] == pytest.approx(0.56)
    assert summary["validation_aggregate"]["brier_score"]["median"] == pytest.approx(0.25)
    assert summary["validation_aggregate"]["validation_net_return"]["median"] == pytest.approx(0.003)
    assert all(row["test_status"] == "not_evaluated_consumed" for row in summary["runs"])


def test_seed_comparison_summary_rejects_mixed_dataset_or_seed_order():
    snapshot = {"snapshot_sha256": "a" * 64}
    result = {
        "training_seed": 42,
        "dataset_snapshot_sha256": "b" * 64,
        "validation": {},
    }
    with pytest.raises(ValueError, match="different dataset"):
        research.build_seed_comparison_summary(snapshot, [result], [42])
    result["dataset_snapshot_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="does not match request"):
        research.build_seed_comparison_summary(snapshot, [result], [123])
