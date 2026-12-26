"""Paired, pre-holdout GRAM-only vs GRAM+BTC GRU-16 research experiment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .dataset import make_labels
from .fusion import build_fusion_features
from .training import _feature_variant_columns, _run_walk_forward_research


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fold_summary(result: dict) -> dict:
    folds = result.get("folds", [])
    out = {}
    for model_key in ("gru", "logistic_baseline"):
        metrics = [fold[model_key]["paper_fixed_threshold"] for fold in folds]
        if not metrics:
            out[model_key] = {"folds": 0}
            continue
        out[model_key] = {
            "folds": len(metrics),
            "positive_net_return_folds": sum(item["net_return"] > 0 for item in metrics),
            "median_net_return": float(np.median([item["net_return"] for item in metrics])),
            "mean_net_return": float(np.mean([item["net_return"] for item in metrics])),
            "median_profit_factor": float(np.median([item["profit_factor"] for item in metrics])),
            "median_max_drawdown": float(np.median([item["max_drawdown"] for item in metrics])),
            "total_trades": int(sum(item["trades"] for item in metrics)),
        }
    return out


def run_btc_context_comparison(
    dataset_dir: str = "artifacts/datasets/gram-btc-context",
    output_dir: str = "artifacts/btc-context-comparison",
    config_path: str = "configs/default.yaml",
    seed: int = 42,
) -> dict:
    """Compare identical GRU-16 experiments using only the original train partition.

    The original validation and consumed historical holdout partitions are excluded
    before feature construction, label generation, scaling, and model fitting.
    BTC is an exogenous feature source; GRAMUSDT remains the only target instrument.
    """
    root = Path(dataset_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("BTC context dataset manifest is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_identity = (
        manifest.get("symbol") == "GRAMUSDT"
        and manifest.get("target_instrument") == "GRAM-USDT-SWAP"
        and manifest.get("context_instrument") == "BTC-USDT-SWAP"
        and manifest.get("interval") == "15m"
        and manifest.get("source") == "OKX"
        and manifest.get("research_only") is True
        and manifest.get("btc_is_traded") is False
        and manifest.get("real_orders_enabled") is False
        and manifest.get("model_training_performed") is False
        and manifest.get("holdout_accessed") is False
    )
    if not expected_identity:
        raise ValueError("Dataset identity or research-only safety flags do not match")
    required_files = ("gram_15m.csv", "btc_15m.csv", "btc_context_features.csv")
    for filename in required_files:
        path = root / filename
        if not path.is_file():
            raise ValueError(f"Dataset file is missing: {filename}")
        expected_hash = manifest.get("files_sha256", {}).get(filename)
        if not expected_hash or _sha256(path) != expected_hash:
            raise ValueError(f"Dataset checksum mismatch: {filename}")

    gram = pd.read_csv(root / "gram_15m.csv", parse_dates=["open_time"])
    btc = pd.read_csv(root / "btc_15m.csv", parse_dates=["open_time"])
    btc_features = pd.read_csv(root / "btc_context_features.csv")
    if len(gram) != len(btc) or len(gram) != len(btc_features):
        raise ValueError("Paired dataset row counts do not match")
    gram_times = pd.to_datetime(gram["open_time"], utc=True)
    btc_times = pd.to_datetime(btc["open_time"], utc=True)
    if not gram_times.equals(btc_times):
        raise ValueError("GRAM and BTC timestamps are not exactly aligned")
    if len(gram) != int(manifest.get("exact_timestamp_matches", -1)):
        raise ValueError("Dataset timestamp count differs from manifest")
    if len(gram) < 2000 or not gram_times.is_monotonic_increasing or gram_times.duplicated().any():
        raise ValueError("Paired dataset is too short or not strictly chronological")
    if not gram_times.diff().iloc[1:].eq(pd.Timedelta(minutes=15)).all():
        raise ValueError("GRAM dataset contains a missing or irregular 15m bar")

    cfg = load_config(config_path)
    if cfg["market"]["symbol"] != "GRAMUSDT" or cfg["market"]["interval"] != "15m":
        raise ValueError("Experiment is locked to GRAMUSDT 15m")
    if cfg["evaluation"]["paper_only"] is not True:
        raise ValueError("Research experiment must remain paper-only")
    if not cfg["evaluation"].get("historical_holdout_consumed", False):
        raise ValueError("This experiment requires the consumed-holdout protection flag")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2_147_483_647:
        raise ValueError("seed must be an integer from 0 to 2147483647")

    # Exclude the original validation and historical holdout partitions up front.
    pre_holdout_end = int(len(gram) * float(cfg["training"]["train_fraction"]))
    if pre_holdout_end < 1500:
        raise ValueError("Insufficient pre-holdout rows for a walk-forward comparison")
    gram = gram.iloc[:pre_holdout_end].reset_index(drop=True)
    btc_features = btc_features.iloc[:pre_holdout_end].reset_index(drop=True)
    gram_times = gram_times.iloc[:pre_holdout_end].reset_index(drop=True)

    base_all = build_fusion_features(gram, news_events=[])
    base_names = _feature_variant_columns(list(base_all.columns))["base_15m"]
    if len(base_names) != 17:
        raise ValueError(f"Expected 17 frozen GRAM 15m features, found {len(base_names)}")
    if btc_features.shape[1] != 16:
        raise ValueError(f"Expected 16 pre-registered BTC context features, found {btc_features.shape[1]}")
    if list(btc_features.columns) != [
        "btc_return_1", "btc_return_4", "btc_return_16", "btc_volatility_20",
        "btc_volume_change", "btc_drawdown_96", "btc_return_1_lag_1",
        "btc_return_1_lag_2", "btc_return_1_lag_3", "btc_return_1_lag_4",
        "btc_gram_corr_4", "btc_gram_beta_4", "btc_gram_corr_16",
        "btc_gram_beta_16", "btc_gram_corr_96", "btc_gram_beta_96",
    ]:
        raise ValueError("BTC context feature schema differs from the pre-registered schema")

    base = base_all.loc[:, base_names].replace([np.inf, -np.inf], np.nan).ffill()
    context = btc_features.replace([np.inf, -np.inf], np.nan).ffill()
    if not base.index.equals(context.index):
        raise ValueError("GRAM and BTC feature indices do not match")
    combined = pd.concat([base, context], axis=1)
    valid = combined.notna().all(axis=1)
    if not valid.any():
        raise ValueError("No complete paired feature rows")
    first_valid = int(np.flatnonzero(valid.to_numpy())[0])
    combined = combined.iloc[first_valid:].reset_index(drop=True)
    gram = gram.iloc[first_valid:].reset_index(drop=True)
    gram_times = gram_times.iloc[first_valid:].reset_index(drop=True)
    if combined.isna().any().any() or not np.isfinite(combined.to_numpy(dtype=float)).all():
        raise ValueError("Feature matrix contains missing or non-finite rows after warm-up")

    horizon = int(cfg["labels"]["horizon_bars"])
    fee = float(cfg["evaluation"]["fee_rate_per_side"])
    slippage = float(cfg["evaluation"]["slippage_rate_per_side"])
    labels = make_labels(
        gram, horizon,
        float(cfg["labels"]["neutral_band"]),
        fee, slippage,
        float(cfg["labels"].get("min_net_edge", 0.0)),
    )
    y = labels.to_numpy(dtype=np.float32)
    closes = gram["close"].to_numpy(dtype=float)
    seq_len = int(cfg["training"]["sequence_length"])
    if len(combined) <= seq_len + horizon + 1000:
        raise ValueError("Insufficient pre-holdout data after feature warm-up")

    # Fixed compact GRU-16 settings, identical seed, folds, labels, and threshold.
    experiment_cfg = json.loads(json.dumps(cfg))
    experiment_cfg["training"].update({
        "hidden_size": 16,
        "model_dropout": 0.35,
        "weight_decay": 0.05,
        "seed": seed,
        "logistic_c": 0.1,
    })
    experiment_cfg["training"]["walk_forward_splits"] = 3
    experiment_cfg["evaluation"]["probability_threshold"] = 0.60

    x_gram = combined.loc[:, base_names].to_numpy(dtype=np.float32)
    x_btc = combined.to_numpy(dtype=np.float32)
    train_end = len(combined)
    baseline_result = _run_walk_forward_research(
        x_gram, y, closes, train_end, seq_len, horizon,
        experiment_cfg, fee, slippage, base_names,
    )
    enhanced_result = _run_walk_forward_research(
        x_btc, y, closes, train_end, seq_len, horizon,
        experiment_cfg, fee, slippage, list(combined.columns),
    )
    if baseline_result.get("fold_count") != 3 or enhanced_result.get("fold_count") != 3:
        raise RuntimeError("Comparison did not produce all three pre-registered walk-forward folds")

    output = {
        "schema_version": 1,
        "experiment": "paired_gram_only_vs_gram_plus_btc_gru16",
        "symbol": "GRAMUSDT",
        "interval": "15m",
        "context_instrument": "BTC-USDT-SWAP",
        "paper_only": True,
        "btc_is_traded": False,
        "real_orders_enabled": False,
        "champion_activated": False,
        "historical_holdout_accessed": False,
        "original_validation_and_holdout_excluded_before_feature_engineering": True,
        "data": {
            "source": "OKX",
            "snapshot_manifest": manifest,
            "original_rows": int(len(gram_times) + first_valid),
            "pre_holdout_rows_before_warmup": pre_holdout_end,
            "feature_warmup_rows_excluded": first_valid,
            "rows_used": int(len(combined)),
            "start": gram_times.iloc[0].isoformat(),
            "end": gram_times.iloc[-1].isoformat(),
            "snapshot_hashes": manifest["files_sha256"],
        },
        "protocol": {
            "baseline_features": base_names,
            "btc_context_features": list(btc_features.columns),
            "baseline_feature_count": len(base_names),
            "enhanced_feature_count": len(combined.columns),
            "architecture": "GRAMGRU hidden_size=16, one layer, sequence_length=64",
            "same_seed_for_both": seed,
            "walk_forward_folds": 3,
            "fold_policy": "expanding chronological folds wholly within original first 70 percent; horizon-purged training labels",
            "scaler_policy": "fit on each fold training era only",
            "label_horizon_bars": horizon,
            "fee_rate_per_side": fee,
            "slippage_rate_per_side": slippage,
            "round_trip_cost_fraction": 2 * (fee + slippage),
            "fixed_probability_threshold": 0.60,
            "threshold_tuning": False,
            "test_or_holdout_evaluation": False,
        },
        "baseline_gram_only": {
            "summary": _fold_summary(baseline_result),
            "walk_forward": baseline_result,
        },
        "enhanced_gram_plus_btc": {
            "summary": _fold_summary(enhanced_result),
            "walk_forward": enhanced_result,
        },
        "interpretation": (
            "Research comparison only. Compare paired fold metrics; three folds inside the "
            "original training partition are not an independent out-of-sample deployment test. "
            "No model promotion or live trading is authorized."
        ),
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "btc_context_comparison.json"
    report_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    output["report_sha256"] = _sha256(report_path)
    (out / "comparison_manifest.json").write_text(
        json.dumps({
            "report": report_path.name,
            "report_sha256": output["report_sha256"],
            "paper_only": True,
            "btc_is_traded": False,
            "real_orders_enabled": False,
            "champion_activated": False,
            "historical_holdout_accessed": False,
        }, indent=2), encoding="utf-8"
    )
    return output
