"""Causal BTC regime filter diagnostics for GRAMUSDT paper research only.

This module does not train or alter the GRU model. It tests a pre-registered,
fixed BTC stress gate against a non-overlapping hourly GRAM long-exposure
diagnostic, using only the original first 70% training partition.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config


BTC_SHOCK_1H = -0.01
BTC_SHOCK_4H = -0.02
VOL_LOOKBACK_BARS = 30 * 96
VOL_MIN_HISTORY_BARS = 7 * 96
VOL_PERCENTILE = 0.90
HORIZON_BARS = 4


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_btc_regime_signals(gram: pd.DataFrame, btc: pd.DataFrame) -> pd.DataFrame:
    """Build fixed, causal BTC stress signals aligned one-to-one to GRAM bars.

    Signals at row t use only closed BTC candles through row t. The volatility
    threshold is shifted by one row, so the current volatility observation
    cannot influence its own threshold.
    """
    required_gram = {"open_time", "open", "close"}
    required_btc = {"open_time", "close"}
    if not required_gram.issubset(gram.columns) or not required_btc.issubset(btc.columns):
        raise ValueError("GRAM and BTC inputs require open_time and close columns")
    g = gram[["open_time", "open", "close"]].copy()
    b = btc[["open_time", "close"]].copy()
    g["open_time"] = pd.to_datetime(g["open_time"], utc=True)
    b["open_time"] = pd.to_datetime(b["open_time"], utc=True)
    if g["open_time"].duplicated().any() or b["open_time"].duplicated().any():
        raise ValueError("Candle timestamps must be unique")
    if not g["open_time"].is_monotonic_increasing or not b["open_time"].is_monotonic_increasing:
        raise ValueError("Candle timestamps must be chronological")
    if len(g) != len(b) or not g["open_time"].equals(b["open_time"]):
        raise ValueError("GRAM and BTC candles must have exact one-to-one timestamp alignment")
    if len(g) > 1 and not g["open_time"].diff().iloc[1:].eq(pd.Timedelta(minutes=15)).all():
        raise ValueError("Paired candles must be contiguous 15m bars")

    g_open = pd.to_numeric(g["open"], errors="coerce")
    g_close = pd.to_numeric(g["close"], errors="coerce")
    b_close = pd.to_numeric(b["close"], errors="coerce")
    if (g_close.dropna() <= 0).any() or (b_close.dropna() <= 0).any():
        raise ValueError("Candle close prices must be positive")

    btc_ret_1 = b_close.pct_change(fill_method=None)
    btc_ret_4 = b_close.pct_change(4, fill_method=None)
    btc_ret_16 = b_close.pct_change(16, fill_method=None)
    btc_vol_20 = btc_ret_1.rolling(20, min_periods=20).std()
    # The one-bar shift makes this a strictly historical percentile threshold.
    vol_threshold = (
        btc_vol_20.rolling(VOL_LOOKBACK_BARS, min_periods=VOL_MIN_HISTORY_BARS)
        .quantile(VOL_PERCENTILE)
        .shift(1)
    )
    downside_shock = (btc_ret_4 <= BTC_SHOCK_1H) | (btc_ret_16 <= BTC_SHOCK_4H)
    volatility_stress = btc_vol_20 > vol_threshold
    valid = (
        g_open.notna() & g_close.notna() & b_close.notna() & btc_ret_4.notna()
        & btc_ret_16.notna() & btc_vol_20.notna() & vol_threshold.notna()
    )
    return pd.DataFrame({
        "open_time": g["open_time"],
        "btc_return_1h": btc_ret_4,
        "btc_return_4h": btc_ret_16,
        "btc_volatility_20": btc_vol_20,
        "btc_volatility_threshold_90p": vol_threshold,
        "btc_downside_shock": downside_shock.fillna(False).astype(bool),
        "btc_volatility_stress": volatility_stress.fillna(False).astype(bool),
        "btc_stress": (downside_shock | volatility_stress).fillna(False).astype(bool),
        "valid": valid.astype(bool),
        "gram_close": g_close,
        "gram_next_open": g_open.shift(-1),
    })


def _trade_metrics(net_returns: np.ndarray) -> dict:
    values = np.asarray(net_returns, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {
            "trades": 0, "win_rate": None, "mean_net_return": None,
            "median_net_return": None, "sum_net_return": 0.0,
            "compounded_net_return": 0.0, "max_drawdown": 0.0,
        }
    equity = np.cumprod(1.0 + values)
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    drawdown = equity / peaks - 1.0
    return {
        "trades": int(len(values)),
        "win_rate": float(np.mean(values > 0)),
        "mean_net_return": float(np.mean(values)),
        "median_net_return": float(np.median(values)),
        "sum_net_return": float(np.sum(values)),
        "compounded_net_return": float(equity[-1] - 1.0),
        "max_drawdown": float(abs(min(0.0, np.min(drawdown)))),
    }


def _event_metrics(forward_returns: pd.Series, mask: pd.Series) -> dict:
    sample = forward_returns.loc[mask].dropna().to_numpy(dtype=float)
    if not len(sample):
        return {"observations": 0, "mean_forward_return": None,
                "median_forward_return": None, "downside_rate": None,
                "p05_forward_return": None}
    return {
        "observations": int(len(sample)),
        "mean_forward_return": float(np.mean(sample)),
        "median_forward_return": float(np.median(sample)),
        "downside_rate": float(np.mean(sample < 0)),
        "p05_forward_return": float(np.quantile(sample, 0.05)),
    }


def _fold_metrics(decisions: pd.DataFrame, cost: float) -> list[dict]:
    folds = []
    chunks = np.array_split(np.arange(len(decisions)), 3)
    for fold_number, indices in enumerate(chunks, start=1):
        part = decisions.iloc[indices]
        all_net = part["gross_forward_return"].to_numpy(dtype=float) - cost
        allowed = part.loc[~part["btc_stress"], "gross_forward_return"].to_numpy(dtype=float) - cost
        folds.append({
            "fold": fold_number,
            "decision_bars": int(len(part)),
            "stress_bars": int(part["btc_stress"].sum()),
            "always_long": _trade_metrics(all_net),
            "btc_stress_gated_long": _trade_metrics(allowed),
        })
    return folds


def run_btc_regime_study(
    dataset_dir: str = "artifacts/datasets/gram-btc-context",
    output_dir: str = "artifacts/btc-regime-study",
    config_path: str = "configs/default.yaml",
) -> dict:
    """Evaluate a fixed BTC stress filter on pre-holdout GRAMUSDT observations."""
    root = Path(dataset_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("BTC context dataset manifest is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    identity_ok = (
        manifest.get("symbol") == "GRAMUSDT"
        and manifest.get("target_instrument") == "GRAM-USDT-SWAP"
        and manifest.get("context_instrument") == "BTC-USDT-SWAP"
        and manifest.get("interval") == "15m"
        and manifest.get("source") == "OKX"
        and manifest.get("research_only") is True
        and manifest.get("btc_is_traded") is False
        and manifest.get("real_orders_enabled") is False
        and manifest.get("holdout_accessed") is False
    )
    if not identity_ok:
        raise ValueError("Dataset identity or research-only safety flags do not match")
    for filename in ("gram_15m.csv", "btc_15m.csv"):
        path = root / filename
        expected = manifest.get("files_sha256", {}).get(filename)
        if not path.is_file() or not expected or _sha256(path) != expected:
            raise ValueError(f"Dataset missing or checksum mismatch: {filename}")

    cfg = load_config(config_path)
    if cfg["market"]["symbol"] != "GRAMUSDT" or cfg["market"]["interval"] != "15m":
        raise ValueError("Regime study is locked to GRAMUSDT 15m")
    if cfg["evaluation"]["paper_only"] is not True:
        raise ValueError("Regime study must remain paper-only")
    if not cfg["evaluation"].get("historical_holdout_consumed", False):
        raise ValueError("Consumed-holdout protection flag is required")

    gram_all = pd.read_csv(root / "gram_15m.csv", parse_dates=["open_time"])
    btc_all = pd.read_csv(root / "btc_15m.csv", parse_dates=["open_time"])
    if len(gram_all) != len(btc_all) or len(gram_all) != int(manifest.get("exact_timestamp_matches", -1)):
        raise ValueError("Paired dataset row counts do not match the manifest")
    # Cut the source candles before calculating any features or forward labels.
    pre_holdout_end = int(len(gram_all) * float(cfg["training"]["train_fraction"]))
    if pre_holdout_end < 4000:
        raise ValueError("Insufficient pre-holdout rows for BTC regime study")
    gram = gram_all.iloc[:pre_holdout_end].reset_index(drop=True)
    btc = btc_all.iloc[:pre_holdout_end].reset_index(drop=True)
    if not pd.to_datetime(gram["open_time"], utc=True).equals(
        pd.to_datetime(btc["open_time"], utc=True)
    ):
        raise ValueError("GRAM and BTC timestamps are not exactly aligned")

    signals = build_btc_regime_signals(gram, btc)
    horizon = HORIZON_BARS
    forward_1h = signals["gram_close"].shift(-horizon) / signals["gram_close"] - 1.0
    event_valid = signals["valid"] & forward_1h.notna()
    event_stress = signals.loc[event_valid, "btc_stress"]
    event_returns = forward_1h.loc[event_valid]
    stress_mask = event_stress.astype(bool)
    calm_mask = ~stress_mask

    # A decision is made after candle t closes. Enter at the next 15m open,
    # then exit at the close four bars after the decision candle.
    trade_forward = signals["gram_close"].shift(-horizon) / signals["gram_next_open"] - 1.0
    trade_valid = signals["valid"] & trade_forward.notna()
    # Fixed, non-overlapping hourly decision schedule. No thresholds are fitted.
    decisions = pd.DataFrame({
        "gross_forward_return": trade_forward,
        "btc_stress": signals["btc_stress"],
    }).loc[trade_valid].iloc[::horizon].copy()
    fee = float(cfg["evaluation"]["fee_rate_per_side"])
    slippage = float(cfg["evaluation"]["slippage_rate_per_side"])
    round_trip_cost = 2.0 * (fee + slippage)
    always = _trade_metrics(decisions["gross_forward_return"].to_numpy(dtype=float) - round_trip_cost)
    filtered = _trade_metrics(
        decisions.loc[~decisions["btc_stress"], "gross_forward_return"].to_numpy(dtype=float)
        - round_trip_cost
    )
    folds = _fold_metrics(decisions, round_trip_cost)

    report = {
        "schema_version": 1,
        "experiment": "fixed_btc_regime_filter_for_gramusdt",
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
            "snapshot_hashes": manifest["files_sha256"],
            "total_source_rows": int(len(gram_all)),
            "pre_holdout_rows_before_features": int(pre_holdout_end),
            "valid_event_rows": int(event_valid.sum()),
            "first_valid_time": signals.loc[event_valid, "open_time"].iloc[0].isoformat(),
            "last_valid_time": signals.loc[event_valid, "open_time"].iloc[-1].isoformat(),
        },
        "protocol": {
            "signal_timing": "use only closed BTC candle at decision timestamp; enter at next GRAM 15m open and exit at close four bars after the decision candle",
            "downside_shock_rule": "BTC return over 4 bars <= -1.0% OR return over 16 bars <= -2.0%",
            "volatility_stress_rule": "BTC 20-bar return volatility above prior-only rolling 30-day 90th percentile; minimum 7 days history",
            "combined_gate": "abstain from GRAM long exposure when downside shock OR volatility stress is true",
            "fixed_thresholds": {
                "btc_1h_return": BTC_SHOCK_1H,
                "btc_4h_return": BTC_SHOCK_4H,
                "volatility_percentile": VOL_PERCENTILE,
                "volatility_lookback_bars": VOL_LOOKBACK_BARS,
                "volatility_min_history_bars": VOL_MIN_HISTORY_BARS,
            },
            "trade_horizon_bars": horizon,
            "decision_schedule": "non-overlapping every 4 bars (1 hour)",
            "round_trip_cost_fraction": round_trip_cost,
            "threshold_tuning": False,
            "model_training": False,
            "test_or_holdout_evaluation": False,
            "strategy_scope": "diagnostic long-only exposure gate, not a GRU signal backtest",
        },
        "event_study": {
            "btc_stress": _event_metrics(event_returns, stress_mask),
            "btc_calm": _event_metrics(event_returns, calm_mask),
            "stress_coverage": float(stress_mask.mean()) if len(stress_mask) else None,
        },
        "non_overlapping_hourly_paper_diagnostic": {
            "decision_bars": int(len(decisions)),
            "stress_abstentions": int(decisions["btc_stress"].sum()),
            "stress_abstention_rate": float(decisions["btc_stress"].mean()) if len(decisions) else None,
            "always_long": always,
            "btc_stress_gated_long": filtered,
            "chronological_folds": folds,
        },
        "interpretation": (
            "Research diagnostic only. This compares a fixed BTC stress abstention gate with "
            "an always-long, non-overlapping GRAM one-hour exposure baseline. It does not "
            "evaluate or modify GRU forecasts. Internal folds are not independent OOS evidence; "
            "no promotion or live trading is authorized."
        ),
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "btc_regime_study.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "regime_manifest.json").write_text(json.dumps({
        "report": report_path.name,
        "report_sha256": _sha256(report_path),
        "paper_only": True,
        "btc_is_traded": False,
        "real_orders_enabled": False,
        "champion_activated": False,
        "historical_holdout_accessed": False,
    }, indent=2), encoding="utf-8")
    return report
