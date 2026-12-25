"""Versioned, paper-only research run orchestration."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

from .config import load_config
from .data import download_multi_timeframe
from .training import train_experiment


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _history_coverage(candles, requested_days: int) -> dict:
    """Describe actual archive coverage; never imply missing history was downloaded."""
    start = pd.to_datetime(candles["open_time"].iloc[0], utc=True)
    end = pd.to_datetime(candles["open_time"].iloc[-1], utc=True)
    actual_days = max(0.0, (end - start).total_seconds() / 86400)
    ratio = min(1.0, actual_days / requested_days) if requested_days > 0 else 0.0
    complete = ratio >= 0.95
    return {
        "requested_days": int(requested_days),
        "actual_days": round(actual_days, 3),
        "coverage_ratio": round(ratio, 4),
        "status": "complete" if complete else "partial",
        "warning": None if complete else (
            "Exchange history contains less data than requested; "
            "results must not be described as a full requested-period study."
        ),
    }


def run_research(days: int = 190, data_dir: str = "data",
                 runs_dir: str = "artifacts/runs",
                 config_path: str = "configs/default.yaml",
                 source: str = "okx", seed: int | None = None) -> dict:
    """Download closed GRAMUSDT 15m candles and create an immutable run folder."""
    if source != "okx":
        raise ValueError("NEUROGRAM research is locked to the OKX GRAM-USDT-SWAP market")
    cfg = load_config(config_path)
    if cfg["market"]["symbol"] != "GRAMUSDT" or cfg["market"]["interval"] != "15m":
        raise ValueError("NEUROGRAM research is locked to GRAMUSDT 15m")
    if cfg["evaluation"]["paper_only"] is not True:
        raise ValueError("Research automation is paper-only")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)
                             or seed < 0 or seed > 2_147_483_647):
        raise ValueError("seed must be an integer between 0 and 2147483647")
    if seed is not None:
        cfg["training"]["seed"] = seed

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"gramusdt-15m-{source}-{stamp}"
    root = Path(runs_dir) / run_id
    root.mkdir(parents=True, exist_ok=False)
    market_data_root = root / "market_data"
    market_data_root.mkdir(parents=True, exist_ok=False)

    try:
        # Store the exact effective config so a seed-specific run is reproducible.
        effective_config_path = root / "effective_config.yaml"
        effective_config_path.write_text(
            yaml.safe_dump(cfg, sort_keys=True), encoding="utf-8"
        )
        print(f"Research {run_id}: downloading {days} days of OKX GRAM-USDT-SWAP history", flush=True)
        timeframe_candles = download_multi_timeframe(days=days, source=source)
        candles = timeframe_candles["15m"]
        print("Research: all timeframes downloaded; writing immutable market-data files", flush=True)
        if len(candles) < 1000:
            raise ValueError("Downloaded history has fewer than 1,000 closed candles")
        data_files = {}
        for interval, frame in timeframe_candles.items():
            data_path = market_data_root / f"{interval}.csv"
            frame.to_csv(data_path, index=False)
            data_files[interval] = {
                "path": f"market_data/{interval}.csv",
                "sha256": _sha256(data_path),
                "candle_count": int(len(frame)),
            }
        candles_path = market_data_root / "15m.csv"
        print(f"Research: starting model training on {len(candles)} closed 15m candles", flush=True)
        result = train_experiment(
            str(candles_path), str(effective_config_path), str(root),
            multi_timeframe_candles=timeframe_candles,
        )
        print("Research: model training and evaluation completed; writing reports", flush=True)
        history_coverage = _history_coverage(candles, days)
        result["history_coverage"] = history_coverage
        result["data_source"] = source
        (root / "experiment.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        manifest = {
            "run_id": run_id,
            "created_at": datetime.now(UTC).isoformat(),
            "symbol": "GRAMUSDT",
            "interval": "15m",
            "data_source": source,
            "source_instrument": "GRAM-USDT-SWAP",
            "history_days_requested": days,
            "candle_count": len(candles),
            "data_sha256": data_files["15m"]["sha256"],
            "data_retained": True,
            "data_files": data_files,
            "candle_start": candles["open_time"].iloc[0].isoformat(),
            "candle_end": candles["open_time"].iloc[-1].isoformat(),
            "history_coverage": history_coverage,
            "timeframes": {interval: {
                "candle_count": int(len(frame)),
                "candle_start": frame["open_time"].iloc[0].isoformat(),
                "candle_end": frame["open_time"].iloc[-1].isoformat(),
                "data_sha256": data_files[interval]["sha256"],
                "data_file": data_files[interval]["path"],
                "coverage": _history_coverage(frame, days),
            } for interval, frame in timeframe_candles.items()},
            "config_sha256": _sha256(Path(config_path)),
            "effective_config_sha256": _sha256(effective_config_path),
            "training_seed": int(cfg["training"]["seed"]),
            "git_sha": os.getenv("GITHUB_SHA"),
            "paper_only": True,
            "champion_activated": False,
            "validation": result["validation"],
            "test": result["test"],
            "model_file": "model.pt",
            "report_file": "experiment.json",
            "effective_config_file": "effective_config.yaml",
        }
        (root / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        print(f"Research {run_id}: completed; Champion remains inactive", flush=True)
        return manifest
    except Exception:
        (root / "FAILED").write_text("Research run failed; inspect workflow logs.\n",
                                    encoding="utf-8")
        raise
