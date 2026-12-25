"""Versioned, paper-only research run orchestration."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

from .config import load_config
from .data import ALLOWED_INTERVALS, download_multi_timeframe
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



def create_dataset_snapshot(days: int = 190, dataset_dir: str = "artifacts/datasets/gramusdt-15m", source: str = "okx") -> dict:
    """Download once and freeze all OKX GRAMUSDT timeframes with verified hashes."""
    if source != "okx":
        raise ValueError("Dataset snapshots are locked to OKX GRAM-USDT-SWAP")
    if days < 1 or days > 3650:
        raise ValueError("days must be between 1 and 3650")
    # Download and validate before claiming the destination. A network or data
    # validation failure must not leave an empty directory that blocks a retry.
    frames = download_multi_timeframe(days=days, source=source)
    if set(frames) != set(ALLOWED_INTERVALS):
        raise ValueError("Snapshot must contain all seven supported timeframes")
    if len(frames["15m"]) < 1000:
        raise ValueError("Downloaded history has fewer than 1,000 closed candles")
    for interval in ALLOWED_INTERVALS:
        frame = frames[interval]
        if frame.empty or not frame["open_time"].is_monotonic_increasing or frame["open_time"].duplicated().any():
            raise ValueError("Snapshot timeframe is empty or not strictly chronological: " + interval)

    root = Path(dataset_dir)
    root.mkdir(parents=True, exist_ok=False)
    try:
        files = {}
        for interval in ALLOWED_INTERVALS:
            frame = frames[interval]
            path = root / (interval + ".csv")
            frame.to_csv(path, index=False)
            files[interval] = {"path": path.name, "sha256": _sha256(path), "candle_count": int(len(frame)), "start": frame["open_time"].iloc[0].isoformat(), "end": frame["open_time"].iloc[-1].isoformat()}
        combined = "".join(key + ":" + files[key]["sha256"] for key in ALLOWED_INTERVALS)
        manifest = {"schema_version": 1, "created_at": datetime.now(UTC).isoformat(), "symbol": "GRAMUSDT", "interval": "15m", "source": source, "source_instrument": "GRAM-USDT-SWAP", "requested_days": int(days), "files": files, "snapshot_sha256": hashlib.sha256(combined.encode()).hexdigest()}
        (root / "snapshot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest
    except Exception:
        # Remove only the directory created by this invocation; never touch an
        # existing snapshot or a path that this function did not create.
        shutil.rmtree(root)
        raise


def _load_dataset_snapshot(dataset_dir: str, source: str) -> tuple[dict, dict]:
    """Load only a complete, hash-verified GRAMUSDT snapshot."""
    root = Path(dataset_dir)
    manifest_path = root / "snapshot_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("Dataset snapshot manifest is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    valid = (manifest.get("schema_version") == 1 and manifest.get("symbol") == "GRAMUSDT" and manifest.get("interval") == "15m" and manifest.get("source") == source and manifest.get("source_instrument") == "GRAM-USDT-SWAP")
    if not valid:
        raise ValueError("Dataset snapshot identity does not match GRAMUSDT / OKX")
    files = manifest.get("files", {})
    if set(files) != set(ALLOWED_INTERVALS):
        raise ValueError("Dataset snapshot is incomplete: all seven timeframes are required")
    frames = {}
    for interval in ALLOWED_INTERVALS:
        item = files[interval]
        if item.get("path") != interval + ".csv":
            raise ValueError("Unexpected snapshot path for " + interval)
        path = root / (interval + ".csv")
        if not path.is_file() or _sha256(path) != item.get("sha256"):
            raise ValueError("Dataset snapshot hash mismatch for " + interval)
        frame = pd.read_csv(path, parse_dates=["open_time"])
        if len(frame) != item.get("candle_count") or frame.empty:
            raise ValueError("Dataset snapshot row-count mismatch for " + interval)
        if not frame["open_time"].is_monotonic_increasing or frame["open_time"].duplicated().any():
            raise ValueError("Dataset snapshot chronology invalid for " + interval)
        frames[interval] = frame
    combined = "".join(key + ":" + files[key]["sha256"] for key in ALLOWED_INTERVALS)
    if manifest.get("snapshot_sha256") != hashlib.sha256(combined.encode()).hexdigest():
        raise ValueError("Dataset snapshot aggregate hash mismatch")
    return manifest, frames

def run_research(days: int = 190, data_dir: str = "data",
                 runs_dir: str = "artifacts/runs",
                 config_path: str = "configs/default.yaml",
                 source: str = "okx", seed: int | None = None, dataset_dir: str | None = None) -> dict:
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

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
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
        snapshot_manifest = None
        if dataset_dir:
            snapshot_manifest, timeframe_candles = _load_dataset_snapshot(dataset_dir, source)
            if int(snapshot_manifest["requested_days"]) != int(days):
                raise ValueError("Snapshot requested-days value does not match this run")
            print("Research " + run_id + ": using frozen dataset " + snapshot_manifest["snapshot_sha256"], flush=True)
        else:
            print("Research " + run_id + ": downloading " + str(days) + " days of OKX GRAM-USDT-SWAP history", flush=True)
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
            "dataset_snapshot_sha256": snapshot_manifest["snapshot_sha256"] if snapshot_manifest else None,
            "dataset_snapshot_dir": str(Path(dataset_dir)) if dataset_dir else None,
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
