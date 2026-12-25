"""Append-only, hash-chained decision journal for GRAMUSDT paper research."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64
ACTIONS = {"short", "flat", "long", "abstain"}
_FORBIDDEN_KEY = re.compile(r"(api.?key|secret|password|private.?key|access.?token)", re.I)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _reject_secrets(value: Any, path: str = "payload") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if _FORBIDDEN_KEY.search(str(key)):
                raise ValueError(f"secret-like field is not allowed in journal: {path}.{key}")
            _reject_secrets(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_secrets(child, f"{path}[{index}]")


def _event_hash(event: dict[str, Any]) -> str:
    unsigned = {key: value for key, value in event.items() if key != "event_hash"}
    return hashlib.sha256(_canonical(unsigned).encode("utf-8")).hexdigest()


def _connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS decision_events (
            sequence INTEGER PRIMARY KEY AUTOINCREMENT,
            event_json TEXT NOT NULL,
            event_hash TEXT NOT NULL UNIQUE
        );
        CREATE TRIGGER IF NOT EXISTS decision_events_no_update
        BEFORE UPDATE ON decision_events BEGIN
            SELECT RAISE(ABORT, 'decision journal is append-only');
        END;
        CREATE TRIGGER IF NOT EXISTS decision_events_no_delete
        BEFORE DELETE ON decision_events BEGIN
            SELECT RAISE(ABORT, 'decision journal is append-only');
        END;
        """
    )
    return connection


def append_decision(
    db_path: str | Path,
    *,
    candle_close_time: str,
    model_name: str,
    model_version: str,
    model_sha256: str,
    input_snapshot: dict[str, Any],
    proposed_action: str,
    agent_outputs: dict[str, Any],
    risk_check: dict[str, Any],
    final_action: str,
    explanation: str = "",
) -> dict[str, Any]:
    """Append one paper decision; this module has no exchange or order interface."""
    if proposed_action not in ACTIONS or final_action not in ACTIONS:
        raise ValueError(f"actions must be one of {sorted(ACTIONS)}")
    if not all(isinstance(item, dict) for item in (input_snapshot, agent_outputs, risk_check)):
        raise ValueError("input_snapshot, agent_outputs and risk_check must be objects")
    if not all(isinstance(item, str) and item.strip() for item in
               (candle_close_time, model_name, model_version, model_sha256)):
        raise ValueError("candle time and model identity fields must be non-empty strings")
    if not isinstance(explanation, str):
        raise ValueError("explanation must be a string")
    payload = {
        "schema_version": 1,
        "event_id": str(uuid.uuid4()),
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "symbol": "GRAMUSDT",
        "interval": "15m",
        "candle_close_time": candle_close_time,
        "model": {
            "name": model_name,
            "version": model_version,
            "sha256": model_sha256,
        },
        "input_snapshot": input_snapshot,
        "input_sha256": hashlib.sha256(_canonical(input_snapshot).encode("utf-8")).hexdigest(),
        "proposed_action": proposed_action,
        "agent_outputs": agent_outputs,
        "risk_check": risk_check,
        "final_action": final_action,
        "explanation": explanation,
        "execution_mode": "paper_observation_only",
        "real_orders_enabled": False,
    }
    _reject_secrets(payload)
    connection = _connect(db_path)
    try:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT event_hash FROM decision_events ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        payload["previous_hash"] = row["event_hash"] if row else GENESIS_HASH
        payload["event_hash"] = _event_hash(payload)
        connection.execute(
            "INSERT INTO decision_events(event_json, event_hash) VALUES (?, ?)",
            (_canonical(payload), payload["event_hash"]),
        )
        connection.commit()
        return payload
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def verify_journal(db_path: str | Path) -> dict[str, Any]:
    """Verify event hashes, input snapshot hashes, and the complete previous-hash chain."""
    if not Path(db_path).is_file():
        return {"valid": False, "checked": 0, "reason": "journal_not_found"}
    connection = _connect(db_path)
    try:
        rows = connection.execute(
            "SELECT sequence, event_json, event_hash FROM decision_events ORDER BY sequence"
        ).fetchall()
    finally:
        connection.close()
    previous = GENESIS_HASH
    for row in rows:
        event = json.loads(row["event_json"])
        if event.get("symbol") != "GRAMUSDT" or event.get("interval") != "15m":
            return {"valid": False, "checked": row["sequence"], "reason": "scope_mismatch"}
        if event.get("previous_hash") != previous:
            return {"valid": False, "checked": row["sequence"], "reason": "chain_mismatch"}
        expected_input = hashlib.sha256(
            _canonical(event.get("input_snapshot")).encode("utf-8")
        ).hexdigest()
        if event.get("input_sha256") != expected_input:
            return {"valid": False, "checked": row["sequence"], "reason": "input_hash_mismatch"}
        expected_event = _event_hash(event)
        if event.get("event_hash") != expected_event or row["event_hash"] != expected_event:
            return {"valid": False, "checked": row["sequence"], "reason": "event_hash_mismatch"}
        if event.get("real_orders_enabled") is not False:
            return {"valid": False, "checked": row["sequence"], "reason": "unsafe_execution_flag"}
        previous = expected_event
    return {
        "valid": True,
        "checked": len(rows),
        "last_event_hash": previous,
        "paper_only": True,
        "real_orders_enabled": False,
    }


def iter_decisions(db_path: str | Path) -> list[dict[str, Any]]:
    """Return journal events in append order for audit and deterministic replay tooling."""
    connection = _connect(db_path)
    try:
        rows = connection.execute(
            "SELECT event_json FROM decision_events ORDER BY sequence"
        ).fetchall()
        return [json.loads(row["event_json"]) for row in rows]
    finally:
        connection.close()
