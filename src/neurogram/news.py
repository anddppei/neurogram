"""Causal, auditable news features and event studies for GRAMUSDT research."""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

SYMBOL = "GRAMUSDT"
INTERVAL = "15m"
SOURCE_RELIABILITY = {
    "official": 1.0,
    "exchange": 0.95,
    "reputable_media": 0.8,
    "community": 0.45,
    "unknown": 0.25,
}
CATEGORY_IMPACT = {
    "security_incident": -1.0,
    "exploit_or_hack": -1.0,
    "exchange_listing": 0.8,
    "exchange_delisting": -0.9,
    "network_outage": -0.9,
    "network_upgrade": 0.35,
    "ecosystem_adoption": 0.65,
    "partnership": 0.45,
    "token_unlock": -0.55,
    "regulatory_positive": 0.55,
    "regulatory_negative": -0.75,
    "market_wide_risk_on": 0.35,
    "market_wide_risk_off": -0.45,
    "other": 0.0,
}
WINDOWS = {"1h": 1, "4h": 4, "24h": 24}


def _utc_timestamp(value: object, field: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError(f"{field} must include a timezone")
    return timestamp.tz_convert("UTC")


def normalize_news_event(event: Mapping) -> dict:
    """Validate and normalize one manually or externally collected news record.

    The caller must supply the actual publication timestamp, not ingestion time.
    No sentiment is inferred from article text in this deterministic core.
    """
    required = {"published_at", "title", "source", "category", "source_tier"}
    missing = required - set(event)
    if missing:
        raise ValueError(f"News event missing fields: {sorted(missing)}")
    category = str(event["category"]).strip().lower()
    if category not in CATEGORY_IMPACT:
        raise ValueError(f"Unsupported news category: {category}")
    source_tier = str(event["source_tier"]).strip().lower()
    if source_tier not in SOURCE_RELIABILITY:
        raise ValueError(f"Unsupported source_tier: {source_tier}")
    title = str(event["title"]).strip()
    source = str(event["source"]).strip()
    if not title or not source:
        raise ValueError("News title and source cannot be empty")
    published_at = _utc_timestamp(event["published_at"], "published_at")
    confidence = float(event.get("confidence", 0.5))
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    impact = float(event.get("impact", CATEGORY_IMPACT[category]))
    if not -1.0 <= impact <= 1.0:
        raise ValueError("impact must be between -1 and 1")
    url = str(event.get("url", "")).strip()
    supplied_id = str(event.get("event_id", "")).strip()
    identity = supplied_id or url or f"{published_at.isoformat()}|{source}|{title}"
    event_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return {
        "event_id": event_id,
        "published_at": published_at,
        "title": title,
        "source": source,
        "source_tier": source_tier,
        "category": category,
        "impact": impact,
        "confidence": confidence,
        "reliability": SOURCE_RELIABILITY[source_tier],
        "url": url or None,
    }


def deduplicate_news(events: Iterable[Mapping]) -> list[dict]:
    """Normalize events and retain one record per stable event identity."""
    unique = {}
    for raw in events:
        event = normalize_news_event(raw)
        unique.setdefault(event["event_id"], event)
    return sorted(unique.values(), key=lambda item: (item["published_at"], item["event_id"]))


def build_news_features(candles: pd.DataFrame, events: Iterable[Mapping]) -> pd.DataFrame:
    """Build strictly point-in-time news features for closed 15m candles.

    A news item contributes only after its publication timestamp. Features use
    1h/4h/24h trailing windows and never inspect future events.
    """
    if "open_time" not in candles:
        raise ValueError("candles must contain open_time")
    opens = pd.to_datetime(candles["open_time"], utc=True, errors="coerce")
    if opens.isna().any() or opens.duplicated().any():
        raise ValueError("candle open_time values must be valid and unique")
    if len(opens) > 1 and not (opens.sort_values().diff().dropna() == pd.Timedelta(minutes=15)).all():
        raise ValueError("candles must be continuous at 15m interval")
    normalized = deduplicate_news(events)
    event_times = [item["published_at"] for item in normalized]
    scores = np.asarray([
        item["impact"] * item["confidence"] * item["reliability"]
        for item in normalized
    ], dtype=float)
    rows = []
    for open_time in opens:
        as_of = open_time + pd.Timedelta(minutes=15)
        available = np.asarray([published <= as_of for published in event_times], dtype=bool)
        row = {}
        for window, hours in WINDOWS.items():
            cutoff = as_of - pd.Timedelta(hours=hours)
            mask = available & np.asarray([published > cutoff for published in event_times], dtype=bool)
            selected = scores[mask]
            row[f"news_sentiment_{window}"] = float(selected.sum()) if len(selected) else 0.0
            row[f"news_count_{window}"] = int(mask.sum())
        row["news_high_impact_24h"] = int(np.sum(
            available
            & np.asarray([published > as_of - pd.Timedelta(hours=24) for published in event_times], dtype=bool)
            & (np.abs(scores) >= 0.5)
        ))
        rows.append(row)
    return pd.DataFrame(rows, index=candles.index)


def event_study(candles: pd.DataFrame, events: Iterable[Mapping]) -> list[dict]:
    """Measure post-publication GRAM returns; publication maps to first closed bar.

    This is descriptive event-study output, not proof of causality. Returns are
    omitted when the full forward horizon is unavailable.
    """
    required = {"open_time", "close"}
    if not required.issubset(candles.columns):
        raise ValueError(f"candles must contain {sorted(required)}")
    frame = candles.copy()
    frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True, errors="coerce")
    if frame["open_time"].isna().any():
        raise ValueError("invalid candle timestamps")
    frame = frame.sort_values("open_time").reset_index(drop=True)
    close_at = frame["open_time"] + pd.Timedelta(minutes=15)
    # Pin both sides to ns: pandas may otherwise retain us resolution.
    close_times_ns = close_at.dt.as_unit("ns").astype("int64").to_numpy()
    closes = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(closes).all() or (closes <= 0).any():
        raise ValueError("close prices must be finite and positive")
    horizons = {"1h": 4, "4h": 16, "24h": 96}
    results = []
    for event in deduplicate_news(events):
        published_ns = event["published_at"].as_unit("ns").value
        start = int(np.searchsorted(close_times_ns, published_ns, side="left"))
        record = {**event, "available_candle_index": start if start < len(frame) else None}
        for label, bars in horizons.items():
            end = start + bars
            record[f"return_{label}"] = (
                float(closes[end] / closes[start] - 1.0)
                if start < len(closes) and end < len(closes) else None
            )
        results.append(record)
    return results
