from datetime import datetime, timezone

import pandas as pd
import pytest

from neurogram import data


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_okx_history_maps_base_and_quote_volumes_and_keeps_closed_candles(monkeypatch):
    now = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
    start = datetime(2026, 12, 24, 10, 0, tzinfo=timezone.utc)
    start_ms = int(start.timestamp() * 1000)
    now_ms = int(now.timestamp() * 1000)
    page = [
        [str(now_ms - 900000), "1.1", "1.2", "1.0", "1.15", "900", "90", "103.5", "1"],
        [str(start_ms), "1.0", "1.1", "0.9", "1.05", "800", "80", "84", "1"],
        [str(start_ms - 900000), "0.9", "1.0", "0.8", "0.95", "700", "70", "66.5", "1"],
    ]
    calls = []

    def fake_get(url, params, timeout):
        calls.append((url, params, timeout))
        return FakeResponse({"code": "0", "msg": "", "data": page})

    monkeypatch.setattr(data.requests, "get", fake_get)
    monkeypatch.setattr(data, "sleep", lambda _: None)
    candles = data._download_okx(start, now, "15m")

    assert len(candles) == 2
    assert candles.iloc[0]["open_time"] == pd.Timestamp(start)
    assert candles.iloc[0]["volume"] == 80
    assert candles.iloc[0]["quote_volume"] == 84
    assert calls[0][1] == {"instId": "GRAM-USDT-SWAP", "bar": "15m", "limit": "100"}


def test_okx_paginates_backwards_until_requested_start(monkeypatch):
    now = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
    start = datetime(2026, 12, 24, 10, 0, tzinfo=timezone.utc)
    ts_new = int((now - pd.Timedelta(minutes=15)).timestamp() * 1000)
    ts_old = int((start - pd.Timedelta(minutes=15)).timestamp() * 1000)
    pages = [
        [[str(ts_new), "1", "1", "1", "1", "1", "1", "1", "1"]],
        [[str(ts_old), "1", "1", "1", "1", "1", "1", "1", "1"]],
    ]
    calls = []

    def fake_get(url, params, timeout):
        calls.append(params.copy())
        return FakeResponse({"code": "0", "msg": "", "data": pages.pop(0)})

    monkeypatch.setattr(data.requests, "get", fake_get)
    monkeypatch.setattr(data, "sleep", lambda _: None)
    candles = data._download_okx(start, now, "15m")

    assert len(candles) == 1
    assert len(calls) == 2
    assert calls[1]["after"] == str(ts_new)


def test_okx_rejects_pagination_page_that_moves_forward(monkeypatch):
    now = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
    start = datetime(2026, 12, 24, 10, 0, tzinfo=timezone.utc)
    first_ts = int((now - pd.Timedelta(minutes=15)).timestamp() * 1000)
    later_ts = first_ts + 60_000
    pages = [
        [[str(first_ts), "1", "1", "1", "1", "1", "1", "1", "1"]],
        [[str(later_ts), "1", "1", "1", "1", "1", "1", "1", "1"]],
    ]

    def fake_get(url, params, timeout):
        return FakeResponse({"code": "0", "msg": "", "data": pages.pop(0)})

    monkeypatch.setattr(data.requests, "get", fake_get)
    monkeypatch.setattr(data, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="did not move strictly backwards"):
        data._download_okx(start, now, "15m")


def test_okx_rejects_mixed_page_with_forward_timestamp(monkeypatch):
    now = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
    start = datetime(2026, 12, 24, 10, 0, tzinfo=timezone.utc)
    first_ts = int((now - pd.Timedelta(minutes=15)).timestamp() * 1000)
    older_ts = first_ts - 900_000
    later_ts = first_ts + 60_000
    pages = [
        [[str(first_ts), "1", "1", "1", "1", "1", "1", "1", "1"]],
        [
            [str(older_ts), "1", "1", "1", "1", "1", "1", "1", "1"],
            [str(later_ts), "1", "1", "1", "1", "1", "1", "1", "1"],
        ],
    ]

    def fake_get(url, params, timeout):
        return FakeResponse({"code": "0", "msg": "", "data": pages.pop(0)})

    monkeypatch.setattr(data.requests, "get", fake_get)
    monkeypatch.setattr(data, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="page contains a timestamp"):
        data._download_okx(start, now, "15m")


def test_okx_rejects_api_error(monkeypatch):
    def fake_get(url, params, timeout):
        return FakeResponse({"code": "51001", "msg": "Instrument ID does not exist", "data": []})

    monkeypatch.setattr(data.requests, "get", fake_get)
    with pytest.raises(RuntimeError, match="51001"):
        data._download_okx(
            datetime(2026, 12, 24, 10, 0, tzinfo=timezone.utc),
            datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc),
            "15m",
        )



def test_okx_accepts_all_configured_timeframes(monkeypatch):
    from neurogram.data import ALLOWED_INTERVALS
    assert ALLOWED_INTERVALS == ("1m", "5m", "15m", "1H", "4H", "1D", "1W")
    now = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
    start = datetime(2026, 12, 24, 10, 0, tzinfo=timezone.utc)
    ts = int(start.timestamp() * 1000)
    calls = []

    def fake_get(url, params, timeout):
        calls.append(params["bar"])
        return FakeResponse({"code": "0", "msg": "", "data": [
            [str(ts), "1", "1.1", "0.9", "1", "10", "10", "10", "1"]
        ]})

    monkeypatch.setattr(data.requests, "get", fake_get)
    monkeypatch.setattr(data, "sleep", lambda _: None)
    candles = data._download_okx(start, now, "1m")
    assert len(candles) == 1
    assert calls == ["1m"]
