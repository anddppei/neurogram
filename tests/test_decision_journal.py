import json
import sqlite3

import pytest

from neurogram.decision_journal import append_decision, iter_decisions, verify_journal


def _append(path, candle="2026-12-25T10:15:00Z"):
    return append_decision(
        path,
        candle_close_time=candle,
        model_name="gru",
        model_version="candidate-abc",
        model_sha256="a" * 64,
        input_snapshot={"close": 0.00123, "rsi": 51.2},
        proposed_action="long",
        agent_outputs={"probability": 0.54},
        risk_check={"allowed": False, "reason": "unvalidated_threshold"},
        final_action="abstain",
        explanation="Paper research only",
    )


def test_journal_appends_hash_chained_paper_decisions(tmp_path):
    path = tmp_path / "journal.sqlite3"
    first = _append(path)
    second = _append(path, "2026-12-25T10:30:00Z")
    assert first["previous_hash"] == "0" * 64
    assert second["previous_hash"] == first["event_hash"]
    assert verify_journal(path)["valid"] is True
    assert verify_journal(path)["checked"] == 2
    assert len(iter_decisions(path)) == 2


def test_journal_rejects_secret_like_fields(tmp_path):
    with pytest.raises(ValueError, match="secret-like"):
        append_decision(
            tmp_path / "journal.sqlite3",
            candle_close_time="2026-12-25T10:15:00Z",
            model_name="gru",
            model_version="v1",
            model_sha256="a" * 64,
            input_snapshot={"api_key": "must-not-be-stored"},
            proposed_action="flat",
            agent_outputs={},
            risk_check={},
            final_action="flat",
        )


def test_journal_detects_tampering(tmp_path):
    path = tmp_path / "journal.sqlite3"
    _append(path)
    connection = sqlite3.connect(path)
    event = json.loads(connection.execute(
        "SELECT event_json FROM decision_events"
    ).fetchone()[0])
    event["explanation"] = "tampered"
    connection.execute(
        "DROP TRIGGER decision_events_no_update"
    )
    connection.execute(
        "UPDATE decision_events SET event_json = ?",
        (json.dumps(event),),
    )
    connection.commit()
    connection.close()
    result = verify_journal(path)
    assert result["valid"] is False
    assert result["reason"] == "event_hash_mismatch"


def test_journal_rejects_non_paper_execution_flag(tmp_path):
    path = tmp_path / "journal.sqlite3"
    _append(path)
    connection = sqlite3.connect(path)
    payload = json.loads(connection.execute(
        "SELECT event_json FROM decision_events"
    ).fetchone()[0])
    payload["real_orders_enabled"] = True
    connection.execute("DROP TRIGGER decision_events_no_update")
    connection.execute(
        "UPDATE decision_events SET event_json = ?",
        (json.dumps(payload),),
    )
    connection.commit()
    connection.close()
    assert verify_journal(path)["valid"] is False


def test_verification_rejects_missing_journal(tmp_path):
    result = verify_journal(tmp_path / "missing.sqlite3")
    assert result == {"valid": False, "checked": 0, "reason": "journal_not_found"}
