# Decision journal and replay foundation

The decision journal is a local, append-only SQLite audit log for GRAMUSDT 15m paper observations.

Each event records:
- candle close time and immutable model identity (name, version, SHA-256);
- a compact input snapshot and its SHA-256;
- proposed action, agent outputs, independent risk-gate result, final action and explanation;
- paper-only execution mode, timestamp, previous event hash and event hash.

The hash chain detects modified events, interior removals, reordering, and insertions during verification. SQLite triggers reject ordinary UPDATE and DELETE operations. A truncated suffix cannot be detected from the remaining local chain alone: periodically export and independently retain the latest event hash (and sequence number) as a trusted external checkpoint. This is tamper-evident audit logging, not cryptographic proof against an administrator who can replace the database and recompute the entire chain. Back up the journal and its hash checkpoints outside the host for stronger evidence.

The module deliberately has no exchange, wallet, credential, or order-routing interface. It rejects secret-like field names and hard-codes GRAMUSDT / 15m / paper-only metadata. It is not connected to TGCloud or the live observation cycle yet; integration requires a separate reviewed change.

Example:

```python
from neurogram.decision_journal import append_decision, verify_journal

append_decision(
    "artifacts/decision-journal.sqlite3",
    candle_close_time="2026-12-25T10:15:00Z",
    model_name="gru",
    model_version="candidate-sha",
    model_sha256="...",
    input_snapshot={"close": 0.001, "rsi": 50.0},
    proposed_action="long",
    agent_outputs={"probability": 0.52},
    risk_check={"allowed": False, "reason": "threshold_unvalidated"},
    final_action="abstain",
)
print(verify_journal("artifacts/decision-journal.sqlite3"))
```

The journal stores model and input references, not private credentials or full raw market datasets. Replay consumers should load the referenced immutable model and input snapshot, then compare the reproduced output with the recorded agent output. No automatic model promotion or order execution is performed.
