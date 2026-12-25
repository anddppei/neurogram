# Shadow monitoring contract

NEUROGRAM shadow monitoring is a prospective, observational evaluation path for
GRAMUSDT 15m. It must not create, simulate, or submit exchange orders.

## Lifecycle target

1. A deployment adapter loads an explicitly approved model artifact and its
   immutable version identifier.
2. On each newly closed GRAMUSDT 15m candle, the adapter computes the model
   probability and, only after the inference gate is approved, records a
   forecast.
3. Persist each pending record with a deterministic `forecast_id` as the
   idempotency key. Retries must not create duplicates.
4. Once the target timestamp has passed and the corresponding closed candle
   is available, settle the record from that candle. Preserve the original
   pending event and append a separate settlement event.
5. Publish aggregate counts, directional hit rate, net win rate, net profit
   factor, and hypothetical net return to the Mini App only after settlement.

## Current implementation status (2026-12-25)

- TGCloud persistent SQLite schema is deployed for `market_candles`,
  `shadow_forecasts`, `shadow_forecast_events`, and `system_runs`.
- `persistClosedCandles` stores closed OKX candles with immutable source hashes
  and rejects a conflicting payload for an existing candle ID.
- `settleDueForecasts` can settle already-persisted due forecasts, writes an
  append-only settlement event, and marks the forecast settled.
- The scheduled `gramResearch` task currently fetches and persists the latest
  closed candles and runs settlement recovery. It does **not** yet call the
  candidate inference function or create forecasts.
- The compact GRU-16 JavaScript inference implementation and parity tests exist,
  but the newly trained candidate artifact has not been installed as an
  approved TGCloud model version.
- Therefore prospective forecast collection has not started; empty shadow
  metrics must not be interpreted as a zero-return strategy.

## Required storage guarantees

The TGCloud SQLite database is the durable store; serverless local files and
module-level memory are not journals. The adapter must preserve unique
forecast IDs, idempotent insert behavior, recoverable pending queries, source
candle hashes, timestamps, and append-only pending/settled events. Aggregate
metrics must be reproducible from this event history.

## Safety and evaluation

- Fixed market: GRAMUSDT, 15m; default horizon: four bars.
- Neutral forecasts are recorded but are not counted as directional trades.
- Directional hit rate measures whether the forecast direction matched the
  gross price move; it does not mean the trade was profitable.
- Net wins require positive return after modeled fees and slippage. Net profit
  factor uses net gains divided by absolute net losses; it is null when there
  are no net losses.
- Hypothetical net return deducts two sides of configured fees and slippage.
- A forecast cannot be settled before its target timestamp or settled twice.
- Shadow metrics are observational only; they do not activate a champion.
- No real orders, exchange credentials, position sizing, or execution endpoints
  are part of this subsystem.
- Do not use the already-consumed independent holdout to tune thresholds or
  model parameters. Shadow observations are prospective evidence, not a
  replacement for a separately governed research protocol.

## Record-integrity boundary

The pure module validates strict input types, deterministic forecast identity,
settlement chronology, and mathematical consistency between stored prices,
gross return, modeled costs, net return, and directional hit. It returns new
settlement dictionaries without mutating pending inputs.

These checks detect malformed or internally inconsistent records; they do not
cryptographically authenticate a market candle or prevent a privileged writer
from replacing every related outcome field consistently. The adapter must
therefore retain the original OKX candle payload or canonical candle hash,
source timestamps, retrieval metadata, and append-only pending/settled events.
It must enforce unique IDs and prohibit updates/deletes through its storage
permissions.
