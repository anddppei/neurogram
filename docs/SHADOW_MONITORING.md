# Shadow monitoring contract

NEUROGRAM shadow monitoring records a forecast and scores it only after its
four-candle horizon has elapsed. It does not create, simulate, or submit orders.

## Lifecycle

1. A deployment adapter loads an explicitly approved model artifact and its
   version identifier.
2. On each newly closed GRAMUSDT 15m candle, the adapter computes the model
   probability and calls `create_forecast`.
3. Persist the returned pending record using a durable, append-only store.
   The deterministic `forecast_id` is the idempotency key; enforce uniqueness
   on it so retries cannot create duplicate forecasts.
4. Once the target timestamp has passed and the corresponding closed candle
   is available, call `settle_forecast` with that candle's close and actual
   settlement time. Persist the settled record as a new event/version; do not
   overwrite the original pending event.
5. Publish aggregate counts, directional hit rate, net win rate, net profit factor, and net hypothetical return
   to the Mini App only after settlement.

## Required storage guarantees

The Python module is intentionally pure and contains no local-file or in-memory
journal. TGCloud's persistent database/storage contract must be selected before
an adapter is implemented. The store must provide durable writes, unique
forecast IDs, atomic insert-if-absent, and recoverable pending-record queries.
A serverless process's local filesystem or module-level memory is not a
production journal.

## Safety and evaluation

- Fixed market: GRAMUSDT, 15m; default horizon: four bars.
- Neutral forecasts are recorded but are not counted as directional trades.\n- Directional hit rate measures whether the forecast direction matched the gross price move; it does not mean the trade was profitable.\n- Net wins require positive return after modeled fees and slippage. Net profit factor uses net gains divided by absolute net losses; it is null when there are no net losses.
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
from replacing every related outcome field consistently. A production adapter
must therefore retain the original OKX candle payload or canonical candle hash,
source timestamps, retrieval metadata, and append-only pending/settled events.
It must enforce unique IDs and prohibit updates/deletes through its storage
permissions. Aggregate metrics must be reproducible from that event history.
