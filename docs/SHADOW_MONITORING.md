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

## Current implementation status (2026-12-26)

- TGCloud persistent storage includes closed market candles, immutable
  inference observations, realized funding records, mark-price candles,
  shadow forecast/event tables, and system-run diagnostics.
- The scheduled `gramResearch` task runs every 15 minutes. It fetches closed
  GRAMUSDT 15m candles, persists immutable source hashes, runs the pinned
  compact GRU-16 inference artifact, and stores an inference-only observation.
- Forecast creation remains disabled. The inference observations are not
  directional forecasts, simulated orders, or a Champion promotion.
- Funding and mark-price collection run as separate scheduled tasks
  (`gramFundingResearch` and `gramMarkPriceResearch`) so public market-data
  ingestion cannot consume the core inference task's short wall-time budget.
  Both collectors persist immutable source hashes; the status endpoint reports
  their freshness independently.
- Paper-forward evaluation reports fixed-threshold outcomes and probability
  quality diagnostics. Portfolio replay reports fixed-notional, after-cost
  results and observed funding cash flows. Funding-adjusted PnL remains
  unavailable until historical settlement cadence can be verified.
- Empty shadow-forecast metrics must not be interpreted as a zero-return
  strategy: forecast creation is intentionally disabled while prospective
  inference observations accumulate.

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


## Candle gap recovery (2026-12-26)

- The core 15m inference task continues to fetch only the latest confirmed candles and never waits for historical recovery.
- Before persisting a new latest-candle batch, the collector detects whether the first fetched candle starts more than one 15m interval after the newest previously stored candle. A durable recovery cursor is created for that gap.
- The separate gramCandleRecovery task makes at most one bounded history-candles request per run (100 rows), persists confirmed candles with immutable source hashes, and moves its cursor backward page by page.
- Recovery status is exposed separately from the inference heartbeat. A recovery gap does not promote a model, create forecasts, or enable orders.
- This is outage recovery, not an automatic initial historical backfill. It does not alter the GRAMUSDT-only research boundary.


## Open interest research collection (2026-12-26)

- A separate scheduled collector requests OKX contract open-interest history for
  GRAM-USDT-SWAP only, at 15m resolution, with a maximum of 100 rows per call.
- Preserve the exchange's contract, base-currency, and USD-denominated values
  as separate raw measures; do not infer position direction from open interest.
- Treat the newest 15m point as provisional: OKX may revise it while its interval
  is forming. Persist only points older than the current 15m bucket, with a
  one-minute grace period, so immutable records are not overwritten. If an
  already stored recent point is revised by OKX, retain the original and append
  a hash-addressed revision; reject revisions arriving outside the one-hour
  mutable window. The newest retrieved version is used for status reporting.
- Store exchange timestamps, the complete raw row, and an immutable source
  hash. Collection is observational and is not an inference input until a
  separate out-of-sample feature ablation supports it.
- Status reports sample count and freshness independently of the core model
  heartbeat. Empty history is reported as no data; API errors remain visible
  in task execution.
- Each 15m collection run checks continuity inside the latest bounded page and
  against the last durable observation. Detected gaps create a durable recovery
  cursor; at most one historical page of 100 samples is fetched per run. The
  cursor advances backward until it reaches the older anchor, and recovered
  rows are stored idempotently with the same immutable source checks.
- Recovery state (pending/completed/stalled, target, cursor, last page count)
  is exposed in the status endpoint. A stalled historical request is visible
  rather than silently treated as a complete time series.
- This collector does not add another tradable asset, generate forecasts, or
  enable real orders.


## Scheduled task staggering (2026-12-26)

- Telegram Serverless scheduled tasks execute one at a time for a bot; a slow
  task delays other scheduled runs, and missed ticks do not pile up for later
  execution. Keep each collector short and stagger independent GRAMUSDT tasks.
- The five 15-minute schedules are offset by three-minute slots: inference at
  minutes 00/15/30/45, funding at 03/18/33/48, mark price at 06/21/36/51,
  open interest at 09/24/39/54, and candle recovery at 12/27/42/57 (UTC).
- Each task retains its 15-minute cadence. Staggering changes scheduling only;
  it does not change model features, thresholds, forecasts, or order behavior.
