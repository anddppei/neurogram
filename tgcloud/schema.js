import { index, integer, json, real, table, text } from 'sdk/db';

export const marketCandles = table('market_candles', {
  candleId: text('candle_id').primaryKey(),
  symbol: text('symbol').notNull(),
  interval: text('interval').notNull(),
  openTime: text('open_time').notNull(),
  closeTime: text('close_time').notNull(),
  open: real('open').notNull(),
  high: real('high').notNull(),
  low: real('low').notNull(),
  close: real('close').notNull(),
  volume: real('volume').notNull(),
  quoteVolume: real('quote_volume').notNull(),
  sourceHash: text('source_hash').notNull(),
  rawPayload: json('raw_payload').notNull(),
  retrievedAt: integer('retrieved_at', { mode: 'timestamp' }).notNull(),
}, (t) => ({
  byCloseTime: index('idx_market_candles_close_time').on(t.closeTime),
  bySymbolInterval: index('idx_market_candles_symbol_interval').on(t.symbol, t.interval),
}));


export const markPriceCandles = table('mark_price_candles', {
  markPriceCandleId: text('mark_price_candle_id').primaryKey(),
  symbol: text('symbol').notNull(),
  instrument: text('instrument').notNull(),
  interval: text('interval').notNull(),
  openTime: text('open_time').notNull(),
  closeTime: text('close_time').notNull(),
  open: real('open').notNull(),
  high: real('high').notNull(),
  low: real('low').notNull(),
  close: real('close').notNull(),
  sourceHash: text('source_hash').notNull(),
  rawPayload: json('raw_payload').notNull(),
  retrievedAt: integer('retrieved_at', { mode: 'timestamp' }).notNull(),
}, (t) => ({
  byCloseTime: index('idx_mark_price_candles_close_time').on(t.closeTime),
  byInstrumentInterval: index('idx_mark_price_candles_instrument_interval').on(t.instrument, t.interval),
}));

export const fundingRates = table('funding_rates', {
  fundingId: text('funding_id').primaryKey(),
  symbol: text('symbol').notNull(),
  instrument: text('instrument').notNull(),
  fundingTime: text('funding_time').notNull(),
  realizedRate: real('realized_rate').notNull(),
  fundingRate: real('funding_rate'),
  method: text('method').notNull(),
  formulaType: text('formula_type').notNull(),
  sourceHash: text('source_hash').notNull(),
  rawPayload: json('raw_payload').notNull(),
  retrievedAt: integer('retrieved_at', { mode: 'timestamp' }).notNull(),
}, (t) => ({
  byFundingTime: index('idx_funding_rates_time').on(t.fundingTime),
  byInstrument: index('idx_funding_rates_instrument').on(t.instrument, t.fundingTime),
}));

export const shadowForecasts = table('shadow_forecasts', {
  forecastId: text('forecast_id').primaryKey(),
  symbol: text('symbol').notNull(),
  interval: text('interval').notNull(),
  modelVersion: text('model_version').notNull(),
  entryTime: text('entry_time').notNull(),
  entryClose: real('entry_close').notNull(),
  probabilityUp: real('probability_up').notNull(),
  threshold: real('threshold').notNull(),
  horizonBars: integer('horizon_bars').notNull(),
  targetTime: text('target_time').notNull(),
  direction: integer('direction').notNull(),
  feeRatePerSide: real('fee_rate_per_side').notNull(),
  slippageRatePerSide: real('slippage_rate_per_side').notNull(),
  sourceCandleId: text('source_candle_id').notNull(),
  sourceCandleHash: text('source_candle_hash').notNull(),
  status: text('status').notNull().default('pending'),
  createdAt: integer('created_at', { mode: 'timestamp' }).notNull(),
}, (t) => ({
  due: index('idx_shadow_forecasts_due').on(t.status, t.targetTime),
  byEntryTime: index('idx_shadow_forecasts_entry_time').on(t.entryTime),
}));

export const shadowEvents = table('shadow_forecast_events', {
  eventId: text('event_id').primaryKey(),
  forecastId: text('forecast_id').notNull(),
  eventType: text('event_type').notNull(),
  sourceCandleHash: text('source_candle_hash').notNull(),
  payload: json('payload').notNull(),
  createdAt: integer('created_at', { mode: 'timestamp' }).notNull(),
}, (t) => ({
  byForecast: index('idx_shadow_events_forecast').on(t.forecastId),
  byType: index('idx_shadow_events_type').on(t.eventType),
}));

export const inferenceObservations = table('inference_observations', {
  observationId: text('observation_id').primaryKey(),
  symbol: text('symbol').notNull(),
  interval: text('interval').notNull(),
  modelSha256: text('model_sha256').notNull(),
  candleId: text('candle_id').notNull(),
  candleCloseTime: text('candle_close_time').notNull(),
  candleHash: text('candle_hash').notNull(),
  logits: json('logits').notNull(),
  rawProbabilityUp: real('raw_probability_up').notNull(),
  probabilityUp: real('probability_up').notNull(),
  observationThreshold: real('observation_threshold').notNull(),
  createdAt: integer('created_at', { mode: 'timestamp' }).notNull(),
}, (t) => ({
  byCandle: index('idx_inference_observations_candle').on(t.candleCloseTime),
  byModel: index('idx_inference_observations_model').on(t.modelSha256),
}));

export const systemRuns = table('system_runs', {
  runId: text('run_id').primaryKey(),
  startedAt: integer('started_at', { mode: 'timestamp' }).notNull(),
  finishedAt: integer('finished_at', { mode: 'timestamp' }).notNull(),
  status: text('status').notNull(),
  details: json('details').notNull(),
}, (t) => ({
  byStartedAt: index('idx_system_runs_started_at').on(t.startedAt),
}));


export const candleRecoveryState = table('candle_recovery_state', {
  recoveryId: text('recovery_id').primaryKey(),
  symbol: text('symbol').notNull(),
  interval: text('interval').notNull(),
  targetOpenTime: text('target_open_time').notNull(),
  cursorOpenTime: text('cursor_open_time').notNull(),
  status: text('status').notNull(),
  lastPageCount: integer('last_page_count').notNull().default(0),
  updatedAt: integer('updated_at', { mode: 'timestamp' }).notNull(),
}, (t) => ({
  byStatusUpdated: index('idx_candle_recovery_status_updated').on(t.status, t.updatedAt),
  bySymbolInterval: index('idx_candle_recovery_symbol_interval').on(t.symbol, t.interval),
}));


export const openInterestSamples = table('open_interest_samples', {
  openInterestId: text('open_interest_id').primaryKey(),
  symbol: text('symbol').notNull(),
  instrument: text('instrument').notNull(),
  interval: text('interval').notNull(),
  observedAt: text('observed_at').notNull(),
  openInterestContracts: real('open_interest_contracts').notNull(),
  openInterestBase: real('open_interest_base').notNull(),
  openInterestUsd: real('open_interest_usd').notNull(),
  sourceHash: text('source_hash').notNull(),
  rawPayload: json('raw_payload').notNull(),
  retrievedAt: integer('retrieved_at', { mode: 'timestamp' }).notNull(),
}, (t) => ({
  byObservedAt: index('idx_open_interest_observed_at').on(t.observedAt),
  byInstrumentInterval: index('idx_open_interest_instrument_interval').on(t.instrument, t.interval),
}));


export const openInterestRecoveryState = table('open_interest_recovery_state', {
  recoveryId: text('recovery_id').primaryKey(),
  symbol: text('symbol').notNull(),
  interval: text('interval').notNull(),
  targetObservedAt: text('target_observed_at').notNull(),
  cursorObservedAt: text('cursor_observed_at').notNull(),
  status: text('status').notNull(),
  lastPageCount: integer('last_page_count').notNull().default(0),
  updatedAt: integer('updated_at', { mode: 'timestamp' }).notNull(),
}, (t) => ({
  byStatusUpdated: index('idx_open_interest_recovery_status_updated').on(t.status, t.updatedAt),
  bySymbolInterval: index('idx_open_interest_recovery_symbol_interval').on(t.symbol, t.interval),
}));



export const fundingRateSnapshots = table('funding_rate_snapshots', {
  snapshotId: text('snapshot_id').primaryKey(),
  symbol: text('symbol').notNull(),
  instrument: text('instrument').notNull(),
  observedAt: text('observed_at').notNull(),
  fundingTime: text('funding_time').notNull(),
  nextFundingTime: text('next_funding_time').notNull(),
  fundingIntervalMs: integer('funding_interval_ms').notNull(),
  fundingRate: real('funding_rate').notNull(),
  settFundingRate: real('sett_funding_rate'),
  settState: text('sett_state').notNull(),
  premium: real('premium'),
  minFundingRate: real('min_funding_rate'),
  maxFundingRate: real('max_funding_rate'),
  method: text('method').notNull(),
  formulaType: text('formula_type').notNull(),
  sourceHash: text('source_hash').notNull(),
  rawPayload: json('raw_payload').notNull(),
  retrievedAt: integer('retrieved_at', { mode: 'timestamp' }).notNull(),
}, (t) => ({
  byObservedAt: index('idx_funding_rate_snapshots_observed_at').on(t.observedAt),
  byFundingTime: index('idx_funding_rate_snapshots_funding_time').on(t.fundingTime),
  byInstrument: index('idx_funding_rate_snapshots_instrument').on(t.instrument, t.observedAt),
}));
