const INTERVAL_MS = 15 * 60 * 1000;
const MAX_AVAILABILITY_AGE_MS = 30 * 60 * 1000;
const MIN_EXPORT_ROWS = 3000;
const MAX_EXPORT_ROWS = 6000;
const CSV_COLUMNS = [
  'open_time', 'open', 'high', 'low', 'close', 'volume',
  'open_interest_contracts', 'open_interest_base', 'open_interest_usd',
  'oi_observed_at', 'oi_retrieved_at',
];

function timeValue(value) {
  if (value instanceof Date) return value.getTime();
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  const parsed = Date.parse(String(value));
  return Number.isFinite(parsed) ? parsed : null;
}

function latestRevisionByTime(samples) {
  const latest = new Map();
  for (const sample of samples) {
    if (sample.symbol !== 'GRAMUSDT'
        || sample.instrument !== 'GRAM-USDT-SWAP'
        || sample.interval !== '15m') continue;
    const timestamp = timeValue(sample.observedAt);
    const retrievedAt = timeValue(sample.retrievedAt);
    if (timestamp === null || retrievedAt === null) continue;
    const prior = latest.get(timestamp);
    const priorRetrievedAt = prior ? timeValue(prior.retrievedAt) : -1;
    if (!prior || retrievedAt > priorRetrievedAt) latest.set(timestamp, sample);
  }
  return latest;
}

function toCsv(rows) {
  return [
    CSV_COLUMNS.join(','),
    ...rows.map((row) => [
      row.open_time,
      row.open,
      row.high,
      row.low,
      row.close,
      row.volume,
      row.open_interest_contracts,
      row.open_interest_base,
      row.open_interest_usd,
      row.oi_observed_at,
      row.oi_retrieved_at,
    ].join(',')),
  ].join('\n') + '\n';
}

/**
 * Join each finalized OI observation to the first candle close at which it
 * had actually been retrieved. This is a causal availability-time join:
 * observedAt labels the exchange interval, while retrievedAt controls when
 * the value became knowable to the research system. No value is forward-filled.
 */
export function buildOpenInterestResearchDataset({ candles, openInterestSamples }) {
  if (!Array.isArray(candles) || !Array.isArray(openInterestSamples)) {
    throw new TypeError('candles and openInterestSamples must be arrays');
  }

  const orderedCandles = candles
    .filter((candle) => candle.symbol === 'GRAMUSDT' && candle.interval === '15m')
    .map((candle) => ({
      ...candle,
      openTimeMs: timeValue(candle.openTime),
      closeTimeMs: timeValue(candle.closeTime),
    }))
    .filter((candle) => candle.openTimeMs !== null
      && candle.closeTimeMs !== null
      && candle.closeTimeMs > candle.openTimeMs)
    .sort((a, b) => a.openTimeMs - b.openTimeMs);

  const latestOi = latestRevisionByTime(openInterestSamples);
  const samples = [...latestOi.values()]
    .map((sample) => ({
      sample,
      observedAtMs: timeValue(sample.observedAt),
      retrievedAtMs: timeValue(sample.retrievedAt),
      values: [
        sample.openInterestContracts,
        sample.openInterestBase,
        sample.openInterestUsd,
      ].map(Number),
    }))
    .filter((item) => item.observedAtMs !== null
      && item.retrievedAtMs !== null
      && item.values.every((value) => Number.isFinite(value) && value > 0))
    .sort((a, b) => a.retrievedAtMs - b.retrievedAtMs);

  // Assign an observation only once, to the earliest candle close at or after
  // its durable retrieval time. If several revisions arrive before one close,
  // the latest retrieved revision wins for that candle.
  const byCandleOpenTime = new Map();
  let candleIndex = 0;
  let skippedLateSamples = 0;
  for (const item of samples) {
    while (candleIndex < orderedCandles.length
        && orderedCandles[candleIndex].closeTimeMs < item.retrievedAtMs) {
      candleIndex += 1;
    }
    if (candleIndex >= orderedCandles.length) {
      skippedLateSamples += 1;
      continue;
    }
    const candle = orderedCandles[candleIndex];
    const availabilityAgeMs = candle.closeTimeMs - item.retrievedAtMs;
    if (availabilityAgeMs < 0 || availabilityAgeMs > MAX_AVAILABILITY_AGE_MS) {
      skippedLateSamples += 1;
      continue;
    }
    const values = [
      candle.open, candle.high, candle.low, candle.close, candle.volume,
      ...item.values,
    ].map(Number);
    if (!values.every(Number.isFinite)
        || values.slice(0, 4).some((value) => value <= 0)
        || values[4] < 0) continue;

    byCandleOpenTime.set(candle.openTimeMs, {
      open_time: new Date(candle.openTimeMs).toISOString(),
      open: values[0],
      high: values[1],
      low: values[2],
      close: values[3],
      volume: values[4],
      open_interest_contracts: values[5],
      open_interest_base: values[6],
      open_interest_usd: values[7],
      oi_observed_at: new Date(item.observedAtMs).toISOString(),
      oi_retrieved_at: new Date(item.retrievedAtMs).toISOString(),
      openTimeMs: candle.openTimeMs,
    });
  }

  const matched = [...byCandleOpenTime.values()].sort((a, b) => a.openTimeMs - b.openTimeMs);
  let longestRun = [];
  let currentRun = [];
  for (const row of matched) {
    if (currentRun.length
        && row.openTimeMs - currentRun[currentRun.length - 1].openTimeMs !== INTERVAL_MS) {
      if (currentRun.length > longestRun.length
          || (currentRun.length === longestRun.length
            && currentRun[currentRun.length - 1].openTimeMs > longestRun[longestRun.length - 1].openTimeMs)) {
        longestRun = currentRun;
      }
      currentRun = [];
    }
    currentRun.push(row);
  }
  if (currentRun.length > longestRun.length
      || (currentRun.length === longestRun.length
        && currentRun.length
        && (!longestRun.length
          || currentRun[currentRun.length - 1].openTimeMs > longestRun[longestRun.length - 1].openTimeMs))) {
    longestRun = currentRun;
  }

  const exportRows = longestRun.slice(-MAX_EXPORT_ROWS);
  const ready = exportRows.length >= MIN_EXPORT_ROWS;
  const revisionRows = openInterestSamples.filter((sample) =>
    sample.symbol === 'GRAMUSDT'
    && sample.instrument === 'GRAM-USDT-SWAP'
    && sample.interval === '15m').length - latestOi.size;
  const oiTimes = [...latestOi.keys()].sort((a, b) => a - b);

  return {
    symbol: 'GRAMUSDT',
    instrument: 'GRAM-USDT-SWAP',
    interval: '15m',
    ready,
    requiredContiguousRows: MIN_EXPORT_ROWS,
    totalCandleRows: orderedCandles.length,
    firstCandleOpenTime: orderedCandles[0]?.openTime ?? null,
    lastCandleOpenTime: orderedCandles[orderedCandles.length - 1]?.openTime ?? null,
    uniqueOpenInterestTimestamps: latestOi.size,
    firstOpenInterestObservedAt: oiTimes.length ? new Date(oiTimes[0]).toISOString() : null,
    lastOpenInterestObservedAt: oiTimes.length ? new Date(oiTimes[oiTimes.length - 1]).toISOString() : null,
    openInterestRevisionRows: Math.max(0, revisionRows),
    causallyAvailableRows: matched.length,
    firstCausallyMatchedOpenTime: matched[0]?.open_time ?? null,
    lastCausallyMatchedOpenTime: matched[matched.length - 1]?.open_time ?? null,
    longestContiguousRows: longestRun.length,
    skippedLateSamples,
    exportedRows: ready ? exportRows.length : 0,
    startOpenTime: ready ? exportRows[0].open_time : null,
    endOpenTime: ready ? exportRows[exportRows.length - 1].open_time : null,
    alignment: 'causal_retrieval_time_to_candle_close',
    csv: ready ? toCsv(exportRows) : null,
    paperOnly: true,
    realOrdersEnabled: false,
    forecastCreationEnabled: false,
    championActivated: false,
  };
}
