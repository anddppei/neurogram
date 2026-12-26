const INTERVAL_MS = 15 * 60 * 1000;
const MIN_EXPORT_ROWS = 3000;
const MAX_EXPORT_ROWS = 6000;
const CSV_COLUMNS = [
  'open_time', 'open', 'high', 'low', 'close', 'volume',
  'open_interest_contracts', 'open_interest_base', 'open_interest_usd',
];

function timeValue(value) {
  const parsed = value instanceof Date ? value.getTime() : Date.parse(String(value));
  return Number.isFinite(parsed) ? parsed : null;
}

function latestRevisionByTime(samples) {
  const latest = new Map();
  for (const sample of samples) {
    if (sample.symbol !== 'GRAMUSDT'
        || sample.instrument !== 'GRAM-USDT-SWAP'
        || sample.interval !== '15m') continue;
    const timestamp = timeValue(sample.observedAt);
    if (timestamp === null) continue;
    const prior = latest.get(timestamp);
    const retrievedAt = timeValue(sample.retrievedAt) ?? 0;
    const priorRetrievedAt = prior ? (timeValue(prior.retrievedAt) ?? 0) : -1;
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
    ].join(',')),
  ].join('\n') + '\n';
}

/**
 * Build a strictly timestamp-matched GRAMUSDT 15m OHLCV/OI export.
 * OI revisions are resolved by latest retrieval time; missing intervals are
 * never forward-filled. The export is withheld until one contiguous run
 * reaches the research study's 3,000-row minimum.
 */
export function buildOpenInterestResearchDataset({ candles, openInterestSamples }) {
  if (!Array.isArray(candles) || !Array.isArray(openInterestSamples)) {
    throw new TypeError('candles and openInterestSamples must be arrays');
  }

  const orderedCandles = candles
    .filter((candle) => candle.symbol === 'GRAMUSDT' && candle.interval === '15m')
    .map((candle) => ({ ...candle, openTimeMs: timeValue(candle.openTime), closeTimeMs: timeValue(candle.closeTime) }))
    .filter((candle) => candle.openTimeMs !== null && candle.closeTimeMs !== null)
    .sort((a, b) => a.openTimeMs - b.openTimeMs);

  const latestOi = latestRevisionByTime(openInterestSamples);
  const validOi = new Map();
  for (const [timestamp, sample] of latestOi) {
    const values = [
      sample.openInterestContracts, sample.openInterestBase, sample.openInterestUsd,
    ].map(Number);
    if (values.every((value) => Number.isFinite(value) && value > 0)) {
      validOi.set(timestamp, sample);
    }
  }
  const closeTimeSet = new Set(orderedCandles.map((candle) => candle.closeTimeMs));
  let closeTimeOffsetMatches = 0;
  for (const timestamp of validOi.keys()) {
    if (closeTimeSet.has(timestamp)) closeTimeOffsetMatches += 1;
  }

  const matched = [];
  for (const candle of orderedCandles) {
    const sample = validOi.get(candle.openTimeMs);
    if (!sample) continue;
    const values = [
      candle.open, candle.high, candle.low, candle.close, candle.volume,
      sample.openInterestContracts, sample.openInterestBase, sample.openInterestUsd,
    ].map(Number);
    if (!values.every(Number.isFinite)
        || values.slice(0, 4).some((value) => value <= 0)
        || values[4] < 0
        || values.slice(5).some((value) => value <= 0)) continue;
    matched.push({
      open_time: new Date(candle.openTimeMs).toISOString(),
      open: values[0],
      high: values[1],
      low: values[2],
      close: values[3],
      volume: values[4],
      open_interest_contracts: values[5],
      open_interest_base: values[6],
      open_interest_usd: values[7],
      openTimeMs: candle.openTimeMs,
    });
  }

  let longestRun = [];
  let currentRun = [];
  for (const row of matched) {
    if (currentRun.length && row.openTimeMs - currentRun[currentRun.length - 1].openTimeMs !== INTERVAL_MS) {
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
        && (!longestRun.length || currentRun[currentRun.length - 1].openTimeMs > longestRun[longestRun.length - 1].openTimeMs))) {
    longestRun = currentRun;
  }

  const exportRows = longestRun.slice(-MAX_EXPORT_ROWS);
  const exactMatchCount = matched.length;
  const alignment = exactMatchCount > closeTimeOffsetMatches
    ? 'exact_candle_open_time'
    : closeTimeOffsetMatches > exactMatchCount
      ? 'oi_matches_candle_close_time_review_required'
      : exactMatchCount > 0 ? 'ambiguous_timestamp_alignment' : 'no_exact_timestamp_alignment';
  const ready = alignment === 'exact_candle_open_time' && exportRows.length >= MIN_EXPORT_ROWS;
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
    exactOpenTimeMatches: exactMatchCount,
    closeTimeOffsetMatches,
    longestContiguousRows: longestRun.length,
    exportedRows: ready ? exportRows.length : 0,
    startOpenTime: ready ? exportRows[0].open_time : null,
    endOpenTime: ready ? exportRows[exportRows.length - 1].open_time : null,
    alignment,
    csv: ready ? toCsv(exportRows) : null,
    paperOnly: true,
    realOrdersEnabled: false,
    forecastCreationEnabled: false,
    championActivated: false,
  };
}
