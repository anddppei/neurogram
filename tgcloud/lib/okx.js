const OKX_CANDLES_URL = 'https://www.okx.com/api/v5/market/candles';
const OKX_FUNDING_HISTORY_URL = 'https://www.okx.com/api/v5/public/funding-rate-history';
const OKX_FUNDING_RATE_URL = 'https://www.okx.com/api/v5/public/funding-rate';
const OKX_MARK_PRICE_CANDLES_URL = 'https://www.okx.com/api/v5/market/mark-price-candles';
const SYMBOL = 'GRAMUSDT';
const INSTRUMENT = 'GRAM-USDT-SWAP';
const INTERVAL = '15m';
const INTERVAL_MS = 15 * 60 * 1000;
const FUNDING_HISTORY_WINDOW_MS = 90 * 24 * 60 * 60 * 1000;

async function sha256(value) {
  const bytes = new TextEncoder().encode(JSON.stringify(value));
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('');
}

function finitePositive(value, name) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed) || parsed <= 0) {
    throw new Error(`OKX returned invalid ${name}`);
  }
  return parsed;
}

export async function fetchClosedCandles({
  fetchImpl,
  nowMs = Date.now(),
  limit = 100,
} = {}) {
  if (typeof fetchImpl !== 'function') throw new TypeError('TGCloud fetch implementation is required');
  if (!Number.isFinite(nowMs)) throw new TypeError('nowMs must be finite');
  if (!Number.isInteger(limit) || limit < 5 || limit > 300) {
    throw new RangeError('limit must be an integer between 5 and 300');
  }

  // TGCloud's isolate does not expose the standard URL constructor.
  const url = `${OKX_CANDLES_URL}?instId=${INSTRUMENT}&bar=${INTERVAL}&limit=${limit}`;
  const response = await fetchImpl(url);
  if (!response.ok) throw new Error(`OKX HTTP error: ${response.status}`);
  const payload = await response.json();
  if (payload?.code !== '0' || !Array.isArray(payload.data)) {
    throw new Error(`OKX candle API error: ${payload?.code ?? 'unknown'} ${payload?.msg ?? ''}`);
  }

  const byOpenTime = new Map();
  for (const row of payload.data) {
    if (!Array.isArray(row) || row.length < 9) {
      throw new Error('Unexpected OKX candle schema');
    }
    const openTimeMs = Number(row[0]);
    if (!Number.isSafeInteger(openTimeMs)) throw new Error('Invalid OKX candle timestamp');
    const closeTimeMs = openTimeMs + INTERVAL_MS;
    if (row[8] !== '1' || closeTimeMs > nowMs) continue;

    const open = finitePositive(row[1], 'open');
    const high = finitePositive(row[2], 'high');
    const low = finitePositive(row[3], 'low');
    const close = finitePositive(row[4], 'close');
    const volume = Number(row[6]);
    const quoteVolume = Number(row[7]);
    if (![volume, quoteVolume].every((v) => Number.isFinite(v) && v >= 0)) {
      throw new Error('OKX returned invalid candle volume');
    }
    if (high < Math.max(open, close, low) || low > Math.min(open, close, high)) {
      throw new Error('OKX returned inconsistent OHLC values');
    }

    const candle = {
      candleId: `${SYMBOL}:${INTERVAL}:${openTimeMs}`,
      symbol: SYMBOL,
      interval: INTERVAL,
      openTime: new Date(openTimeMs).toISOString(),
      closeTime: new Date(closeTimeMs).toISOString(),
      openTimeMs,
      closeTimeMs,
      open,
      high,
      low,
      close,
      volume,
      quoteVolume,
      sourceHash: await sha256(row),
      rawPayload: row,
      confirm: true,
    };
    byOpenTime.set(openTimeMs, candle);
  }

  const candles = [...byOpenTime.values()].sort((a, b) => a.openTimeMs - b.openTimeMs);
  if (!candles.length) throw new Error('OKX returned no fully closed GRAMUSDT 15m candles');
  const latestAgeMs = nowMs - candles[candles.length - 1].closeTimeMs;
  if (latestAgeMs < 0 || latestAgeMs > 30 * 60 * 1000) {
    throw new Error('Latest confirmed OKX 15m candle is stale');
  }
  return candles;
}


export async function fetchClosedMarkPriceCandles({
  fetchImpl,
  nowMs = Date.now(),
  limit = 100,
} = {}) {
  if (typeof fetchImpl !== 'function') throw new TypeError('TGCloud fetch implementation is required');
  if (!Number.isFinite(nowMs)) throw new TypeError('nowMs must be finite');
  if (!Number.isInteger(limit) || limit < 5 || limit > 100) {
    throw new RangeError('mark-price candle limit must be an integer between 5 and 100');
  }

  const url = `${OKX_MARK_PRICE_CANDLES_URL}?instId=${INSTRUMENT}&bar=${INTERVAL}&limit=${limit}`;
  const response = await fetchImpl(url);
  if (!response.ok) throw new Error(`OKX mark-price candles HTTP error: ${response.status}`);
  const payload = await response.json();
  if (payload?.code !== '0' || !Array.isArray(payload.data)) {
    throw new Error(`OKX mark-price candles API error: ${payload?.code ?? 'unknown'} ${payload?.msg ?? ''}`);
  }

  const byOpenTime = new Map();
  for (const row of payload.data) {
    if (!Array.isArray(row) || row.length < 6) {
      throw new Error('Unexpected OKX mark-price candle schema');
    }
    const openTimeMs = Number(row[0]);
    if (!Number.isSafeInteger(openTimeMs) || openTimeMs <= 0) {
      throw new Error('Invalid OKX mark-price candle timestamp');
    }
    const closeTimeMs = openTimeMs + INTERVAL_MS;
    if (row[5] !== '1' || closeTimeMs > nowMs) continue;

    const open = finitePositive(row[1], 'mark open');
    const high = finitePositive(row[2], 'mark high');
    const low = finitePositive(row[3], 'mark low');
    const close = finitePositive(row[4], 'mark close');
    if (high < Math.max(open, close, low) || low > Math.min(open, close, high)) {
      throw new Error('OKX returned inconsistent mark-price OHLC values');
    }
    byOpenTime.set(openTimeMs, {
      markPriceCandleId: `${INSTRUMENT}:${INTERVAL}:mark:${openTimeMs}`,
      symbol: SYMBOL,
      instrument: INSTRUMENT,
      interval: INTERVAL,
      openTime: new Date(openTimeMs).toISOString(),
      closeTime: new Date(closeTimeMs).toISOString(),
      openTimeMs,
      closeTimeMs,
      open,
      high,
      low,
      close,
      sourceHash: await sha256(row),
      rawPayload: row,
      confirm: true,
    });
  }

  const candles = [...byOpenTime.values()].sort((a, b) => a.openTimeMs - b.openTimeMs);
  if (!candles.length) throw new Error('OKX returned no fully closed GRAMUSDT 15m mark-price candles');
  const latestAgeMs = nowMs - candles[candles.length - 1].closeTimeMs;
  if (latestAgeMs < 0 || latestAgeMs > 30 * 60 * 1000) {
    throw new Error('Latest confirmed OKX 15m mark-price candle is stale');
  }
  return candles;
}

export async function fetchFundingRateHistory({
  fetchImpl,
  limit = 400,
  nowMs = Date.now(),
  maxPages = 10,
} = {}) {
  if (typeof fetchImpl !== 'function') throw new TypeError('TGCloud fetch implementation is required');
  if (!Number.isInteger(limit) || limit < 1 || limit > 400) {
    throw new RangeError('funding history limit must be an integer between 1 and 400');
  }
  if (!Number.isInteger(maxPages) || maxPages < 1 || maxPages > 10) {
    throw new RangeError('maxPages must be an integer between 1 and 10');
  }
  if (!Number.isFinite(nowMs)) throw new TypeError('nowMs must be finite');

  const byFundingTime = new Map();
  const cutoffMs = nowMs - FUNDING_HISTORY_WINDOW_MS;
  let after = null;
  let pagesFetched = 0;
  let duplicateFundingRecordCount = 0;
  let paginationOverlapCount = 0;
  let paginationStopReason = 'max_pages_reached';
  const seenFundingTimes = new Set();

  for (let page = 0; page < maxPages; page++) {
    const cursor = after === null ? '' : `&after=${after}`;
    const url = `${OKX_FUNDING_HISTORY_URL}?instId=${INSTRUMENT}&limit=${limit}${cursor}`;
    const response = await fetchImpl(url);
    if (!response.ok) throw new Error(`OKX funding history HTTP error: ${response.status}`);
    const payload = await response.json();
    if (payload?.code !== '0' || !Array.isArray(payload.data)) {
      throw new Error(`OKX funding history API error: ${payload?.code ?? 'unknown'} ${payload?.msg ?? ''}`);
    }
    pagesFetched += 1;
    if (!payload.data.length) {
      paginationStopReason = 'empty_page';
      break;
    }

    let oldestOnPage = Number.POSITIVE_INFINITY;
    const pageFundingTimes = new Set();
    for (const row of payload.data) {
      if (row?.instId !== INSTRUMENT) throw new Error('OKX returned funding data for an unexpected instrument');
      const fundingTimeMs = Number(row.fundingTime);
      if (!Number.isSafeInteger(fundingTimeMs) || fundingTimeMs <= 0) {
        throw new Error('OKX returned invalid fundingTime');
      }
      oldestOnPage = Math.min(oldestOnPage, fundingTimeMs);
      // Never substitute predicted fundingRate for the settled realizedRate.
      if (row.realizedRate === '' || row.realizedRate === null || row.realizedRate === undefined) {
        throw new Error('OKX funding record is missing a valid realizedRate');
      }
      const realizedRate = Number(row.realizedRate);
      const fundingRate = row.fundingRate === '' || row.fundingRate === null || row.fundingRate === undefined
        ? null
        : Number(row.fundingRate);
      if (!Number.isFinite(realizedRate) || (fundingRate !== null && !Number.isFinite(fundingRate))) {
        throw new Error('OKX funding record contains an invalid realizedRate or fundingRate');
      }
      const fundingTime = new Date(fundingTimeMs).toISOString();
      const fundingRecord = {
        fundingId: `${INSTRUMENT}:${fundingTimeMs}`,
        symbol: SYMBOL,
        instrument: INSTRUMENT,
        fundingTime,
        fundingTimeMs,
        realizedRate,
        fundingRate,
        method: String(row.method ?? 'unknown'),
        formulaType: String(row.formulaType ?? 'unknown'),
        sourceHash: await sha256(row),
        rawPayload: row,
      };
      const prior = byFundingTime.get(fundingTimeMs);
      if (prior && prior.sourceHash !== fundingRecord.sourceHash) {
        throw new Error('OKX returned conflicting realized funding records for one settlement timestamp');
      }
      if (pageFundingTimes.has(fundingTimeMs)) duplicateFundingRecordCount += 1;
      else if (seenFundingTimes.has(fundingTimeMs)) paginationOverlapCount += 1;
      else if (!prior) byFundingTime.set(fundingTimeMs, fundingRecord);
      pageFundingTimes.add(fundingTimeMs);
      seenFundingTimes.add(fundingTimeMs);
    }

    if (oldestOnPage <= cutoffMs) {
      paginationStopReason = 'cutoff_reached';
      break;
    }
    if (payload.data.length < limit) {
      paginationStopReason = 'short_page';
      break;
    }
    if (after !== null && oldestOnPage >= Number(after)) {
      paginationStopReason = 'cursor_stalled';
      break;
    }
    if (page === maxPages - 1) {
      paginationStopReason = 'max_pages_reached';
      break;
    }
    after = String(oldestOnPage);
  }

  const rates = [...byFundingTime.values()].sort((a, b) => a.fundingTimeMs - b.fundingTimeMs);
  if (!rates.length) throw new Error('OKX returned no settled GRAMUSDT funding records');
  rates.pagesFetched = pagesFetched;
  rates.duplicateFundingRecordCount = duplicateFundingRecordCount;
  rates.paginationOverlapCount = paginationOverlapCount;
  rates.paginationStopReason = paginationStopReason;
  rates.paginationComplete = !['max_pages_reached', 'cursor_stalled'].includes(paginationStopReason);
  rates.maxPagesReached = paginationStopReason === 'max_pages_reached';
  rates.historyWindowLimited = rates[0].fundingTimeMs > cutoffMs;
  return rates;
}


const OKX_HISTORY_CANDLES_URL = 'https://www.okx.com/api/v5/market/history-candles';

/**
 * Fetch one bounded page of closed historical GRAMUSDT 15m candles older
 * than the supplied cursor. The caller advances the cursor to the oldest
 * returned candle so recovery remains bounded to one public request per run.
 */
export async function fetchHistoricalClosedCandles({
  fetchImpl,
  afterMs,
  nowMs = Date.now(),
  limit = 100,
} = {}) {
  if (typeof fetchImpl !== 'function') throw new TypeError('TGCloud fetch implementation is required');
  if (!Number.isSafeInteger(afterMs) || afterMs <= 0) {
    throw new TypeError('afterMs must be a positive safe integer');
  }
  if (!Number.isFinite(nowMs)) throw new TypeError('nowMs must be finite');
  if (!Number.isInteger(limit) || limit < 1 || limit > 300) {
    throw new RangeError('historical candle limit must be an integer between 1 and 300');
  }

  const url = `${OKX_HISTORY_CANDLES_URL}?instId=${INSTRUMENT}&bar=${INTERVAL}&after=${afterMs}&limit=${limit}`;
  const response = await fetchImpl(url);
  if (!response.ok) throw new Error(`OKX historical candles HTTP error: ${response.status}`);
  const payload = await response.json();
  if (payload?.code !== '0' || !Array.isArray(payload.data)) {
    throw new Error(`OKX historical candle API error: ${payload?.code ?? 'unknown'} ${payload?.msg ?? ''}`);
  }

  const byOpenTime = new Map();
  for (const row of payload.data) {
    if (!Array.isArray(row) || row.length < 9) {
      throw new Error('Unexpected OKX historical candle schema');
    }
    const openTimeMs = Number(row[0]);
    if (!Number.isSafeInteger(openTimeMs) || openTimeMs <= 0) {
      throw new Error('Invalid OKX historical candle timestamp');
    }
    if (openTimeMs >= afterMs || row[8] !== '1') continue;
    const closeTimeMs = openTimeMs + INTERVAL_MS;
    if (closeTimeMs > nowMs) continue;

    const open = finitePositive(row[1], 'historical open');
    const high = finitePositive(row[2], 'historical high');
    const low = finitePositive(row[3], 'historical low');
    const close = finitePositive(row[4], 'historical close');
    const volume = Number(row[6]);
    const quoteVolume = Number(row[7]);
    if (![volume, quoteVolume].every((v) => Number.isFinite(v) && v >= 0)) {
      throw new Error('OKX returned invalid historical candle volume');
    }
    if (high < Math.max(open, close, low) || low > Math.min(open, close, high)) {
      throw new Error('OKX returned inconsistent historical OHLC values');
    }

    byOpenTime.set(openTimeMs, {
      candleId: `${SYMBOL}:${INTERVAL}:${openTimeMs}`,
      symbol: SYMBOL,
      interval: INTERVAL,
      openTime: new Date(openTimeMs).toISOString(),
      closeTime: new Date(closeTimeMs).toISOString(),
      openTimeMs,
      closeTimeMs,
      open,
      high,
      low,
      close,
      volume,
      quoteVolume,
      sourceHash: await sha256(row),
      rawPayload: row,
      confirm: true,
    });
  }

  return [...byOpenTime.values()].sort((a, b) => a.openTimeMs - b.openTimeMs);
}


const OKX_OPEN_INTEREST_HISTORY_URL = 'https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-history';

/**
 * Fetch a bounded 15m open-interest history page for the single research
 * instrument. OKX rows are [timestamp, contracts, base currency, USD].
 */
export async function fetchOpenInterestHistory({
  fetchImpl,
  nowMs = Date.now(),
  limit = 100,
  end = null,
  requireFresh = true,
} = {}) {
  if (typeof fetchImpl !== 'function') throw new TypeError('TGCloud fetch implementation is required');
  if (!Number.isFinite(nowMs)) throw new TypeError('nowMs must be finite');
  if (!Number.isInteger(limit) || limit < 1 || limit > 100) {
    throw new RangeError('open-interest history limit must be an integer between 1 and 100');
  }

  if (end !== null && (!Number.isSafeInteger(Number(end)) || Number(end) <= 0)) {
    throw new RangeError('open-interest history end must be a positive millisecond timestamp');
  }
  if (typeof requireFresh !== 'boolean') throw new TypeError('requireFresh must be a boolean');
  const endParam = end === null ? '' : `&end=${Number(end)}`;
  const url = `${OKX_OPEN_INTEREST_HISTORY_URL}?instId=${INSTRUMENT}&period=15m&limit=${limit}${endParam}`;
  const response = await fetchImpl(url);
  if (!response.ok) throw new Error(`OKX open-interest history HTTP error: ${response.status}`);
  const payload = await response.json();
  if (payload?.code !== '0' || !Array.isArray(payload.data)) {
    throw new Error(`OKX open-interest history API error: ${payload?.code ?? 'unknown'} ${payload?.msg ?? ''}`);
  }

  const byTimestamp = new Map();
  for (const row of payload.data) {
    if (!Array.isArray(row) || row.length < 4) {
      throw new Error('Unexpected OKX open-interest history schema');
    }
    const timestampMs = Number(row[0]);
    if (!Number.isSafeInteger(timestampMs) || timestampMs <= 0 || timestampMs > nowMs + 60_000) {
      throw new Error('OKX returned invalid open-interest timestamp');
    }
    const openInterestContracts = Number(row[1]);
    const openInterestBase = Number(row[2]);
    const openInterestUsd = Number(row[3]);
    if (![openInterestContracts, openInterestBase, openInterestUsd]
      .every((value) => Number.isFinite(value) && value >= 0)) {
      throw new Error('OKX returned invalid open-interest values');
    }
    byTimestamp.set(timestampMs, {
      openInterestId: `${INSTRUMENT}:15m:${timestampMs}`,
      symbol: SYMBOL,
      instrument: INSTRUMENT,
      interval: '15m',
      observedAt: new Date(timestampMs).toISOString(),
      timestampMs,
      openInterestContracts,
      openInterestBase,
      openInterestUsd,
      sourceHash: await sha256(row),
      rawPayload: row,
    });
  }

  const samples = [...byTimestamp.values()].sort((a, b) => a.timestampMs - b.timestampMs);
  if (samples.length) {
    const latestAgeMs = nowMs - samples[samples.length - 1].timestampMs;
    if (requireFresh && (latestAgeMs < -60_000 || latestAgeMs > 60 * 60 * 1000)) {
      throw new Error('Latest OKX GRAMUSDT open-interest sample is stale');
    }
    if (end !== null && samples[samples.length - 1].timestampMs >= Number(end)) {
      throw new Error('OKX historical open-interest pagination did not move before its end cursor');
    }
  }
  return samples;
}


const OPEN_INTEREST_BAR_MS = 15 * 60 * 1000;

/**
 * OKX may revise the newest 15m open-interest point while its interval is
 * still forming. Keep only points at least one full interval old, with a
 * one-minute publication grace period, before treating them as immutable.
 */
export function filterClosedOpenInterestSamples(samples, nowMs = Date.now(), graceMs = 60_000) {
  if (!Array.isArray(samples)) throw new TypeError('open-interest samples must be an array');
  if (!Number.isFinite(nowMs)) throw new TypeError('nowMs must be finite');
  if (!Number.isFinite(graceMs) || graceMs < 0) throw new RangeError('graceMs must be a non-negative finite number');
  const currentBarStart = Math.floor(nowMs / OPEN_INTEREST_BAR_MS) * OPEN_INTEREST_BAR_MS;
  const closedThrough = currentBarStart - graceMs;
  return samples.filter((sample) => Number.isSafeInteger(sample?.timestampMs)
    && sample.timestampMs <= closedThrough);
}


/**
 * Resolve an append-only storage key for an OKX open-interest observation.
 * If OKX revises a recently recorded interval, preserve the original row and
 * append a hash-addressed revision. Revisions outside the one-hour mutable
 * window are rejected rather than silently rewriting old history.
 */
export function resolveOpenInterestStorageId(sample, existingRows, retrievedAt = new Date()) {
  if (!sample || typeof sample.openInterestId !== 'string' || typeof sample.sourceHash !== 'string') {
    throw new TypeError('open-interest sample identity is required');
  }
  if (!Array.isArray(existingRows)) throw new TypeError('existingRows must be an array');
  if (!(retrievedAt instanceof Date) || !Number.isFinite(retrievedAt.getTime())) {
    throw new TypeError('retrievedAt must be a valid Date');
  }
  const original = existingRows.find((row) => row.openInterestId === sample.openInterestId);
  if (!original || original.sourceHash === sample.sourceHash) {
    return original ? null : sample.openInterestId;
  }
  const revisionId = sample.openInterestId + ':' + sample.sourceHash;
  if (existingRows.some((row) => row.openInterestId === revisionId)) return null;
  const ageMs = retrievedAt.getTime() - sample.timestampMs;
  if (!Number.isFinite(ageMs) || ageMs < -60_000 || ageMs > 60 * 60 * 1000) {
    throw new Error('Immutable OKX open-interest sample changed outside revision window: ' + sample.openInterestId);
  }
  return revisionId;
}



/**
 * Fetch one timestamped snapshot of the current GRAMUSDT funding estimate.
 * fundingRate is an estimate, never a realized settlement; keep both fields
 * separate and preserve the exchange timestamp for causal research joins.
 */
export async function fetchCurrentFundingRate({ fetchImpl, nowMs = Date.now() } = {}) {
  if (typeof fetchImpl !== 'function') throw new TypeError('TGCloud fetch implementation is required');
  if (!Number.isFinite(nowMs)) throw new TypeError('nowMs must be finite');
  const response = await fetchImpl(`${OKX_FUNDING_RATE_URL}?instId=${INSTRUMENT}`);
  if (!response.ok) throw new Error(`OKX current funding rate HTTP error: ${response.status}`);
  const payload = await response.json();
  if (payload?.code !== '0' || !Array.isArray(payload.data) || payload.data.length !== 1) {
    throw new Error(`OKX current funding rate API error: ${payload?.code ?? 'unknown'} ${payload?.msg ?? ''}`);
  }
  const row = payload.data[0];
  if (row?.instId !== INSTRUMENT) throw new Error('OKX returned funding data for an unexpected instrument');
  const ts = Number(row.ts);
  const fundingTimeMs = Number(row.fundingTime);
  const nextFundingTimeMs = Number(row.nextFundingTime);
  if (![ts, fundingTimeMs, nextFundingTimeMs].every(Number.isSafeInteger)
      || ts <= 0 || fundingTimeMs <= 0 || nextFundingTimeMs <= fundingTimeMs) {
    throw new Error('OKX returned invalid current funding timestamps');
  }
  if (ts > nowMs + 60_000 || nowMs - ts > 10 * 60 * 1000) {
    throw new Error('Latest OKX current funding rate snapshot is stale or future-dated');
  }
  const fundingRate = Number(row.fundingRate);
  if (!Number.isFinite(fundingRate)) throw new Error('OKX returned invalid predicted fundingRate');
  const optionalRate = (value, name) => {
    if (value === '' || value === null || value === undefined) return null;
    const parsed = Number(value);
    if (!Number.isFinite(parsed)) throw new Error(`OKX returned invalid ${name}`);
    return parsed;
  };
  const settFundingRate = optionalRate(row.settFundingRate, 'settFundingRate');
  const premium = optionalRate(row.premium, 'premium');
  const minFundingRate = optionalRate(row.minFundingRate, 'minFundingRate');
  const maxFundingRate = optionalRate(row.maxFundingRate, 'maxFundingRate');
  if (minFundingRate !== null && maxFundingRate !== null && minFundingRate > maxFundingRate) {
    throw new Error('OKX returned inconsistent funding rate bounds');
  }
  const snapshot = {
    snapshotId: `${INSTRUMENT}:${ts}:${fundingTimeMs}`,
    symbol: SYMBOL,
    instrument: INSTRUMENT,
    observedAt: new Date(ts).toISOString(),
    observedAtMs: ts,
    fundingTime: new Date(fundingTimeMs).toISOString(),
    fundingTimeMs,
    nextFundingTime: new Date(nextFundingTimeMs).toISOString(),
    nextFundingTimeMs,
    fundingIntervalMs: nextFundingTimeMs - fundingTimeMs,
    fundingRate,
    settFundingRate,
    settState: String(row.settState ?? 'unknown'),
    premium,
    minFundingRate,
    maxFundingRate,
    method: String(row.method ?? 'unknown'),
    formulaType: String(row.formulaType ?? 'unknown'),
    sourceHash: await sha256(row),
    rawPayload: row,
  };
  if (!['processing', 'settled'].includes(snapshot.settState)) {
    throw new Error('OKX returned an unknown funding settlement state');
  }
  return snapshot;
}
