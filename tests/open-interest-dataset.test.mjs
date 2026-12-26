import test from 'node:test';
import assert from 'node:assert/strict';
import { buildOpenInterestResearchDataset } from '../tgcloud/lib/openInterestDataset.js';

const BAR_MS = 15 * 60 * 1000;
const startMs = Date.parse('2026-10-01T00:00:00.000Z');

function makeCandles(count, gaps = new Set()) {
  return Array.from({ length: count }, (_, index) => {
    const openTimeMs = startMs + index * BAR_MS;
    return {
      symbol: 'GRAMUSDT',
      interval: '15m',
      openTime: new Date(openTimeMs).toISOString(),
      closeTime: new Date(openTimeMs + BAR_MS).toISOString(),
      open: 1 + index / 100_000,
      high: 1.01 + index / 100_000,
      low: 0.99 + index / 100_000,
      close: 1.005 + index / 100_000,
      volume: 100 + index,
      omitted: gaps.has(index),
    };
  }).filter((candle) => !candle.omitted);
}

function makeOi(candles) {
  return candles.map((candle, index) => ({
    symbol: 'GRAMUSDT',
    instrument: 'GRAM-USDT-SWAP',
    interval: '15m',
    observedAt: candle.openTime,
    openInterestContracts: 1000 + index,
    openInterestBase: 10_000 + index,
    openInterestUsd: 50_000 + index,
    retrievedAt: new Date(Date.parse(candle.openTime) + 60_000),
  }));
}

test('exports only the latest revision of exact-open-time GRAMUSDT matches', () => {
  const candles = makeCandles(3005);
  const oi = makeOi(candles);
  const revised = {
    ...oi[100],
    openInterestContracts: 9999,
    openInterestBase: 99999,
    openInterestUsd: 999999,
    retrievedAt: new Date(Date.parse(oi[100].retrievedAt) + 60_000),
  };
  oi.push(revised);
  oi.push({ ...oi[0], symbol: 'BTCUSDT', instrument: 'BTC-USDT-SWAP' });

  const result = buildOpenInterestResearchDataset({ candles, openInterestSamples: oi });
  assert.equal(result.ready, true);
  assert.equal(result.symbol, 'GRAMUSDT');
  assert.equal(result.alignment, 'exact_candle_open_time');
  assert.equal(result.exactOpenTimeMatches, 3005);
  assert.equal(result.uniqueOpenInterestTimestamps, 3005);
  assert.equal(result.openInterestRevisionRows, 1);
  assert.equal(result.exportedRows, 3005);
  assert.match(result.csv, /^open_time,open,high,low,close,volume,open_interest_contracts/);
  assert.match(result.csv, /9999,99999,999999/);
  assert.equal(result.paperOnly, true);
  assert.equal(result.realOrdersEnabled, false);
  assert.equal(result.forecastCreationEnabled, false);
  assert.equal(result.championActivated, false);
});

test('withholds export when 3,000 matches are not one contiguous 15m run', () => {
  const candles = makeCandles(3001, new Set([1500]));
  const oi = makeOi(candles);
  const result = buildOpenInterestResearchDataset({ candles, openInterestSamples: oi });

  assert.equal(result.exactOpenTimeMatches, 3000);
  assert.equal(result.longestContiguousRows, 1500);
  assert.equal(result.ready, false);
  assert.equal(result.exportedRows, 0);
  assert.equal(result.csv, null);
});

test('detects close-time offset instead of silently shifting OI timestamps', () => {
  const candles = makeCandles(10);
  const oi = makeOi(candles).map((sample) => ({
    ...sample,
    observedAt: new Date(Date.parse(sample.observedAt) + BAR_MS).toISOString(),
  }));
  const result = buildOpenInterestResearchDataset({ candles, openInterestSamples: oi });

  assert.equal(result.exactOpenTimeMatches, 9);
  assert.equal(result.closeTimeOffsetMatches, 10);
  assert.equal(result.alignment, 'oi_matches_candle_close_time_review_required');
  assert.equal(result.ready, false);
  assert.equal(result.csv, null);
});

test('withholds export when open-time and close-time timestamp interpretations are tied', () => {
  const candles = makeCandles(11);
  const oi = makeOi(candles.slice(1));
  const result = buildOpenInterestResearchDataset({ candles, openInterestSamples: oi });

  assert.equal(result.exactOpenTimeMatches, 10);
  assert.equal(result.closeTimeOffsetMatches, 10);
  assert.equal(result.alignment, 'ambiguous_timestamp_alignment');
  assert.equal(result.ready, false);
  assert.equal(result.csv, null);
});

test('rejects invalid inputs and does not export another instrument or interval', () => {
  assert.throws(
    () => buildOpenInterestResearchDataset({ candles: null, openInterestSamples: [] }),
    /must be arrays/,
  );
  const candles = makeCandles(3000).map((candle) => ({ ...candle, symbol: 'OTHER' }));
  const oi = makeOi(makeCandles(3000));
  const result = buildOpenInterestResearchDataset({ candles, openInterestSamples: oi });
  assert.equal(result.totalCandleRows, 0);
  assert.equal(result.exactOpenTimeMatches, 0);
  assert.equal(result.ready, false);
});
