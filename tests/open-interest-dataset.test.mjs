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

function makeOi(candles, retrievalDelayMs = 60_000) {
  return candles.map((candle, index) => ({
    symbol: 'GRAMUSDT',
    instrument: 'GRAM-USDT-SWAP',
    interval: '15m',
    observedAt: candle.openTime,
    openInterestContracts: 1000 + index,
    openInterestBase: 10_000 + index,
    openInterestUsd: 50_000 + index,
    retrievedAt: new Date(Date.parse(candle.closeTime) + retrievalDelayMs),
  }));
}

test('assigns finalized OI only to a candle close after the value was retrieved', () => {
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
  assert.equal(result.alignment, 'causal_retrieval_time_to_candle_close');
  assert.equal(result.causallyAvailableRows, 3004);
  assert.equal(result.openInterestRevisionRows, 1);
  assert.equal(result.exportedRows, 3004);
  assert.match(result.csv, /^open_time,open,high,low,close,volume,open_interest_contracts/);
  assert.match(result.csv, /9999,99999,999999/);
  assert.match(result.csv, /oi_observed_at,oi_retrieved_at/);
  assert.equal(result.paperOnly, true);
  assert.equal(result.realOrdersEnabled, false);
  assert.equal(result.forecastCreationEnabled, false);
  assert.equal(result.championActivated, false);
});

test('does not attach a sample to a candle that closed before retrieval', () => {
  const candles = makeCandles(3);
  const oi = [{
    ...makeOi(candles.slice(0, 1))[0],
    retrievedAt: new Date(Date.parse(candles[0].closeTime) + 60_000),
  }];
  const result = buildOpenInterestResearchDataset({ candles, openInterestSamples: oi });
  assert.equal(result.causallyAvailableRows, 1);
  assert.equal(result.firstCausallyMatchedOpenTime, candles[1].openTime);
  assert.equal(result.csv, null);
  assert.equal(result.ready, false);
});

test('withholds export when causal matches are fragmented into runs below 3,000 rows', () => {
  const candles = makeCandles(3002, new Set([1500]));
  const oi = makeOi(candles);
  const result = buildOpenInterestResearchDataset({ candles, openInterestSamples: oi });
  assert.equal(result.ready, false);
  assert.equal(result.exportedRows, 0);
  assert.equal(result.csv, null);
  assert.ok(result.longestContiguousRows < 3000);
});

test('does not reuse a delayed sample beyond the bounded availability window', () => {
  const candles = makeCandles(3);
  const oi = [{
    ...makeOi(candles.slice(0, 1))[0],
    retrievedAt: new Date(Date.parse(candles[0].closeTime) + 60 * 60 * 1000),
  }];
  const result = buildOpenInterestResearchDataset({ candles, openInterestSamples: oi });
  assert.equal(result.causallyAvailableRows, 0);
  assert.equal(result.skippedLateSamples, 1);
  assert.equal(result.ready, false);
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
  assert.equal(result.causallyAvailableRows, 0);
  assert.equal(result.ready, false);
});
