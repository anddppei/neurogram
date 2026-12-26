import test from 'node:test';
import assert from 'node:assert/strict';
import { fetchClosedMarkPriceCandles } from '../tgcloud/lib/okx.js';

const BAR_MS = 15 * 60 * 1000;
const nowMs = 1_800_000_000_000;

function row(openTimeMs, open, high, low, close, confirm = '1') {
  return [String(openTimeMs), String(open), String(high), String(low), String(close), confirm];
}

function response(data) {
  return { ok: true, json: async () => ({ code: '0', msg: '', data }) };
}

test('mark-price parser keeps only confirmed GRAMUSDT 15m candles and derives close timestamps', async () => {
  const urls = [];
  const data = [
    row(nowMs - BAR_MS, 1.01, 1.03, 1.00, 1.02),
    row(nowMs - 2 * BAR_MS, 1.00, 1.02, 0.99, 1.01),
    row(nowMs, 1.02, 1.04, 1.01, 1.03, '0'),
  ];
  const candles = await fetchClosedMarkPriceCandles({
    fetchImpl: async (url) => {
      urls.push(url);
      return response(data);
    },
    nowMs,
    limit: 100,
  });

  assert.equal(urls.length, 1);
  assert.match(urls[0], /instId=GRAM-USDT-SWAP&bar=15m&limit=100$/);
  assert.equal(candles.length, 2);
  assert.equal(candles[0].instrument, 'GRAM-USDT-SWAP');
  assert.equal(candles[0].symbol, 'GRAMUSDT');
  assert.equal(candles[0].interval, '15m');
  assert.equal(candles[0].closeTime, new Date(nowMs - BAR_MS).toISOString());
  assert.equal(candles[1].closeTime, new Date(nowMs).toISOString());
  assert.equal(candles[1].close, 1.02);
  assert.equal(candles[1].confirm, true);
  assert.equal(candles[1].sourceHash.length, 64);
});

test('mark-price parser rejects malformed and inconsistent OHLC records', async () => {
  await assert.rejects(
    fetchClosedMarkPriceCandles({
      fetchImpl: async () => response([['bad', '1', '2', '0.5', '1.5', '1']]),
      nowMs,
    }),
    /timestamp/,
  );
  await assert.rejects(
    fetchClosedMarkPriceCandles({
      fetchImpl: async () => response([row(nowMs - BAR_MS, 1.0, 0.9, 0.8, 1.1)]),
      nowMs,
    }),
    /inconsistent/,
  );
});

test('mark-price parser rejects stale latest confirmed data', async () => {
  await assert.rejects(
    fetchClosedMarkPriceCandles({
      fetchImpl: async () => response([row(nowMs - 4 * BAR_MS, 1.0, 1.1, 0.9, 1.05)]),
      nowMs,
    }),
    /stale/,
  );
});

test('mark-price parser validates limit and fetch implementation', async () => {
  await assert.rejects(
    fetchClosedMarkPriceCandles({ fetchImpl: async () => response([]), nowMs, limit: 101 }),
    /limit/,
  );
  await assert.rejects(
    fetchClosedMarkPriceCandles({ nowMs }),
    /fetch implementation/,
  );
});
