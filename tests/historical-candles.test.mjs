import test from 'node:test';
import assert from 'node:assert/strict';
import { fetchHistoricalClosedCandles } from '../tgcloud/lib/okx.js';

const BAR_MS = 15 * 60 * 1000;
const nowMs = 1_800_000_000_000;

function row(openTimeMs, open, high, low, close, confirm = '1') {
  return [
    String(openTimeMs), String(open), String(high), String(low), String(close),
    '100', '100', '100', confirm,
  ];
}

function response(data) {
  return { ok: true, json: async () => ({ code: '0', msg: '', data }) };
}

test('historical recovery requests one bounded page older than its cursor', async () => {
  const afterMs = nowMs - BAR_MS;
  const urls = [];
  const candles = await fetchHistoricalClosedCandles({
    fetchImpl: async (url) => {
      urls.push(url);
      return response([
        row(afterMs - BAR_MS, 1.01, 1.03, 1.00, 1.02),
        row(afterMs - 2 * BAR_MS, 1.00, 1.02, 0.99, 1.01),
        row(afterMs, 1.02, 1.04, 1.01, 1.03),
        row(afterMs - 3 * BAR_MS, 1.02, 1.04, 1.01, 1.03, '0'),
      ]);
    },
    afterMs,
    nowMs,
    limit: 100,
  });

  assert.equal(urls.length, 1);
  assert.match(urls[0], /\/api\/v5\/market\/history-candles\?/);
  assert.match(urls[0], new RegExp('after=' + afterMs));
  assert.match(urls[0], /bar=15m&after=/);
  assert.match(urls[0], /limit=100$/);
  assert.equal(candles.length, 2);
  assert.deepEqual(candles.map((c) => c.openTimeMs), [afterMs - 2 * BAR_MS, afterMs - BAR_MS]);
  assert.equal(candles[0].candleId, 'GRAMUSDT:15m:' + (afterMs - 2 * BAR_MS));
  assert.equal(candles[0].confirm, true);
  assert.equal(candles[0].sourceHash.length, 64);
});

test('historical recovery rejects malformed and inconsistent records', async () => {
  await assert.rejects(
    fetchHistoricalClosedCandles({
      fetchImpl: async () => response([['bad', '1', '2', '0.5', '1.5', '1', '1', '1', '1']]),
      afterMs: nowMs,
      nowMs,
    }),
    /timestamp/,
  );
  await assert.rejects(
    fetchHistoricalClosedCandles({
      fetchImpl: async () => response([row(nowMs - BAR_MS, 1.0, 0.9, 0.8, 1.1)]),
      afterMs: nowMs,
      nowMs,
    }),
    /inconsistent/,
  );
});

test('historical recovery validates cursor and page limit', async () => {
  await assert.rejects(
    fetchHistoricalClosedCandles({ fetchImpl: async () => response([]), afterMs: 0, nowMs }),
    /afterMs/,
  );
  await assert.rejects(
    fetchHistoricalClosedCandles({ fetchImpl: async () => response([]), afterMs: nowMs, nowMs, limit: 301 }),
    /limit/,
  );
  await assert.rejects(
    fetchHistoricalClosedCandles({ afterMs: nowMs, nowMs }),
    /fetch implementation/,
  );
});
