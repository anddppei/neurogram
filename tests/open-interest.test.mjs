import test from 'node:test';
import assert from 'node:assert/strict';
import { fetchOpenInterestHistory, filterClosedOpenInterestSamples, resolveOpenInterestStorageId } from '../tgcloud/lib/okx.js';

const nowMs = 1_800_000_000_000;
const BAR_MS = 15 * 60 * 1000;

function response(data, code = '0', msg = '') {
  return { ok: true, json: async () => ({ code, msg, data }) };
}

test('open interest parser fetches bounded GRAMUSDT 15m samples and preserves all units', async () => {
  const urls = [];
  const samples = await fetchOpenInterestHistory({
    fetchImpl: async (url) => {
      urls.push(url);
      return response([
        [String(nowMs - BAR_MS), '12345.5', '123456.7', '987654.3'],
        [String(nowMs - 2 * BAR_MS), '12000', '120000', '960000'],
        [String(nowMs - BAR_MS), '12345.5', '123456.7', '987654.3'],
      ]);
    },
    nowMs,
    limit: 100,
  });

  assert.equal(urls.length, 1);
  assert.match(urls[0], /instId=GRAM-USDT-SWAP/);
  assert.match(urls[0], /period=15m/);
  assert.match(urls[0], /limit=100$/);
  assert.equal(samples.length, 2);
  assert.deepEqual(samples.map((sample) => sample.timestampMs), [nowMs - 2 * BAR_MS, nowMs - BAR_MS]);
  assert.equal(samples[1].symbol, 'GRAMUSDT');
  assert.equal(samples[1].instrument, 'GRAM-USDT-SWAP');
  assert.equal(samples[1].openInterestContracts, 12345.5);
  assert.equal(samples[1].openInterestBase, 123456.7);
  assert.equal(samples[1].openInterestUsd, 987654.3);
  assert.equal(samples[1].sourceHash.length, 64);
});

test('open interest parser validates response, timestamp, values, and freshness', async () => {
  await assert.rejects(
    fetchOpenInterestHistory({ fetchImpl: async () => response([], '51001', 'Instrument ID does not exist'), nowMs }),
    /API error/,
  );
  await assert.rejects(
    fetchOpenInterestHistory({ fetchImpl: async () => response([['bad', '1', '1', '1']]), nowMs }),
    /timestamp/,
  );
  await assert.rejects(
    fetchOpenInterestHistory({ fetchImpl: async () => response([[String(nowMs - BAR_MS), '-1', '1', '1']]), nowMs }),
    /invalid open-interest values/,
  );
  await assert.rejects(
    fetchOpenInterestHistory({ fetchImpl: async () => response([[String(nowMs - 2 * 60 * 60 * 1000), '1', '1', '1']]), nowMs }),
    /stale/,
  );
});

test('open interest parser accepts an empty history without fabricating samples', async () => {
  const samples = await fetchOpenInterestHistory({
    fetchImpl: async () => response([]),
    nowMs,
  });
  assert.deepEqual(samples, []);
});

test('open interest parser validates the bounded page limit and fetch implementation', async () => {
  await assert.rejects(
    fetchOpenInterestHistory({ fetchImpl: async () => response([]), nowMs, limit: 101 }),
    /limit/,
  );
  await assert.rejects(
    fetchOpenInterestHistory({ nowMs }),
    /fetch implementation/,
  );
});


test('open interest history supports bounded historical pagination without live freshness checks', async () => {
  const end = nowMs - 20 * BAR_MS;
  let requestedUrl = '';
  const historical = await fetchOpenInterestHistory({
    fetchImpl: async (url) => {
      requestedUrl = url;
      return response([
        [String(end - 2 * BAR_MS), '10', '100', '1000'],
        [String(end - BAR_MS), '11', '110', '1100'],
      ]);
    },
    nowMs,
    limit: 100,
    end,
    requireFresh: false,
  });
  assert.match(requestedUrl, new RegExp(`end=${end}$`));
  assert.equal(historical.length, 2);
  assert.ok(historical.every((sample) => sample.timestampMs < end));
  await assert.rejects(
    fetchOpenInterestHistory({ fetchImpl: async () => response([]), nowMs, end: -1 }),
    /end/,
  );
});


test('open interest collector excludes the still-forming 15m point until the next interval closes', () => {
  const nowMs = Date.parse('2026-12-26T17:51:00.000Z');
  const samples = [
    { timestampMs: Date.parse('2026-12-26T17:30:00.000Z'), openInterestUsd: 100 },
    { timestampMs: Date.parse('2026-12-26T17:45:00.000Z'), openInterestUsd: 110 },
  ];
  assert.deepEqual(
    filterClosedOpenInterestSamples(samples, nowMs).map((sample) => sample.timestampMs),
    [Date.parse('2026-12-26T17:30:00.000Z')],
  );
  const afterNextInterval = Date.parse('2026-12-26T18:01:00.000Z');
  assert.deepEqual(
    filterClosedOpenInterestSamples(samples, afterNextInterval),
    samples,
  );
});


test('open interest revisions are append-only and bounded to the recent mutable window', () => {
  const sample = {
    openInterestId: 'GRAM-USDT-SWAP:15m:1798307100000',
    timestampMs: Date.parse('2026-12-26T17:45:00.000Z'),
    sourceHash: 'new-hash',
  };
  const retrievedAt = new Date('2026-12-26T18:01:00.000Z');
  const original = { openInterestId: sample.openInterestId, sourceHash: 'old-hash' };
  assert.equal(resolveOpenInterestStorageId(sample, [], retrievedAt), sample.openInterestId);
  assert.equal(resolveOpenInterestStorageId(sample, [ { ...original, sourceHash: 'new-hash' } ], retrievedAt), null);
  assert.equal(resolveOpenInterestStorageId(sample, [original], retrievedAt), sample.openInterestId + ':new-hash');
  assert.equal(resolveOpenInterestStorageId(sample, [original, { openInterestId: sample.openInterestId + ':new-hash', sourceHash: 'new-hash' }], retrievedAt), null);
  assert.throws(
    () => resolveOpenInterestStorageId(sample, [original], new Date('2026-12-26T19:00:01.000Z')),
    /outside revision window/,
  );
});
