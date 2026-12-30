import test from 'node:test';
import assert from 'node:assert/strict';
import { fetchFundingRateHistory } from '../tgcloud/lib/okx.js';

function record(fundingTime, realizedRate = '0.001') {
  return {
    instId: 'GRAM-USDT-SWAP',
    instType: 'SWAP',
    fundingTime: String(fundingTime),
    fundingRate: '0.002',
    realizedRate,
    method: 'current_period',
    formulaType: 'withRate',
  };
}

function response(data) {
  return { ok: true, json: async () => ({ code: '0', msg: '', data }) };
}

test('funding history uses realizedRate and paginates older records', async () => {
  const nowMs = 1_800_000_000_000;
  const times = [nowMs - 3_600_000, nowMs - 7_200_000, nowMs - 10_800_000];
  const urls = [];
  const pages = [
    [record(times[0]), record(times[1])],
    [record(times[2])],
  ];
  const rates = await fetchFundingRateHistory({
    nowMs,
    limit: 2,
    fetchImpl: async (url) => {
      urls.push(url);
      return response(pages[urls.length - 1]);
    },
  });

  assert.equal(urls.length, 2);
  assert.match(urls[0], /instId=GRAM-USDT-SWAP&limit=2$/);
  assert.ok(urls[1].includes(`after=${times[1]}`));
  assert.deepEqual(rates.map((item) => item.fundingTimeMs), [...times].reverse());
  assert.equal(rates[0].realizedRate, 0.001);
  assert.equal(rates[0].fundingRate, 0.002);
  assert.equal(rates[0].instrument, 'GRAM-USDT-SWAP');
  assert.equal(rates.pagesFetched, 2);
});

test('funding history never substitutes predicted rate when realizedRate is missing', async () => {
  const nowMs = 1_800_000_000_000;
  await assert.rejects(
    fetchFundingRateHistory({
      nowMs,
      limit: 1,
      fetchImpl: async () => response([record(nowMs - 3_600_000, '')]),
    }),
    /realizedRate/,
  );
});

test('funding history rejects records for another instrument', async () => {
  const nowMs = 1_800_000_000_000;
  await assert.rejects(
    fetchFundingRateHistory({
      nowMs,
      limit: 1,
      fetchImpl: async () => response([{ ...record(nowMs - 3_600_000), instId: 'BTC-USDT-SWAP' }]),
    }),
    /unexpected instrument/,
  );
});

test('funding history counts duplicate rows within a page and rejects conflicting duplicates', async () => {
  const nowMs = 1_800_000_000_000;
  const item = record(nowMs - 3_600_000, '0.001');
  const rates = await fetchFundingRateHistory({
    nowMs,
    limit: 3,
    fetchImpl: async () => response([item, { ...item }]),
  });
  assert.equal(rates.length, 1);
  assert.equal(rates.duplicateFundingRecordCount, 1);

  await assert.rejects(
    fetchFundingRateHistory({
      nowMs,
      limit: 3,
      fetchImpl: async () => response([item, record(nowMs - 3_600_000, '0.009')]),
    }),
    /conflicting realized funding records/,
  );
});

test('funding history counts identical duplicates across page boundaries', async () => {
  const nowMs = 1_800_000_000_000;
  const times = [nowMs - 3_600_000, nowMs - 7_200_000, nowMs - 10_800_000];
  const pages = [
    [record(times[0]), record(times[1])],
    [record(times[1]), record(times[2])],
    [],
  ];
  let page = 0;
  const rates = await fetchFundingRateHistory({
    nowMs,
    limit: 2,
    fetchImpl: async () => response(pages[page++]),
  });
  assert.equal(rates.length, 3);
  assert.equal(rates.duplicateFundingRecordCount, 0);
  assert.equal(rates.paginationOverlapCount, 1);
  assert.equal(rates.pagesFetched, 3);
});

test('counts identical funding rows repeated across pagination pages', async () => {
  const nowMs = 1_800_000_000_000;
  const times = [nowMs - 3_600_000, nowMs - 7_200_000, nowMs - 10_800_000];
  const pages = [
    [record(times[0]), record(times[1])],
    [record(times[1]), record(times[2])],
  ];
  let page = 0;
  const rates = await fetchFundingRateHistory({
    nowMs,
    limit: 2,
    maxPages: 2,
    fetchImpl: async () => response(pages[page++]),
  });
  assert.equal(rates.length, 3);
  assert.equal(rates.duplicateFundingRecordCount, 0);
  assert.equal(rates.paginationOverlapCount, 1);
  assert.equal(rates.pagesFetched, 2);
});


test('funding history reports when its bounded page budget truncates pagination', async () => {
  const nowMs = 1_800_000_000_000;
  const rates = await fetchFundingRateHistory({
    nowMs, limit: 1, maxPages: 1,
    fetchImpl: async () => response([record(nowMs - 3_600_000)]),
  });
  assert.equal(rates.paginationStopReason, 'max_pages_reached');
  assert.equal(rates.paginationComplete, false);
  assert.equal(rates.maxPagesReached, true);
});

test('funding history distinguishes a short final page from a page-budget stop', async () => {
  const nowMs = 1_800_000_000_000;
  const rates = await fetchFundingRateHistory({
    nowMs, limit: 3, maxPages: 3,
    fetchImpl: async () => response([record(nowMs - 3_600_000)]),
  });
  assert.equal(rates.paginationStopReason, 'short_page');
  assert.equal(rates.paginationComplete, true);
  assert.equal(rates.maxPagesReached, false);
});

test('funding history reports cursor stalls rather than claiming complete coverage', async () => {
  const nowMs = 1_800_000_000_000;
  const item = record(nowMs - 3_600_000);
  let page = 0;
  const rates = await fetchFundingRateHistory({
    nowMs, limit: 1, maxPages: 3,
    fetchImpl: async () => response(page++ === 0 ? [item] : [item]),
  });
  assert.equal(rates.paginationStopReason, 'cursor_stalled');
  assert.equal(rates.paginationComplete, false);
  assert.equal(rates.maxPagesReached, false);
});
