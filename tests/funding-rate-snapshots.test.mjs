import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { fetchCurrentFundingRate } from '../tgcloud/lib/okx.js';

const nowMs = 1_800_000_000_000;
function response(data, code = '0') {
  return { ok: true, json: async () => ({ code, msg: '', data }) };
}
function row(overrides = {}) {
  return {
    instId: 'GRAM-USDT-SWAP',
    instType: 'SWAP',
    ts: String(nowMs - 1_000),
    fundingTime: String(nowMs + 60 * 60 * 1000),
    nextFundingTime: String(nowMs + 5 * 60 * 60 * 1000),
    fundingRate: '0.00012',
    settFundingRate: '0.00008',
    settState: 'processing',
    premium: '-0.0002',
    minFundingRate: '-0.00375',
    maxFundingRate: '0.00375',
    method: 'current_period',
    formulaType: 'withRate',
    ...overrides,
  };
}

test('parses current funding estimate separately from the settled rate', async () => {
  const urls = [];
  const snapshot = await fetchCurrentFundingRate({
    nowMs,
    fetchImpl: async (url) => { urls.push(url); return response([row()]); },
  });
  assert.match(urls[0], /public\/funding-rate\?instId=GRAM-USDT-SWAP$/);
  assert.equal(snapshot.instrument, 'GRAM-USDT-SWAP');
  assert.equal(snapshot.fundingRate, 0.00012);
  assert.equal(snapshot.settFundingRate, 0.00008);
  assert.equal(snapshot.fundingIntervalMs, 4 * 60 * 60 * 1000);
  assert.equal(snapshot.premium, -0.0002);
  assert.equal(snapshot.settState, 'processing');
  assert.equal(snapshot.observedAtMs, nowMs - 1_000);
  assert.ok(snapshot.sourceHash.length === 64);
});

test('rejects another instrument and invalid funding intervals', async () => {
  await assert.rejects(fetchCurrentFundingRate({
    nowMs, fetchImpl: async () => response([row({ instId: 'BTC-USDT-SWAP' })]),
  }), /unexpected instrument/);
  await assert.rejects(fetchCurrentFundingRate({
    nowMs, fetchImpl: async () => response([row({ nextFundingTime: String(nowMs) })]),
  }), /invalid current funding timestamps/);
});

test('rejects stale snapshots and invalid predicted funding rates', async () => {
  await assert.rejects(fetchCurrentFundingRate({
    nowMs, fetchImpl: async () => response([row({ ts: String(nowMs - 11 * 60 * 1000) })]),
  }), /stale or future-dated/);
  await assert.rejects(fetchCurrentFundingRate({
    nowMs, fetchImpl: async () => response([row({ fundingRate: 'NaN' })]),
  }), /invalid predicted fundingRate/);
});

test('rejects missing and malformed API responses', async () => {
  await assert.rejects(fetchCurrentFundingRate({
    nowMs, fetchImpl: async () => response([]),
  }), /API error/);
  await assert.rejects(fetchCurrentFundingRate({
    nowMs, fetchImpl: async () => ({ ok: false, status: 503 }),
  }), /HTTP error/);
});


test('schedules current funding snapshots and exposes separate estimate status', async () => {
  const config = JSON.parse(await readFile(new URL('../tgcloud.jsonc', import.meta.url), 'utf8'));
  assert.deepEqual(config.schedules['gramusdt-funding-rate-snapshot-collection'], {
    task: 'gramFundingRateSnapshotResearch',
    cron: '14,29,44,59 * * * *',
  });
  const statusSource = await readFile(new URL('../tgcloud/endpoints/getStatus.js', import.meta.url), 'utf8');
  assert.match(statusSource, /fundingRateEstimate/);
  assert.match(statusSource, /predictedFundingRate/);
  assert.match(statusSource, /settledFundingRate/);
  assert.match(statusSource, /fundingSnapshotAgeMs/);
});
