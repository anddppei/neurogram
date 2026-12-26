import { fetch } from 'sdk';
import { fetchOpenInterestHistory } from '../lib/okx.js';
import { persistOpenInterestSamples } from '../lib/shadowStore.js';

export default async function gramOpenInterestResearchTask() {
  const startedAt = new Date();
  const samples = await fetchOpenInterestHistory({
    fetchImpl: fetch,
    nowMs: Date.now(),
    limit: 100,
  });
  const inserted = await persistOpenInterestSamples(samples, new Date());
  const latest = samples[samples.length - 1] ?? null;

  return {
    status: samples.length ? 'success' : 'no_data',
    symbol: 'GRAMUSDT',
    instrument: 'GRAM-USDT-SWAP',
    interval: '15m',
    collection: 'okx_contract_open_interest_history',
    samplesFetched: samples.length,
    samplesInserted: inserted,
    latestObservedAt: latest?.observedAt ?? null,
    latestOpenInterestContracts: latest?.openInterestContracts ?? null,
    latestOpenInterestBase: latest?.openInterestBase ?? null,
    latestOpenInterestUsd: latest?.openInterestUsd ?? null,
    collectedAt: startedAt.toISOString(),
    forecastCreation: 'disabled',
    realOrdersEnabled: false,
  };
}
