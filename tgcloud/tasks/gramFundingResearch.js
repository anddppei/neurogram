import { fetch } from 'sdk';
import { fetchFundingRateHistory } from '../lib/okx.js';
import { persistFundingRates } from '../lib/shadowStore.js';

export default async function gramFundingResearchTask() {
  const startedAt = new Date();
  const rates = await fetchFundingRateHistory({
    fetchImpl: fetch,
    limit: 100,
    maxPages: 1,
  });
  const inserted = await persistFundingRates(rates, new Date());
  return {
    status: 'success',
    symbol: 'GRAMUSDT',
    instrument: 'GRAM-USDT-SWAP',
    fundingCollection: 'public_realized_settlements',
    fundingRatesFetched: rates.length,
    fundingRatesInserted: inserted,
    fundingPagesFetched: rates.pagesFetched,
    fundingCoverageStart: rates[0]?.fundingTime ?? null,
    fundingCoverageEnd: rates[rates.length - 1]?.fundingTime ?? null,
    fundingHistoryWindowLimited: rates.historyWindowLimited,
    collectedAt: startedAt.toISOString(),
    forecastCreation: 'disabled',
    realOrdersEnabled: false,
  };
}
