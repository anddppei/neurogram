import { fetch } from 'sdk';
import { fetchFundingRateHistory } from '../lib/okx.js';
import { persistFundingRates } from '../lib/shadowStore.js';

/**
 * Daily bounded backfill of the available OKX realized funding history.
 * The frequent collector remains intentionally small; this separate task
 * fills older records without increasing every 15-minute collection run.
 */
export default async function gramFundingHistoryBackfillTask() {
  const startedAt = new Date();
  const rates = await fetchFundingRateHistory({
    fetchImpl: fetch,
    limit: 400,
    maxPages: 10,
    nowMs: startedAt.getTime(),
  });
  const inserted = await persistFundingRates(rates, new Date());
  return {
    status: 'success',
    symbol: 'GRAMUSDT',
    instrument: 'GRAM-USDT-SWAP',
    fundingCollection: 'daily_bounded_90_day_realized_history_backfill',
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
