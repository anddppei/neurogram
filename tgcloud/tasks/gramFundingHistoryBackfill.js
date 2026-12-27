import { db, fetch } from 'sdk';
import { and, asc, eq, gte, lte } from 'sdk/db';
import { fundingRateSnapshots } from '../schema.js';
import { fetchFundingRateHistory } from '../lib/okx.js';
import { auditFundingSettlementCoverage } from '../lib/fundingSettlementAudit.js';
import { persistFundingRates } from '../lib/shadowStore.js';

/**
 * Daily bounded backfill of the available OKX realized funding history.
 * Also compares settled snapshots with realized settlements; no fixed cadence
 * is assumed because OKX can adjust an instrument's settlement interval.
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
  const firstSnapshot = await db.select().from(fundingRateSnapshots)
    .where(eq(fundingRateSnapshots.instrument, 'GRAM-USDT-SWAP'))
    .orderBy(asc(fundingRateSnapshots.observedAt))
    .limit(1)
    .get();
  const snapshots = await db.select().from(fundingRateSnapshots)
    .where(and(
      eq(fundingRateSnapshots.instrument, 'GRAM-USDT-SWAP'),
      gte(fundingRateSnapshots.fundingTime, rates[0].fundingTime),
      lte(fundingRateSnapshots.fundingTime, rates[rates.length - 1].fundingTime),
    ))
    .all();
  const fundingSettlementAudit = auditFundingSettlementCoverage(rates, snapshots, {
    snapshotCoverageStartMs: firstSnapshot ? Date.parse(firstSnapshot.observedAt) : null,
    sourceDuplicateSettlementCount: rates.duplicateFundingRecordCount ?? 0,
  });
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
    fundingSettlementAudit,
    collectedAt: startedAt.toISOString(),
    forecastCreation: 'disabled',
    realOrdersEnabled: false,
  };
}
