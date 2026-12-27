import { db, fetch } from 'sdk';
import { and, asc, eq, gte } from 'sdk/db';
import { fundingRateSnapshots } from '../schema.js';
import { fetchFundingRateHistory } from '../lib/okx.js';
import { auditFundingSettlementCoverage } from '../lib/fundingSettlementAudit.js';
import { persistFundingRates } from '../lib/shadowStore.js';

const FUNDING_HISTORY_WINDOW_MS = 90 * 24 * 60 * 60 * 1000;

/**
 * Daily bounded backfill of the available OKX realized funding history.
 * Also compares settled snapshots with realized settlements; no fixed cadence
 * is assumed because OKX can adjust an instrument's settlement interval.
 */
export default async function gramFundingHistoryBackfillTask() {
  const startedAt = new Date();
  const snapshotWindowStart = new Date(startedAt.getTime() - FUNDING_HISTORY_WINDOW_MS).toISOString();
  const rates = await fetchFundingRateHistory({
    fetchImpl: fetch,
    limit: 400,
    maxPages: 10,
    nowMs: startedAt.getTime(),
  });
  const inserted = await persistFundingRates(rates, new Date());
  const firstSnapshot = await db.select().from(fundingRateSnapshots)
    .where(and(
      eq(fundingRateSnapshots.instrument, 'GRAM-USDT-SWAP'),
      gte(fundingRateSnapshots.observedAt, snapshotWindowStart),
    ))
    .orderBy(asc(fundingRateSnapshots.observedAt))
    .limit(1)
    .get();
  // Bound snapshot reads to the same 90-day horizon as the realized history.
  // Include pre- and post-settlement observations. OKX's settled
  // settFundingRate belongs to the previous period, so a safe join needs
  // the snapshot transition across nextFundingTime -> fundingTime.
  const snapshots = await db.select().from(fundingRateSnapshots)
    .where(and(
      eq(fundingRateSnapshots.instrument, 'GRAM-USDT-SWAP'),
      gte(fundingRateSnapshots.observedAt, snapshotWindowStart),
    ))
    .orderBy(asc(fundingRateSnapshots.observedAt))
    .all();
  const fundingSettlementAudit = auditFundingSettlementCoverage(rates, snapshots, {
    snapshotCoverageStartMs: firstSnapshot ? Date.parse(firstSnapshot.observedAt) : null,
    sourceDuplicateSettlementCount: rates.duplicateFundingRecordCount ?? 0,
    sourcePaginationOverlapCount: rates.paginationOverlapCount ?? 0,
  });
  return {
    status: 'success',
    symbol: 'GRAMUSDT',
    instrument: 'GRAM-USDT-SWAP',
    fundingCollection: 'daily_bounded_90_day_realized_history_backfill',
    fundingRatesFetched: rates.length,
    fundingRatesInserted: inserted,
    fundingPagesFetched: rates.pagesFetched,
    fundingHistoryPaginationStopReason: rates.paginationStopReason,
    fundingHistoryPaginationComplete: rates.paginationComplete,
    fundingHistoryMaxPagesReached: rates.maxPagesReached,
    fundingCoverageStart: rates[0]?.fundingTime ?? null,
    fundingCoverageEnd: rates[rates.length - 1]?.fundingTime ?? null,
    fundingHistoryWindowLimited: rates.historyWindowLimited,
    fundingSettlementAudit,
    collectedAt: startedAt.toISOString(),
    forecastCreation: 'disabled',
    realOrdersEnabled: false,
  };
}
