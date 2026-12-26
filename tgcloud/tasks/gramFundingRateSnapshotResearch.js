import { db } from 'sdk';
import { eq } from 'sdk/db';
import { fetch } from 'sdk';
import { fundingRateSnapshots } from '../schema.js';
import { fetchCurrentFundingRate } from '../lib/okx.js';

export default async function gramFundingRateSnapshotResearchTask() {
  const startedAt = new Date();
  const snapshot = await fetchCurrentFundingRate({ fetchImpl: fetch, nowMs: startedAt.getTime() });
  const existing = await db.select().from(fundingRateSnapshots)
    .where(eq(fundingRateSnapshots.snapshotId, snapshot.snapshotId)).get();
  let inserted = 0;
  if (existing) {
    if (existing.sourceHash !== snapshot.sourceHash) {
      throw new Error(`Immutable OKX funding snapshot changed: ${snapshot.snapshotId}`);
    }
  } else {
    try {
      await db.insert(fundingRateSnapshots).values({
        snapshotId: snapshot.snapshotId,
        symbol: snapshot.symbol,
        instrument: snapshot.instrument,
        observedAt: snapshot.observedAt,
        fundingTime: snapshot.fundingTime,
        nextFundingTime: snapshot.nextFundingTime,
        fundingIntervalMs: snapshot.fundingIntervalMs,
        fundingRate: snapshot.fundingRate,
        settFundingRate: snapshot.settFundingRate,
        settState: snapshot.settState,
        premium: snapshot.premium,
        minFundingRate: snapshot.minFundingRate,
        maxFundingRate: snapshot.maxFundingRate,
        method: snapshot.method,
        formulaType: snapshot.formulaType,
        sourceHash: snapshot.sourceHash,
        rawPayload: snapshot.rawPayload,
        retrievedAt: startedAt,
      }).run();
      inserted = 1;
    } catch (error) {
      const raced = await db.select().from(fundingRateSnapshots)
        .where(eq(fundingRateSnapshots.snapshotId, snapshot.snapshotId)).get();
      if (!raced || raced.sourceHash !== snapshot.sourceHash) throw error;
    }
  }
  return {
    status: 'success',
    symbol: 'GRAMUSDT',
    instrument: 'GRAM-USDT-SWAP',
    collection: 'public_current_funding_rate_snapshots',
    snapshotsFetched: 1,
    snapshotsInserted: inserted,
    observedAt: snapshot.observedAt,
    fundingTime: snapshot.fundingTime,
    nextFundingTime: snapshot.nextFundingTime,
    fundingIntervalHours: snapshot.fundingIntervalMs / 3_600_000,
    predictedFundingRate: snapshot.fundingRate,
    settledFundingRate: snapshot.settFundingRate,
    settlementState: snapshot.settState,
    premium: snapshot.premium,
    collectedAt: startedAt.toISOString(),
    forecastsEnabled: false,
    realOrdersEnabled: false,
  };
}
