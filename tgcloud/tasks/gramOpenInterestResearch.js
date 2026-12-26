import { fetch } from 'sdk';
import { fetchOpenInterestHistory, filterClosedOpenInterestSamples } from '../lib/okx.js';
import {
  getLatestOpenInterestSample,
  getNextOpenInterestRecovery,
  persistOpenInterestSamples,
  startOpenInterestRecovery,
  updateOpenInterestRecovery,
} from '../lib/shadowStore.js';

const BAR_MS = 15 * 60 * 1000;

export default async function gramOpenInterestResearchTask() {
  const startedAt = new Date();
  const nowMs = Date.now();
  const fetchedSamples = await fetchOpenInterestHistory({
    fetchImpl: fetch,
    nowMs,
    limit: 100,
  });
  const samples = filterClosedOpenInterestSamples(fetchedSamples, nowMs);
  const latestBeforeInsert = await getLatestOpenInterestSample();
  const inserted = await persistOpenInterestSamples(samples, new Date());

  // Compare the prior durable observation with the latest page. Also scan
  // adjacent samples for holes inside the bounded 100-row response.
  const ordered = [...samples];
  if (latestBeforeInsert) {
    ordered.push({
      timestampMs: Date.parse(latestBeforeInsert.observedAt),
      observedAt: latestBeforeInsert.observedAt,
    });
  }
  const byTime = new Map(ordered.map((sample) => [sample.timestampMs, sample]));
  const timeline = [...byTime.values()].sort((a, b) => a.timestampMs - b.timestampMs);
  let detectedGap = null;
  for (let index = 1; index < timeline.length; index += 1) {
    const older = timeline[index - 1];
    const newer = timeline[index];
    if (newer.timestampMs - older.timestampMs > BAR_MS + 60_000) {
      detectedGap = { olderObservedAt: older.observedAt, newerObservedAt: newer.observedAt };
      break;
    }
  }

  let recovery = await getNextOpenInterestRecovery();
  if (!recovery && detectedGap) {
    recovery = await startOpenInterestRecovery(detectedGap);
  }

  let recoveryResult = { status: 'not_needed', pagesFetched: 0, samplesFetched: 0, samplesInserted: 0 };
  if (recovery) {
    const cursorMs = Date.parse(recovery.cursorObservedAt);
    const targetMs = Date.parse(recovery.targetObservedAt);
    const fetchedPage = await fetchOpenInterestHistory({
      fetchImpl: fetch,
      nowMs,
      limit: 100,
      end: cursorMs,
      requireFresh: false,
    });
    const page = filterClosedOpenInterestSamples(fetchedPage, nowMs);
    if (!page.length) {
      await updateOpenInterestRecovery({
        recoveryId: recovery.recoveryId,
        cursorObservedAt: recovery.cursorObservedAt,
        status: 'stalled',
        lastPageCount: 0,
        updatedAt: new Date(),
      });
      recoveryResult = {
        status: 'stalled',
        recoveryId: recovery.recoveryId,
        pagesFetched: 1,
        samplesFetched: 0,
        samplesInserted: 0,
      };
    } else {
      const oldest = page[0];
      if (oldest.timestampMs >= cursorMs) {
        throw new Error('OKX historical open-interest recovery cursor did not move backward');
      }
      const recoveryInserted = await persistOpenInterestSamples(page, new Date());
      const complete = oldest.timestampMs <= targetMs;
      await updateOpenInterestRecovery({
        recoveryId: recovery.recoveryId,
        cursorObservedAt: oldest.observedAt,
        status: complete ? 'completed' : 'pending',
        lastPageCount: page.length,
        updatedAt: new Date(),
      });
      recoveryResult = {
        status: complete ? 'completed' : 'in_progress',
        recoveryId: recovery.recoveryId,
        targetObservedAt: recovery.targetObservedAt,
        previousCursorObservedAt: recovery.cursorObservedAt,
        nextCursorObservedAt: oldest.observedAt,
        pagesFetched: 1,
        samplesFetched: page.length,
        samplesInserted: recoveryInserted,
      };
    }
  }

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
    gapDetected: Boolean(detectedGap),
    recovery: recoveryResult,
    collectedAt: startedAt.toISOString(),
    forecastCreation: 'disabled',
    realOrdersEnabled: false,
  };
}
