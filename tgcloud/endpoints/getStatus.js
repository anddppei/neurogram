import { db } from 'sdk';
import { desc } from 'sdk/db';
import { candleRecoveryState, fundingRateSnapshots, fundingRates, inferenceObservations, marketCandles, markPriceCandles, openInterestRecoveryState, openInterestSamples, shadowForecasts, systemRuns } from '../schema.js';
import { evaluatePaperHeartbeat } from '../lib/heartbeat.js';

export default async function getStatus() {
  const latestRun = await db.select().from(systemRuns)
    .orderBy(desc(systemRuns.startedAt)).limit(1).get();
  const latestForecast = await db.select().from(shadowForecasts)
    .orderBy(desc(shadowForecasts.createdAt)).limit(1).get();
  const latestInference = await db.select().from(inferenceObservations)
    .orderBy(desc(inferenceObservations.createdAt)).limit(1).get();
  const latestCandle = await db.select().from(marketCandles)
    .orderBy(desc(marketCandles.closeTime)).limit(1).get();
  const latestFunding = await db.select().from(fundingRates)
    .orderBy(desc(fundingRates.fundingTime)).limit(1).get();
  const latestFundingRateSnapshot = await db.select().from(fundingRateSnapshots)
    .orderBy(desc(fundingRateSnapshots.observedAt)).limit(1).get();
  const latestMarkPrice = await db.select().from(markPriceCandles)
    .orderBy(desc(markPriceCandles.closeTime)).limit(1).get();
  const latestCandleRecovery = await db.select().from(candleRecoveryState)
    .orderBy(desc(candleRecoveryState.updatedAt)).limit(1).get();
  const latestOpenInterest = await db.select().from(openInterestSamples)
    .orderBy(desc(openInterestSamples.observedAt), desc(openInterestSamples.retrievedAt)).limit(1).get();
  const latestOpenInterestRecovery = await db.select().from(openInterestRecoveryState)
    .orderBy(desc(openInterestRecoveryState.updatedAt)).limit(1).get();
  const candleCount = await db.$count(marketCandles);
  const fundingRateCount = await db.$count(fundingRates);
  const fundingRateSnapshotCount = await db.$count(fundingRateSnapshots);
  const markPriceCandleCount = await db.$count(markPriceCandles);
  const openInterestSampleCount = await db.$count(openInterestSamples);
  const forecastCount = await db.$count(shadowForecasts);
  const inferenceObservationCount = await db.$count(inferenceObservations);
  const nowMs = Date.now();
  const observationAgeMs = latestInference
    ? nowMs - Date.parse(latestInference.candleCloseTime)
    : null;
  const observationFresh = Number.isFinite(observationAgeMs)
    && observationAgeMs >= 0
    && observationAgeMs <= 30 * 60 * 1000;
  const heartbeat = evaluatePaperHeartbeat({ latestRun, latestInference, latestCandle, nowMs });
  const fundingAgeMs = latestFunding ? nowMs - Date.parse(latestFunding.fundingTime) : null;
  const fundingSnapshotAgeMs = latestFundingRateSnapshot
    ? nowMs - Date.parse(latestFundingRateSnapshot.observedAt) : null;
  const markPriceAgeMs = latestMarkPrice ? nowMs - Date.parse(latestMarkPrice.closeTime) : null;
  const openInterestAgeMs = latestOpenInterest ? nowMs - Date.parse(latestOpenInterest.observedAt) : null;

  return {
    symbol: 'GRAMUSDT',
    interval: '15m',
    mode: 'paper',
    realOrdersEnabled: false,
    heartbeat,
    status: latestRun?.status === 'success'
      ? (observationFresh ? 'observation_active' : latestInference ? 'observation_stale' : 'data_collection_active')
      : latestRun?.status === 'failed' ? 'cycle_failed' : 'awaiting_first_successful_cycle',
    collectionStatus: latestRun?.status === 'success' ? 'data_collection_active'
      : latestRun?.status === 'failed' ? 'collection_cycle_failed' : 'awaiting_first_successful_cycle',
    lastCycleAt: latestRun?.finishedAt?.toISOString?.() ?? null,
    latestClosedCandle: latestRun?.details?.latestClosedCandle ?? null,
    lastCycle: latestRun ? {
      status: latestRun.status,
      finishedAt: latestRun.finishedAt?.toISOString?.() ?? null,
      candlesFetched: latestRun.details?.candlesFetched ?? null,
      candlesInserted: latestRun.details?.candlesInserted ?? null,
      inferenceObservationInserted: latestRun.details?.inferenceObservationInserted ?? null,
      inferenceObservationId: latestRun.details?.inferenceObservationId ?? null,
      inferenceMode: latestRun.details?.inferenceMode ?? 'observation_only',
      error: latestRun.details?.error ?? null,
      forecastCreation: latestRun.details?.forecastCreation ?? 'disabled',
      realOrdersEnabled: latestRun.details?.realOrdersEnabled ?? false,
    } : null,
    candleCount,
    candleRecovery: latestCandleRecovery ? {
      status: latestCandleRecovery.status,
      targetOpenTime: latestCandleRecovery.targetOpenTime,
      cursorOpenTime: latestCandleRecovery.cursorOpenTime,
      lastPageCount: latestCandleRecovery.lastPageCount,
      updatedAt: latestCandleRecovery.updatedAt?.toISOString?.() ?? null,
    } : { status: 'not_needed' },
    marketDataCollections: {
      funding: {
        status: fundingAgeMs !== null && fundingAgeMs >= 0 && fundingAgeMs <= 24 * 60 * 60 * 1000
          ? 'fresh' : latestFunding ? 'stale' : 'unavailable',
        recordCount: fundingRateCount,
        latestFundingTime: latestFunding?.fundingTime ?? null,
        ageMinutes: fundingAgeMs === null ? null : Math.round(fundingAgeMs / 60000),
      },
      fundingRateEstimate: {
        status: fundingSnapshotAgeMs !== null && fundingSnapshotAgeMs >= 0
          && fundingSnapshotAgeMs <= 30 * 60 * 1000
          ? 'fresh' : latestFundingRateSnapshot ? 'stale' : 'unavailable',
        sampleCount: fundingRateSnapshotCount,
        latestObservedAt: latestFundingRateSnapshot?.observedAt ?? null,
        fundingTime: latestFundingRateSnapshot?.fundingTime ?? null,
        nextFundingTime: latestFundingRateSnapshot?.nextFundingTime ?? null,
        fundingIntervalHours: latestFundingRateSnapshot
          ? latestFundingRateSnapshot.fundingIntervalMs / 3600000 : null,
        predictedFundingRate: latestFundingRateSnapshot?.fundingRate ?? null,
        settledFundingRate: latestFundingRateSnapshot?.settFundingRate ?? null,
        settlementState: latestFundingRateSnapshot?.settState ?? null,
        premium: latestFundingRateSnapshot?.premium ?? null,
        ageMinutes: fundingSnapshotAgeMs === null
          ? null : Math.round(fundingSnapshotAgeMs / 60000),
      },
      markPrice: {
        status: markPriceAgeMs !== null && markPriceAgeMs >= 0 && markPriceAgeMs <= 30 * 60 * 1000
          ? 'fresh' : latestMarkPrice ? 'stale' : 'unavailable',
        candleCount: markPriceCandleCount,
        latestCloseTime: latestMarkPrice?.closeTime ?? null,
        ageMinutes: markPriceAgeMs === null ? null : Math.round(markPriceAgeMs / 60000),
      },
      openInterest: {
        status: openInterestAgeMs !== null && openInterestAgeMs >= 0 && openInterestAgeMs <= 60 * 60 * 1000
          ? 'fresh' : latestOpenInterest ? 'stale' : 'unavailable',
        sampleCount: openInterestSampleCount,
        latestObservedAt: latestOpenInterest?.observedAt ?? null,
        openInterestUsd: latestOpenInterest?.openInterestUsd ?? null,
        ageMinutes: openInterestAgeMs === null ? null : Math.round(openInterestAgeMs / 60000),
        recovery: latestOpenInterestRecovery ? {
          status: latestOpenInterestRecovery.status,
          targetObservedAt: latestOpenInterestRecovery.targetObservedAt,
          cursorObservedAt: latestOpenInterestRecovery.cursorObservedAt,
          lastPageCount: latestOpenInterestRecovery.lastPageCount,
          updatedAt: latestOpenInterestRecovery.updatedAt?.toISOString?.() ?? null,
        } : { status: 'not_needed' },
      },
    },
    forecastCount,
    modelStatus: observationFresh ? 'observation_active'
      : latestInference ? 'observation_stale' : 'deployed_waiting_for_first_inference',
    observationFresh,
    observationAgeMinutes: observationAgeMs === null ? null : Math.round(observationAgeMs / 60000),
    inferenceMode: 'observation_only',
    inferenceObservationCount,
    lastInference: latestInference ? {
      modelSha256: latestInference.modelSha256,
      candleCloseTime: latestInference.candleCloseTime,
      probabilityUp: latestInference.probabilityUp,
      rawProbabilityUp: latestInference.rawProbabilityUp,
      observationThreshold: latestInference.observationThreshold,
      createdAt: latestInference.createdAt.toISOString(),
      fresh: observationFresh,
      ageMinutes: observationAgeMs === null ? null : Math.round(observationAgeMs / 60000),
    } : null,
    forecastGeneration: 'disabled',
    lastSignal: latestForecast
      ? { direction: latestForecast.direction, probabilityUp: latestForecast.probabilityUp, createdAt: latestForecast.createdAt.toISOString() }
      : null,
    message: latestRun?.status === 'success' && observationFresh
      ? 'Сбор закрытых свечей OKX работает. Последнее наблюдение модели свежее; прогнозы и ордера отключены.'
      : latestRun?.status === 'success' && latestInference
        ? 'Последнее наблюдение модели устарело. Проверьте расписание и журнал циклов; прогнозы и ордера отключены.'
      : latestRun?.status === 'success'
        ? 'Сбор данных работает. Ожидается первое наблюдение модели; прогнозы и ордера отключены.'
        : latestRun?.status === 'failed'
          ? 'Последний цикл сбора данных завершился ошибкой. Проверьте журнал запусков.'
          : 'Ожидается первый успешный цикл сбора данных OKX.'
  };
}
