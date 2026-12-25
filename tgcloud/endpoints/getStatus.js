import { db } from 'sdk';
import { desc } from 'sdk/db';
import { inferenceObservations, marketCandles, shadowForecasts, systemRuns } from '../schema.js';

export default async function getStatus() {
  const latestRun = await db.select().from(systemRuns)
    .orderBy(desc(systemRuns.startedAt)).limit(1).get();
  const latestForecast = await db.select().from(shadowForecasts)
    .orderBy(desc(shadowForecasts.createdAt)).limit(1).get();
  const latestInference = await db.select().from(inferenceObservations)
    .orderBy(desc(inferenceObservations.createdAt)).limit(1).get();
  const candleCount = await db.$count(marketCandles);
  const forecastCount = await db.$count(shadowForecasts);
  const inferenceObservationCount = await db.$count(inferenceObservations);

  return {
    symbol: 'GRAMUSDT',
    interval: '15m',
    mode: 'paper',
    realOrdersEnabled: false,
    status: latestRun?.status === 'success' ? 'data_collection_active' : 'awaiting_first_successful_cycle',
    lastCycleAt: latestRun?.finishedAt?.toISOString?.() ?? null,
    latestClosedCandle: latestRun?.details?.latestClosedCandle ?? null,
    candleCount,
    forecastCount,
    modelStatus: latestInference ? 'observation_active' : 'deployed_waiting_for_first_inference',
    inferenceMode: 'observation_only',
    inferenceObservationCount,
    lastInference: latestInference ? {
      modelSha256: latestInference.modelSha256,
      candleCloseTime: latestInference.candleCloseTime,
      probabilityUp: latestInference.probabilityUp,
      rawProbabilityUp: latestInference.rawProbabilityUp,
      observationThreshold: latestInference.observationThreshold,
      createdAt: latestInference.createdAt.toISOString(),
    } : null,
    forecastGeneration: 'disabled',
    lastSignal: latestForecast
      ? { direction: latestForecast.direction, probabilityUp: latestForecast.probabilityUp, createdAt: latestForecast.createdAt.toISOString() }
      : null,
    message: latestRun?.status === 'success'
      ? 'Сбор закрытых свечей OKX и наблюдение за моделью выполняются без создания прогнозов и ордеров.'
      : 'Ожидается первый успешный цикл сбора данных OKX.',
  };
}
