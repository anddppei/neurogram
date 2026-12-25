import { db } from 'sdk';
import { desc } from 'sdk/db';
import { marketCandles, shadowForecasts, systemRuns } from '../schema.js';

export default async function getStatus() {
  const latestRun = await db.select().from(systemRuns)
    .orderBy(desc(systemRuns.startedAt)).limit(1).get();
  const latestForecast = await db.select().from(shadowForecasts)
    .orderBy(desc(shadowForecasts.createdAt)).limit(1).get();
  const candleCount = await db.$count(marketCandles);
  const forecastCount = await db.$count(shadowForecasts);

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
    modelStatus: 'not_deployed',
    forecastGeneration: 'disabled_until_verified_model_inference_is_deployed',
    lastSignal: latestForecast
      ? { direction: latestForecast.direction, probabilityUp: latestForecast.probabilityUp, createdAt: latestForecast.createdAt.toISOString() }
      : null,
    message: latestRun?.status === 'success'
      ? 'Сбор закрытых свечей OKX работает. Генерация прогнозов ожидает подключения проверенной модели.'
      : 'Ожидается первый успешный цикл сбора данных OKX.',
  };
}
