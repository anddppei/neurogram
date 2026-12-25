import { fetch } from 'sdk';
import { fetchClosedCandles } from '../lib/okx.js';
import { persistClosedCandles, recordSystemRun, settleDueForecasts } from '../lib/shadowStore.js';

export default async function gramResearchTask() {
  const startedAt = new Date();
  const runId = `gramusdt-15m-${startedAt.getTime()}`;

  try {
    const candles = await fetchClosedCandles({ fetchImpl: fetch, nowMs: Date.now(), limit: 100 });
    const candlesInserted = await persistClosedCandles(candles, new Date());
    const settlement = await settleDueForecasts(candles, new Date());
    const finishedAt = new Date();
    const details = {
      symbol: 'GRAMUSDT',
      instrument: 'GRAM-USDT-SWAP',
      interval: '15m',
      candlesFetched: candles.length,
      candlesInserted,
      latestClosedCandle: candles[candles.length - 1].closeTime,
      settlementsDue: settlement.due,
      forecastsSettled: settlement.settled,
      forecastsAwaitingCandle: settlement.awaitingCandle,
      forecastCreation: 'disabled_until_verified_model_inference_is_deployed',
      realOrdersEnabled: false,
    };
    await recordSystemRun({ runId, startedAt, finishedAt, status: 'success', details });
    return { status: 'success', ...details };
  } catch (error) {
    const finishedAt = new Date();
    await recordSystemRun({
      runId,
      startedAt,
      finishedAt,
      status: 'failed',
      details: {
        symbol: 'GRAMUSDT',
        interval: '15m',
        error: String(error?.message ?? error),
        realOrdersEnabled: false,
      },
    });
    throw error;
  }
}
