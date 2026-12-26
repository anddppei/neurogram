import { fetch } from 'sdk';
import { fetchClosedMarkPriceCandles } from '../lib/okx.js';
import { persistMarkPriceCandles } from '../lib/shadowStore.js';

export default async function gramMarkPriceResearchTask() {
  const startedAt = new Date();
  const candles = await fetchClosedMarkPriceCandles({
    fetchImpl: fetch,
    nowMs: Date.now(),
    limit: 100,
  });
  const inserted = await persistMarkPriceCandles(candles, new Date());
  return {
    status: 'success',
    symbol: 'GRAMUSDT',
    instrument: 'GRAM-USDT-SWAP',
    interval: '15m',
    markPriceCollection: 'public_confirmed_mark_price_candles',
    markPriceCandlesFetched: candles.length,
    markPriceCandlesInserted: inserted,
    latestMarkPriceCandle: candles[candles.length - 1]?.closeTime ?? null,
    collectedAt: startedAt.toISOString(),
    forecastCreation: 'disabled',
    realOrdersEnabled: false,
  };
}
