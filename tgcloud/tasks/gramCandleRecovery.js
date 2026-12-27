import { fetch } from 'sdk';
import { fetchHistoricalClosedCandles } from '../lib/okx.js';
import { validateCandleRecoveryPage } from '../lib/candleRecovery.js';
import {
  getNextCandleRecovery,
  persistClosedCandles,
  updateCandleRecovery,
} from '../lib/shadowStore.js';

export default async function gramCandleRecoveryTask() {
  const startedAt = new Date();
  const recovery = await getNextCandleRecovery();
  if (!recovery) {
    return {
      status: 'idle',
      symbol: 'GRAMUSDT',
      interval: '15m',
      recoveryPagesFetched: 0,
      forecastCreation: 'disabled',
      realOrdersEnabled: false,
    };
  }

  const cursorMs = Date.parse(recovery.cursorOpenTime);
  const targetMs = Date.parse(recovery.targetOpenTime);
  const candles = await fetchHistoricalClosedCandles({
    fetchImpl: fetch,
    afterMs: cursorMs,
    nowMs: Date.now(),
    limit: 100,
  });

  if (!candles.length) {
    await updateCandleRecovery({
      recoveryId: recovery.recoveryId,
      cursorOpenTime: recovery.cursorOpenTime,
      status: 'stalled',
      lastPageCount: 0,
      updatedAt: new Date(),
    });
    return {
      status: 'stalled',
      symbol: 'GRAMUSDT',
      interval: '15m',
      recoveryId: recovery.recoveryId,
      targetOpenTime: recovery.targetOpenTime,
      cursorOpenTime: recovery.cursorOpenTime,
      recoveryPagesFetched: 1,
      recoveryCandlesFetched: 0,
      collectedAt: startedAt.toISOString(),
      forecastCreation: 'disabled',
      realOrdersEnabled: false,
    };
  }

  const page = validateCandleRecoveryPage(candles, { afterMs: cursorMs, targetMs });
  const oldest = candles[0];
  const inserted = await persistClosedCandles(candles, new Date());
  const complete = page.complete;
  await updateCandleRecovery({
    recoveryId: recovery.recoveryId,
    cursorOpenTime: oldest.openTime,
    status: complete ? 'completed' : 'pending',
    lastPageCount: candles.length,
    updatedAt: new Date(),
  });

  return {
    status: complete ? 'success' : 'in_progress',
    symbol: 'GRAMUSDT',
    instrument: 'GRAM-USDT-SWAP',
    interval: '15m',
    recoveryId: recovery.recoveryId,
    targetOpenTime: recovery.targetOpenTime,
    previousCursorOpenTime: recovery.cursorOpenTime,
    nextCursorOpenTime: oldest.openTime,
    recoveryCandlesFetched: candles.length,
    recoveryCandlesInserted: inserted,
    recoveryComplete: complete,
    collectedAt: startedAt.toISOString(),
    forecastCreation: 'disabled',
    realOrdersEnabled: false,
  };
}
