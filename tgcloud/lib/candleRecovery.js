const BAR_MS = 15 * 60 * 1000;

/**
 * Validate that a backward OKX history page bridges exactly to its cursor
 * and contains no internal 15m gaps. Completion is only possible when the
 * page reaches the stored target candle itself.
 */
export function validateCandleRecoveryPage(candles, { afterMs, targetMs }) {
  if (!Array.isArray(candles) || candles.length === 0) {
    throw new TypeError('candle recovery page must contain candles');
  }
  if (!Number.isSafeInteger(afterMs) || afterMs <= 0
      || !Number.isSafeInteger(targetMs) || targetMs <= 0
      || targetMs >= afterMs) {
    throw new TypeError('candle recovery cursors are invalid');
  }

  const ordered = [...candles].sort((a, b) => a.openTimeMs - b.openTimeMs);
  for (let index = 0; index < ordered.length; index += 1) {
    const candle = ordered[index];
    if (!Number.isSafeInteger(candle?.openTimeMs) || candle.openTimeMs <= 0) {
      throw new TypeError('candle recovery page contains an invalid timestamp');
    }
    if (candle.openTimeMs >= afterMs) {
      throw new Error('candle recovery page contains a candle at or after its cursor');
    }
    if (index > 0 && candle.openTimeMs - ordered[index - 1].openTimeMs !== BAR_MS) {
      throw new Error('candle recovery page contains an internal 15m gap');
    }
  }

  if (ordered[ordered.length - 1].openTimeMs !== afterMs - BAR_MS) {
    throw new Error('candle recovery page does not bridge to its cursor');
  }

  const oldestOpenTimeMs = ordered[0].openTimeMs;
  const complete = oldestOpenTimeMs <= targetMs;
  if (complete && !ordered.some((candle) => candle.openTimeMs === targetMs)) {
    throw new Error('candle recovery page crossed the target without containing it');
  }

  return {
    complete,
    oldestOpenTimeMs,
    newestOpenTimeMs: ordered[ordered.length - 1].openTimeMs,
    candleCount: ordered.length,
  };
}
