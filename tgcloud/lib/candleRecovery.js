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


/**
 * Validate a complete ascending or descending 15m candle batch before any
 * persistence path can accept it. Sorting is performed on a copy; duplicates
 * and internal gaps fail closed.
 */
export function validateContiguousCandleBatch(candles) {
  if (!Array.isArray(candles) || candles.length === 0) {
    throw new TypeError('candle batch must contain candles');
  }
  const ordered = [...candles].sort((a, b) => a.openTimeMs - b.openTimeMs);
  for (let index = 0; index < ordered.length; index += 1) {
    const openTimeMs = ordered[index]?.openTimeMs;
    if (!Number.isSafeInteger(openTimeMs) || openTimeMs <= 0 || openTimeMs % BAR_MS !== 0) {
      throw new TypeError('candle batch contains an invalid or unaligned timestamp');
    }
    if (index > 0) {
      const delta = openTimeMs - ordered[index - 1].openTimeMs;
      if (delta === 0) throw new Error('candle batch contains duplicate timestamps');
      if (delta !== BAR_MS) throw new Error('candle batch contains an internal 15m gap');
    }
  }
  return {
    candleCount: ordered.length,
    oldestOpenTimeMs: ordered[0].openTimeMs,
    newestOpenTimeMs: ordered[ordered.length - 1].openTimeMs,
  };
}
