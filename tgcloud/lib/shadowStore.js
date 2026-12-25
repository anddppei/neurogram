import { db } from 'sdk';
import { and, asc, eq, gte, lte } from 'sdk/db';
import { marketCandles, shadowEvents, shadowForecasts, systemRuns } from '../schema.js';

export async function persistClosedCandles(candles, retrievedAt = new Date()) {
  if (!Array.isArray(candles) || candles.length === 0) return 0;
  const first = candles[0].openTime;
  const last = candles[candles.length - 1].openTime;
  const existing = await db.select().from(marketCandles)
    .where(and(gte(marketCandles.openTime, first), lte(marketCandles.openTime, last)))
    .all();
  const byId = new Map(existing.map((row) => [row.candleId, row]));
  let inserted = 0;

  for (const candle of candles) {
    const prior = byId.get(candle.candleId);
    if (prior) {
      if (prior.sourceHash !== candle.sourceHash) {
        throw new Error(`Immutable OKX candle changed: ${candle.candleId}`);
      }
      continue;
    }
    try {
      await db.insert(marketCandles).values({
        candleId: candle.candleId,
        symbol: candle.symbol,
        interval: candle.interval,
        openTime: candle.openTime,
        closeTime: candle.closeTime,
        open: candle.open,
        high: candle.high,
        low: candle.low,
        close: candle.close,
        volume: candle.volume,
        quoteVolume: candle.quoteVolume,
        sourceHash: candle.sourceHash,
        rawPayload: candle.rawPayload,
        retrievedAt,
      }).run();
      inserted += 1;
    } catch (error) {
      const raced = await db.select().from(marketCandles)
        .where(eq(marketCandles.candleId, candle.candleId)).get();
      if (!raced || raced.sourceHash !== candle.sourceHash) throw error;
    }
  }
  return inserted;
}

export async function settleDueForecasts(candles, now = new Date()) {
  const nowIso = now.toISOString();
  const due = await db.select().from(shadowForecasts)
    .where(and(
      eq(shadowForecasts.status, 'pending'),
      lte(shadowForecasts.targetTime, nowIso),
    ))
    .orderBy(asc(shadowForecasts.targetTime))
    .limit(200)
    .all();
  const byCloseTime = new Map(candles.map((candle) => [candle.closeTime, candle]));
  let settled = 0;
  let awaitingCandle = 0;

  for (const forecast of due) {
    const candle = byCloseTime.get(new Date(forecast.targetTime).toISOString());
    if (!candle) {
      awaitingCandle += 1;
      continue;
    }

    const grossReturn = candle.close / forecast.entryClose - 1;
    const netReturn = forecast.direction === 0
      ? 0
      : forecast.direction * grossReturn
        - 2 * (forecast.feeRatePerSide + forecast.slippageRatePerSide);
    const payload = {
      settledAt: nowIso,
      entryTime: forecast.entryTime,
      targetTime: forecast.targetTime,
      futureClose: candle.close,
      grossReturn,
      netReturn,
      directionalHit: Boolean(forecast.direction && forecast.direction * grossReturn > 0),
      direction: forecast.direction,
      candleId: candle.candleId,
      candleHash: candle.sourceHash,
      candlePayload: candle.rawPayload,
    };
    const eventId = `${forecast.forecastId}:settled`;

    try {
      await db.insert(shadowEvents).values({
        eventId,
        forecastId: forecast.forecastId,
        eventType: 'settled',
        sourceCandleHash: candle.sourceHash,
        payload,
        createdAt: now,
      }).run();
    } catch (error) {
      const prior = await db.select().from(shadowEvents)
        .where(eq(shadowEvents.eventId, eventId)).get();
      if (!prior || prior.sourceCandleHash !== candle.sourceHash) throw error;
    }

    await db.update(shadowForecasts)
      .set({ status: 'settled' })
      .where(eq(shadowForecasts.forecastId, forecast.forecastId))
      .run();
    settled += 1;
  }
  return { due: due.length, settled, awaitingCandle };
}

export async function recordSystemRun({
  runId, startedAt, finishedAt, status, details,
}) {
  await db.insert(systemRuns).values({
    runId, startedAt, finishedAt, status, details,
  }).run();
}
