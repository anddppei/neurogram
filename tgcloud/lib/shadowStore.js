import { db } from 'sdk';
import { and, asc, eq, gte, lte } from 'sdk/db';
import { fundingRates, inferenceObservations, marketCandles, markPriceCandles, shadowEvents, shadowForecasts, systemRuns } from '../schema.js';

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


export async function persistMarkPriceCandles(candles, retrievedAt = new Date()) {
  if (!Array.isArray(candles) || candles.length === 0) return 0;
  const first = candles[0].openTime;
  const last = candles[candles.length - 1].openTime;
  const existing = await db.select().from(markPriceCandles)
    .where(and(gte(markPriceCandles.openTime, first), lte(markPriceCandles.openTime, last)))
    .all();
  const byId = new Map(existing.map((row) => [row.markPriceCandleId, row]));
  const rowsToInsert = [];

  for (const candle of candles) {
    const prior = byId.get(candle.markPriceCandleId);
    if (prior) {
      if (prior.sourceHash !== candle.sourceHash) {
        throw new Error(`Immutable OKX mark-price candle changed: ${candle.markPriceCandleId}`);
      }
      continue;
    }
    rowsToInsert.push({
      markPriceCandleId: candle.markPriceCandleId,
      symbol: candle.symbol,
      instrument: candle.instrument,
      interval: candle.interval,
      openTime: candle.openTime,
      closeTime: candle.closeTime,
      open: candle.open,
      high: candle.high,
      low: candle.low,
      close: candle.close,
      sourceHash: candle.sourceHash,
      rawPayload: candle.rawPayload,
      retrievedAt,
    });
  }

  let inserted = 0;
  for (let offset = 0; offset < rowsToInsert.length; offset += 40) {
    const batch = rowsToInsert.slice(offset, offset + 40);
    try {
      await db.insert(markPriceCandles).values(batch).run();
      inserted += batch.length;
    } catch (error) {
      const raced = await db.select().from(markPriceCandles)
        .where(and(gte(markPriceCandles.openTime, first), lte(markPriceCandles.openTime, last)))
        .all();
      const racedById = new Map(raced.map((row) => [row.markPriceCandleId, row]));
      const missing = [];
      for (const row of batch) {
        const prior = racedById.get(row.markPriceCandleId);
        if (prior && prior.sourceHash !== row.sourceHash) {
          throw new Error(`Immutable OKX mark-price candle changed: ${row.markPriceCandleId}`);
        }
        if (!prior) missing.push(row);
      }
      if (missing.length) {
        await db.insert(markPriceCandles).values(missing).run();
        inserted += missing.length;
      }
    }
  }
  return inserted;
}

export async function persistFundingRates(rates, retrievedAt = new Date()) {
  if (!Array.isArray(rates) || rates.length === 0) return 0;
  const first = rates[0].fundingTime;
  const last = rates[rates.length - 1].fundingTime;
  const existing = await db.select().from(fundingRates)
    .where(and(gte(fundingRates.fundingTime, first), lte(fundingRates.fundingTime, last)))
    .all();
  const byId = new Map(existing.map((row) => [row.fundingId, row]));
  const rowsToInsert = [];

  for (const rate of rates) {
    const prior = byId.get(rate.fundingId);
    if (prior) {
      if (prior.sourceHash !== rate.sourceHash
          || prior.realizedRate !== rate.realizedRate
          || prior.fundingTime !== rate.fundingTime) {
        throw new Error(`Immutable OKX funding record changed: ${rate.fundingId}`);
      }
      continue;
    }
    rowsToInsert.push({
      fundingId: rate.fundingId,
      symbol: rate.symbol,
      instrument: rate.instrument,
      fundingTime: rate.fundingTime,
      realizedRate: rate.realizedRate,
      fundingRate: rate.fundingRate,
      method: rate.method,
      formulaType: rate.formulaType,
      sourceHash: rate.sourceHash,
      rawPayload: rate.rawPayload,
      retrievedAt,
    });
  }

  let inserted = 0;
  for (let offset = 0; offset < rowsToInsert.length; offset += 40) {
    const batch = rowsToInsert.slice(offset, offset + 40);
    try {
      await db.insert(fundingRates).values(batch).run();
      inserted += batch.length;
    } catch (error) {
      const raced = await db.select().from(fundingRates)
        .where(and(gte(fundingRates.fundingTime, first), lte(fundingRates.fundingTime, last)))
        .all();
      const racedById = new Map(raced.map((row) => [row.fundingId, row]));
      const missing = [];
      for (const row of batch) {
        const prior = racedById.get(row.fundingId);
        if (prior && prior.sourceHash !== row.sourceHash) {
          throw new Error(`Immutable OKX funding record changed: ${row.fundingId}`);
        }
        if (!prior) missing.push(row);
      }
      if (missing.length) {
        await db.insert(fundingRates).values(missing).run();
        inserted += missing.length;
      }
    }
  }
  return inserted;
}

export async function persistInferenceObservation({
  observationId,
  symbol,
  interval,
  modelSha256,
  candleId,
  candleCloseTime,
  candleHash,
  logits,
  rawProbabilityUp,
  probabilityUp,
  observationThreshold,
  createdAt = new Date(),
}) {
  const values = {
    observationId,
    symbol,
    interval,
    modelSha256,
    candleId,
    candleCloseTime,
    candleHash,
    logits,
    rawProbabilityUp,
    probabilityUp,
    observationThreshold,
    createdAt,
  };
  const assertSameObservation = (prior) => {
    if (!prior
        || prior.modelSha256 !== modelSha256
        || prior.candleHash !== candleHash
        || prior.candleId !== candleId
        || prior.symbol !== symbol
        || prior.interval !== interval
        || JSON.stringify(prior.logits) !== JSON.stringify(logits)
        || prior.rawProbabilityUp !== rawProbabilityUp
        || prior.probabilityUp !== probabilityUp
        || prior.observationThreshold !== observationThreshold) {
      throw new Error(`Immutable inference observation changed: ${observationId}`);
    }
  };

  const existing = await db.select().from(inferenceObservations)
    .where(eq(inferenceObservations.observationId, observationId)).get();
  if (existing) {
    assertSameObservation(existing);
    return false;
  }
  try {
    await db.insert(inferenceObservations).values(values).run();
    return true;
  } catch (error) {
    const raced = await db.select().from(inferenceObservations)
      .where(eq(inferenceObservations.observationId, observationId)).get();
    if (!raced) throw error;
    assertSameObservation(raced);
    return false;
  }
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
