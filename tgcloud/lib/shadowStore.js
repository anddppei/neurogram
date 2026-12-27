import { db } from 'sdk';
import { and, asc, desc, eq, gte, lte } from 'sdk/db';
import { resolveOpenInterestStorageId } from './okx.js';
import { validateContiguousCandleBatch } from './candleRecovery.js';
import { candleRecoveryState, fundingRates, inferenceObservations, marketCandles, markPriceCandles, openInterestRecoveryState, openInterestSamples, shadowEvents, shadowForecasts, systemRuns } from '../schema.js';

export async function persistClosedCandles(candles, retrievedAt = new Date()) {
  if (!Array.isArray(candles) || candles.length === 0) return 0;
  validateContiguousCandleBatch(candles);
  const ordered = [...candles].sort((a, b) => a.openTimeMs - b.openTimeMs);
  const first = ordered[0].openTime;
  const last = ordered[ordered.length - 1].openTime;

  // Detect a discontinuity before writing the newest batch. Recovery is
  // deliberately separate from inference and advances one bounded page/run.
  const latestStored = await db.select().from(marketCandles)
    .orderBy(desc(marketCandles.openTime)).limit(1).get();
  if (latestStored) {
    const gapMs = Date.parse(first) - Date.parse(latestStored.openTime);
    if (gapMs > 15 * 60 * 1000) {
      const recoveryId = `GRAMUSDT:15m:${latestStored.openTime}:${first}`;
      const existingRecovery = await db.select().from(candleRecoveryState)
        .where(eq(candleRecoveryState.recoveryId, recoveryId)).get();
      if (!existingRecovery) {
        try {
          await db.insert(candleRecoveryState).values({
            recoveryId,
            symbol: 'GRAMUSDT',
            interval: '15m',
            targetOpenTime: latestStored.openTime,
            cursorOpenTime: first,
            status: 'pending',
            lastPageCount: 0,
            updatedAt: retrievedAt,
          }).run();
        } catch (error) {
          const raced = await db.select().from(candleRecoveryState)
            .where(eq(candleRecoveryState.recoveryId, recoveryId)).get();
          if (!raced) throw error;
        }
      }
    }
  }

  const existing = await db.select().from(marketCandles)
    .where(and(gte(marketCandles.openTime, first), lte(marketCandles.openTime, last)))
    .all();
  const byId = new Map(existing.map((row) => [row.candleId, row]));
  const rowsToInsert = [];

  for (const candle of ordered) {
    const prior = byId.get(candle.candleId);
    if (prior) {
      if (prior.sourceHash !== candle.sourceHash) {
        throw new Error(`Immutable OKX candle changed: ${candle.candleId}`);
      }
      continue;
    }
    rowsToInsert.push({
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
    });
  }

  let inserted = 0;
  for (let offset = 0; offset < rowsToInsert.length; offset += 40) {
    const batch = rowsToInsert.slice(offset, offset + 40);
    try {
      await db.insert(marketCandles).values(batch).run();
      inserted += batch.length;
    } catch (error) {
      const raced = await db.select().from(marketCandles)
        .where(and(gte(marketCandles.openTime, first), lte(marketCandles.openTime, last)))
        .all();
      const racedById = new Map(raced.map((row) => [row.candleId, row]));
      const missing = [];
      for (const row of batch) {
        const prior = racedById.get(row.candleId);
        if (prior && prior.sourceHash !== row.sourceHash) {
          throw new Error(`Immutable OKX candle changed: ${row.candleId}`);
        }
        if (!prior) missing.push(row);
      }
      if (missing.length) {
        await db.insert(marketCandles).values(missing).run();
        inserted += missing.length;
      }
    }
  }
  return inserted;
}

export async function getNextCandleRecovery(now = new Date()) {
  const pending = await db.select().from(candleRecoveryState)
    .where(eq(candleRecoveryState.status, 'pending'))
    .orderBy(asc(candleRecoveryState.updatedAt))
    .limit(1).get();
  if (pending) return pending;

  // Empty OKX pages are treated as transient stalls. Retry at most once per
  // hour while preserving the cursor; each failed retry refreshes updatedAt.
  const retryBefore = new Date(now.getTime() - 60 * 60 * 1000);
  return db.select().from(candleRecoveryState)
    .where(and(
      eq(candleRecoveryState.status, 'stalled'),
      lte(candleRecoveryState.updatedAt, retryBefore),
    ))
    .orderBy(asc(candleRecoveryState.updatedAt))
    .limit(1).get();
}

export async function updateCandleRecovery({
  recoveryId, cursorOpenTime, status, lastPageCount, updatedAt = new Date(),
}) {
  await db.update(candleRecoveryState)
    .set({ cursorOpenTime, status, lastPageCount, updatedAt })
    .where(eq(candleRecoveryState.recoveryId, recoveryId))
    .run();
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


export async function persistOpenInterestSamples(samples, retrievedAt = new Date()) {
  if (!Array.isArray(samples) || samples.length === 0) return 0;
  const ordered = [...samples].sort((a, b) => a.timestampMs - b.timestampMs);
  const first = ordered[0].observedAt;
  const last = ordered[ordered.length - 1].observedAt;
  const existing = await db.select().from(openInterestSamples)
    .where(and(gte(openInterestSamples.observedAt, first), lte(openInterestSamples.observedAt, last)))
    .all();
  const rowsToInsert = [];

  for (const sample of ordered) {
    const storageId = resolveOpenInterestStorageId(sample, existing, retrievedAt);
    if (!storageId) continue;
    rowsToInsert.push({
      openInterestId: storageId,
      symbol: sample.symbol,
      instrument: sample.instrument,
      interval: sample.interval,
      observedAt: sample.observedAt,
      openInterestContracts: sample.openInterestContracts,
      openInterestBase: sample.openInterestBase,
      openInterestUsd: sample.openInterestUsd,
      sourceHash: sample.sourceHash,
      rawPayload: sample.rawPayload,
      retrievedAt,
    });
  }

  let inserted = 0;
  for (let offset = 0; offset < rowsToInsert.length; offset += 40) {
    const batch = rowsToInsert.slice(offset, offset + 40);
    try {
      await db.insert(openInterestSamples).values(batch).run();
      inserted += batch.length;
    } catch (error) {
      const raced = await db.select().from(openInterestSamples)
        .where(and(gte(openInterestSamples.observedAt, first), lte(openInterestSamples.observedAt, last)))
        .all();
      const racedById = new Map(raced.map((row) => [row.openInterestId, row]));
      const missing = [];
      for (const row of batch) {
        const prior = racedById.get(row.openInterestId);
        if (prior && prior.sourceHash !== row.sourceHash) {
          throw new Error(`Immutable OKX open-interest sample changed: ${row.openInterestId}`);
        }
        if (!prior) missing.push(row);
      }
      if (missing.length) {
        await db.insert(openInterestSamples).values(missing).run();
        inserted += missing.length;
      }
    }
  }
  return inserted;
}


export async function getLatestOpenInterestSample() {
  return db.select().from(openInterestSamples)
    .orderBy(desc(openInterestSamples.observedAt), desc(openInterestSamples.retrievedAt)).limit(1).get();
}

export async function getNextOpenInterestRecovery() {
  return db.select().from(openInterestRecoveryState)
    .where(eq(openInterestRecoveryState.status, 'pending'))
    .orderBy(asc(openInterestRecoveryState.updatedAt))
    .limit(1).get();
}

export async function startOpenInterestRecovery({
  olderObservedAt, newerObservedAt, updatedAt = new Date(),
}) {
  const recoveryId = `GRAMUSDT:15m:${olderObservedAt}:${newerObservedAt}`;
  const existing = await db.select().from(openInterestRecoveryState)
    .where(eq(openInterestRecoveryState.recoveryId, recoveryId)).get();
  if (existing) return existing.status === 'pending' ? existing : null;
  try {
    await db.insert(openInterestRecoveryState).values({
      recoveryId,
      symbol: 'GRAMUSDT',
      interval: '15m',
      targetObservedAt: olderObservedAt,
      cursorObservedAt: newerObservedAt,
      status: 'pending',
      lastPageCount: 0,
      updatedAt,
    }).run();
  } catch (error) {
    const raced = await db.select().from(openInterestRecoveryState)
      .where(eq(openInterestRecoveryState.recoveryId, recoveryId)).get();
    if (!raced) throw error;
  }
  return db.select().from(openInterestRecoveryState)
    .where(eq(openInterestRecoveryState.recoveryId, recoveryId)).get();
}

export async function updateOpenInterestRecovery({
  recoveryId, cursorObservedAt, status, lastPageCount, updatedAt = new Date(),
}) {
  await db.update(openInterestRecoveryState)
    .set({ cursorObservedAt, status, lastPageCount, updatedAt })
    .where(eq(openInterestRecoveryState.recoveryId, recoveryId))
    .run();
}
