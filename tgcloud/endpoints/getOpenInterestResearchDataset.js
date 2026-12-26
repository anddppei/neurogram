import { db } from 'sdk';
import { and, asc, desc, eq } from 'sdk/db';
import { marketCandles, openInterestSamples } from '../schema.js';
import { buildOpenInterestResearchDataset } from '../lib/openInterestDataset.js';

export default async function getOpenInterestResearchDataset({ includeCsv = false } = {}) {
  const [candles, openInterestSamplesRows] = await Promise.all([
    db.select().from(marketCandles)
      .where(and(
        eq(marketCandles.symbol, 'GRAMUSDT'),
        eq(marketCandles.interval, '15m'),
      ))
      .orderBy(asc(marketCandles.openTime))
      .all(),
    db.select().from(openInterestSamples)
      .where(and(
        eq(openInterestSamples.symbol, 'GRAMUSDT'),
        eq(openInterestSamples.instrument, 'GRAM-USDT-SWAP'),
        eq(openInterestSamples.interval, '15m'),
      ))
      .orderBy(asc(openInterestSamples.observedAt), desc(openInterestSamples.retrievedAt))
      .all(),
  ]);

  const result = buildOpenInterestResearchDataset({
    candles,
    openInterestSamples: openInterestSamplesRows,
  });
  return { ...result, csv: includeCsv === true ? result.csv : null };
}
