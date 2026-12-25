import { db } from 'sdk';
import { asc } from 'sdk/db';
import { inferenceObservations, marketCandles } from '../schema.js';
import { evaluatePaperForwardObservations } from '../lib/paperForward.js';

export default async function getPaperForwardMetrics() {
  const observations = await db.select().from(inferenceObservations)
    .orderBy(asc(inferenceObservations.candleCloseTime)).all();
  const candles = await db.select().from(marketCandles)
    .orderBy(asc(marketCandles.closeTime)).all();

  return {
    ...evaluatePaperForwardObservations({
      observations,
      candles,
      horizonBars: 4,
      feeRatePerSide: 0.0005,
      slippageRatePerSide: 0.0002,
    }),
    status: 'observational_only',
    note: 'Fixed-threshold prospective evaluation only. Metrics are descriptive and do not authorize candidate promotion or trading.',
  };
}
