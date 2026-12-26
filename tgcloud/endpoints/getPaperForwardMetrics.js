import { db } from 'sdk';
import { asc } from 'sdk/db';
import { inferenceObservations, marketCandles } from '../schema.js';
import { evaluatePaperForwardObservations } from '../lib/paperForward.js';
import { evaluatePortfolioReplay } from '../lib/portfolioReplay.js';

export default async function getPaperForwardMetrics() {
  const observations = await db.select().from(inferenceObservations)
    .orderBy(asc(inferenceObservations.candleCloseTime)).all();
  const candles = await db.select().from(marketCandles)
    .orderBy(asc(marketCandles.closeTime)).all();

  const paperForward = evaluatePaperForwardObservations({
    observations,
    candles,
    horizonBars: 4,
    feeRatePerSide: 0.0005,
    slippageRatePerSide: 0.0002,
  });
  const portfolioReplay = evaluatePortfolioReplay({
    observations,
    candles,
    horizonBars: 4,
    initialCapital: 10_000,
    maxConcurrentPositions: 4,
    feeRatePerSide: 0.0005,
    slippageRatePerSide: 0.0002,
  });

  return {
    ...paperForward,
    portfolioReplay,
    status: 'observational_only',
    note: 'Fixed-threshold prospective evaluation only. Portfolio replay uses fixed notional, no leverage or reinvestment; funding is excluded pending timestamped historical rates. Metrics are descriptive and do not authorize candidate promotion or trading.',
  };
}
