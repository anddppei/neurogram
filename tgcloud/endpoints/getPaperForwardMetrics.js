import { db } from 'sdk';
import { asc } from 'sdk/db';
import { fundingRates, inferenceObservations, marketCandles, markPriceCandles } from '../schema.js';
import { evaluatePaperForwardObservations } from '../lib/paperForward.js';
import { evaluatePortfolioReplay } from '../lib/portfolioReplay.js';

export default async function getPaperForwardMetrics() {
  const observations = await db.select().from(inferenceObservations)
    .orderBy(asc(inferenceObservations.candleCloseTime)).all();
  const candles = await db.select().from(marketCandles)
    .orderBy(asc(marketCandles.closeTime)).all();
  const funding = await db.select().from(fundingRates)
    .orderBy(asc(fundingRates.fundingTime)).all();
  const markPrices = await db.select().from(markPriceCandles)
    .orderBy(asc(markPriceCandles.closeTime)).all();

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
    fundingRates: funding,
    markPriceCandles: markPrices,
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
    note: 'Fixed-threshold prospective evaluation only. Portfolio funding cash flows use OKX realized settlement rates and matching 15m mark-price candle closes as boundary proxies; funding-adjusted PnL remains withheld until settlement cadence can be verified. Metrics do not authorize candidate promotion or trading.',
  };
}
