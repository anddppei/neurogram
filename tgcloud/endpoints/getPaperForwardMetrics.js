import { db } from 'sdk';
import { asc, gte } from 'sdk/db';
import { fundingRates, inferenceObservations, marketCandles, markPriceCandles } from '../schema.js';
import { evaluatePaperForwardObservations } from '../lib/paperForward.js';
import { evaluatePortfolioReplay } from '../lib/portfolioReplay.js';

const METRIC_WINDOW_DAYS = 90;
const DAY_MS = 24 * 60 * 60 * 1000;

export default async function getPaperForwardMetrics() {
  const evaluatedAt = new Date();
  const windowStart = new Date(evaluatedAt.getTime() - METRIC_WINDOW_DAYS * DAY_MS).toISOString();

  // Bound each request's working set. The append-only journal is not pruned:
  // older records remain available for offline research and audits.
  const observations = await db.select().from(inferenceObservations)
    .where(gte(inferenceObservations.candleCloseTime, windowStart))
    .orderBy(asc(inferenceObservations.candleCloseTime)).all();
  const candles = await db.select().from(marketCandles)
    .where(gte(marketCandles.closeTime, windowStart))
    .orderBy(asc(marketCandles.closeTime)).all();
  const funding = await db.select().from(fundingRates)
    .where(gte(fundingRates.fundingTime, windowStart))
    .orderBy(asc(fundingRates.fundingTime)).all();
  const markPrices = await db.select().from(markPriceCandles)
    .where(gte(markPriceCandles.closeTime, windowStart))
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
    metricWindow: {
      type: 'rolling',
      days: METRIC_WINDOW_DAYS,
      startTime: windowStart,
      evaluatedAt: evaluatedAt.toISOString(),
      scope: 'prospective_observations_and_market_data_within_window',
      historicalJournalPruned: false,
    },
    status: 'observational_only',
    note: 'Metrics cover a rolling 90-day window; older append-only journal records are retained and are not deleted. Fixed-threshold prospective evaluation only. Portfolio funding cash flows use OKX realized settlement rates and matching 15m mark-price candle closes as boundary proxies; funding-adjusted PnL remains withheld until settlement cadence can be verified. Metrics do not authorize candidate promotion or trading.',
  };
}
