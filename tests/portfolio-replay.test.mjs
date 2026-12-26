import test from 'node:test';
import assert from 'node:assert/strict';
import { evaluatePortfolioReplay } from '../tgcloud/lib/portfolioReplay.js';

const hash = 'a'.repeat(64);
const start = Date.parse('2026-12-25T00:15:00.000Z');
function candle(index, close) {
  const openTime = new Date(start + index * 15 * 60 * 1000).toISOString();
  const closeTime = new Date(start + (index + 1) * 15 * 60 * 1000).toISOString();
  return {
    candleId: `GRAMUSDT:15m:${start + index * 15 * 60 * 1000}`,
    symbol: 'GRAMUSDT', interval: '15m', openTime, closeTime,
    open: 1 + index * 0.01, close,
    sourceHash: `${index}`.padStart(64, '0'),
  };
}
function observation(entry, probability, modelSha256 = hash) {
  return {
    symbol: 'GRAMUSDT', interval: '15m', modelSha256,
    candleId: entry.candleId, candleHash: entry.sourceHash,
    candleCloseTime: entry.closeTime, probabilityUp: probability,
    observationThreshold: 0.60,
  };
}
function funding(candleAt, realizedRate) {
  return {
    symbol: 'GRAMUSDT', instrument: 'GRAM-USDT-SWAP',
    fundingTime: candleAt.closeTime, realizedRate, fundingRate: realizedRate,
  };
}
function markPrice(candleAt, close) {
  return {
    symbol: 'GRAMUSDT', instrument: 'GRAM-USDT-SWAP', interval: '15m',
    openTime: candleAt.openTime, closeTime: candleAt.closeTime, close,
  };
}

test('portfolio replay compounds neither notional nor capital and accounts for overlapping positions', () => {
  const candles = Array.from({ length: 10 }, (_, i) => candle(i, 1 + i * 0.01));
  const result = evaluatePortfolioReplay({
    observations: [observation(candles[0], 0.70), observation(candles[1], 0.70)],
    candles, horizonBars: 4, initialCapital: 1000, maxConcurrentPositions: 2,
    feeRatePerSide: 0, slippageRatePerSide: 0,
  });
  const model = result.models[0];
  assert.equal(model.acceptedTrades, 2);
  assert.equal(model.settledTrades, 2);
  assert.equal(model.capacityRejectedSignals, 0);
  assert.equal(model.maxConcurrentPositionsObserved, 2);
  assert.ok(model.netPnl > 0);
  assert.equal(result.notionalPerPosition, 500);
  assert.equal(result.fundingIncluded, false);
  assert.equal(result.realOrdersEnabled, false);
});

test('portfolio replay rejects signals when the configured concurrent-position cap is full', () => {
  const candles = Array.from({ length: 10 }, (_, i) => candle(i, 1 + i * 0.01));
  const result = evaluatePortfolioReplay({
    observations: [0, 1, 2].map((i) => observation(candles[i], 0.70)),
    candles, horizonBars: 4, initialCapital: 1000, maxConcurrentPositions: 1,
    feeRatePerSide: 0, slippageRatePerSide: 0,
  });
  assert.equal(result.models[0].acceptedTrades, 1);
  assert.equal(result.models[0].capacityRejectedSignals, 2);
  assert.equal(result.models[0].maxConcurrentPositionsObserved, 1);
});

test('portfolio replay uses next-open execution and exact horizon close, including costs', () => {
  const candles = Array.from({ length: 7 }, (_, i) => candle(i, 1 + i * 0.01));
  const result = evaluatePortfolioReplay({
    observations: [observation(candles[0], 0.70)], candles, horizonBars: 4,
    initialCapital: 1000, maxConcurrentPositions: 1,
    feeRatePerSide: 0.001, slippageRatePerSide: 0.001,
  });
  const gross = candles[4].close / candles[1].open - 1;
  const expected = 1000 * gross - 1000 * 0.004;
  assert.ok(Math.abs(result.models[0].netPnl - expected) < 1e-9);
  assert.equal(result.models[0].settledTrades, 1);
});

test('realized funding estimates charge positive-rate longs and credit positive-rate shorts', () => {
  const candles = Array.from({ length: 8 }, (_, i) => candle(i, 1 + i * 0.01));
  const rates = [
    funding(candles[0], 0.0005),
    funding(candles[2], 0.001),
    funding(candles[6], 0.0005),
  ];
  const result = evaluatePortfolioReplay({
    observations: [
      observation(candles[0], 0.70, 'b'.repeat(64)),
      observation(candles[0], 0.20, 'c'.repeat(64)),
    ],
    candles, fundingRates: rates,
    markPriceCandles: [markPrice(candles[2], 1.234)],
    horizonBars: 4, initialCapital: 1000,
    maxConcurrentPositions: 1, feeRatePerSide: 0, slippageRatePerSide: 0,
  });
  const long = result.models.find((model) => model.modelSha256 === 'b'.repeat(64));
  const short = result.models.find((model) => model.modelSha256 === 'c'.repeat(64));
  const markPriceAtFunding = 1.234;
  const positionValue = 1000 * markPriceAtFunding / candles[1].open;
  assert.ok(Math.abs(long.observedFundingPnlEstimate + positionValue * 0.001) < 1e-9);
  assert.ok(Math.abs(short.observedFundingPnlEstimate - positionValue * 0.001) < 1e-9);
  assert.equal(long.fundingWindowBracketsTrades, true);
  assert.equal(short.fundingWindowBracketsTrades, true);
  assert.equal(long.fundingCoverageVerified, false);
  assert.equal(result.fundingIncluded, false);
  assert.equal(result.fundingAdjustedEstimateAvailable, false);
  assert.equal(long.fundingAdjustedNetPnlEstimate, null);
  assert.ok(Number.isFinite(long.observedFundingPnlEstimate));
});


test('funding estimate uses the OKX mark-price close rather than the last-price candle close', () => {
  const candles = Array.from({ length: 8 }, (_, i) => candle(i, 1 + i * 0.01));
  const result = evaluatePortfolioReplay({
    observations: [observation(candles[0], 0.70)],
    candles,
    fundingRates: [funding(candles[2], 0.001), funding(candles[6], 0.0005)],
    markPriceCandles: [markPrice(candles[2], 1.25)],
    horizonBars: 4, initialCapital: 1000, maxConcurrentPositions: 1,
    feeRatePerSide: 0, slippageRatePerSide: 0,
  });
  const expectedPositionValue = 1000 * 1.25 / candles[1].open;
  assert.ok(Math.abs(result.models[0].observedFundingPnlEstimate + expectedPositionValue * 0.001) < 1e-9);
  assert.equal(result.models[0].allObservedFundingEventsMapped, true);
  assert.equal(result.markPriceCandlesAvailable, 1);
  assert.equal(result.fundingAdjustedEstimateAvailable, false);
});

test('funding estimate is marked unmapped when the exact settlement mark-price candle is missing', () => {
  const candles = Array.from({ length: 8 }, (_, i) => candle(i, 1 + i * 0.01));
  const result = evaluatePortfolioReplay({
    observations: [observation(candles[0], 0.70)],
    candles,
    fundingRates: [funding(candles[2], 0.001), funding(candles[6], 0.0005)],
    markPriceCandles: [],
    horizonBars: 4, initialCapital: 1000, maxConcurrentPositions: 1,
    feeRatePerSide: 0, slippageRatePerSide: 0,
  });
  assert.equal(result.models[0].observedFundingPnlEstimate, 0);
  assert.equal(result.models[0].allObservedFundingEventsMapped, false);
  assert.equal(result.fundingAdjustedEstimateAvailable, false);
});

test('funding-adjusted PnL is withheld when funding history does not bracket the trade', () => {
  const candles = Array.from({ length: 7 }, (_, i) => candle(i, 1 + i * 0.01));
  const result = evaluatePortfolioReplay({
    observations: [observation(candles[0], 0.70)],
    candles, fundingRates: [funding(candles[2], 0.001)],
    horizonBars: 4, initialCapital: 1000, maxConcurrentPositions: 1,
    feeRatePerSide: 0, slippageRatePerSide: 0,
  });
  assert.equal(result.models[0].fundingWindowBracketsTrades, false);
  assert.equal(result.models[0].fundingCoverageVerified, false);
  assert.equal(result.models[0].fundingAdjustedNetPnlEstimate, null);
  assert.equal(result.fundingIncluded, false);
  assert.equal(result.fundingAdjustedEstimateAvailable, false);
});

test('portfolio replay validates scope and risk parameters', () => {
  const candles = Array.from({ length: 6 }, (_, i) => candle(i, 1 + i * 0.01));
  assert.throws(() => evaluatePortfolioReplay({
    observations: [], candles, initialCapital: 0,
  }), /capital/);
  assert.throws(() => evaluatePortfolioReplay({
    observations: [], candles, maxConcurrentPositions: 0,
  }), /maxConcurrentPositions/);
});
