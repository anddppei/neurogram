import test from 'node:test';
import assert from 'node:assert/strict';
import { evaluatePaperForwardObservations } from '../tgcloud/lib/paperForward.js';

const hash = 'a'.repeat(64);
const start = Date.parse('2026-12-25T00:15:00.000Z');
function candle(index, close) {
  const openTime = new Date(start + index * 15 * 60 * 1000).toISOString();
  const closeTime = new Date(start + (index + 1) * 15 * 60 * 1000).toISOString();
  return {
    candleId: `GRAMUSDT:15m:${start + index * 15 * 60 * 1000}`,
    symbol: 'GRAMUSDT', interval: '15m', openTime, closeTime,
    open: 1 + index * 0.01, close, sourceHash: `${index}`.padStart(64, '0'),
  };
}
function observation(entry, probability) {
  return {
    symbol: 'GRAMUSDT', interval: '15m', modelSha256: hash,
    candleId: entry.candleId, candleHash: entry.sourceHash,
    candleCloseTime: entry.closeTime, probabilityUp: probability,
    observationThreshold: 0.60,
  };
}

test('paper-forward enters at the next candle open and exits at the exact horizon close', () => {
  const candles = Array.from({ length: 6 }, (_, index) => candle(index, 1 + index * 0.01));
  const result = evaluatePaperForwardObservations({
    observations: [observation(candles[0], 0.70), observation(candles[1], 0.50)],
    candles, horizonBars: 4,
  });
  const model = result.models[0];
  const expectedGross = candles[4].close / candles[1].open - 1;
  const expectedNet = expectedGross - result.roundTripCost;
  assert.equal(model.observations, 2);
  assert.equal(model.settledObservations, 2);
  assert.equal(model.directionalTrades, 1);
  assert.equal(model.abstainedObservations, 1);
  assert.ok(Math.abs(model.meanNetReturn - expectedNet) < 1e-12);
  assert.ok(Math.abs(result.roundTripCost - 0.0014) < 1e-12);
  assert.equal(result.entryPricePolicy, 'next_15m_candle_open_after_signal_close');
  assert.equal(result.exitPricePolicy, 'close_of_exact_horizon_candle');
  assert.equal(result.historicalHoldoutAccessed, false);
  assert.equal(result.forecastsCreated, false);
  assert.equal(result.realOrdersEnabled, false);
});


test('paper-forward reports proper probability scores across all settled observations, including abstentions', () => {
  const closes = [1.00, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.07, 1.08, 0.99, 1.00];
  const candles = closes.map((close, index) => candle(index, close));
  const result = evaluatePaperForwardObservations({
    observations: [
      observation(candles[0], 0.80),
      observation(candles[1], 0.55),
      observation(candles[5], 0.20),
    ],
    candles,
    horizonBars: 4,
  });
  const model = result.models[0];
  const expectedBrier = (0.04 + 0.2025 + 0.04) / 3;
  const expectedLogLoss = (-Math.log(0.8) - Math.log(0.55) - Math.log(0.8)) / 3;
  assert.equal(model.probabilityScoreObservations, 3);
  assert.equal(model.settledObservations, 3);
  assert.equal(model.directionalTrades, 2);
  assert.equal(model.abstainedObservations, 1);
  assert.ok(Math.abs(model.brierScore - expectedBrier) < 1e-12);
  assert.ok(Math.abs(model.logLoss - expectedLogLoss) < 1e-12);
  assert.ok(Math.abs(model.expectedCalibrationError - (0.2 + 0.45 + 0.2) / 3) < 1e-12);
  assert.equal(model.calibrationBins.length, 3);
  assert.equal(model.probabilityQualityScope, 'all_settled_observations_including_abstentions_excluding_exactly_flat_outcomes');
});

test('paper-forward omits probability scores when all settled target returns are exactly flat', () => {
  const candles = Array.from({ length: 6 }, (_, index) => candle(index, 1.01));
  const result = evaluatePaperForwardObservations({
    observations: [observation(candles[0], 0.70)],
    candles,
    horizonBars: 4,
  });
  assert.equal(result.models[0].probabilityScoreObservations, 0);
  assert.equal(result.models[0].brierScore, null);
  assert.equal(result.models[0].logLoss, null);
  assert.equal(result.models[0].expectedCalibrationError, null);
});

test('paper-forward leaves outcomes pending when the next-open execution candle is missing', () => {
  const all = Array.from({ length: 6 }, (_, index) => candle(index, 1 + index * 0.01));
  const candlesWithGap = [all[0], all[2], all[3], all[4], all[5]];
  const result = evaluatePaperForwardObservations({
    observations: [observation(all[0], 0.70)],
    candles: candlesWithGap, horizonBars: 4,
  });
  assert.equal(result.models[0].pendingObservations, 1);
  assert.equal(result.models[0].directionalTrades, 0);
  assert.equal(result.models[0].netReturnSum, null);
});

test('paper-forward leaves missing future horizon candles pending', () => {
  const candles = [candle(0, 1), candle(1, 1.01), candle(2, 1.02)];
  const result = evaluatePaperForwardObservations({
    observations: [observation(candles[0], 0.30)],
    candles, horizonBars: 4,
  });
  assert.equal(result.models[0].pendingObservations, 1);
  assert.equal(result.models[0].directionalTrades, 0);
  assert.equal(result.models[0].netReturnSum, null);
});

test('paper-forward evaluator rejects invalid probability, threshold, and scope', () => {
  const entry = candle(0, 1);
  const candles = Array.from({ length: 6 }, (_, index) => candle(index, 1 + index * 0.01));
  assert.throws(() => evaluatePaperForwardObservations({
    observations: [{ ...observation(entry, 1.2) }], candles,
  }), /probability or threshold/);
  const outOfScope = evaluatePaperForwardObservations({
    observations: [{ ...observation(entry, 0.7), interval: '1h' }], candles,
  });
  assert.equal(outOfScope.models.length, 0);
});
