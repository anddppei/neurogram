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
    close, sourceHash: `${index}`.padStart(64, '0'),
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

test('paper-forward evaluator settles only exact horizon candles and charges round-trip costs', () => {
  const candles = Array.from({ length: 6 }, (_, index) => candle(index, 1 + index * 0.01));
  const result = evaluatePaperForwardObservations({
    observations: [observation(candles[0], 0.70), observation(candles[1], 0.50)],
    candles, horizonBars: 4,
  });
  const model = result.models[0];
  assert.equal(model.observations, 2);
  assert.equal(model.settledObservations, 2);
  assert.equal(model.directionalTrades, 1);
  assert.equal(model.abstainedObservations, 1);
  assert.ok(Math.abs(result.roundTripCost - 0.0014) < 1e-12);
  assert.ok(model.meanNetReturn > 0);
  assert.equal(result.historicalHoldoutAccessed, false);
  assert.equal(result.forecastsCreated, false);
  assert.equal(result.realOrdersEnabled, false);
});

test('paper-forward evaluator leaves missing future candles pending', () => {
  const candles = [candle(0, 1), candle(1, 1.01), candle(2, 1.02)];
  const result = evaluatePaperForwardObservations({
    observations: [observation(candles[0], 0.30)],
    candles, horizonBars: 4,
  });
  assert.equal(result.models[0].pendingObservations, 1);
  assert.equal(result.models[0].directionalTrades, 0);
  assert.equal(result.models[0].compoundedNetReturn, null);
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
