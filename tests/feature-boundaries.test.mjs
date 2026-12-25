import test from 'node:test';
import assert from 'node:assert/strict';
import { buildBase15mFeatures } from '../tgcloud/lib/features.js';

const featureNames = [
  'return_1', 'return_4', 'return_16', 'ema_gap_9', 'ema_gap_21', 'ema_gap_50',
  'rsi_14', 'atr_pct_14', 'volatility_20', 'volume_change', 'math_log_return_1',
  'math_realized_vol_16', 'math_return_zscore_20', 'math_efficiency_ratio_16',
  'math_range_position_16', 'math_volume_zscore_20', 'math_risk_adjusted_momentum_16',
];

function directionalCandles(direction, count) {
  return Array.from({ length: count }, (_, index) => {
    const close = 1 + direction * index * 0.001
      + direction * Math.sin(index / 4) * 0.0001;
    return {
      open: close - direction * 0.0001,
      high: close + 0.0002,
      low: close - 0.0002,
      close,
      volume: 100 + index * 0.4 + Math.sin(index / 5),
    };
  });
}

test('base_15m warm-up requires 20 returns before a complete feature row exists', () => {
  const beforeWarmup = buildBase15mFeatures(directionalCandles(1, 20), featureNames);
  const atWarmup = buildBase15mFeatures(directionalCandles(1, 21), featureNames);

  assert.equal(beforeWarmup.length, 0);
  assert.equal(atWarmup.length, 1);
  assert.ok(atWarmup[0].every(Number.isFinite));
});

test('RSI handles all-gain and all-loss windows without NaN or division errors', () => {
  const rising = buildBase15mFeatures(directionalCandles(1, 21), featureNames);
  const falling = buildBase15mFeatures(directionalCandles(-1, 21), featureNames);

  assert.equal(rising.length, 1);
  assert.equal(falling.length, 1);
  assert.ok(Math.abs(rising[0][6] - 1) < 1e-12);
  assert.ok(Math.abs(falling[0][6]) < 1e-12);
  assert.ok(rising[0].every(Number.isFinite));
  assert.ok(falling[0].every(Number.isFinite));
});
