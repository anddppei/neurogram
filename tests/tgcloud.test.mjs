import test from 'node:test';
import assert from 'node:assert/strict';
import { fetchClosedCandles } from '../tgcloud/lib/okx.js';
import { gruForward, probabilityUp } from '../tgcloud/lib/gru.js';
import { buildBase15mFeatures, prepareCompactSequence } from '../tgcloud/lib/features.js';
import { inferCompactCandidate } from '../tgcloud/lib/candidate.js';

const row = (openTime, close = '1.25', confirm = '1') => [
  String(openTime), '1.20', '1.30', '1.10', close, '100', '90', '112.5', confirm,
];

test('OKX parser keeps only fully closed, confirmed GRAMUSDT 15m candles', async () => {
  const now = Date.parse('2026-12-25T07:30:00.000Z');
  const data = [
    row(Date.parse('2026-12-25T07:15:00.000Z'), '1.25', '1'),
    row(Date.parse('2026-12-25T07:00:00.000Z'), '1.24', '1'),
    row(Date.parse('2026-12-25T07:30:00.000Z'), '1.26', '0'),
  ];
  const candles = await fetchClosedCandles({
    nowMs: now,
    fetchImpl: async (url) => {
      assert.match(url, /instId=GRAM-USDT-SWAP/);
      assert.match(url, /bar=15m/);
      return { ok: true, json: async () => ({ code: '0', data }) };
    },
  });
  assert.equal(candles.length, 2);
  assert.equal(candles[0].closeTime, '2026-12-25T07:15:00.000Z');
  assert.equal(candles[1].closeTime, '2026-12-25T07:30:00.000Z');
  assert.equal(candles[0].symbol, 'GRAMUSDT');
  assert.equal(candles[0].interval, '15m');
  assert.match(candles[0].sourceHash, /^[a-f0-9]{64}$/);
});

test('OKX parser rejects malformed responses and invalid OHLC', async () => {
  await assert.rejects(
    fetchClosedCandles({
      fetchImpl: async () => ({ ok: true, json: async () => ({ code: '500', data: [] }) }),
    }),
    /OKX candle API error/,
  );
  const now = Date.parse('2026-12-25T07:30:00.000Z');
  await assert.rejects(
    fetchClosedCandles({
      nowMs: now,
      fetchImpl: async () => ({
        ok: true,
        json: async () => ({
          code: '0',
          data: [[
            String(Date.parse('2026-12-25T07:00:00.000Z')),
            '1.20', '1.10', '1.15', '1.18', '100', '90', '112.5', '1',
          ]],
        }),
      }),
    }),
    /inconsistent OHLC/,
  );
});

test('OKX parser rejects a stale latest confirmed candle', async () => {
  const now = Date.parse('2026-12-25T08:00:00.000Z');
  await assert.rejects(
    fetchClosedCandles({
      nowMs: now,
      fetchImpl: async () => ({
        ok: true,
        json: async () => ({
          code: '0',
          data: [row(Date.parse('2026-12-25T07:00:00.000Z'), '1.25', '1')],
        }),
      }),
    }),
    /stale/,
  );
});

test('PyTorch-compatible GRU kernel follows reset-update-new gate semantics', () => {
  const weights = {
    hiddenSize: 1,
    weight_ih_l0: [0, 0, 0],
    weight_hh_l0: [0, 0, 0],
    bias_ih_l0: [0, 0, 0.2],
    bias_hh_l0: [0, 0, 0],
    head_weight: [0, 1],
    head_bias: [0, 0],
  };
  const expectedHidden = 0.5 * Math.tanh(0.2);
  const output = gruForward([[0]], weights);
  assert.ok(Math.abs(output.hidden[0] - expectedHidden) < 1e-12);
  assert.ok(Math.abs(output.logits[1] - expectedHidden) < 1e-12);
  assert.ok(Math.abs(probabilityUp([[0]], weights) - (1 / (1 + Math.exp(-expectedHidden)))) < 1e-12);
});

test('GRU kernel rejects malformed tensor shapes and non-finite inputs', () => {
  const weights = {
    hiddenSize: 1,
    weight_ih_l0: [0, 0, 0],
    weight_hh_l0: [0, 0, 0],
    bias_ih_l0: [0, 0, 0],
    bias_hh_l0: [0, 0, 0],
    head_weight: [0, 1],
    head_bias: [0, 0],
  };
  assert.throws(() => gruForward([[Number.NaN]], weights), /finite/);
  assert.throws(() => gruForward([[0]], { ...weights, head_weight: [0] }), /head_weight/);
});


const baseFeatureNames = [
  'return_1', 'return_4', 'return_16', 'ema_gap_9', 'ema_gap_21', 'ema_gap_50',
  'rsi_14', 'atr_pct_14', 'volatility_20', 'volume_change', 'math_log_return_1',
  'math_realized_vol_16', 'math_return_zscore_20', 'math_efficiency_ratio_16',
  'math_range_position_16', 'math_volume_zscore_20', 'math_risk_adjusted_momentum_16',
];

function syntheticCandles(count = 120) {
  return Array.from({ length: count }, (_, index) => {
    const close = 1 + index * 0.001 + Math.sin(index / 4) * 0.01;
    return {
      open: close - 0.001,
      high: close + 0.01,
      low: close - 0.01,
      close,
      volume: 100 + index * 0.5 + Math.cos(index / 5),
    };
  });
}

function zeroCandidate() {
  const inputSize = baseFeatureNames.length;
  const hiddenSize = 16;
  return {
    format: 'neurogram.compact-gru16.v1',
    symbol: 'GRAMUSDT',
    interval: '15m',
    paper_only: true,
    architecture: {
      type: 'torch.nn.GRU', hidden_size: hiddenSize,
      gate_order: ['reset', 'update', 'new'],
    },
    feature_names: baseFeatureNames,
    sequence_length: 64,
    scaler: { mean: new Array(inputSize).fill(0), scale: new Array(inputSize).fill(1) },
    class_weights: [1, 1],
    probability_correction: 'inverse_class_weight_prior_correction',
    observation_threshold: 0.60,
    weights: {
      weight_ih_l0: new Array(3 * hiddenSize * inputSize).fill(0),
      weight_hh_l0: new Array(3 * hiddenSize * hiddenSize).fill(0),
      bias_ih_l0: new Array(3 * hiddenSize).fill(0),
      bias_hh_l0: new Array(3 * hiddenSize).fill(0),
      head_weight: new Array(2 * hiddenSize).fill(0),
      head_bias: [0, 0.2],
    },
  };
}

test('base_15m feature builder emits ordered, finite causal rows', () => {
  const features = buildBase15mFeatures(syntheticCandles(), baseFeatureNames);
  assert.ok(features.length >= 64);
  assert.equal(features.at(-1).length, baseFeatureNames.length);
  assert.ok(features.every((row) => row.every(Number.isFinite)));
  const sequence = prepareCompactSequence(syntheticCandles(), zeroCandidate());
  assert.equal(sequence.length, 64);
  assert.equal(sequence[0].length, baseFeatureNames.length);
});

test('compact candidate inference is research-only and cannot enable forecasts or orders', () => {
  const result = inferCompactCandidate(syntheticCandles(), zeroCandidate());
  assert.equal(result.symbol, 'GRAMUSDT');
  assert.equal(result.interval, '15m');
  assert.equal(result.thresholdIsValidated, false);
  assert.equal(result.forecastCreationEnabled, false);
  assert.equal(result.realOrdersEnabled, false);
  assert.ok(Number.isFinite(result.probabilityUp));
  assert.ok(result.probabilityUp > 0.5);
});
