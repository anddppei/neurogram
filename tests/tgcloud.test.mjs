import test from 'node:test';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { createHash } from 'node:crypto';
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

test('GRU kernel matches a PyTorch GRU plus linear-head golden fixture', () => {
  const sequence = [
    [0.2, -0.1, 0.4],
    [0.0, 0.3, -0.2],
    [-0.15, 0.25, 0.1],
    [0.4, -0.05, 0.2],
  ];
  const weights = {
    hiddenSize: 2,
    weight_ih_l0: [
      0.10, -0.20, 0.05, -0.15, 0.08, 0.12,
      0.03, 0.07, -0.11, 0.09, -0.04, 0.02,
      -0.06, 0.13, 0.04, 0.02, -0.08, 0.16,
    ],
    weight_hh_l0: [
      0.04, -0.03, -0.02, 0.06,
      0.05, 0.01, -0.07, 0.03,
      0.08, -0.05, 0.02, 0.09,
    ],
    bias_ih_l0: [0.01, -0.02, 0.03, 0.01, -0.01, 0.02],
    bias_hh_l0: [-0.01, 0.02, 0.01, -0.02, 0.02, -0.01],
    head_weight: [0.30, -0.20, -0.10, 0.25],
    head_bias: [0.015, -0.025],
  };
  const output = gruForward(sequence, weights);
  assert.ok(Math.abs(output.hidden[0] - 0.003930393606424332) < 1e-6);
  assert.ok(Math.abs(output.hidden[1] - 0.03201926499605179) < 1e-6);
  assert.ok(Math.abs(output.logits[0] - 0.00977526418864727) < 1e-6);
  assert.ok(Math.abs(output.logits[1] - (-0.017388224601745605)) < 1e-6);
  assert.ok(Math.abs(probabilityUp(sequence, weights) - 0.4932095408439636) < 1e-6);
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

test('base_15m feature builder matches Python golden fixture', () => {
  const features = buildBase15mFeatures(syntheticCandles(), baseFeatureNames);
  assert.ok(features.length >= 64);
  assert.equal(features.at(-1).length, baseFeatureNames.length);
  assert.ok(features.every((row) => row.every(Number.isFinite)));
  const expectedTail = [
    [-0.0005808881841057323, -0.004063864416128604, 0.0059422258282531,
      -0.002342867020286743, 0.001205068790098851, 0.014170153024892107,
      0.607960239696614, 0.018038831824849597, 0.001790319986494166,
      0.004395013138902115, -0.0005810569650120035, 0.0015705569642076665,
      -0.840952216409923, 0.27020555167179755, 0.4106148691701957,
      1.9506271413856504, 0.9458787493344608],
    [-0.00011685464940847101, -0.0028538090127359084, 0.002712669971143722,
      -0.001968526613559951, 0.000989059732589448, 0.013493162385195712,
      0.6039418218969478, 0.018040939992567426, 0.0017572713038548826,
      0.004416378332782411, -0.00011686147744494559, 0.0014051902676836796,
      -0.507090812059353, 0.14317404449690463, 0.34513614544876875,
      1.934532812779887, 0.4826161327631624],
    [0.0004109083448293749, -0.0012387000229159284, 0.00023196060211416736,
      -0.001247130434581023, 0.001272905668957991, 0.013356854246354022,
      0.613612042663151, 0.01803352986465931, 0.0016829414438409216,
      0.004387422540138353, 0.00041082394511502275, 0.0012211206244097832,
      -0.13154177811983275, 0.014127454372579656, 0.36085808924167107,
      1.9091965880876651, 0.04748928923919438],
  ];
  for (let row = 0; row < expectedTail.length; row += 1) {
    for (let column = 0; column < baseFeatureNames.length; column += 1) {
      assert.ok(Math.abs(features.at(-3 + row)[column] - expectedTail[row][column]) < 1e-9,
        `feature parity mismatch at tail row ${row}, column ${column}`);
    }
  }
  const sequence = prepareCompactSequence(syntheticCandles(), zeroCandidate());
  assert.equal(sequence.length, 64);
  assert.equal(sequence[0].length, baseFeatureNames.length);
});

test('base feature builder rejects missing volume rather than coercing it to zero', () => {
  const candles = syntheticCandles();
  candles.at(-1).volume = null;
  assert.throws(() => buildBase15mFeatures(candles, baseFeatureNames), /all five OHLCV/);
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


test('base_15m feature builder matches an actual OKX GRAMUSDT candle reference', () => {
  const encoded = readFileSync(new URL('./fixtures/real-candle-parity-2026-12-25.json.gz.b64', import.meta.url), 'utf8').trim();
  const fixture = JSON.parse(gunzipSync(Buffer.from(encoded, 'base64')).toString('utf8'));
  const candles = fixture.candles_micro_price.map(([open, high, low, close, volume]) => ({
    open: open / 1_000_000, high: high / 1_000_000, low: low / 1_000_000,
    close: close / 1_000_000, volume,
  }));
  const rows = buildBase15mFeatures(candles, baseFeatureNames);
  assert.ok(rows.length >= 64, 'real-candle history must yield a full model sequence');
  const actual = rows.at(-1);
  assert.equal(actual.length, baseFeatureNames.length);
  for (let column = 0; column < baseFeatureNames.length; column += 1) {
    assert.ok(Math.abs(actual[column] - fixture.expected_last_feature_row[column]) < 1e-6,
      `real-candle feature parity mismatch for ${baseFeatureNames[column]}: ${actual[column]} vs ${fixture.expected_last_feature_row[column]}`);
  }
});


test('real OKX candle window matches the full 64x17 Python feature reference', () => {
  const encoded = readFileSync(new URL('./fixtures/real-candle-parity-2026-12-25.json.gz.b64', import.meta.url), 'utf8').trim();
  const fixture = JSON.parse(gunzipSync(Buffer.from(encoded, 'base64')).toString('utf8'));
  const candles = fixture.candles_micro_price.map(([open, high, low, close, volume]) => ({
    open: open / 1_000_000, high: high / 1_000_000, low: low / 1_000_000,
    close: close / 1_000_000, volume,
  }));
  const rows = buildBase15mFeatures(candles, baseFeatureNames);
  assert.ok(rows.length >= 64);
  const window = rows.slice(-64);
  assert.equal(window.length, 64);
  assert.ok(window.every((row) => row.length === 17 && row.every(Number.isFinite)));
  // Python reference checksum over all 1,088 values, quantized to 1e-4.
  const quantized = window.flat().map((value) => Math.floor(value * 10_000 + 0.5));
  const digest = createHash('sha256').update(quantized.join(',')).digest('hex');
  assert.equal(digest, 'b5d5c10bb8c231dab604c541fb6d0e2f4e65c8df83e58263eb63e6a8864cb153');
});


test('actual exported GRU candidate matches PyTorch on a real OKX GRAMUSDT window', () => {
  const candleEncoded = readFileSync(new URL('./fixtures/real-candle-parity-2026-12-25.json.gz.b64', import.meta.url), 'utf8').trim();
  const candidateEncoded = readFileSync(new URL('./fixtures/actual-candidate-reference-2026-12-25.json.gz.b64', import.meta.url), 'utf8').trim();
  const candleFixture = JSON.parse(gunzipSync(Buffer.from(candleEncoded, 'base64')).toString('utf8'));
  const reference = JSON.parse(gunzipSync(Buffer.from(candidateEncoded, 'base64')).toString('utf8'));
  assert.equal(reference.symbol, 'GRAMUSDT');
  assert.equal(reference.interval, '15m');
  const candles = candleFixture.candles_micro_price.map(([open, high, low, close, volume]) => ({
    open: open / 1_000_000, high: high / 1_000_000, low: low / 1_000_000,
    close: close / 1_000_000, volume,
  }));

  const actual = inferCompactCandidate(candles, reference.candidate);
  for (let index = 0; index < 2; index += 1) {
    assert.ok(Math.abs(actual.logits[index] - reference.expected_logits[index]) < reference.tolerance_logits,
      `actual candidate logit ${index} differs from PyTorch reference`);
  }
  assert.ok(Math.abs(actual.rawProbabilityUp - reference.expected_raw_probability_up)
    < reference.tolerance_probability);
  assert.ok(Math.abs(actual.probabilityUp - reference.expected_probability_up)
    < reference.tolerance_probability);
  assert.equal(actual.thresholdIsValidated, false);
  assert.equal(actual.forecastCreationEnabled, false);
  assert.equal(actual.realOrdersEnabled, false);
  assert.equal(actual.state, 'research_inference_only');
});


test('new GRU-16 candidate e3df98 matches PyTorch end-to-end on real GRAMUSDT 15m candles', () => {
  const encoded = readFileSync(new URL('./fixtures/new-candidate-end-to-end-2026-12-25.json.gz.b64', import.meta.url), 'utf8').trim();
  const fixture = JSON.parse(gunzipSync(Buffer.from(encoded, 'base64')).toString('utf8'));
  const decodeFloat32 = (value) => {
    const bytes = Buffer.from(value, 'base64');
    assert.equal(bytes.length % 4, 0, 'float32 fixture byte length must be aligned');
    return Array.from({ length: bytes.length / 4 }, (_, index) => bytes.readFloatLE(index * 4));
  };

  assert.equal(fixture.candidate_sha256,
    'e3df98d109178508a9908a99916f6e648c63140047b7917c7866fffa48f5985e');
  assert.equal(fixture.symbol, 'GRAMUSDT');
  assert.equal(fixture.interval, '15m');
  assert.equal(fixture.candles_count, 100);

  const candidate = {
    ...fixture.candidate,
    scaler: {
      mean: decodeFloat32(fixture.candidate.scaler.mean),
      scale: decodeFloat32(fixture.candidate.scaler.scale),
    },
    weights: Object.fromEntries(
      Object.entries(fixture.candidate.weights).map(([name, values]) => [name, decodeFloat32(values)]),
    ),
  };
  const candleValues = decodeFloat32(fixture.candles_ohlcv_f32);
  assert.equal(candleValues.length, fixture.candles_count * 5);
  const candles = Array.from({ length: fixture.candles_count }, (_, index) => {
    const [open, high, low, close, volume] = candleValues.slice(index * 5, index * 5 + 5);
    return { open, high, low, close, volume };
  });

  const actual = inferCompactCandidate(candles, candidate);
  for (let index = 0; index < 2; index += 1) {
    assert.ok(Math.abs(actual.logits[index] - fixture.expected_logits[index]) < fixture.tolerance_logits,
      `new candidate logit ${index} differs from PyTorch reference`);
  }
  assert.ok(Math.abs(actual.rawProbabilityUp - fixture.expected_raw_probability_up)
    < fixture.tolerance_probability, 'new candidate raw probability differs from PyTorch reference');
  assert.ok(Math.abs(actual.probabilityUp - fixture.expected_probability_up)
    < fixture.tolerance_probability, 'new candidate corrected probability differs from PyTorch reference');
  assert.equal(actual.symbol, 'GRAMUSDT');
  assert.equal(actual.interval, '15m');
  assert.equal(actual.thresholdIsValidated, false);
  assert.equal(actual.forecastCreationEnabled, false);
  assert.equal(actual.realOrdersEnabled, false);
  assert.equal(actual.state, 'research_inference_only');
});


import { evaluatePaperHeartbeat } from '../tgcloud/lib/heartbeat.js';

test('paper heartbeat requires a fresh successful cycle, observation, and candle', () => {
  const nowMs = Date.parse('2026-12-26T12:00:00.000Z');
  const healthy = evaluatePaperHeartbeat({
    nowMs,
    latestRun: { status: 'success', finishedAt: new Date(nowMs - 5 * 60_000) },
    latestInference: { candleCloseTime: new Date(nowMs - 15 * 60_000).toISOString() },
    latestCandle: { closeTime: new Date(nowMs - 15 * 60_000).toISOString() },
  });
  assert.equal(healthy.status, 'healthy');
  assert.equal(healthy.healthy, true);
  assert.equal(healthy.realOrdersEnabled, false);
  assert.equal(healthy.forecastCreationEnabled, false);

  const staleCycle = evaluatePaperHeartbeat({
    nowMs,
    latestRun: { status: 'success', finishedAt: new Date(nowMs - 31 * 60_000) },
    latestInference: { candleCloseTime: new Date(nowMs - 15 * 60_000).toISOString() },
    latestCandle: { closeTime: new Date(nowMs - 15 * 60_000).toISOString() },
  });
  assert.equal(staleCycle.status, 'stale');
  assert.equal(staleCycle.cycle.status, 'stale');
});

test('paper heartbeat surfaces failed, missing, and clock-skewed signals', () => {
  const nowMs = Date.parse('2026-12-26T12:00:00.000Z');
  const failed = evaluatePaperHeartbeat({
    nowMs,
    latestRun: { status: 'failed', finishedAt: new Date(nowMs - 1_000) },
    latestInference: null,
    latestCandle: null,
  });
  assert.equal(failed.status, 'cycle_failed');
  assert.equal(failed.observation.status, 'missing');
  assert.equal(failed.candle.status, 'missing');

  const skew = evaluatePaperHeartbeat({
    nowMs,
    latestRun: { status: 'success', finishedAt: new Date(nowMs + 60_000) },
    latestInference: { candleCloseTime: new Date(nowMs - 60_000).toISOString() },
    latestCandle: { closeTime: new Date(nowMs - 60_000).toISOString() },
  });
  assert.equal(skew.cycle.status, 'clock_skew');
  assert.equal(skew.status, 'stale');
});


test('GRAMUSDT research schedules are staggered while retaining 15m cadence', () => {
  const config = JSON.parse(readFileSync(new URL('../tgcloud.jsonc', import.meta.url), 'utf8'));
  const expected = {
    'gramusdt-paper-cycle': '0,15,30,45 * * * *',
    'gramusdt-funding-collection': '3,18,33,48 * * * *',
    'gramusdt-funding-history-backfill': '7 2 * * *',
    'gramusdt-mark-price-collection': '6,21,36,51 * * * *',
    'gramusdt-open-interest-collection': '9,24,39,54 * * * *',
    'gramusdt-candle-recovery': '12,27,42,57 * * * *',
    'gramusdt-funding-rate-snapshot-collection': '14,29,44,59 * * * *',
  };
  assert.deepEqual(Object.fromEntries(Object.entries(expected).map(([name]) => [name, config.schedules[name].cron])), expected);
  assert.equal(Object.keys(config.schedules).length, Object.keys(expected).length);
});
