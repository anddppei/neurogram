import test from 'node:test';
import assert from 'node:assert/strict';
import { fetchClosedCandles } from '../tgcloud/lib/okx.js';
import { gruForward, probabilityUp } from '../tgcloud/lib/gru.js';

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
