import test from 'node:test';
import assert from 'node:assert/strict';
import { validateCandleRecoveryPage } from '../tgcloud/lib/candleRecovery.js';

const BAR_MS = 15 * 60 * 1000;
const afterMs = 100 * BAR_MS;
const targetMs = 96 * BAR_MS;
const candle = (openTimeMs) => ({ openTimeMs });

test('recovery page is complete only when contiguous data reaches stored target', () => {
  const page = [97, 98, 99].map((n) => candle(n * BAR_MS));
  const result = validateCandleRecoveryPage(page, { afterMs, targetMs });
  assert.equal(result.complete, false);
  assert.equal(result.oldestOpenTimeMs, 97 * BAR_MS);

  const completingPage = [96, 97, 98, 99].map((n) => candle(n * BAR_MS));
  const completed = validateCandleRecoveryPage(completingPage, { afterMs, targetMs });
  assert.equal(completed.complete, true);
  assert.equal(completed.candleCount, 4);
});

test('recovery rejects an internal missing 15m candle', () => {
  assert.throws(
    () => validateCandleRecoveryPage(
      [97, 99].map((n) => candle(n * BAR_MS)),
      { afterMs, targetMs },
    ),
    /internal 15m gap/,
  );
});

test('recovery rejects a page that does not bridge to its cursor', () => {
  assert.throws(
    () => validateCandleRecoveryPage(
      [97, 98].map((n) => candle(n * BAR_MS)),
      { afterMs, targetMs },
    ),
    /does not bridge to its cursor/,
  );
});

test('recovery rejects invalid cursors and a page crossing target without target candle', () => {
  assert.throws(
    () => validateCandleRecoveryPage([candle(99 * BAR_MS)], { afterMs: 0, targetMs }),
    /cursors are invalid/,
  );
  assert.throws(
    () => validateCandleRecoveryPage(
      [95, 96, 97, 98, 99].map((n) => candle(n * BAR_MS)),
      { afterMs, targetMs: 96 * BAR_MS + 1 },
    ),
    /crossed the target/,
  );
});
