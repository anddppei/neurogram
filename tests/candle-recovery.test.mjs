import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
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


test('stalled candle recovery is retried after a one-hour cooldown', async () => {
  const source = await readFile(new URL('../tgcloud/lib/shadowStore.js', import.meta.url), 'utf8');
  assert.match(source, /export async function getNextCandleRecovery\(now = new Date\(\)\)/);
  assert.match(source, /eq\(candleRecoveryState\.status, 'pending'\)/);
  assert.match(source, /const retryBefore = new Date\(now\.getTime\(\) - 60 \* 60 \* 1000\)/);
  assert.match(source, /eq\(candleRecoveryState\.status, 'stalled'\)/);
  assert.match(source, /lte\(candleRecoveryState\.updatedAt, retryBefore\)/);
  assert.match(source, /preserving the cursor/);
});


test('persistence batch validator accepts sorted or unsorted contiguous candles', async () => {
  const { validateContiguousCandleBatch } = await import('../tgcloud/lib/candleRecovery.js');
  const batch = [103, 101, 102].map((n) => candle(n * BAR_MS));
  const result = validateContiguousCandleBatch(batch);
  assert.equal(result.candleCount, 3);
  assert.equal(result.oldestOpenTimeMs, 101 * BAR_MS);
  assert.equal(result.newestOpenTimeMs, 103 * BAR_MS);
});

test('persistence batch validator rejects internal gaps and duplicate timestamps', async () => {
  const { validateContiguousCandleBatch } = await import('../tgcloud/lib/candleRecovery.js');
  assert.throws(
    () => validateContiguousCandleBatch([101, 103].map((n) => candle(n * BAR_MS))),
    /internal 15m gap/,
  );
  assert.throws(
    () => validateContiguousCandleBatch([101, 101].map((n) => candle(n * BAR_MS))),
    /duplicate timestamps/,
  );
});

test('persistence batch validator rejects invalid timestamps', async () => {
  const { validateContiguousCandleBatch } = await import('../tgcloud/lib/candleRecovery.js');
  assert.throws(() => validateContiguousCandleBatch([candle(0)]), /invalid or unaligned timestamp/);
});


test('closed candle persistence invokes continuity validation before database writes', async () => {
  const source = await readFile(new URL('../tgcloud/lib/shadowStore.js', import.meta.url), 'utf8');
  assert.match(source, /import \{ validateContiguousCandleBatch \} from '\.\/candleRecovery\.js'/);
  assert.match(source, /validateContiguousCandleBatch\(candles\);[\s\S]*?const latestStored/);
});


test('persistence batch validator rejects off-grid 15m timestamps', async () => {
  const { validateContiguousCandleBatch } = await import('../tgcloud/lib/candleRecovery.js');
  assert.throws(
    () => validateContiguousCandleBatch([candle(BAR_MS + 1)]),
    /invalid or unaligned timestamp/,
  );
});
