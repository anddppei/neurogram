import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

test('daily funding history backfill is scheduled separately from frequent collection', async () => {
  const config = JSON.parse(await readFile(new URL('../tgcloud.jsonc', import.meta.url), 'utf8'));
  assert.deepEqual(config.schedules['gramusdt-funding-history-backfill'], {
    task: 'gramFundingHistoryBackfill',
    cron: '7 2 * * *',
  });
  assert.deepEqual(config.schedules['gramusdt-funding-collection'], {
    task: 'gramFundingResearch',
    cron: '3,18,33,48 * * * *',
  });
});

test('daily backfill requests bounded full available history and persists idempotently', async () => {
  const source = await readFile(
    new URL('../tgcloud/tasks/gramFundingHistoryBackfill.js', import.meta.url),
    'utf8',
  );
  assert.match(source, /limit:\s*400/);
  assert.match(source, /maxPages:\s*10/);
  assert.match(source, /persistFundingRates\(rates/);
  assert.match(source, /realOrdersEnabled:\s*false/);
  assert.match(source, /forecastCreation:\s*'disabled'/);
});


test('daily backfill reports realized settlement snapshot audit without enabling PnL', async () => {
  const source = await readFile(
    new URL('../tgcloud/tasks/gramFundingHistoryBackfill.js', import.meta.url),
    'utf8',
  );
  assert.match(source, /fundingRateSnapshots/);
  assert.match(source, /auditFundingSettlementCoverage\(rates, snapshots, \{/);
  assert.match(source, /fundingSettlementAudit/);
  assert.match(source, /realOrdersEnabled:\s*false/);
  assert.match(source, /forecastCreation:\s*'disabled'/);
});


test('funding snapshot audit reads are bounded to the same 90-day history window', async () => {
  const source = await readFile(
    new URL('../tgcloud/tasks/gramFundingHistoryBackfill.js', import.meta.url),
    'utf8',
  );
  assert.match(source, /FUNDING_HISTORY_WINDOW_MS = 90 \* 24 \* 60 \* 60 \* 1000/);
  assert.equal((source.match(/gte\(fundingRateSnapshots\.observedAt, snapshotWindowStart\)/g) ?? []).length, 1);
  assert.match(source, /snapshotCoverageStartMs: snapshots\.length \? Date\.parse\(snapshots\[0\]\.observedAt\) : null/);
});


test('daily backfill exposes pagination completeness instead of only a history-window flag', async () => {
  const source = await readFile(
    new URL('../tgcloud/tasks/gramFundingHistoryBackfill.js', import.meta.url),
    'utf8',
  );
  assert.match(source, /fundingHistoryPaginationStopReason: rates\.paginationStopReason/);
  assert.match(source, /fundingHistoryPaginationComplete: rates\.paginationComplete/);
  assert.match(source, /fundingHistoryMaxPagesReached: rates\.maxPagesReached/);
});
