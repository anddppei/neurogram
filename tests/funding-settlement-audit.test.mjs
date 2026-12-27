import test from 'node:test';
import assert from 'node:assert/strict';
import { auditFundingSettlementCoverage } from '../tgcloud/lib/fundingSettlementAudit.js';

const HOUR = 60 * 60 * 1000;
const BASE_MS = 1_800_000_000_000;
const at = (hours) => new Date(BASE_MS + hours * HOUR).toISOString();

test('maps settled snapshots to the previous period across variable intervals', () => {
  const settlements = [
    { fundingTime: at(0), realizedRate: 0.0001 },
    { fundingTime: at(1), realizedRate: -0.0002 },
    { fundingTime: at(5), realizedRate: 0.0003 },
    { fundingTime: at(13), realizedRate: 0.0004 },
  ];
  const snapshots = [];
  const nextTimes = [1, 5, 13, 21];
  for (let i = 0; i < settlements.length; i += 1) {
    const current = settlements[i];
    const next = nextTimes[i];
    snapshots.push({
      fundingTime: current.fundingTime,
      nextFundingTime: at(next),
      observedAt: at((i === 0 ? -0.5 : [0.5, 4.5, 12.5][i - 1])),
      settFundingRate: null,
      settState: 'processing',
    });
    snapshots.push({
      fundingTime: at(next),
      nextFundingTime: at(next + (i === 0 ? 4 : i === 1 ? 8 : 8)),
      observedAt: at(current === settlements[0] ? 0.1 : i === 1 ? 1.1 : i === 2 ? 5.1 : 13.1),
      settFundingRate: current.realizedRate,
      settState: 'settled',
    });
  }

  const audit = auditFundingSettlementCoverage(settlements, snapshots);
  assert.equal(audit.settlementCount, 4);
  assert.equal(audit.intervalCount, 3);
  assert.deepEqual(audit.observedIntervalsMs, [HOUR, 4 * HOUR, 8 * HOUR]);
  assert.equal(audit.settlementsWithSnapshot, 4);
  assert.equal(audit.missingSnapshotCount, 0);
  assert.equal(audit.snapshotRateMismatchCount, 0);
  assert.equal(audit.processingSnapshotCount, 4);
  assert.equal(audit.mappedSettledSnapshotCount, 4);
  assert.equal(audit.unmappedSettledSnapshotCount, 0);
  assert.equal(audit.snapshotCoverageComplete, true);
  assert.equal(audit.fundingPnlEnabled, false);
});

test('reports missing snapshots and settled-rate disagreements without imputing values', () => {
  const audit = auditFundingSettlementCoverage([
    { fundingTime: at(0), realizedRate: 0.001 },
    { fundingTime: at(4), realizedRate: 0.002 },
  ], [
    { fundingTime: at(0), nextFundingTime: at(4), observedAt: at(-1), settState: 'processing' },
    { fundingTime: at(4), nextFundingTime: at(8), observedAt: at(0.1), settFundingRate: 0.001, settState: 'settled' },
    { fundingTime: at(4), nextFundingTime: at(8), observedAt: at(3), settState: 'processing' },
    { fundingTime: at(8), nextFundingTime: at(12), observedAt: at(4.1), settFundingRate: 0.009, settState: 'settled' },
  ]);
  assert.equal(audit.missingSnapshotCount, 0);
  assert.equal(audit.snapshotRateMismatchCount, 1);
  assert.equal(audit.snapshotCoverageComplete, false);
  assert.deepEqual(audit.mismatchedSnapshotFundingTimes, [at(4)]);
});

test('reports missing snapshots and duplicate settlements', () => {
  const audit = auditFundingSettlementCoverage([
    { fundingTime: at(0), realizedRate: 0.001 },
    { fundingTime: at(0), realizedRate: 0.001 },
    { fundingTime: at(4), realizedRate: 0.002 },
  ], [
    { fundingTime: at(0), nextFundingTime: at(4), observedAt: at(-1), settState: 'processing' },
    { fundingTime: at(4), nextFundingTime: at(8), observedAt: at(0.1), settFundingRate: 0.001, settState: 'settled' },
  ]);
  assert.equal(audit.duplicateSettlementCount, 1);
  assert.equal(audit.missingSnapshotCount, 1);
  assert.equal(audit.snapshotCoverageComplete, false);
});

test('rejects invalid settlement records and tolerance', () => {
  assert.throws(() => auditFundingSettlementCoverage([{ fundingTime: 'bad', realizedRate: 0 }], []), /invalid realized/);
  assert.throws(() => auditFundingSettlementCoverage([], [], { rateTolerance: -1 }), /rateTolerance/);
});


test('does not count settlements before snapshot collection began as missing', () => {
  const audit = auditFundingSettlementCoverage([
    { fundingTime: at(0), realizedRate: 0.001 },
    { fundingTime: at(4), realizedRate: 0.002 },
    { fundingTime: at(8), realizedRate: 0.003 },
  ], [
    { fundingTime: at(8), nextFundingTime: at(12), observedAt: at(7), settState: 'processing' },
    { fundingTime: at(12), nextFundingTime: at(16), observedAt: at(8.1), settFundingRate: 0.003, settState: 'settled' },
  ], { snapshotCoverageStartMs: BASE_MS + 6 * HOUR });
  assert.equal(audit.excludedBeforeSnapshotCoverageCount, 2);
  assert.equal(audit.eligibleSettlementCount, 1);
  assert.equal(audit.missingSnapshotCount, 0);
  assert.equal(audit.snapshotCoverageComplete, true);
});

test('includes duplicate rows detected by the OKX history fetcher', () => {
  const audit = auditFundingSettlementCoverage(
    [{ fundingTime: at(0), realizedRate: 0.001 }],
    [{ fundingTime: at(0), nextFundingTime: at(4), observedAt: at(-1), settState: 'processing' },
      { fundingTime: at(4), nextFundingTime: at(8), observedAt: at(0.1), settFundingRate: 0.001, settState: 'settled' }],
    { sourceDuplicateSettlementCount: 2 },
  );
  assert.equal(audit.duplicateSettlementCount, 2);
  assert.equal(audit.sourceDuplicateSettlementCount, 2);
  assert.equal(audit.snapshotCoverageComplete, false);
});

test('does not join settled rate directly to the upcoming fundingTime without a prior transition', () => {
  const audit = auditFundingSettlementCoverage([
    { fundingTime: at(4), realizedRate: 0.002 },
  ], [
    { fundingTime: at(4), nextFundingTime: at(8), observedAt: at(5), settFundingRate: 0.002, settState: 'settled' },
  ], { snapshotCoverageStartMs: BASE_MS });
  assert.equal(audit.settlementsWithSnapshot, 0);
  assert.equal(audit.missingSnapshotCount, 1);
  assert.equal(audit.unmappedSettledSnapshotCount, 1);
  assert.equal(audit.snapshotCoverageComplete, false);
});

test('reports pagination overlaps without treating them as duplicate settlements', () => {
  const audit = auditFundingSettlementCoverage(
    [{ fundingTime: at(0), realizedRate: 0.001 }],
    [
      { fundingTime: at(0), nextFundingTime: at(4), observedAt: at(-1), settState: 'processing' },
      { fundingTime: at(4), nextFundingTime: at(8), observedAt: at(0.1), settFundingRate: 0.001, settState: 'settled' },
    ],
    { sourcePaginationOverlapCount: 1 },
  );
  assert.equal(audit.sourcePaginationOverlapCount, 1);
  assert.equal(audit.duplicateSettlementCount, 0);
  assert.equal(audit.snapshotCoverageComplete, true);
});
