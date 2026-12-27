import test from 'node:test';
import assert from 'node:assert/strict';
import { auditFundingSettlementCoverage } from '../tgcloud/lib/fundingSettlementAudit.js';

const HOUR = 60 * 60 * 1000;
const BASE_MS = 1_800_000_000_000;
const at = (hours) => new Date(BASE_MS + hours * HOUR).toISOString();

test('matches settled snapshots to realized settlements across variable intervals', () => {
  const settlements = [
    { fundingTime: at(0), realizedRate: 0.0001 },
    { fundingTime: at(1), realizedRate: -0.0002 },
    { fundingTime: at(5), realizedRate: 0.0003 },
    { fundingTime: at(13), realizedRate: 0.0004 },
  ];
  const snapshots = settlements.map((row) => ({
    fundingTime: row.fundingTime,
    observedAt: row.fundingTime,
    settFundingRate: row.realizedRate,
    settState: 'settled',
  }));
  snapshots.push({ fundingTime: at(14), settFundingRate: 0.0005, settState: 'processing' });

  const audit = auditFundingSettlementCoverage(settlements, snapshots);
  assert.equal(audit.settlementCount, 4);
  assert.equal(audit.intervalCount, 3);
  assert.deepEqual(audit.observedIntervalsMs, [HOUR, 4 * HOUR, 8 * HOUR]);
  assert.equal(audit.settlementsWithSnapshot, 4);
  assert.equal(audit.missingSnapshotCount, 0);
  assert.equal(audit.snapshotRateMismatchCount, 0);
  assert.equal(audit.processingSnapshotCount, 1);
  assert.equal(audit.snapshotCoverageComplete, true);
  assert.equal(audit.fundingPnlEnabled, false);
});

test('reports missing snapshots and settled-rate disagreements without imputing values', () => {
  const audit = auditFundingSettlementCoverage([
    { fundingTime: at(0), realizedRate: 0.001 },
    { fundingTime: at(4), realizedRate: 0.002 },
  ], [
    { fundingTime: at(0), observedAt: at(0), settFundingRate: 0.001, settState: 'settled' },
    { fundingTime: at(4), observedAt: at(4), settFundingRate: 0.009, settState: 'settled' },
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
    { fundingTime: at(0), observedAt: at(0), settFundingRate: 0.001, settState: 'settled' },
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
    { fundingTime: at(8), observedAt: at(6), settFundingRate: 0.003, settState: 'settled' },
  ], { snapshotCoverageStartMs: BASE_MS + 6 * HOUR });
  assert.equal(audit.excludedBeforeSnapshotCoverageCount, 2);
  assert.equal(audit.eligibleSettlementCount, 1);
  assert.equal(audit.missingSnapshotCount, 0);
  assert.equal(audit.snapshotCoverageComplete, true);
});

test('includes duplicate rows detected by the OKX history fetcher', () => {
  const audit = auditFundingSettlementCoverage(
    [{ fundingTime: at(0), realizedRate: 0.001 }],
    [{ fundingTime: at(0), observedAt: at(0), settFundingRate: 0.001, settState: 'settled' }],
    { sourceDuplicateSettlementCount: 2 },
  );
  assert.equal(audit.duplicateSettlementCount, 2);
  assert.equal(audit.sourceDuplicateSettlementCount, 2);
  assert.equal(audit.snapshotCoverageComplete, false);
});
