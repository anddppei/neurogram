/**
 * Compare OKX realized funding settlements with the separately sampled current
 * funding endpoint. No fixed cadence is assumed: OKX may change settlement
 * intervals for individual perpetual swaps.
 */
function timestampMs(value, explicitMs) {
  const ms = explicitMs ?? Date.parse(value);
  return Number.isSafeInteger(ms) && ms > 0 ? ms : null;
}

export function auditFundingSettlementCoverage(settlements, snapshots, { rateTolerance = 1e-10, snapshotCoverageStartMs = null, sourceDuplicateSettlementCount = 0, sourcePaginationOverlapCount = 0 } = {}) {
  if (!Array.isArray(settlements) || !Array.isArray(snapshots)) {
    throw new TypeError('settlements and snapshots must be arrays');
  }
  if (!Number.isFinite(rateTolerance) || rateTolerance < 0) {
    throw new RangeError('rateTolerance must be a non-negative finite number');
  }
  if (!Number.isSafeInteger(sourceDuplicateSettlementCount) || sourceDuplicateSettlementCount < 0) {
    throw new RangeError('sourceDuplicateSettlementCount must be a non-negative safe integer');
  }
  if (!Number.isSafeInteger(sourcePaginationOverlapCount) || sourcePaginationOverlapCount < 0) {
    throw new RangeError('sourcePaginationOverlapCount must be a non-negative safe integer');
  }

  const ordered = settlements.map((row) => {
    const timeMs = timestampMs(row?.fundingTime, row?.fundingTimeMs);
    const rawRate = row?.realizedRate;
    const realizedRate = rawRate === null || rawRate === undefined || rawRate === ''
      ? NaN
      : Number(rawRate);
    if (timeMs === null || !Number.isFinite(realizedRate)) {
      throw new Error('invalid realized funding settlement supplied to audit');
    }
    return { timeMs, realizedRate };
  }).sort((a, b) => a.timeMs - b.timeMs);

  const duplicateSettlementTimes = [];
  const unique = [];
  for (const row of ordered) {
    const prior = unique[unique.length - 1];
    if (prior?.timeMs === row.timeMs) {
      duplicateSettlementTimes.push(row.timeMs);
      if (Math.abs(prior.realizedRate - row.realizedRate) > rateTolerance) {
        throw new Error('conflicting realized funding rates share one settlement timestamp');
      }
      continue;
    }
    unique.push(row);
  }

  const intervals = [];
  for (let i = 1; i < unique.length; i += 1) {
    intervals.push(unique[i].timeMs - unique[i - 1].timeMs);
  }
  const intervalCounts = new Map();
  for (const intervalMs of intervals) {
    intervalCounts.set(intervalMs, (intervalCounts.get(intervalMs) ?? 0) + 1);
  }

  if (snapshotCoverageStartMs !== null
      && (!Number.isSafeInteger(snapshotCoverageStartMs) || snapshotCoverageStartMs <= 0)) {
    throw new RangeError('snapshotCoverageStartMs must be a positive safe integer or null');
  }
  const inferredCoverageStart = snapshots
    .map((row) => Date.parse(row?.observedAt))
    .filter((value) => Number.isSafeInteger(value) && value > 0)
    .reduce((earliest, value) => earliest === null || value < earliest ? value : earliest, null);
  const coverageStartMs = snapshotCoverageStartMs ?? inferredCoverageStart;
  const eligibleSettlements = coverageStartMs === null
    ? []
    : unique.filter((row) => row.timeMs >= coverageStartMs);

  // OKX documents settFundingRate as the previous settlement when
  // settState=settled, while fundingTime identifies the upcoming settlement.
  // Map it only through a recorded pre-settlement snapshot whose
  // nextFundingTime equals the current snapshot's fundingTime.
  const orderedSnapshots = [...snapshots].sort((a, b) => {
    const left = Date.parse(a?.observedAt);
    const right = Date.parse(b?.observedAt);
    return (Number.isFinite(left) ? left : 0) - (Number.isFinite(right) ? right : 0);
  });
  const preSettlementByNextFundingTime = new Map();
  let processingSnapshotCount = 0;
  for (const row of orderedSnapshots) {
    if (row?.settState === 'processing') processingSnapshotCount += 1;
    const fundingTimeMs = timestampMs(row?.fundingTime);
    const nextFundingTimeMs = timestampMs(row?.nextFundingTime);
    const observedAtMs = timestampMs(row?.observedAt);
    if (fundingTimeMs === null || nextFundingTimeMs === null
        || observedAtMs === null || fundingTimeMs >= nextFundingTimeMs
        || observedAtMs > fundingTimeMs) continue;
    const candidates = preSettlementByNextFundingTime.get(nextFundingTimeMs) ?? [];
    if (!candidates.includes(fundingTimeMs)) candidates.push(fundingTimeMs);
    preSettlementByNextFundingTime.set(nextFundingTimeMs, candidates);
  }
  for (const candidates of preSettlementByNextFundingTime.values()) candidates.sort((a, b) => a - b);

  const settledSnapshots = new Map();
  let mappedSettledSnapshotCount = 0;
  let unmappedSettledSnapshotCount = 0;
  for (const row of orderedSnapshots) {
    if (row?.settState !== 'settled') continue;
    const currentFundingTimeMs = timestampMs(row.fundingTime);
    const observedAtMs = timestampMs(row.observedAt);
    const settledRate = row.settFundingRate === null || row.settFundingRate === undefined || row.settFundingRate === ''
      ? NaN
      : Number(row.settFundingRate);
    if (currentFundingTimeMs === null || observedAtMs === null || !Number.isFinite(settledRate)) {
      unmappedSettledSnapshotCount += 1;
      continue;
    }
    const candidates = preSettlementByNextFundingTime.get(currentFundingTimeMs) ?? [];
    const previousFundingTimeMs = candidates.filter((value) => value <= observedAtMs).slice(-1)[0];
    if (previousFundingTimeMs === undefined) {
      unmappedSettledSnapshotCount += 1;
      continue;
    }
    const list = settledSnapshots.get(previousFundingTimeMs) ?? [];
    list.push({ settledRate, observedAt: row.observedAt ?? '' });
    settledSnapshots.set(previousFundingTimeMs, list);
    mappedSettledSnapshotCount += 1;
  }

  let settlementsWithSnapshot = 0;
  let snapshotRateMismatchCount = 0;
  const missingSnapshotFundingTimes = [];
  const mismatchedSnapshotFundingTimes = [];
  for (const settlement of eligibleSettlements) {
    const matches = settledSnapshots.get(settlement.timeMs) ?? [];
    if (!matches.length) {
      missingSnapshotFundingTimes.push(new Date(settlement.timeMs).toISOString());
      continue;
    }
    settlementsWithSnapshot += 1;
    if (matches.some((snapshot) => Math.abs(snapshot.settledRate - settlement.realizedRate) > rateTolerance)) {
      snapshotRateMismatchCount += 1;
      mismatchedSnapshotFundingTimes.push(new Date(settlement.timeMs).toISOString());
    }
  }

  const observedIntervalsMs = [...intervalCounts.keys()].sort((a, b) => a - b);
  return {
    settlementCount: unique.length,
    duplicateSettlementCount: duplicateSettlementTimes.length + sourceDuplicateSettlementCount,
    sourceDuplicateSettlementCount,
    sourcePaginationOverlapCount,
    snapshotCoverageStart: coverageStartMs === null ? null : new Date(coverageStartMs).toISOString(),
    snapshotCoverageAvailable: coverageStartMs !== null,
    eligibleSettlementCount: eligibleSettlements.length,
    excludedBeforeSnapshotCoverageCount: unique.length - eligibleSettlements.length,
    intervalCount: intervals.length,
    observedIntervalsMs,
    intervalCounts: Object.fromEntries([...intervalCounts.entries()].sort((a, b) => a[0] - b[0])),
    minIntervalMs: intervals.length ? Math.min(...intervals) : null,
    maxIntervalMs: intervals.length ? Math.max(...intervals) : null,
    snapshotCount: snapshots.length,
    settledSnapshotCount: snapshots.filter((row) => row?.settState === 'settled').length,
    mappedSettledSnapshotCount,
    unmappedSettledSnapshotCount,
    snapshotJoinMethod: 'previous-period transition: prior nextFundingTime must equal settled snapshot fundingTime',
    processingSnapshotCount,
    settlementsWithSnapshot,
    missingSnapshotCount: missingSnapshotFundingTimes.length,
    missingSnapshotFundingTimes,
    snapshotRateMismatchCount,
    mismatchedSnapshotFundingTimes,
    snapshotCoverageComplete: coverageStartMs !== null
      && eligibleSettlements.length > 0
      && missingSnapshotFundingTimes.length === 0
      && snapshotRateMismatchCount === 0
      && duplicateSettlementTimes.length + sourceDuplicateSettlementCount === 0,
    cadenceAssumption: 'none; observed settlement intervals are reported without enforcing a fixed schedule',
    fundingPnlEnabled: false,
  };
}
