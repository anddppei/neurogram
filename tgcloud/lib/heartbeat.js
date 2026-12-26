const MAX_AGE_MS = 30 * 60 * 1000;

function ageMs(value, nowMs) {
  if (!value) return null;
  const parsed = typeof value === 'string' ? Date.parse(value) : new Date(value).getTime();
  return Number.isFinite(parsed) ? nowMs - parsed : null;
}

function ageStatus(age) {
  if (age === null) return 'missing';
  if (age < 0) return 'clock_skew';
  return age <= MAX_AGE_MS ? 'fresh' : 'stale';
}

export function evaluatePaperHeartbeat({ latestRun, latestInference, latestCandle, nowMs = Date.now() }) {
  const cycleAgeMs = ageMs(latestRun?.finishedAt, nowMs);
  const observationAgeMs = ageMs(latestInference?.candleCloseTime, nowMs);
  const candleAgeMs = ageMs(latestCandle?.closeTime, nowMs);
  const cycle = ageStatus(cycleAgeMs);
  const observation = ageStatus(observationAgeMs);
  const candle = ageStatus(candleAgeMs);

  let status = 'healthy';
  if (!latestRun) status = 'awaiting_first_cycle';
  else if (latestRun.status === 'failed') status = 'cycle_failed';
  else if (latestRun.status !== 'success') status = 'cycle_incomplete';
  else if (cycle !== 'fresh' || candle !== 'fresh' || observation !== 'fresh') status = 'stale';

  return {
    status,
    healthy: status === 'healthy',
    maxAgeMinutes: MAX_AGE_MS / 60000,
    cycle: { status: cycle, ageMinutes: cycleAgeMs === null ? null : Math.round(cycleAgeMs / 60000) },
    observation: { status: observation, ageMinutes: observationAgeMs === null ? null : Math.round(observationAgeMs / 60000) },
    candle: { status: candle, ageMinutes: candleAgeMs === null ? null : Math.round(candleAgeMs / 60000) },
    realOrdersEnabled: false,
    forecastCreationEnabled: false,
  };
}
