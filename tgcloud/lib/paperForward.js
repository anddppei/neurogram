const SYMBOL = 'GRAMUSDT';
const INTERVAL = '15m';

function finite(value, name) {
  const number = Number(value);
  if (!Number.isFinite(number)) throw new TypeError(`Invalid ${name}`);
  return number;
}

export function evaluatePaperForwardObservations({
  observations,
  candles,
  horizonBars = 4,
  feeRatePerSide = 0.0005,
  slippageRatePerSide = 0.0002,
}) {
  if (!Array.isArray(observations) || !Array.isArray(candles)) {
    throw new TypeError('observations and candles must be arrays');
  }
  if (!Number.isInteger(horizonBars) || horizonBars < 1 || horizonBars > 96) {
    throw new RangeError('horizonBars must be an integer from 1 to 96');
  }
  const fee = finite(feeRatePerSide, 'feeRatePerSide');
  const slippage = finite(slippageRatePerSide, 'slippageRatePerSide');
  if (fee < 0 || slippage < 0) throw new RangeError('cost rates cannot be negative');

  const candleById = new Map(candles.map((candle) => [candle.candleId, candle]));
  const candleByClose = new Map(candles.map((candle) => [candle.closeTime, candle]));
  const groups = new Map();

  const orderedObservations = [...observations].sort((a, b) =>
    Date.parse(a.candleCloseTime) - Date.parse(b.candleCloseTime));
  for (const observation of orderedObservations) {
    if (observation.symbol !== SYMBOL || observation.interval !== INTERVAL) continue;
    const probability = finite(observation.probabilityUp, 'probabilityUp');
    const threshold = finite(observation.observationThreshold, 'observationThreshold');
    if (probability < 0 || probability > 1 || threshold <= 0.5 || threshold > 1) {
      throw new RangeError('Observation probability or threshold is outside its valid range');
    }
    const modelSha256 = String(observation.modelSha256 ?? '');
    if (!/^[a-f0-9]{64}$/.test(modelSha256)) throw new TypeError('Invalid model SHA-256');
    const entry = candleById.get(observation.candleId);
    if (!entry || entry.sourceHash !== observation.candleHash
        || entry.closeTime !== observation.candleCloseTime) continue;

    const targetTime = new Date(Date.parse(entry.closeTime) + horizonBars * 15 * 60 * 1000).toISOString();
    const target = candleByClose.get(targetTime);
    let direction = 0;
    if (probability >= threshold) direction = 1;
    else if (probability <= 1 - threshold) direction = -1;

    if (!groups.has(modelSha256)) groups.set(modelSha256, {
      modelSha256, observations: 0, settled: 0, pending: 0, abstained: 0,
      directionalTrades: 0, wins: 0, netReturns: [], grossReturns: [],
      firstEntryTime: null, lastEntryTime: null,
    });
    const group = groups.get(modelSha256);
    group.observations += 1;
    group.firstEntryTime ??= entry.closeTime;
    group.lastEntryTime = entry.closeTime;
    if (!target) {
      group.pending += 1;
      continue;
    }
    group.settled += 1;
    if (direction === 0) {
      group.abstained += 1;
      continue;
    }
    const gross = direction * (target.close / entry.close - 1);
    const net = gross - 2 * (fee + slippage);
    group.directionalTrades += 1;
    group.grossReturns.push(gross);
    group.netReturns.push(net);
    if (net > 0) group.wins += 1;
  }

  const models = [...groups.values()].map((group) => {
    const gains = group.netReturns.filter((value) => value > 0).reduce((sum, value) => sum + value, 0);
    const losses = -group.netReturns.filter((value) => value < 0).reduce((sum, value) => sum + value, 0);
    let equity = 1;
    let peak = 1;
    let maxDrawdown = 0;
    for (const value of group.netReturns) {
      equity *= 1 + value;
      peak = Math.max(peak, equity);
      maxDrawdown = Math.max(maxDrawdown, (peak - equity) / peak);
    }
    const trades = group.directionalTrades;
    return {
      modelSha256: group.modelSha256,
      observations: group.observations,
      settledObservations: group.settled,
      pendingObservations: group.pending,
      abstainedObservations: group.abstained,
      directionalTrades: trades,
      netWinRate: trades ? group.wins / trades : null,
      netProfitFactor: losses > 0 ? gains / losses : gains > 0 ? null : 0,
      compoundedNetReturn: trades ? equity - 1 : null,
      maxDrawdown: trades ? maxDrawdown : null,
      meanNetReturn: trades ? group.netReturns.reduce((sum, value) => sum + value, 0) / trades : null,
      firstEntryTime: group.firstEntryTime,
      lastEntryTime: group.lastEntryTime,
    };
  });

  return {
    symbol: SYMBOL,
    interval: INTERVAL,
    evaluation: 'prospective_paper_forward_observations',
    horizonBars,
    horizonMinutes: horizonBars * 15,
    thresholdPolicy: 'fixed_observation_threshold_two_sided_no_tuning',
    feeRatePerSide: fee,
    slippageRatePerSide: slippage,
    roundTripCost: 2 * (fee + slippage),
    models,
    historicalHoldoutAccessed: false,
    forecastsCreated: false,
    realOrdersEnabled: false,
  };
}
