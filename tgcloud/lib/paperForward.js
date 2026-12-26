const SYMBOL = 'GRAMUSDT';
const INTERVAL = '15m';
const BAR_MS = 15 * 60 * 1000;

function finite(value, name) {
  const number = Number(value);
  if (!Number.isFinite(number)) throw new TypeError(`Invalid ${name}`);
  return number;
}

function probabilityQuality(scores, binCount = 10) {
  if (!scores.length) {
    return {
      probabilityScoreObservations: 0,
      brierScore: null,
      logLoss: null,
      expectedCalibrationError: null,
      calibrationBins: [],
    };
  }
  const epsilon = 1e-15;
  const brierScore = scores.reduce((sum, item) => sum + (item.probability - item.actualUp) ** 2, 0) / scores.length;
  const logLoss = -scores.reduce((sum, item) => {
    const p = Math.min(1 - epsilon, Math.max(epsilon, item.probability));
    return sum + item.actualUp * Math.log(p) + (1 - item.actualUp) * Math.log(1 - p);
  }, 0) / scores.length;
  const bins = Array.from({ length: binCount }, (_, index) => ({
    lower: index / binCount,
    upper: (index + 1) / binCount,
    count: 0,
    probabilitySum: 0,
    positiveSum: 0,
  }));
  for (const item of scores) {
    const index = Math.min(binCount - 1, Math.floor(item.probability * binCount));
    bins[index].count += 1;
    bins[index].probabilitySum += item.probability;
    bins[index].positiveSum += item.actualUp;
  }
  const calibrationBins = bins.filter((bin) => bin.count > 0).map((bin) => ({
    lower: bin.lower,
    upper: bin.upper,
    count: bin.count,
    meanPredictedProbability: bin.probabilitySum / bin.count,
    observedPositiveRate: bin.positiveSum / bin.count,
  }));
  const expectedCalibrationError = calibrationBins.reduce((sum, bin) =>
    sum + (bin.count / scores.length) * Math.abs(bin.meanPredictedProbability - bin.observedPositiveRate), 0);
  return {
    probabilityScoreObservations: scores.length,
    brierScore,
    logLoss,
    expectedCalibrationError,
    calibrationBins,
  };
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
  const candleByOpen = new Map(candles.map((candle) => [candle.openTime, candle]));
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
    const signalCandle = candleById.get(observation.candleId);
    if (!signalCandle || signalCandle.sourceHash !== observation.candleHash
        || signalCandle.closeTime !== observation.candleCloseTime) continue;

    // The signal is known only after the signal candle closes. Model execution
    // at that same close is not available; enter at the next candle's open.
    const entryTime = signalCandle.closeTime;
    const executionCandle = candleByOpen.get(entryTime);
    const targetTime = new Date(Date.parse(entryTime) + horizonBars * BAR_MS).toISOString();
    const targetCandle = candleByClose.get(targetTime);
    let direction = 0;
    if (probability >= threshold) direction = 1;
    else if (probability <= 1 - threshold) direction = -1;

    if (!groups.has(modelSha256)) groups.set(modelSha256, {
      modelSha256, observations: 0, settled: 0, pending: 0, abstained: 0,
      directionalTrades: 0, wins: 0, netReturns: [], grossReturns: [], probabilityScores: [],
      firstEntryTime: null, lastEntryTime: null,
    });
    const group = groups.get(modelSha256);
    group.observations += 1;
    group.firstEntryTime ??= entryTime;
    group.lastEntryTime = entryTime;
    // Do not settle a forecast unless both the executable next-open entry
    // and the exact horizon close are present in the candle journal.
    if (!executionCandle || !targetCandle) {
      group.pending += 1;
      continue;
    }
    group.settled += 1;
    const entryPrice = finite(executionCandle.open, 'execution open');
    const exitPrice = finite(targetCandle.close, 'target close');
    if (entryPrice <= 0 || exitPrice <= 0) {
      throw new RangeError('Execution and target prices must be positive');
    }
    const underlyingReturn = exitPrice / entryPrice - 1;
    // Probability scores use every settled observation, including abstentions.
    // Exactly flat outcomes are omitted because they have no binary direction.
    if (underlyingReturn !== 0) {
      group.probabilityScores.push({
        probability: probability,
        actualUp: underlyingReturn > 0 ? 1 : 0,
      });
    }
    if (direction === 0) {
      group.abstained += 1;
      continue;
    }
    const gross = direction * underlyingReturn;
    const net = gross - 2 * (fee + slippage);
    group.directionalTrades += 1;
    group.grossReturns.push(gross);
    group.netReturns.push(net);
    if (net > 0) group.wins += 1;
  }

  const models = [...groups.values()].map((group) => {
    const gains = group.netReturns.filter((value) => value > 0).reduce((sum, value) => sum + value, 0);
    const losses = -group.netReturns.filter((value) => value < 0).reduce((sum, value) => sum + value, 0);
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
      netReturnSum: trades ? group.netReturns.reduce((sum, value) => sum + value, 0) : null,
      overlapPolicy: 'independent_overlapping_forecast_cohorts_no_portfolio_drawdown',
      meanNetReturn: trades ? group.netReturns.reduce((sum, value) => sum + value, 0) / trades : null,
      ...probabilityQuality(group.probabilityScores),
      probabilityQualityScope: 'all_settled_observations_including_abstentions_excluding_exactly_flat_outcomes',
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
    entryPricePolicy: 'next_15m_candle_open_after_signal_close',
    exitPricePolicy: 'close_of_exact_horizon_candle',
    thresholdPolicy: 'fixed_observation_threshold_two_sided_no_tuning',
    returnAggregation: 'per_forecast_independent; signals may overlap; no compounded portfolio return or drawdown is reported',
    feeRatePerSide: fee,
    slippageRatePerSide: slippage,
    roundTripCost: 2 * (fee + slippage),
    models,
    historicalHoldoutAccessed: false,
    forecastsCreated: false,
    realOrdersEnabled: false,
  };
}
