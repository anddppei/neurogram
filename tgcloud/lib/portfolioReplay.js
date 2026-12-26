const SYMBOL = 'GRAMUSDT';
const INTERVAL = '15m';
const BAR_MS = 15 * 60 * 1000;

function finite(value, name) {
  const number = Number(value);
  if (!Number.isFinite(number)) throw new TypeError(`Invalid ${name}`);
  return number;
}

/**
 * Fixed-notional, long/short portfolio replay for GRAMUSDT observations.
 * Each accepted position uses initialCapital / maxConcurrentPositions notional.
 * Signals execute at the next candle open and exit at the exact horizon close.
 * No leverage, reinvestment, funding, or real orders are assumed.
 */
export function evaluatePortfolioReplay({
  observations,
  candles,
  horizonBars = 4,
  initialCapital = 10_000,
  maxConcurrentPositions = 4,
  feeRatePerSide = 0.0005,
  slippageRatePerSide = 0.0002,
}) {
  if (!Array.isArray(observations) || !Array.isArray(candles)) {
    throw new TypeError('observations and candles must be arrays');
  }
  if (!Number.isInteger(horizonBars) || horizonBars < 1 || horizonBars > 96) {
    throw new RangeError('horizonBars must be an integer from 1 to 96');
  }
  if (!Number.isInteger(maxConcurrentPositions) || maxConcurrentPositions < 1 || maxConcurrentPositions > 100) {
    throw new RangeError('maxConcurrentPositions must be an integer from 1 to 100');
  }
  const capital = finite(initialCapital, 'initialCapital');
  const fee = finite(feeRatePerSide, 'feeRatePerSide');
  const slippage = finite(slippageRatePerSide, 'slippageRatePerSide');
  if (capital <= 0 || fee < 0 || slippage < 0) throw new RangeError('capital must be positive and costs cannot be negative');

  const orderedCandles = [...candles].filter((c) => c.symbol === SYMBOL && c.interval === INTERVAL)
    .sort((a, b) => Date.parse(a.openTime) - Date.parse(b.openTime));
  const byOpen = new Map(orderedCandles.map((c) => [c.openTime, c]));
  const byClose = new Map(orderedCandles.map((c) => [c.closeTime, c]));
  const candleIndex = new Map(orderedCandles.map((c, i) => [c.openTime, i]));
  const byModel = new Map();
  for (const observation of observations) {
    if (observation.symbol !== SYMBOL || observation.interval !== INTERVAL) continue;
    const probability = finite(observation.probabilityUp, 'probabilityUp');
    const threshold = finite(observation.observationThreshold, 'observationThreshold');
    if (probability < 0 || probability > 1 || threshold <= 0.5 || threshold > 1) {
      throw new RangeError('Observation probability or threshold is outside its valid range');
    }
    const model = String(observation.modelSha256 ?? '');
    if (!/^[a-f0-9]{64}$/.test(model)) throw new TypeError('Invalid model SHA-256');
    const signal = orderedCandles.find((c) => c.candleId === observation.candleId);
    if (!signal || signal.sourceHash !== observation.candleHash || signal.closeTime !== observation.candleCloseTime) continue;
    const direction = probability >= threshold ? 1 : probability <= 1 - threshold ? -1 : 0;
    if (!byModel.has(model)) byModel.set(model, []);
    byModel.get(model).push({ observation, signal, direction });
  }

  const models = [];
  for (const [modelSha256, signals] of byModel) {
    const entries = new Map();
    for (const item of signals) {
      if (!item.direction) continue;
      const entryTime = item.signal.closeTime;
      const entryCandle = byOpen.get(entryTime);
      const entryIndex = candleIndex.get(entryTime);
      if (!entryCandle || entryIndex === undefined) continue;
      const targetCandle = orderedCandles[entryIndex + horizonBars - 1];
      if (!targetCandle || targetCandle.closeTime !== new Date(Date.parse(entryTime) + horizonBars * BAR_MS).toISOString()) continue;
      if (!entries.has(entryTime)) entries.set(entryTime, []);
      entries.get(entryTime).push({
        direction: item.direction,
        entryTime,
        targetTime: targetCandle.closeTime,
        entryPrice: finite(entryCandle.open, 'entry open'),
        exitPrice: finite(targetCandle.close, 'target close'),
      });
    }

    const active = [];
    const tradeResults = [];
    let realizedPnl = 0;
    let peakEquity = capital;
    let maxDrawdown = 0;
    let maxConcurrentObserved = 0;
    let accepted = 0;
    let capacityRejected = 0;
    let pending = signals.filter((item) => {
      if (!item.direction) return false;
      const entryTime = item.signal.closeTime;
      const entryIndex = candleIndex.get(entryTime);
      const target = entryIndex === undefined ? null : orderedCandles[entryIndex + horizonBars - 1];
      return !byOpen.has(entryTime) || !target
        || target.closeTime !== new Date(Date.parse(entryTime) + horizonBars * BAR_MS).toISOString();
    }).length;
    let abstained = signals.filter((item) => item.direction === 0).length;
    const notional = capital / maxConcurrentPositions;
    const roundTripCostRate = 2 * (fee + slippage);

    for (const candle of orderedCandles) {
      const arriving = entries.get(candle.openTime) ?? [];
      for (const candidate of arriving) {
        if (active.length >= maxConcurrentPositions) {
          capacityRejected += 1;
          continue;
        }
        active.push({ ...candidate, notional, entryCost: notional * (fee + slippage) });
        accepted += 1;
      }
      maxConcurrentObserved = Math.max(maxConcurrentObserved, active.length);

      const closing = active.filter((position) => position.targetTime === candle.closeTime);
      for (const position of closing) {
        const grossReturn = position.direction * (position.exitPrice / position.entryPrice - 1);
        const netPnl = position.notional * grossReturn - position.notional * roundTripCostRate;
        realizedPnl += netPnl;
        tradeResults.push({ netPnl, netReturn: netPnl / position.notional, direction: position.direction });
      }
      for (let i = active.length - 1; i >= 0; i--) {
        if (active[i].targetTime === candle.closeTime) active.splice(i, 1);
      }

      let unrealizedPnl = 0;
      for (const position of active) {
        const mark = finite(candle.close, 'mark close');
        const gross = position.direction * (mark / position.entryPrice - 1);
        unrealizedPnl += position.notional * gross - position.notional * roundTripCostRate;
      }
      const equity = capital + realizedPnl + unrealizedPnl;
      peakEquity = Math.max(peakEquity, equity);
      const drawdown = peakEquity > 0 ? (peakEquity - equity) / peakEquity : 0;
      maxDrawdown = Math.max(maxDrawdown, drawdown);
    }

    const wins = tradeResults.filter((trade) => trade.netPnl > 0);
    const gains = wins.reduce((sum, trade) => sum + trade.netPnl, 0);
    const losses = -tradeResults.filter((trade) => trade.netPnl < 0).reduce((sum, trade) => sum + trade.netPnl, 0);
    const finalEquity = capital + realizedPnl;
    models.push({
      modelSha256,
      observations: signals.length,
      abstainedObservations: abstained,
      acceptedTrades: accepted,
      capacityRejectedSignals: capacityRejected,
      pendingDirectionalSignals: pending,
      settledTrades: tradeResults.length,
      winRate: tradeResults.length ? wins.length / tradeResults.length : null,
      profitFactor: losses > 0 ? gains / losses : gains > 0 ? null : 0,
      netPnl: realizedPnl,
      netReturnOnInitialCapital: realizedPnl / capital,
      finalEquity,
      maxDrawdown,
      maxConcurrentPositionsObserved: maxConcurrentObserved,
    });
  }

  return {
    symbol: SYMBOL,
    interval: INTERVAL,
    evaluation: 'fixed_notional_overlapping_portfolio_replay',
    horizonBars,
    initialCapital: capital,
    maxConcurrentPositions,
    notionalPerPosition: capital / maxConcurrentPositions,
    entryPricePolicy: 'next_15m_candle_open_after_signal_close',
    exitPricePolicy: 'close_of_exact_horizon_candle',
    feeRatePerSide: fee,
    slippageRatePerSide: slippage,
    fundingIncluded: false,
    fundingNote: 'Funding is deliberately excluded until timestamped historical funding rates and settlement rules are integrated.',
    leverage: 1,
    reinvestment: false,
    historicalHoldoutAccessed: false,
    forecastsCreated: false,
    realOrdersEnabled: false,
    models,
  };
}
