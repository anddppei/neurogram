const SYMBOL = 'GRAMUSDT';
const INSTRUMENT = 'GRAM-USDT-SWAP';
const INTERVAL = '15m';
const BAR_MS = 15 * 60 * 1000;

function finite(value, name) {
  const number = Number(value);
  if (!Number.isFinite(number)) throw new TypeError(`Invalid ${name}`);
  return number;
}

/**
 * Fixed-notional, long/short portfolio replay for GRAMUSDT observations.
 * Funding uses OKX realized settlement rates and the matching OKX 15m
 * mark-price candle close at each settlement timestamp. The candle close is
 * still a boundary proxy rather than the instantaneous mark price. Complete
 * funding-adjusted results remain withheld until settlement cadence is verified.
 */
export function evaluatePortfolioReplay({
  observations,
  candles,
  fundingRates = [],
  markPriceCandles = [],
  horizonBars = 4,
  initialCapital = 10_000,
  maxConcurrentPositions = 4,
  feeRatePerSide = 0.0005,
  slippageRatePerSide = 0.0002,
}) {
  if (!Array.isArray(observations) || !Array.isArray(candles)
      || !Array.isArray(fundingRates) || !Array.isArray(markPriceCandles)) {
    throw new TypeError('observations, candles, fundingRates and markPriceCandles must be arrays');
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
  const orderedMarkPriceCandles = [...markPriceCandles]
    .filter((c) => c.symbol === SYMBOL && c.instrument === INSTRUMENT && c.interval === INTERVAL)
    .sort((a, b) => Date.parse(a.openTime) - Date.parse(b.openTime));
  const markPriceByClose = new Map(orderedMarkPriceCandles.map((c) => [c.closeTime, c]));
  const candleIndex = new Map(orderedCandles.map((c, i) => [c.openTime, i]));
  const byCandleId = new Map(orderedCandles.map((c) => [c.candleId, c]));
  const orderedFunding = fundingRates
    .filter((rate) => rate.instrument === INSTRUMENT && rate.symbol === SYMBOL)
    .map((rate) => ({
      ...rate,
      fundingTimeMs: Date.parse(rate.fundingTime),
      realizedRate: finite(rate.realizedRate, 'realized funding rate'),
    }))
    .sort((a, b) => a.fundingTimeMs - b.fundingTimeMs);
  if (orderedFunding.some((rate) => !Number.isFinite(rate.fundingTimeMs))) {
    throw new TypeError('Invalid fundingTime');
  }
  const fundingStartMs = orderedFunding[0]?.fundingTimeMs ?? null;
  const fundingEndMs = orderedFunding[orderedFunding.length - 1]?.fundingTimeMs ?? null;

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
    const signal = byCandleId.get(observation.candleId);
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
    let fundingPnlKnown = 0;
    let fundingEventsMapped = orderedFunding.length > 0;
    let fundingWindowBracketsTrades = orderedFunding.length > 0;
    let peakEquity = capital;
    let maxDrawdown = 0;
    let maxConcurrentObserved = 0;
    let accepted = 0;
    let capacityRejected = 0;
    const pending = signals.filter((item) => {
      if (!item.direction) return false;
      const entryTime = item.signal.closeTime;
      const entryIndex = candleIndex.get(entryTime);
      const target = entryIndex === undefined ? null : orderedCandles[entryIndex + horizonBars - 1];
      return !byOpen.has(entryTime) || !target
        || target.closeTime !== new Date(Date.parse(entryTime) + horizonBars * BAR_MS).toISOString();
    }).length;
    const abstained = signals.filter((item) => item.direction === 0).length;
    const notional = capital / maxConcurrentPositions;
    const roundTripCostRate = 2 * (fee + slippage);

    for (const candle of orderedCandles) {
      const arriving = entries.get(candle.openTime) ?? [];
      for (const candidate of arriving) {
        if (active.length >= maxConcurrentPositions) {
          capacityRejected += 1;
          continue;
        }
        active.push({ ...candidate, notional });
        accepted += 1;
      }
      maxConcurrentObserved = Math.max(maxConcurrentObserved, active.length);

      const closing = active.filter((position) => position.targetTime === candle.closeTime);
      for (const position of closing) {
        const grossReturn = position.direction * (position.exitPrice / position.entryPrice - 1);
        const netPnlBeforeFunding = position.notional * grossReturn - position.notional * roundTripCostRate;
        const entryMs = Date.parse(position.entryTime);
        const exitMs = Date.parse(position.targetTime);
        let tradeFundingPnl = 0;
        let fundingMarkMissing = false;
        for (const rate of orderedFunding) {
          if (rate.fundingTimeMs <= entryMs || rate.fundingTimeMs > exitMs) continue;
          const fundingMarkCandle = markPriceByClose.get(rate.fundingTime);
          if (!fundingMarkCandle) {
            fundingMarkMissing = true;
            continue;
          }
          // Linear USDT swap: keep base quantity fixed, value it at the
          // OKX mark-price candle close at settlement, then apply realizedRate.
          const positionValueAtSettlement = position.notional * (fundingMarkCandle.close / position.entryPrice);
          tradeFundingPnl -= position.direction * positionValueAtSettlement * rate.realizedRate;
        }
        const tradeBracketed = fundingStartMs !== null
          && entryMs >= fundingStartMs
          && exitMs <= fundingEndMs;
        if (!tradeBracketed) fundingWindowBracketsTrades = false;
        if (fundingMarkMissing) fundingEventsMapped = false;
        fundingPnlKnown += tradeFundingPnl;
        realizedPnl += netPnlBeforeFunding;
        tradeResults.push({
          netPnl: netPnlBeforeFunding,
          fundingPnlEstimate: tradeFundingPnl,
          fundingWindowBracketed: tradeBracketed,
          allObservedFundingEventsMapped: !fundingMarkMissing,
        });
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

    if (!tradeResults.length) {
      fundingWindowBracketsTrades = false;
      fundingEventsMapped = false;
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
      fundingWindowBracketsTrades,
      allObservedFundingEventsMapped: fundingEventsMapped,
      fundingCoverageVerified: false,
      fundingRecordsAvailable: orderedFunding.length,
      observedFundingPnlEstimate: fundingPnlKnown,
      fundingAdjustedNetPnlEstimate: null,
    });
  }

  const fundingWindowBracketsTrades = models.length > 0 && models.every((model) => model.fundingWindowBracketsTrades);
  const allObservedFundingEventsMapped = models.length > 0 && models.every((model) => model.allObservedFundingEventsMapped);
  return {
    symbol: SYMBOL,
    instrument: INSTRUMENT,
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
    fundingAdjustedEstimateAvailable: false,
    fundingCoverageVerified: false,
    fundingWindowBracketsTrades,
    allObservedFundingEventsMapped,
    fundingCoverageStatus: orderedFunding.length ? 'observed_events_only_interval_cadence_unverified' : 'unavailable',
    fundingRecordsAvailable: orderedFunding.length,
    fundingCoverageStart: orderedFunding[0]?.fundingTime ?? null,
    fundingCoverageEnd: orderedFunding[orderedFunding.length - 1]?.fundingTime ?? null,
    fundingRateField: 'realizedRate_only',
    markPriceCandlesAvailable: orderedMarkPriceCandles.length,
    fundingPricePolicy: 'OKX_15m_mark_price_candle_close_at_exact_funding_timestamp_boundary_proxy',
    fundingSettlementRule: 'fundingTime strictly after entry and at or before exit',
    fundingNote: 'Observed funding cash-flow estimates use OKX realized rates and the matching OKX 15m mark-price candle close at settlement. This is a candle-boundary proxy, not the instantaneous mark price. The history endpoint does not expose a guaranteed expected settlement cadence for each historical interval; therefore complete funding coverage cannot be proven from timestamps alone and funding-adjusted net PnL remains withheld pending cadence verification.',
    leverage: 1,
    reinvestment: false,
    historicalHoldoutAccessed: false,
    forecastsCreated: false,
    realOrdersEnabled: false,
    models,
  };
}
