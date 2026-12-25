/**
 * Causal GRAMUSDT 15m base-feature builder matching neurogram.fusion.base_15m.
 * The caller must pass chronological, closed OHLCV candles only.
 */

function isFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value);
}

function meanStd(values, end, window, ddof = 0) {
  const start = end - window + 1;
  if (start < 0) return null;
  let sum = 0;
  for (let i = start; i <= end; i += 1) {
    if (!isFiniteNumber(values[i])) return null;
    sum += values[i];
  }
  const mean = sum / window;
  let squared = 0;
  for (let i = start; i <= end; i += 1) squared += (values[i] - mean) ** 2;
  const denominator = window - ddof;
  if (denominator <= 0) return null;
  const variance = squared / denominator;
  return { mean, std: Math.sqrt(variance) };
}

function rollingSum(values, end, window) {
  const start = end - window + 1;
  if (start < 0) return null;
  let sum = 0;
  for (let i = start; i <= end; i += 1) {
    if (!isFiniteNumber(values[i])) return null;
    sum += values[i];
  }
  return sum;
}

function ewm(values, alpha, minPeriods) {
  const result = new Array(values.length).fill(null);
  let state = null;
  let count = 0;
  for (let i = 0; i < values.length; i += 1) {
    const value = values[i];
    if (!isFiniteNumber(value)) continue;
    state = state === null ? value : alpha * value + (1 - alpha) * state;
    count += 1;
    if (count >= minPeriods) result[i] = state;
  }
  return result;
}

function pctChange(values, periods) {
  return values.map((value, index) => {
    const previous = values[index - periods];
    if (!isFiniteNumber(value) || !isFiniteNumber(previous) || previous === 0) return null;
    const result = value / previous - 1;
    return Number.isFinite(result) ? result : null;
  });
}

function ema(values, span) {
  const alpha = 2 / (span + 1);
  const result = new Array(values.length).fill(null);
  let state = null;
  for (let i = 0; i < values.length; i += 1) {
    const value = values[i];
    if (!isFiniteNumber(value)) continue;
    state = state === null ? value : alpha * value + (1 - alpha) * state;
    result[i] = state;
  }
  return result;
}

function rollingStd(values, window, ddof) {
  return values.map((_, index) => meanStd(values, index, window, ddof)?.std ?? null);
}

function rollingZScore(values, window) {
  return values.map((value, index) => {
    const stats = meanStd(values, index, window, 0);
    if (!stats || !isFiniteNumber(value) || stats.std === 0) return null;
    const result = (value - stats.mean) / stats.std;
    return Number.isFinite(result) ? result : null;
  });
}

function forwardFillRows(rows, featureNames) {
  const last = new Array(featureNames.length).fill(null);
  return rows.map((row) => featureNames.map((name, column) => {
    const value = row[name];
    if (isFiniteNumber(value)) last[column] = value;
    return last[column];
  }));
}

export function buildBase15mFeatures(candles, featureNames) {
  if (!Array.isArray(candles) || candles.length < 2) {
    throw new TypeError('candles must contain at least two closed OHLCV rows');
  }
  if (!Array.isArray(featureNames) || featureNames.length === 0) {
    throw new TypeError('featureNames must be a non-empty exported feature order');
  }
  const open = [], high = [], low = [], close = [], volume = [];
  for (const candle of candles) {
    const raw = ['open', 'high', 'low', 'close', 'volume'].map((key) => candle?.[key]);
    if (raw.some((value) => value === null || value === undefined
        || (typeof value === 'string' && value.trim() === ''))) {
      throw new TypeError('every candle must contain all five OHLCV values');
    }
    const values = raw.map(Number);
    if (!values.every(Number.isFinite)
        || values.slice(0, 4).some((value) => value <= 0) || values[4] < 0) {
      throw new TypeError('every candle must contain finite, valid OHLCV values');
    }
    const [o, h, l, c, v] = values;
    if (h < Math.max(o, c, l) || l > Math.min(o, c, h)) {
      throw new TypeError('candle OHLC values are internally inconsistent');
    }
    open.push(o); high.push(h); low.push(l); close.push(c); volume.push(v);
  }

  const returns1 = pctChange(close, 1);
  const returns4 = pctChange(close, 4);
  const returns16 = pctChange(close, 16);
  const ema9 = ema(close, 9), ema21 = ema(close, 21), ema50 = ema(close, 50);
  const emaGap = (average) => close.map((value, i) => (
    isFiniteNumber(average[i]) && average[i] !== 0 ? value / average[i] - 1 : null
  ));
  const emaGap9 = emaGap(ema9), emaGap21 = emaGap(ema21), emaGap50 = emaGap(ema50);

  const delta = close.map((value, i) => i === 0 ? null : value - close[i - 1]);
  const gains = delta.map((value) => isFiniteNumber(value) ? Math.max(value, 0) : null);
  const losses = delta.map((value) => isFiniteNumber(value) ? Math.max(-value, 0) : null);
  const avgGain = ewm(gains, 1 / 14, 14);
  const avgLoss = ewm(losses, 1 / 14, 14);
  const rsi = close.map((_, i) => {
    const gain = avgGain[i], loss = avgLoss[i];
    if (!isFiniteNumber(gain) || !isFiniteNumber(loss)) return null;
    if (loss === 0 && gain > 0) return 1;
    if (gain === 0 && loss > 0) return 0;
    if (gain === 0 && loss === 0) return 0.5;
    const rs = gain / loss;
    return (100 - 100 / (1 + rs)) / 100;
  });

  const trueRange = close.map((value, i) => i === 0
    ? high[i] - low[i]
    : Math.max(high[i] - low[i], Math.abs(high[i] - close[i - 1]),
      Math.abs(low[i] - close[i - 1])));
  const atr = ewm(trueRange, 1 / 14, 14).map((value, i) => (
    isFiniteNumber(value) ? value / close[i] : null
  ));
  const volatility20 = rollingStd(returns1, 20, 1);
  const volumeChange = pctChange(volume, 1);

  const logReturn1 = close.map((value, i) => (
    i > 0 ? Math.log(value / close[i - 1]) : null
  ));
  const realizedVol16 = rollingStd(returns1, 16, 0);
  const returnZScore20 = rollingZScore(returns1, 20);
  const volumeZScore20 = rollingZScore(volume, 20);
  const efficiencyRatio16 = close.map((value, i) => {
    if (i < 16) return null;
    const path = rollingSum(delta.map((item) => isFiniteNumber(item) ? Math.abs(item) : null), i, 16);
    if (!isFiniteNumber(path) || path === 0) return null;
    return Math.min(1, Math.max(0, Math.abs(value - close[i - 16]) / path));
  });
  const rangePosition16 = close.map((value, i) => {
    if (i < 15) return null;
    const start = i - 15;
    const maxHigh = Math.max(...high.slice(start, i + 1));
    const minLow = Math.min(...low.slice(start, i + 1));
    const range = maxHigh - minLow;
    return range === 0 ? null : (value - minLow) / range;
  });
  const riskAdjustedMomentum16 = close.map((value, i) => {
    const volatility = realizedVol16[i];
    if (i < 16 || !isFiniteNumber(volatility) || volatility === 0) return null;
    return Math.max(-8, Math.min(8, (value / close[i - 16] - 1) / (volatility * Math.sqrt(16))));
  });

  const rows = close.map((_, i) => ({
    return_1: returns1[i],
    return_4: returns4[i],
    return_16: returns16[i],
    ema_gap_9: emaGap9[i],
    ema_gap_21: emaGap21[i],
    ema_gap_50: emaGap50[i],
    rsi_14: rsi[i],
    atr_pct_14: atr[i],
    volatility_20: volatility20[i],
    volume_change: volumeChange[i],
    math_log_return_1: logReturn1[i],
    math_realized_vol_16: realizedVol16[i],
    math_return_zscore_20: returnZScore20[i],
    math_efficiency_ratio_16: efficiencyRatio16[i],
    math_range_position_16: rangePosition16[i],
    math_volume_zscore_20: volumeZScore20[i],
    math_risk_adjusted_momentum_16: riskAdjustedMomentum16[i],
  }));
  const allNames = Object.keys(rows[0]);
  const unknown = featureNames.filter((name) => !allNames.includes(name));
  if (unknown.length) throw new TypeError(`unsupported base_15m feature: ${unknown[0]}`);
  const filled = forwardFillRows(rows, featureNames);
  return filled.map((row) => row.every(isFiniteNumber) ? row : null).filter(Boolean);
}

export function prepareCompactSequence(candles, candidate) {
  if (candidate?.symbol !== 'GRAMUSDT' || candidate?.interval !== '15m'
      || candidate?.paper_only !== true) {
    throw new TypeError('candidate must be a paper-only GRAMUSDT 15m model');
  }
  const rows = buildBase15mFeatures(candles, candidate.feature_names);
  const length = candidate.sequence_length;
  if (!Number.isInteger(length) || length < 1 || rows.length < length) {
    throw new RangeError('not enough feature-ready candles for the exported sequence length');
  }
  const mean = candidate.scaler?.mean;
  const scale = candidate.scaler?.scale;
  if (!Array.isArray(mean) || !Array.isArray(scale)
      || mean.length !== candidate.feature_names.length
      || scale.length !== candidate.feature_names.length
      || scale.some((value) => !Number.isFinite(value) || value <= 0)) {
    throw new TypeError('candidate scaler metadata is invalid');
  }
  return rows.slice(-length).map((row) => row.map((value, i) => (value - mean[i]) / scale[i]));
}
