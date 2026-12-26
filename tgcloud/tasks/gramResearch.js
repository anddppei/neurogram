import { fetch } from 'sdk';
import { candidate, candidateSha256 } from '../lib/candidateModel.js';
import { inferCompactCandidate } from '../lib/candidate.js';
import { fetchClosedCandles, fetchClosedMarkPriceCandles, fetchFundingRateHistory } from '../lib/okx.js';
import {
  persistClosedCandles,
  persistFundingRates,
  persistMarkPriceCandles,
  persistInferenceObservation,
  recordSystemRun,
  settleDueForecasts,
} from '../lib/shadowStore.js';

const EXPECTED_CANDIDATE_SHA256 = 'e3df98d109178508a9908a99916f6e648c63140047b7917c7866fffa48f5985e';

export default async function gramResearchTask() {
  const startedAt = new Date();
  const runId = `gramusdt-15m-${startedAt.getTime()}`;

  try {
    if (candidateSha256 !== EXPECTED_CANDIDATE_SHA256) {
      throw new Error('deployed GRU-16 candidate hash does not match the approved research artifact');
    }
    const candles = await fetchClosedCandles({ fetchImpl: fetch, nowMs: Date.now(), limit: 100 });
    if (!candles.length) throw new Error('OKX returned no closed GRAMUSDT 15m candles');

    const candlesInserted = await persistClosedCandles(candles, new Date());
    const inference = inferCompactCandidate(candles, candidate);
    const latestCandle = candles[candles.length - 1];
    const observationInserted = await persistInferenceObservation({
      observationId: `${candidateSha256}:${latestCandle.candleId}`,
      symbol: inference.symbol,
      interval: inference.interval,
      modelSha256: candidateSha256,
      candleId: latestCandle.candleId,
      candleCloseTime: latestCandle.closeTime,
      candleHash: latestCandle.sourceHash,
      logits: inference.logits,
      rawProbabilityUp: inference.rawProbabilityUp,
      probabilityUp: inference.probabilityUp,
      observationThreshold: inference.observationThreshold,
      createdAt: new Date(),
    });

    let markPriceCandlesFetched = 0;
    let markPriceCandlesInserted = 0;
    let markPriceHistoryError = null;
    try {
      const markCandles = await fetchClosedMarkPriceCandles({ fetchImpl: fetch, nowMs: Date.now(), limit: 100 });
      markPriceCandlesFetched = markCandles.length;
      markPriceCandlesInserted = await persistMarkPriceCandles(markCandles, new Date());
    } catch (error) {
      markPriceHistoryError = String(error?.message ?? error);
    }

    let fundingRatesFetched = 0;
    let fundingRatesInserted = 0;
    let fundingPagesFetched = 0;
    let fundingHistoryWindowLimited = null;
    let fundingHistoryError = null;
    let fundingCoverageStart = null;
    let fundingCoverageEnd = null;
    try {
      const rates = await fetchFundingRateHistory({ fetchImpl: fetch, limit: 400, maxPages: 10 });
      fundingRatesFetched = rates.length;
      fundingPagesFetched = rates.pagesFetched;
      fundingHistoryWindowLimited = rates.historyWindowLimited;
      fundingCoverageStart = rates[0]?.fundingTime ?? null;
      fundingCoverageEnd = rates[rates.length - 1]?.fundingTime ?? null;
      fundingRatesInserted = await persistFundingRates(rates, new Date());
    } catch (error) {
      fundingHistoryError = String(error?.message ?? error);
    }

    const settlement = await settleDueForecasts(candles, new Date());
    const finishedAt = new Date();
    const details = {
      symbol: 'GRAMUSDT',
      instrument: 'GRAM-USDT-SWAP',
      interval: '15m',
      candlesFetched: candles.length,
      candlesInserted,
      latestClosedCandle: latestCandle.closeTime,
      inferenceMode: 'observation_only',
      modelSha256: candidateSha256,
      inferenceObservationInserted: observationInserted,
      inferenceObservationId: `${candidateSha256}:${latestCandle.candleId}`,
      rawProbabilityUp: inference.rawProbabilityUp,
      probabilityUp: inference.probabilityUp,
      observationThreshold: inference.observationThreshold,
      thresholdIsValidated: false,
      markPriceCollection: 'public_confirmed_15m_mark_price_candles',
      markPriceCandlesFetched,
      markPriceCandlesInserted,
      markPriceHistoryError,
      fundingCollection: 'public_realized_settlements',
      fundingRatesFetched,
      fundingRatesInserted,
      fundingPagesFetched,
      fundingHistoryWindowLimited,
      fundingCoverageStart,
      fundingCoverageEnd,
      fundingHistoryError,
      forecastCreation: 'disabled',
      realOrdersEnabled: false,
      settlementsDue: settlement.due,
      forecastsSettled: settlement.settled,
      forecastsAwaitingCandle: settlement.awaitingCandle,
    };
    await recordSystemRun({ runId, startedAt, finishedAt, status: 'success', details });
    return { status: 'success', ...details };
  } catch (error) {
    const finishedAt = new Date();
    await recordSystemRun({
      runId,
      startedAt,
      finishedAt,
      status: 'failed',
      details: {
        symbol: 'GRAMUSDT',
        interval: '15m',
        error: String(error?.message ?? error),
        inferenceMode: 'observation_only',
        forecastCreation: 'disabled',
        realOrdersEnabled: false,
      },
    });
    throw error;
  }
}
