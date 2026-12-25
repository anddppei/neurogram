import { buildBase15mFeatures, prepareCompactSequence } from './features.js';
import { gruForward } from './gru.js';

function validateCandidate(candidate) {
  if (candidate?.format !== 'neurogram.compact-gru16.v1'
      || candidate?.symbol !== 'GRAMUSDT' || candidate?.interval !== '15m'
      || candidate?.paper_only !== true) {
    throw new TypeError('unsupported or non-paper GRAMUSDT candidate');
  }
  if (candidate.architecture?.hidden_size !== 16
      || candidate.architecture?.type !== 'torch.nn.GRU'
      || candidate.architecture?.gate_order?.join(',') !== 'reset,update,new') {
    throw new TypeError('candidate architecture does not match compact GRU16 contract');
  }
  if (!Array.isArray(candidate.class_weights) || candidate.class_weights.length !== 2
      || candidate.class_weights.some((value) => !Number.isFinite(value) || value <= 0)) {
    throw new TypeError('candidate class weights are invalid');
  }
  if (candidate.probability_correction !== 'inverse_class_weight_prior_correction') {
    throw new TypeError('unsupported probability correction');
  }
}

export function inferCompactCandidate(candles, candidate) {
  validateCandidate(candidate);
  const sequence = prepareCompactSequence(candles, candidate);
  const weights = { ...candidate.weights, hiddenSize: candidate.architecture.hidden_size };
  const output = gruForward(sequence, weights);
  const maximum = Math.max(...output.logits);
  const down = Math.exp(output.logits[0] - maximum);
  const up = Math.exp(output.logits[1] - maximum);
  const rawProbabilityUp = up / (down + up);
  const weightedDown = (1 - rawProbabilityUp) / candidate.class_weights[0];
  const weightedUp = rawProbabilityUp / candidate.class_weights[1];
  const denominator = weightedDown + weightedUp;
  const probabilityUp = denominator > 0 ? weightedUp / denominator : 0.5;
  return {
    symbol: 'GRAMUSDT',
    interval: '15m',
    logits: output.logits,
    rawProbabilityUp,
    probabilityUp,
    observationThreshold: candidate.observation_threshold,
    thresholdIsValidated: false,
    forecastCreationEnabled: false,
    realOrdersEnabled: false,
    state: 'research_inference_only',
  };
}

export { buildBase15mFeatures };
