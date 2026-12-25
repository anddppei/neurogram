/**
 * Minimal inference kernel matching torch.nn.GRU(batch_first=true), one layer,
 * one direction, eval mode. Gate order is PyTorch's reset, update, new.
 *
 * Arrays are row-major and use the exact tensor shapes exported from PyTorch:
 * weight_ih_l0 [3H,I], weight_hh_l0 [3H,H], both biases [3H],
 * head.weight [2,H], head.bias [2].
 *
 * This kernel is intentionally not connected to forecast creation. It must pass
 * exported-model parity fixtures before any paper forecast can be enabled.
 */

function assertMatrix(values, rows, columns, name) {
  if (!Array.isArray(values) || values.length !== rows * columns
      || values.some((value) => !Number.isFinite(value))) {
    throw new TypeError(`${name} must contain ${rows * columns} finite row-major values`);
  }
}

function assertVector(values, length, name) {
  if (!Array.isArray(values) || values.length !== length
      || values.some((value) => !Number.isFinite(value))) {
    throw new TypeError(`${name} must contain ${length} finite values`);
  }
}

function sigmoid(value) {
  if (value >= 0) {
    const z = Math.exp(-value);
    return 1 / (1 + z);
  }
  const z = Math.exp(value);
  return z / (1 + z);
}

function dotRow(matrix, row, columns, vector) {
  let total = 0;
  const offset = row * columns;
  for (let column = 0; column < columns; column += 1) {
    total += matrix[offset + column] * vector[column];
  }
  return total;
}

export function gruForward(sequence, weights) {
  if (!Array.isArray(sequence) || sequence.length === 0) {
    throw new TypeError('sequence must be a non-empty array of feature rows');
  }
  const inputSize = sequence[0]?.length;
  const hiddenSize = weights?.hiddenSize;
  if (!Number.isInteger(inputSize) || inputSize < 1
      || !Number.isInteger(hiddenSize) || hiddenSize < 1) {
    throw new TypeError('inputSize and hiddenSize must be positive integers');
  }
  if (sequence.some((row) => !Array.isArray(row) || row.length !== inputSize
      || row.some((value) => !Number.isFinite(value)))) {
    throw new TypeError('every sequence row must contain finite, equal-width features');
  }

  const gates = 3 * hiddenSize;
  assertMatrix(weights.weight_ih_l0, gates, inputSize, 'weight_ih_l0');
  assertMatrix(weights.weight_hh_l0, gates, hiddenSize, 'weight_hh_l0');
  assertVector(weights.bias_ih_l0, gates, 'bias_ih_l0');
  assertVector(weights.bias_hh_l0, gates, 'bias_hh_l0');
  assertMatrix(weights.head_weight, 2, hiddenSize, 'head_weight');
  assertVector(weights.head_bias, 2, 'head_bias');

  let hidden = new Array(hiddenSize).fill(0);
  for (const input of sequence) {
    const inputGates = new Array(gates);
    const hiddenGates = new Array(gates);
    for (let gate = 0; gate < gates; gate += 1) {
      inputGates[gate] = dotRow(weights.weight_ih_l0, gate, inputSize, input)
        + weights.bias_ih_l0[gate];
      hiddenGates[gate] = dotRow(weights.weight_hh_l0, gate, hiddenSize, hidden)
        + weights.bias_hh_l0[gate];
    }

    const next = new Array(hiddenSize);
    for (let unit = 0; unit < hiddenSize; unit += 1) {
      const reset = sigmoid(inputGates[unit] + hiddenGates[unit]);
      const update = sigmoid(inputGates[hiddenSize + unit]
        + hiddenGates[hiddenSize + unit]);
      const candidate = Math.tanh(inputGates[2 * hiddenSize + unit]
        + reset * hiddenGates[2 * hiddenSize + unit]);
      next[unit] = (1 - update) * candidate + update * hidden[unit];
    }
    hidden = next;
  }

  const logits = [0, 0];
  for (let output = 0; output < 2; output += 1) {
    logits[output] = weights.head_bias[output]
      + dotRow(weights.head_weight, output, hiddenSize, hidden);
  }
  return { hidden, logits };
}

export function probabilityUp(sequence, weights) {
  const { logits } = gruForward(sequence, weights);
  const maxLogit = Math.max(...logits);
  const down = Math.exp(logits[0] - maxLogit);
  const up = Math.exp(logits[1] - maxLogit);
  return up / (down + up);
}
