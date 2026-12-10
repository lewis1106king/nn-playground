import { describe, expect, it } from 'vitest';
import { Mat } from './mat';
import { meanSquaredError, softmax, softmaxCrossEntropy } from './losses';

describe('losses', () => {
  it('turns equal logits into a uniform distribution and ln 2 of cross-entropy', () => {
    const logits = Mat.fromRows([[0, 0]]);
    const target = Mat.fromRows([[1, 0]]);
    const probs = softmax(logits);
    expect(probs.at(0, 0)).toBeCloseTo(0.5, 12);
    expect(probs.at(0, 1)).toBeCloseTo(0.5, 12);
    const result = softmaxCrossEntropy(logits, target);
    expect(result.loss).toBeCloseTo(Math.log(2), 10);
    expect(result.grad.toRows()[0][0]).toBeCloseTo(-0.5, 10);
    expect(result.grad.toRows()[0][1]).toBeCloseTo(0.5, 10);
  });

  it('matches a hand-computed mean squared error', () => {
    const pred = Mat.fromRows([[0, 0]]);
    const target = Mat.fromRows([[1, 0]]);
    const result = meanSquaredError(pred, target);
    expect(result.loss).toBeCloseTo(0.5, 12);
    expect(result.grad.toRows()).toEqual([[-1, 0]]);
  });

  it('checks softmax cross-entropy against a central difference', () => {
    const logits = Mat.fromRows([
      [0.2, -0.4, 0.1],
      [1.0, 0.3, -0.7],
    ]);
    const target = Mat.fromRows([
      [0, 1, 0],
      [1, 0, 0],
    ]);
    const base = softmaxCrossEntropy(logits, target);
    const eps = 1e-5;
    for (let k = 0; k < logits.data.length; k++) {
      const original = logits.data[k];
      logits.data[k] = original + eps;
      const plus = softmaxCrossEntropy(logits, target).loss;
      logits.data[k] = original - eps;
      const minus = softmaxCrossEntropy(logits, target).loss;
      logits.data[k] = original;
      const numerical = (plus - minus) / (2 * eps);
      expect(base.grad.data[k]).toBeCloseTo(numerical, 6);
    }
  });
});
