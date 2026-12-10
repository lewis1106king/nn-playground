import { Mat } from './mat';

/**
 * Stable row-wise softmax.
 * Returns probabilities with the same shape as logits.
 */
export function softmax(logits: Mat): Mat {
  const out = Mat.zeros(logits.rows, logits.cols);
  for (let r = 0; r < logits.rows; r++) {
    let max = -Infinity;
    const offset = r * logits.cols;
    for (let c = 0; c < logits.cols; c++) max = Math.max(max, logits.data[offset + c]);
    let sum = 0;
    for (let c = 0; c < logits.cols; c++) {
      const e = Math.exp(logits.data[offset + c] - max);
      out.data[offset + c] = e;
      sum += e;
    }
    for (let c = 0; c < logits.cols; c++) out.data[offset + c] /= sum;
  }
  return out;
}

/**
 * Mean categorical cross-entropy after softmax.
 * Target rows are distributions (one-hot in the playground).
 * Gradient w.r.t. logits is (probability - target) / batch.
 */
export function softmaxCrossEntropy(logits: Mat, target: Mat): { loss: number; grad: Mat; probs: Mat } {
  logits.assertSame(target, 'softmaxCrossEntropy');
  const probs = softmax(logits);
  const batch = logits.rows;
  const grad = Mat.zeros(logits.rows, logits.cols);
  let loss = 0;
  for (let i = 0; i < logits.data.length; i++) {
    const y = target.data[i];
    const p = Math.min(1, Math.max(probs.data[i], 1e-15));
    if (y !== 0) loss -= y * Math.log(p);
    grad.data[i] = (probs.data[i] - y) / batch;
  }
  return { loss: loss / batch, grad, probs };
}

/**
 * Mean squared error over every element.
 * Gradient is 2 (pred - target) / (rows * cols).
 */
export function meanSquaredError(pred: Mat, target: Mat): { loss: number; grad: Mat } {
  pred.assertSame(target, 'meanSquaredError');
  const n = pred.data.length;
  const grad = Mat.zeros(pred.rows, pred.cols);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const diff = pred.data[i] - target.data[i];
    sum += diff * diff;
    grad.data[i] = (2 * diff) / n;
  }
  return { loss: sum / n, grad };
}
