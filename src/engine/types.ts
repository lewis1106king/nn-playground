import type { ActivationName } from './activations';

export type HiddenActivation = Exclude<ActivationName, 'linear'>;
export type LossName = 'cross_entropy' | 'mse';
export type OptimizerName = 'sgd' | 'momentum' | 'adam';

export interface NetworkConfig {
  inputSize: number;
  hiddenSizes: number[];
  outputSize: number;
  activation: HiddenActivation;
  loss: LossName;
  /** Multiplier on (1/2) * sum of squared weights. 0 turns L2 off. */
  l2: number;
  seed: number;
}

export interface ExplainLayer {
  activation: ActivationName;
  input: number[];
  z: number[];
  a: number[];
  gradZ: number[];
  gradInput: number[];
  bias: number[];
  gradB: number[];
  /** weights[input][neuron] */
  weights: number[][];
  gradW: number[][];
}

export interface ExplainTrace {
  input: number[];
  target: number[];
  label: 0 | 1;
  /** Class probabilities for cross-entropy, sigmoid outputs for MSE. */
  output: number[];
  logits?: number[];
  loss: number;
  dataLoss: number;
  l2Loss: number;
  lossName: LossName;
  l2: number;
  layers: ExplainLayer[];
}
