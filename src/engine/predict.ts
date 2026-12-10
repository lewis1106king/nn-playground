import { DOMAIN } from '../data/types';
import { Mat } from './mat';
import type { Network } from './network';

export interface GridEvaluation {
  gridSize: number;
  /** P(class B) or the class-B score, row-major, y from +DOMAIN (top) to -DOMAIN. */
  field: Float64Array;
  /** One activation map per neuron, hidden layers then output. */
  neurons: Float64Array[];
  layerSizes: number[];
}

export function gridInputs(gridSize: number): Mat {
  if (gridSize < 2) throw new Error('gridSize must be at least 2');
  const input = Mat.zeros(gridSize * gridSize, 2);
  let row = 0;
  for (let iy = 0; iy < gridSize; iy++) {
    const y = DOMAIN - (iy / (gridSize - 1)) * 2 * DOMAIN;
    for (let ix = 0; ix < gridSize; ix++) {
      const x = -DOMAIN + (ix / (gridSize - 1)) * 2 * DOMAIN;
      input.set(row, 0, x);
      input.set(row, 1, y);
      row += 1;
    }
  }
  return input;
}

export function evaluateGrid(net: Network, fieldSize: number, neuronSize: number): GridEvaluation {
  const field = classField(net, fieldSize);
  const neuronInput = gridInputs(neuronSize);
  const { passes, output } = net.forward(neuronInput);
  const scores = net.classScores(output);
  const neurons: Float64Array[] = [];
  const layerSizes: number[] = [];
  for (let layerIndex = 0; layerIndex < passes.length; layerIndex++) {
    const isOutput = layerIndex === passes.length - 1;
    const values = isOutput ? scores : passes[layerIndex].a;
    layerSizes.push(values.cols);
    for (let neuron = 0; neuron < values.cols; neuron++) {
      const map = new Float64Array(neuronSize * neuronSize);
      for (let row = 0; row < values.rows; row++) map[row] = values.at(row, neuron);
      neurons.push(map);
    }
  }
  return { gridSize: fieldSize, field, neurons, layerSizes };
}

function classField(net: Network, gridSize: number): Float64Array {
  const input = gridInputs(gridSize);
  const scores = net.classScores(net.forward(input).output);
  const field = new Float64Array(gridSize * gridSize);
  for (let i = 0; i < field.length; i++) field[i] = scores.at(i, 1);
  return field;
}
