import type { HiddenActivation, LossName, OptimizerName } from '../engine/types';
import type { DatasetName, Point } from '../data/types';

export interface ShareState {
  dataset: DatasetName;
  noise: number;
  samples: number;
  seed: number;
  hidden: number[];
  activation: HiddenActivation;
  loss: LossName;
  optimizer: OptimizerName;
  lr: number;
  l2: number;
  customPoints: Point[];
}

const DATASETS: DatasetName[] = ['circle', 'xor', 'spiral', 'gaussian', 'custom'];
const ACTIVATIONS: HiddenActivation[] = ['relu', 'tanh', 'sigmoid'];
const LOSSES: LossName[] = ['cross_entropy', 'mse'];
const OPTIMIZERS: OptimizerName[] = ['sgd', 'momentum', 'adam'];

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function trim(value: number): string {
  if (value === 0) return '0';
  const abs = Math.abs(value);
  if (abs >= 0.0001 && abs < 1000) {
    return value.toFixed(4).replace(/(\.\d*?)0+$/, '$1').replace(/\.$/, '');
  }
  return value.toExponential(2);
}

export function encodeState(state: ShareState): string {
  const params = new URLSearchParams();
  params.set('ds', state.dataset);
  params.set('noise', trim(state.noise));
  params.set('n', String(state.samples));
  params.set('seed', String(state.seed));
  params.set('h', state.hidden.join(','));
  params.set('act', state.activation);
  params.set('loss', state.loss === 'cross_entropy' ? 'ce' : 'mse');
  params.set('opt', state.optimizer);
  params.set('lr', trim(state.lr));
  params.set('l2', trim(state.l2));
  if (state.dataset === 'custom' && state.customPoints.length > 0) {
    const encoded = state.customPoints
      .slice(0, 120)
      .map((point) => `${point.x.toFixed(3)},${point.y.toFixed(3)},${point.label}`)
      .join(';');
    params.set('pts', encoded);
  }
  return params.toString();
}

function parseHidden(raw: string | null, fallback: number[]): number[] {
  if (raw === null) return fallback;
  if (raw.trim() === '') return [];
  const sizes = raw
    .split(',')
    .map((part) => Number(part))
    .filter((size) => Number.isInteger(size) && size >= 1 && size <= 8)
    .slice(0, 4);
  return sizes;
}

function parsePoints(raw: string | null): Point[] {
  if (!raw) return [];
  const points: Point[] = [];
  for (const chunk of raw.split(';')) {
    if (points.length >= 120) break;
    const [xs, ys, ls] = chunk.split(',');
    const x = Number(xs);
    const y = Number(ys);
    const label = Number(ls);
    if (!Number.isFinite(x) || !Number.isFinite(y) || (label !== 0 && label !== 1)) continue;
    points.push({
      x: clamp(x, -1, 1),
      y: clamp(y, -1, 1),
      label: label as 0 | 1,
    });
  }
  return points;
}

function readNumber(params: URLSearchParams, key: string): number | null {
  if (!params.has(key)) return null;
  const raw = params.get(key)?.trim() ?? '';
  if (raw === '') return null;
  const value = Number(raw);
  return Number.isFinite(value) ? value : null;
}

export function decodeState(query: string): Partial<ShareState> {
  const params = new URLSearchParams(query.startsWith('?') ? query.slice(1) : query);
  const partial: Partial<ShareState> = {};
  const dataset = params.get('ds');
  if (dataset && DATASETS.includes(dataset as DatasetName)) partial.dataset = dataset as DatasetName;
  const noise = readNumber(params, 'noise');
  if (noise !== null) partial.noise = clamp(noise, 0, 0.2);
  const samples = readNumber(params, 'n');
  if (samples !== null) partial.samples = clamp(Math.round(samples), 20, 300);
  const seed = readNumber(params, 'seed');
  if (seed !== null) partial.seed = clamp(Math.round(seed), 0, 1_000_000);
  if (params.has('h')) partial.hidden = parseHidden(params.get('h'), []);
  const activation = params.get('act');
  if (activation && ACTIVATIONS.includes(activation as HiddenActivation)) {
    partial.activation = activation as HiddenActivation;
  }
  const loss = params.get('loss');
  if (loss === 'ce') partial.loss = 'cross_entropy';
  if (loss === 'mse') partial.loss = 'mse';
  if (loss && LOSSES.includes(loss as LossName)) partial.loss = loss as LossName;
  const optimizer = params.get('opt');
  if (optimizer && OPTIMIZERS.includes(optimizer as OptimizerName)) {
    partial.optimizer = optimizer as OptimizerName;
  }
  const lr = readNumber(params, 'lr');
  if (lr !== null) partial.lr = clamp(lr, 0.0001, 1);
  const l2 = readNumber(params, 'l2');
  if (l2 !== null) partial.l2 = clamp(l2, 0, 0.1);
  if (params.has('pts')) partial.customPoints = parsePoints(params.get('pts'));
  return partial;
}

export function hydrate(base: ShareState, query: string): ShareState {
  return { ...base, ...decodeState(query), customPoints: decodeState(query).customPoints ?? base.customPoints };
}
