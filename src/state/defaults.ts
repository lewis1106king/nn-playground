import type { ShareState } from './urlState';

export const defaultConfig: ShareState = {
  dataset: 'circle',
  noise: 0.03,
  samples: 140,
  seed: 7,
  hidden: [6, 6],
  activation: 'relu',
  loss: 'cross_entropy',
  optimizer: 'adam',
  lr: 0.06,
  l2: 0,
  customPoints: [],
};
