export interface Point {
  x: number;
  y: number;
  label: 0 | 1;
}

export type DatasetName = 'circle' | 'xor' | 'spiral' | 'gaussian' | 'custom';

export const DOMAIN = 1;
