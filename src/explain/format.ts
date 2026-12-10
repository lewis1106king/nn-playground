export function formatFixed(value: number, digits = 3): string {
  if (!Number.isFinite(value)) return '-';
  const sign = value < 0 ? '-' : '';
  const text = Math.abs(value).toFixed(digits);
  return sign + text.replace(/(\.\d*?)0+$/, '$1').replace(/\.$/, '');
}

export function formatVector(values: number[], digits = 3): string {
  return `[${values.map((value) => formatFixed(value, digits)).join(', ')}]`;
}
