export interface RGB {
  r: number;
  g: number;
  b: number;
}

function mix(a: RGB, b: RGB, t: number): RGB {
  const clamped = Math.min(1, Math.max(0, t));
  return {
    r: Math.round(a.r + (b.r - a.r) * clamped),
    g: Math.round(a.g + (b.g - a.g) * clamped),
    b: Math.round(a.b + (b.b - a.b) * clamped),
  };
}

export function probabilityColor(probability: number, dark: boolean): RGB {
  const t = Math.min(1, Math.max(0, (probability - 0.5) * 1.25 + 0.5));
  const mid = dark ? { r: 23, g: 27, b: 34 } : { r: 255, g: 255, b: 255 };
  const classA = dark ? { r: 110, g: 162, b: 255 } : { r: 27, g: 100, b: 218 };
  const classB = dark ? { r: 255, g: 123, b: 134 } : { r: 214, g: 59, b: 74 };
  if (t < 0.5) return mix(classA, mid, t / 0.5);
  return mix(mid, classB, (t - 0.5) / 0.5);
}

export function neuronColor(value: number, min: number, max: number, dark: boolean): RGB {
  const mid = dark ? { r: 23, g: 27, b: 34 } : { r: 246, g: 248, b: 251 };
  const positive = dark ? { r: 110, g: 162, b: 255 } : { r: 27, g: 100, b: 218 };
  const negative = dark ? { r: 255, g: 123, b: 134 } : { r: 214, g: 59, b: 74 };
  const low = dark ? { r: 32, g: 36, b: 46 } : { r: 232, g: 236, b: 242 };
  if (min < -0.05 && max > 0.05) {
    const limit = Math.max(Math.abs(min), Math.abs(max), 1e-6);
    if (value >= 0) return mix(mid, positive, value / limit);
    return mix(mid, negative, -value / limit);
  }
  const span = max - min;
  const t = span < 1e-8 ? 0.5 : (value - min) / span;
  return mix(low, positive, t);
}

export function paintValues(
  canvas: HTMLCanvasElement,
  values: ArrayLike<number>,
  grid: number,
  dark: boolean,
  mode: 'probability' | 'neuron',
): void {
  const context = canvas.getContext('2d');
  if (!context || values.length < grid * grid) return;
  if (canvas.width !== grid || canvas.height !== grid) {
    canvas.width = grid;
    canvas.height = grid;
  }
  let min = Infinity;
  let max = -Infinity;
  if (mode === 'neuron') {
    for (let i = 0; i < grid * grid; i++) {
      const value = values[i] ?? 0;
      if (value < min) min = value;
      if (value > max) max = value;
    }
  }
  const image = context.createImageData(grid, grid);
  for (let i = 0; i < grid * grid; i++) {
    const value = values[i] ?? 0;
    const color = mode === 'probability' ? probabilityColor(value, dark) : neuronColor(value, min, max, dark);
    const offset = i * 4;
    image.data[offset] = color.r;
    image.data[offset + 1] = color.g;
    image.data[offset + 2] = color.b;
    image.data[offset + 3] = 255;
  }
  context.putImageData(image, 0, 0);
}
