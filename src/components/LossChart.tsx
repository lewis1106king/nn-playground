import { formatFixed } from '../explain/format';

export function LossChart({ losses }: { losses: number[] }) {
  const width = 280;
  const height = 92;
  const pad = 8;
  const finite = losses.filter((value) => Number.isFinite(value));
  if (finite.length < 2) {
    return (
      <div>
        <h2 className="text-[13px] font-semibold">손실 곡선</h2>
        <p className="mt-2 text-[12px] leading-5 text-muted">학습을 시작하면 손실이 여기에 쌓입니다.</p>
      </div>
    );
  }
  const min = Math.min(...finite);
  const max = Math.max(...finite);
  const span = max - min || 1;
  const path = finite
    .map((value, index) => {
      const x = pad + (index / (finite.length - 1)) * (width - pad * 2);
      const y = pad + (1 - (value - min) / span) * (height - pad * 2);
      return `${index === 0 ? 'M' : 'L'}${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join(' ');
  const latest = finite[finite.length - 1] ?? 0;
  return (
    <div>
      <div className="flex items-baseline justify-between">
        <h2 className="text-[13px] font-semibold">손실 곡선</h2>
        <span className="tabular text-[12px] text-muted">{formatFixed(latest, 3)}</span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`최근 학습 손실 곡선. 최솟값 ${formatFixed(min, 3)}, 최댓값 ${formatFixed(max, 3)}, 최근 값 ${formatFixed(latest, 3)}`}
        className="mt-2 h-16 w-full"
      >
        <path d={path} fill="none" stroke="var(--accent)" strokeWidth="1.6" strokeLinejoin="round" strokeLinecap="round" />
      </svg>
      <div className="flex justify-between text-[11px] text-muted">
        <span className="tabular">처음 {formatFixed(finite[0] ?? 0, 3)}</span>
        <span>최근 {finite.length}단계</span>
        <span className="tabular">지금 {formatFixed(latest, 3)}</span>
      </div>
    </div>
  );
}
