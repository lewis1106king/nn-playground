import type { StoryStep } from '../explain/story';
import { Button } from './ui';

export function BackpropPanel({
  steps,
  cursor,
  onCursor,
  onClose,
}: {
  steps: StoryStep[];
  cursor: number;
  onCursor: (cursor: number) => void;
  onClose: () => void;
}) {
  const step = steps[cursor];
  if (!step) {
    return (
      <section className="rounded-xl border border-line bg-surface p-3">
        <h2 className="text-[13px] font-semibold">역전파 한 걸음</h2>
        <p className="mt-2 text-[13px] text-muted">이 점의 계산을 준비하고 있습니다.</p>
      </section>
    );
  }
  const last = steps.length - 1;
  return (
    <section className="rounded-xl border border-line bg-surface p-3" aria-live="polite">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-[12px] text-muted">
            역전파 한 걸음 · {cursor + 1} / {steps.length}
          </p>
          <h2 className="mt-0.5 text-[15px] font-semibold">{step.title}</h2>
        </div>
        <Button tone="ghost" onClick={onClose}>
          닫기
        </Button>
      </div>
      <p className="mt-2 text-[13px] leading-6 text-ink">{step.body}</p>
      {step.table ? (
        <div className="mt-3 overflow-x-auto">
          <table className="w-full border-collapse text-left text-[12px]">
            <thead>
              <tr>
                {step.table.headers.map((header) => (
                  <th key={header} className="border-b border-line py-1 pr-3 font-medium text-muted">
                    {header}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {step.table.rows.map((row) => (
                <tr key={row.join('|')}>
                  {row.map((cell, index) => (
                    <td key={`${cell}-${index}`} className="tabular border-b border-line/70 py-1 pr-3">
                      {cell}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
      <div className="mt-3 flex gap-2">
        <Button onClick={() => onCursor(Math.max(0, cursor - 1))} disabled={cursor === 0}>
          이전
        </Button>
        <Button tone="primary" onClick={() => onCursor(Math.min(last, cursor + 1))} disabled={cursor === last}>
          다음
        </Button>
      </div>
      <p className="mt-2 text-[12px] text-muted">방향키로 단계를 옮기고, Esc로 닫습니다. 칸의 점을 누르면 그 샘플로 바꿉니다.</p>
    </section>
  );
}
