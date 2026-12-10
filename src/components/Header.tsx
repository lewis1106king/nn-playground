import { formatFixed } from '../explain/format';
import { Button, IconButton, LinkIcon, MoonIcon, PauseIcon, PlayIcon, SunIcon } from './ui';

export function Header({
  playing,
  canPlay,
  loss,
  accuracy,
  step,
  dark,
  onTogglePlay,
  onToggleTheme,
  onShare,
}: {
  playing: boolean;
  canPlay: boolean;
  loss: number | null;
  accuracy: number | null;
  step: number;
  dark: boolean;
  onTogglePlay: () => void;
  onToggleTheme: () => void;
  onShare: () => void;
}) {
  return (
    <header className="flex h-14 shrink-0 items-center gap-3 border-b border-line bg-surface px-3 sm:px-4">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-3 focus:top-3 focus:z-10 focus:bg-surface focus:px-2 focus:py-1">
        본문으로
      </a>
      <svg width="28" height="28" viewBox="0 0 32 32" aria-hidden="true" className="shrink-0">
        <rect width="32" height="32" rx="8" fill="var(--accent)" />
        <circle cx="9" cy="16" r="2.2" fill="#fff" />
        <circle cx="23" cy="10" r="2.2" fill="#fff" />
        <circle cx="23" cy="22" r="2.2" fill="#fff" />
        <path d="M11 16 L21 10 M11 16 L21 22" stroke="#fff" strokeWidth="1.4" />
      </svg>
      <div className="min-w-0">
        <p className="text-[11px] leading-none text-muted">nn-playground</p>
        <h1 className="truncate text-[15px] font-semibold leading-5">신경망 놀이터</h1>
      </div>
      <div className="ml-auto flex items-center gap-2 sm:gap-4">
        <Stat label="손실" value={loss === null ? '-' : formatFixed(loss, 3)} attr="data-loss" raw={loss ?? 0} />
        <Stat
          label="정확도"
          value={accuracy === null ? '-' : `${Math.round(accuracy * 100)}%`}
          attr="data-accuracy"
          raw={accuracy ?? 0}
        />
        <Stat label="단계" value={String(step)} attr="data-epoch" raw={step} />
        <IconButton label={dark ? '라이트 모드' : '다크 모드'} pressed={dark} onClick={onToggleTheme}>
          {dark ? <SunIcon /> : <MoonIcon />}
        </IconButton>
        <Button onClick={onShare}>
          <span className="mr-1.5 hidden sm:inline-flex">
            <LinkIcon />
          </span>
          링크 복사
        </Button>
        <Button tone="primary" onClick={onTogglePlay} disabled={!canPlay && !playing}>
          <span className="mr-1.5 inline-flex">{playing ? <PauseIcon /> : <PlayIcon />}</span>
          {playing ? '일시정지' : '학습 시작'}
        </Button>
      </div>
    </header>
  );
}

function Stat({ label, value, attr, raw }: { label: string; value: string; attr: string; raw: number }) {
  return (
    <div className="hidden min-w-[4.2rem] sm:block">
      <div className="text-[11px] leading-none text-muted">{label}</div>
      <div className="tabular mt-1 text-sm font-medium" {...{ [attr]: String(raw) }}>
        {value}
      </div>
    </div>
  );
}
