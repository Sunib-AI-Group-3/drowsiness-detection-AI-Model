import { AlertTriangle, Eye, ScanFace, ShieldAlert, ShieldCheck, Timer } from 'lucide-react';
import type { DrowsinessState } from '@/hooks/useDrowsinessEngine';
import { STATUS_THEMES } from '@/lib/statusTheme';

interface Props {
  state: DrowsinessState;
}

export function TelemetryStack({ state }: Props) {
  const theme = STATUS_THEMES[state.status];
  const score = state.combinedScore;

  const circumference = 2 * Math.PI * 52;
  const dash = (score / 100) * circumference;

  const failsafeActive = state.failsafe === 'ACTIVE (NORMAL)';
  const failsafeColor = failsafeActive
    ? '#10B981'
    : state.failsafe === 'PAUSED (LOOKING AWAY)'
      ? '#22D3EE'
      : '#F59E0B';

  const timerItems = [
    { label: 'Bilateral Closure', value: state.bilateralTimer, threshold: ' / 2.5s', color: '#EF4444' },
    { label: 'Unilateral Closure', value: state.unilateralTimer, threshold: 's', color: '#F59E0B' },
    { label: 'Droopy Duration', value: state.droopyTimer, threshold: 's', color: '#F97316' },
  ];

  const fusionSummary =
    state.activeModel === 'EYE'
      ? 'Adaptive Takeover: 100% Eye CNN'
      : state.activeModel === 'FACE'
        ? 'Adaptive Takeover: 100% Face Mesh'
        : state.activeModel === 'NONE'
          ? 'Awaiting Active Face & Eye Signal'
          : 'Adaptive Fusion: 55% Eye + 45% Face';

  return (
    <div className="flex flex-col gap-4">
      {/* Primary status banner */}
      <div
        className={`glass relative overflow-hidden border-2 ${theme.border} px-5 py-4 transition-colors duration-500 ${
          state.status === 'SUSPECTED MICROSLEEP' ? 'animate-pulse-danger' : ''
        }`}
        style={{ boxShadow: `0 0 30px ${theme.glow}30, inset 0 1px 0 0 rgba(255,255,255,0.1)` }}
      >
        <div
          className="pointer-events-none absolute -right-10 -top-10 h-40 w-40 rounded-full opacity-25 blur-2xl"
          style={{ backgroundColor: theme.glow }}
        />
        <div className="flex items-center gap-4">
          <div
            className="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl border"
            style={{ backgroundColor: `${theme.glow}1f`, borderColor: `${theme.glow}55` }}
          >
            {state.status === 'AWAKE' ? (
              <Eye className="h-6 w-6" style={{ color: theme.glow }} />
            ) : (
              <AlertTriangle className="h-6 w-6" style={{ color: theme.glow }} />
            )}
          </div>
          <div className="min-w-0">
            <div className="text-[10px] font-semibold uppercase tracking-[0.2em] text-slate-400">
              Current Status
            </div>
            <div
              className="truncate text-xl font-bold tracking-tight transition-colors duration-500"
              style={{ color: theme.glow }}
            >
              {state.status}
            </div>
            {state.rawStatus && state.rawStatus !== state.status && (
              <div className="mono mt-0.5 truncate text-[10px] text-slate-400">{state.rawStatus}</div>
            )}
          </div>
        </div>
      </div>

      {/* Combined gauge */}
      <div className="glass flex items-center gap-5 px-5 py-4">
        <div className="relative h-32 w-32 shrink-0">
          <svg viewBox="0 0 120 120" className="h-full w-full -rotate-90">
            <circle cx="60" cy="60" r="52" fill="none" stroke="rgba(255,255,255,0.07)" strokeWidth="9" />
            <circle
              cx="60"
              cy="60"
              r="52"
              fill="none"
              stroke={theme.glow}
              strokeWidth="9"
              strokeLinecap="round"
              strokeDasharray={`${dash} ${circumference}`}
              className="transition-all duration-300 ease-out"
              style={{ filter: `drop-shadow(0 0 6px ${theme.glow})` }}
            />
          </svg>
          <div className="absolute inset-0 flex flex-col items-center justify-center">
            <span className="mono text-2xl font-semibold text-white">{score.toFixed(0)}%</span>
            <span className="text-[9px] uppercase tracking-widest text-slate-500">Combined</span>
          </div>
        </div>
        <div className="min-w-0 flex-1">
          <div className="flex items-center justify-between gap-2">
            <span className="text-sm font-semibold text-white">Drowsiness Gauge</span>
            <span className="mono rounded border border-white/10 bg-white/[0.04] px-1.5 py-0.5 text-[10px] text-slate-300">
              {state.activeModel}
            </span>
          </div>
          <p className="mt-1 text-xs leading-relaxed text-slate-400">{fusionSummary}</p>
          <div className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-white/10">
            <div
              className={`h-full rounded-full bg-gradient-to-r ${theme.barFrom} ${theme.barTo} transition-all duration-300`}
              style={{ width: `${score}%` }}
            />
          </div>
        </div>
      </div>

      {/* Dual-model breakdown */}
      <div className="grid grid-cols-2 gap-4">
        <div className="glass px-4 py-3.5">
          <div className="flex items-center gap-2 text-[11px] font-medium text-slate-400">
            <Eye className="h-3.5 w-3.5 text-sky-400" />
            Eye Model (CNN)
          </div>
          <div className="mono mt-2 text-2xl font-semibold text-white">
            {state.eyeAvailable ? `${state.eyeScore.toFixed(0)}%` : '--'}
          </div>
          <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-white/10">
            <div
              className="h-full rounded-full bg-sky-400 transition-all duration-300"
              style={{ width: `${state.eyeAvailable ? state.eyeScore : 0}%` }}
            />
          </div>
          <span className="mono mt-3 inline-block rounded-md border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 text-[11px] font-semibold text-sky-300">
            {state.eyePattern}
          </span>
        </div>
        <div className="glass px-4 py-3.5">
          <div className="flex items-center gap-2 text-[11px] font-medium text-slate-400">
            <ScanFace className="h-3.5 w-3.5 text-violet-400" />
            Face Mesh Model
          </div>
          <div className="mono mt-2 text-2xl font-semibold text-white">
            {state.faceAvailable ? `${state.faceScore.toFixed(0)}%` : '--'}
          </div>
          <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-white/10">
            <div
              className="h-full rounded-full bg-violet-400 transition-all duration-300"
              style={{ width: `${state.faceAvailable ? state.faceScore : 0}%` }}
            />
          </div>
          <span className="mono mt-3 inline-block rounded-md border border-violet-500/30 bg-violet-500/10 px-2 py-0.5 text-[11px] font-semibold text-violet-300">
            {state.faces > 0 ? (state.hasMesh ? 'MESH 468' : 'HEAD TRACKED') : 'HEAD LOST'}
          </span>
        </div>
      </div>

      {/* Timers & episodes */}
      <div className="glass px-4 py-4">
        <div className="flex items-center gap-2 text-[11px] font-medium text-slate-400">
          <Timer className="h-3.5 w-3.5" />
          Closure Timers
        </div>
        <div className="mt-3 grid grid-cols-3 gap-2">
          {timerItems.map((t) => (
            <div
              key={t.label}
              className="rounded-xl border border-white/10 bg-white/[0.03] px-2.5 py-2 text-center"
            >
              <div className="mono text-base font-semibold" style={{ color: t.color }}>
                {t.value.toFixed(1)}
                <span className="text-[10px] text-slate-500">{t.threshold}</span>
              </div>
              <div className="mt-0.5 text-[9px] leading-tight text-slate-500">{t.label}</div>
            </div>
          ))}
        </div>
        <div className="mt-3 flex items-center justify-between rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2">
          <span className="text-[11px] text-slate-400">Abnormal Episodes (30s window)</span>
          <span
            className={`mono rounded-md border px-2 py-0.5 text-xs font-semibold ${
              state.episodes > 0
                ? 'border-red-500/40 bg-red-500/15 text-red-300'
                : 'border-white/10 bg-white/[0.04] text-slate-400'
            }`}
          >
            {state.episodes} / 3
          </span>
        </div>
      </div>

      {/* Failsafe & recovery */}
      <div className="glass flex items-center gap-3 px-4 py-3">
        {failsafeActive ? (
          <ShieldCheck className="h-5 w-5 shrink-0" style={{ color: failsafeColor }} />
        ) : (
          <ShieldAlert className="h-5 w-5 shrink-0" style={{ color: failsafeColor }} />
        )}
        <div className="min-w-0 flex-1">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-medium text-slate-300">Failsafe Filter</span>
            <span className="mono text-[11px] font-semibold" style={{ color: failsafeColor }}>
              {state.failsafe}
            </span>
          </div>
          {(state.failsafe === 'FILTERING (TIMER)' || state.recoveryProgress > 0) &&
            state.recoveryProgress < 100 && (
              <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-white/10">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-amber-400 to-emerald-400 transition-all duration-200"
                  style={{ width: `${state.recoveryProgress}%` }}
                />
              </div>
            )}
        </div>
      </div>
    </div>
  );
}
