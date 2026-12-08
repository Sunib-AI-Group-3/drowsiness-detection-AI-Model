import { useEffect, useRef, useState } from 'react';
import { Eye, ScanFace } from 'lucide-react';
import type { DrowsinessState } from '@/hooks/useDrowsinessEngine';
import { STATUS_THEMES } from '@/lib/statusTheme';

interface Props {
  state: DrowsinessState;
  running: boolean;
}

export function CameraPanel({ state, running }: Props) {
  const theme = STATUS_THEMES[state.status];
  const wrapRef = useRef<HTMLDivElement>(null);
  const [isFs, setIsFs] = useState(false);

  useEffect(() => {
    const onChange = () => setIsFs(Boolean(document.fullscreenElement));
    document.addEventListener('fullscreenchange', onChange);
    return () => document.removeEventListener('fullscreenchange', onChange);
  }, []);

  const toggleFullscreen = () => {
    if (document.fullscreenElement) {
      void document.exitFullscreen();
    } else {
      void wrapRef.current?.requestFullscreen();
    }
  };

  const eyeTag = (label: string, pct: number) => {
    const closed = label === 'CLOSED';
    const droopy = label === 'DROOPY';
    const color = closed ? '#EF4444' : droopy ? '#F59E0B' : '#10B981';
    return (
      <span
        className="inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[10px] font-semibold tracking-wide backdrop-blur-md"
        style={{ color, backgroundColor: `${color}1a`, borderColor: `${color}55` }}
      >
        <Eye className="h-3 w-3" />
        {label} {closed ? '—' : `${pct}%`}
      </span>
    );
  };

  return (
    <div ref={wrapRef} className="glass relative flex flex-col overflow-hidden bg-black/30">
      <div className="flex items-center justify-between border-b border-white/10 px-4 py-2.5">
        <span className="text-[11px] font-semibold uppercase tracking-widest text-slate-400">Live Feed</span>
        <div className="flex items-center gap-2">
          <span className="mono text-[11px] text-slate-500">{state.fps.toFixed(1)} FPS</span>
          <span
            className="h-2 w-2 rounded-full"
            style={{ backgroundColor: running ? theme.glow : '#64748b', boxShadow: running ? `0 0 8px ${theme.glow}` : 'none' }}
          />
          <button
            onClick={toggleFullscreen}
            className="text-slate-400 transition-colors hover:text-white"
            aria-label="Toggle fullscreen"
          >
            {isFs ? <ScanFace className="hidden h-4 w-4" /> : null}
            <span className="text-[11px] text-slate-400">{isFs ? 'EXIT' : 'EXPAND'}</span>
          </button>
        </div>
      </div>

      <div className="relative flex-1 aspect-video w-full bg-[#02040a]">
        {running ? (
          <>
            <div className="absolute inset-0 flex items-center justify-center">
              <div className="text-center">
                <div className="mono mb-2 text-xs tracking-widest text-slate-600">AWAITING MJPEG STREAM</div>
                <div className="mono text-2xl text-slate-800">00:00:00</div>
              </div>
            </div>

            {/* AR face bounding box */}
            <div
              className="absolute left-1/2 top-1/2 h-[62%] w-[38%] -translate-x-1/2 -translate-y-1/2 rounded-lg border transition-colors duration-500"
              style={{ borderColor: theme.glow, boxShadow: `0 0 20px ${theme.glow}55, inset 0 0 20px ${theme.glow}22` }}
            >
              {/* corner ticks */}
              {['-top-px -left-px border-l-2 border-t-2 rounded-tl', '-top-px -right-px border-r-2 border-t-2 rounded-tr', '-bottom-px -left-px border-b-2 border-l-2 rounded-bl', '-bottom-px -right-px border-b-2 border-r-2 rounded-br'].map(
                (pos) => (
                  <span key={pos} className={`absolute h-4 w-4 ${pos}`} style={{ borderColor: theme.glow }} />
                )
              )}

              {/* face mesh badge */}
              <div
                className="absolute -top-8 left-1/2 -translate-x-1/2 rounded-md border px-2 py-0.5 text-[10px] font-semibold tracking-wide backdrop-blur-md"
                style={{ color: theme.glow, backgroundColor: `${theme.glow}1a`, borderColor: `${theme.glow}55` }}
              >
                FACE MESH · 468 PTS
              </div>

              {/* eye tags */}
              <div className="absolute -top-2 left-2 flex flex-col gap-1">
                {eyeTag(state.leftEye, state.leftEyePct)}
              </div>
              <div className="absolute -top-2 right-2 flex flex-col items-end gap-1">
                {eyeTag(state.rightEye, state.rightEyePct)}
              </div>

              {/* eye position markers */}
              <div className="absolute left-[18%] top-[34%] h-2 w-2 rounded-full" style={{ backgroundColor: theme.glow }} />
              <div className="absolute right-[18%] top-[34%] h-2 w-2 rounded-full" style={{ backgroundColor: theme.glow }} />
              <div className="absolute left-1/2 top-[70%] h-1.5 w-8 -translate-x-1/2 rounded-full" style={{ backgroundColor: `${theme.glow}88` }} />

              {/* mini HUD */}
              <div className="glass absolute bottom-2 right-2 rounded-lg px-3 py-2 text-[10px] leading-relaxed">
                <div className="mono text-slate-300">
                  EYE <span style={{ color: theme.glow }}>{state.eyeScore.toFixed(0)}%</span>
                  <span className="text-slate-600"> · </span>
                  FACE <span style={{ color: theme.glow }}>{state.faceScore.toFixed(0)}%</span>
                </div>
                <div className="mono text-slate-400">
                  PATTERN <span className="text-white">{state.eyePattern}</span>
                </div>
              </div>
            </div>

            {/* scanline */}
            <div className="animate-scanline absolute left-0 h-px w-full bg-gradient-to-r from-transparent via-white/40 to-transparent" />

            {/* vignette */}
            <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_center,transparent_55%,rgba(0,0,0,0.55))]" />
          </>
        ) : (
          <div className="flex h-full flex-col items-center justify-center gap-3">
            <div className="h-14 w-14 rounded-2xl border border-white/10 bg-white/[0.03] p-4">
              <ScanFace className="h-full w-full text-slate-600" />
            </div>
            <p className="text-sm text-slate-500">Camera feed is off</p>
            <p className="mono text-[11px] text-slate-600">Start the feed from the top bar to begin monitoring</p>
          </div>
        )}
      </div>
    </div>
  );
}
