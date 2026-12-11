import {
  Camera,
  CameraOff,
  Laptop,
  Maximize2,
  Moon,
  Server,
  Shrink,
  Sparkles,
  Sun,
  Volume2,
  VolumeX,
  Wifi,
  WifiOff,
} from 'lucide-react';
import type { DrowsinessStatus } from '@/hooks/useDrowsinessEngine';
import { STATUS_THEMES } from '@/lib/statusTheme';
import type { EngineMode } from '@/types';

interface Props {
  connected: boolean;
  fps: number;
  faces: number;
  darkMode: boolean;
  running: boolean;
  muted: boolean;
  fullscreen: boolean;
  status: DrowsinessStatus;
  mode: EngineMode;
  onSelectMode: (mode: EngineMode) => void;
  onToggleCamera: () => void;
  onToggleMute: () => void;
  onToggleFullscreen: () => void;
}

const MODES: { key: EngineMode; label: string; icon: typeof Laptop }[] = [
  { key: 'BROWSER_CAM', label: 'Browser AI', icon: Laptop },
  { key: 'SERVER_CAM', label: 'Edge Cam', icon: Server },
  { key: 'SIMULATION', label: 'Simulate', icon: Sparkles },
];

export function Navbar({
  connected,
  fps,
  faces,
  darkMode,
  running,
  muted,
  fullscreen,
  status,
  mode,
  onSelectMode,
  onToggleCamera,
  onToggleMute,
  onToggleFullscreen,
}: Props) {
  const theme = STATUS_THEMES[status];

  return (
    <header className="glass flex flex-wrap items-center gap-3 px-4 py-3 sm:px-6">
      <div className="mr-auto flex items-center gap-3">
        <div
          className="flex h-9 w-9 items-center justify-center rounded-xl border border-white/10"
          style={{ backgroundColor: `${theme.glow}1f`, boxShadow: `0 0 18px ${theme.glow}40` }}
        >
          <Maximize2 className="h-4 w-4" style={{ color: theme.glow }} />
        </div>
        <div>
          <h1 className="text-sm font-semibold tracking-tight text-white sm:text-base">
            VigilAI <span className="font-normal text-slate-400">— Dual-Model Drowsiness Monitor</span>
          </h1>
        </div>
      </div>

      {/* Engine source switcher */}
      <div className="inline-flex items-center rounded-full border border-white/10 bg-white/[0.03] p-0.5">
        {MODES.map(({ key, label, icon: Icon }) => {
          const active = mode === key;
          return (
            <button
              key={key}
              onClick={() => onSelectMode(key)}
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-medium transition-all ${
                active
                  ? 'bg-white/15 text-white shadow-sm'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Icon className="h-3 w-3" />
              <span>{label}</span>
            </button>
          );
        })}
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <span
          className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-[11px] font-medium ${
            connected
              ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
              : 'border-red-500/30 bg-red-500/10 text-red-300'
          }`}
        >
          {connected ? <Wifi className="h-3 w-3" /> : <WifiOff className="h-3 w-3" />}
          {mode === 'SIMULATION'
            ? running
              ? 'Simulating'
              : 'Paused'
            : connected
              ? 'Connected'
              : running
                ? 'Connecting'
                : 'Offline'}
          <span className="mono text-slate-400">• {fps.toFixed(1)} FPS</span>
        </span>

        <span className="inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-white/[0.04] px-3 py-1 text-[11px] font-medium text-slate-300">
          {darkMode ? (
            <Moon className="h-3 w-3 text-indigo-300" />
          ) : (
            <Sun className="h-3 w-3 text-amber-300" />
          )}
          {darkMode ? 'DARK MODE • GAMMA BOOST' : 'NORMAL LIGHT'}
        </span>

        <span className="inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-white/[0.04] px-3 py-1 text-[11px] font-medium text-slate-300">
          Faces: <span className="mono text-white">{faces}</span>
        </span>

        <button
          onClick={onToggleCamera}
          className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-[11px] font-medium transition-colors ${
            running
              ? 'border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/10'
              : 'border-sky-500/40 bg-sky-500/15 text-sky-300 hover:bg-sky-500/25'
          }`}
        >
          {running ? <Camera className="h-3 w-3" /> : <CameraOff className="h-3 w-3" />}
          {running ? 'Stop Feed' : 'Start Feed'}
        </button>

        <button
          onClick={onToggleMute}
          title={muted ? 'Unmute alarm' : 'Mute alarm'}
          className={`inline-flex h-7 w-7 items-center justify-center rounded-full border transition-colors ${
            muted
              ? 'border-red-500/30 bg-red-500/10 text-red-300 hover:bg-red-500/20'
              : 'border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/10'
          }`}
        >
          {muted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
        </button>

        <button
          onClick={onToggleFullscreen}
          title="Toggle fullscreen"
          className="inline-flex h-7 w-7 items-center justify-center rounded-full border border-white/10 bg-white/[0.04] text-slate-300 transition-colors hover:bg-white/10"
        >
          {fullscreen ? <Shrink className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
        </button>
      </div>
    </header>
  );
}
