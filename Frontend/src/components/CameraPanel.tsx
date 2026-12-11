import { useEffect, useRef, useState, type MutableRefObject } from 'react';
import { AlertCircle, Cpu, Eye, Layers, RefreshCw, ScanFace, Sparkles } from 'lucide-react';
import type { DrowsinessState } from '@/hooks/useDrowsinessEngine';
import { STATUS_THEMES } from '@/lib/statusTheme';
import { apiUrl } from '@/lib/apiConfig';
import type { EngineMode } from '@/types';

interface Props {
  state: DrowsinessState;
  running: boolean;
  mode: EngineMode;
  connected: boolean;
  cvOverlay: boolean;
  onToggleCvOverlay: () => void;
  cameraError: string | null;
  onRetryCamera: () => void;
  onSwitchToSim: () => void;
  mediaStream: MediaStream | null;
  videoElRef: MutableRefObject<HTMLVideoElement | null>;
}

export function CameraPanel({
  state,
  running,
  mode,
  connected,
  cvOverlay,
  onToggleCvOverlay,
  cameraError,
  onRetryCamera,
  onSwitchToSim,
  mediaStream,
  videoElRef,
}: Props) {
  const theme = STATUS_THEMES[state.status];
  const wrapRef = useRef<HTMLDivElement>(null);
  const [isFs, setIsFs] = useState(false);
  const [videoAspect, setVideoAspect] = useState<number>(4 / 3);
  const [serverStreamNonce] = useState(() => Date.now());

  useEffect(() => {
    const onChange = () => setIsFs(Boolean(document.fullscreenElement));
    document.addEventListener('fullscreenchange', onChange);
    return () => document.removeEventListener('fullscreenchange', onChange);
  }, []);

  useEffect(() => {
    const el = videoElRef.current;
    if (!el) return;
    if (mediaStream && mode === 'BROWSER_CAM' && running) {
      el.srcObject = mediaStream;
      void el.play().catch(() => undefined);
    } else {
      el.srcObject = null;
    }
  }, [mediaStream, mode, running, videoElRef]);

  const toggleFullscreen = () => {
    if (document.fullscreenElement) {
      void document.exitFullscreen();
    } else {
      void wrapRef.current?.requestFullscreen();
    }
  };

  const eyeTag = (side: 'L' | 'R', label: string, pct: number) => {
    const notFound = label === 'NOT_FOUND';
    const closed = label === 'CLOSED';
    const droopy = label === 'DROOPY';
    const color = notFound ? '#64748B' : closed ? '#EF4444' : droopy ? '#F59E0B' : '#10B981';
    const displayLabel = notFound ? 'NO EYE' : label;
    return (
      <span
        className="inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[10px] font-semibold tracking-wide backdrop-blur-md whitespace-nowrap"
        style={{ color, backgroundColor: `${color}22`, borderColor: `${color}66` }}
      >
        <Eye className="h-3 w-3 shrink-0" />
        <span className="opacity-70">{side}:</span> {displayLabel} {notFound ? '' : `${pct}%`}
      </span>
    );
  };

  const bbox = state.bbox;
  const showArOverlay =
    (mode === 'SIMULATION' || (mode === 'BROWSER_CAM' && !cvOverlay)) && bbox !== null;

  return (
    <div ref={wrapRef} className="glass relative flex flex-col overflow-hidden bg-black/30">
      {/* Header bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 px-4 py-2.5">
        <div className="flex items-center gap-2.5">
          <span className="text-[11px] font-semibold uppercase tracking-widest text-slate-400">
            {mode === 'BROWSER_CAM'
              ? 'Live Webcam Feed'
              : mode === 'SERVER_CAM'
                ? 'Edge OpenCV Stream'
                : 'Simulated Feed'}
          </span>
          <span className="mono hidden items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-2 py-0.5 text-[10px] text-slate-300 sm:inline-flex">
            <Cpu className="h-3 w-3 text-sky-400" />
            {state.backendLabel}
          </span>
          {mode !== 'SIMULATION' && connected && state.latencyMs > 0 && (
            <span className="mono hidden text-[10px] text-slate-500 md:inline">
              {state.latencyMs.toFixed(0)}ms
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          {mode === 'BROWSER_CAM' && running && (
            <button
              onClick={onToggleCvOverlay}
              title="Switch between Glass AR HUD and OpenCV 468-pt Tessellation view"
              className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[10px] font-semibold transition-colors ${
                cvOverlay
                  ? 'border-violet-500/40 bg-violet-500/15 text-violet-300'
                  : 'border-white/10 bg-white/[0.04] text-slate-300 hover:bg-white/10'
              }`}
            >
              <Layers className="h-3 w-3" />
              {cvOverlay ? 'CV2 HUD' : 'AR HUD'}
            </button>
          )}
          <span className="mono text-[11px] text-slate-500">{state.fps.toFixed(1)} FPS</span>
          <span
            className="h-2 w-2 rounded-full"
            style={{
              backgroundColor: running ? theme.glow : '#64748b',
              boxShadow: running ? `0 0 8px ${theme.glow}` : 'none',
            }}
          />
          <button
            onClick={toggleFullscreen}
            className="text-slate-400 transition-colors hover:text-white"
            aria-label="Toggle fullscreen"
          >
            <span className="text-[11px] text-slate-400">{isFs ? 'EXIT' : 'EXPAND'}</span>
          </button>
        </div>
      </div>

      {/* Main viewport */}
      <div className="relative flex flex-1 items-center justify-center aspect-video w-full overflow-hidden bg-[#02040a]">
        {running ? (
          <>
            {/* Camera Error Overlay */}
            {cameraError && mode !== 'SIMULATION' ? (
              <div className="z-20 flex max-w-md flex-col items-center gap-3 px-6 text-center">
                <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-red-500/30 bg-red-500/10">
                  <AlertCircle className="h-6 w-6 text-red-400" />
                </div>
                <p className="text-sm font-medium text-slate-200">Camera Unavailable</p>
                <p className="mono text-xs text-slate-400">{cameraError}</p>
                <div className="mt-1 flex flex-wrap items-center justify-center gap-2">
                  {mode === 'BROWSER_CAM' && (
                    <button
                      onClick={onRetryCamera}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-sky-500/40 bg-sky-500/15 px-3.5 py-1.5 text-xs font-medium text-sky-300 transition-colors hover:bg-sky-500/25"
                    >
                      <RefreshCw className="h-3.5 w-3.5" />
                      Retry Camera
                    </button>
                  )}
                  <button
                    onClick={onSwitchToSim}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-white/10 bg-white/[0.06] px-3.5 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:bg-white/10"
                  >
                    <Sparkles className="h-3.5 w-3.5 text-amber-400" />
                    Use Simulation
                  </button>
                </div>
              </div>
            ) : (
              /* Aspect-locked stage so normalized [0..1] AR boxes align pixel-for-pixel */
              <div
                className="relative max-h-full max-w-full h-full flex items-center justify-center"
                style={
                  mode === 'BROWSER_CAM'
                    ? { aspectRatio: `${videoAspect}` }
                    : { width: '100%', height: '100%' }
                }
              >
                {/* 1. BROWSER_CAM video element */}
                {mode === 'BROWSER_CAM' && (
                  <video
                    ref={videoElRef}
                    autoPlay
                    playsInline
                    muted
                    onLoadedMetadata={(e) => {
                      const v = e.currentTarget;
                      if (v.videoWidth && v.videoHeight) {
                        setVideoAspect(v.videoWidth / v.videoHeight);
                      }
                    }}
                    className={`h-full w-full object-contain -scale-x-100 ${
                      cvOverlay && state.annotatedFrame ? 'opacity-0' : 'opacity-100'
                    }`}
                  />
                )}

                {/* Optional server-rendered OpenCV frame inside BROWSER_CAM */}
                {mode === 'BROWSER_CAM' && cvOverlay && state.annotatedFrame && (
                  <img
                    src={state.annotatedFrame}
                    alt="Annotated OpenCV Drowsiness Feed"
                    className="absolute inset-0 h-full w-full object-contain"
                  />
                )}

                {/* 2. SERVER_CAM MJPEG stream */}
                {mode === 'SERVER_CAM' && (
                  <img
                    src={apiUrl(`/api/server-cam/stream.mjpg?t=${serverStreamNonce}`)}
                    alt="Server OpenCV MJPEG Stream"
                    className="h-full w-full object-contain"
                  />
                )}

                {/* 3. SIMULATION background */}
                {mode === 'SIMULATION' && (
                  <div className="absolute inset-0 flex items-center justify-center">
                    <div className="text-center">
                      <div className="mono mb-1 text-[11px] tracking-widest text-slate-500">
                        SIMULATION TELEMETRY STAGE
                      </div>
                      <div className="mono text-xs text-slate-600">
                        Switch to Browser AI in top bar for live webcam detection
                      </div>
                    </div>
                  </div>
                )}

                {/* Secondary tracked faces (multi-person support from base model) */}
                {mode === 'BROWSER_CAM' &&
                  !cvOverlay &&
                  state.allFaces
                    .filter((f) => f.bbox && f.bbox !== bbox)
                    .map((f) =>
                      f.bbox ? (
                        <div
                          key={f.id}
                          className="pointer-events-none absolute rounded-lg border border-sky-400/50 transition-all duration-100"
                          style={{
                            left: `${f.bbox.x * 100}%`,
                            top: `${f.bbox.y * 100}%`,
                            width: `${f.bbox.w * 100}%`,
                            height: `${f.bbox.h * 100}%`,
                          }}
                        >
                          <span className="mono absolute -top-5 left-0 rounded bg-black/70 px-1.5 py-0.5 text-[9px] text-sky-300">
                            P{f.id} · {f.status} ({f.combinedScore.toFixed(0)}%)
                          </span>
                        </div>
                      ) : null
                    )}

                {/* Primary AR Face Bounding Box & Eye Markers */}
                {showArOverlay && bbox && (
                  <>
                    <div
                      className="pointer-events-none absolute rounded-lg border transition-all duration-100"
                      style={{
                        left: `${bbox.x * 100}%`,
                        top: `${bbox.y * 100}%`,
                        width: `${bbox.w * 100}%`,
                        height: `${bbox.h * 100}%`,
                        borderColor: theme.glow,
                        boxShadow: `0 0 20px ${theme.glow}55, inset 0 0 20px ${theme.glow}22`,
                      }}
                    >
                      {/* corner ticks */}
                      {[
                        '-top-px -left-px border-l-2 border-t-2 rounded-tl',
                        '-top-px -right-px border-r-2 border-t-2 rounded-tr',
                        '-bottom-px -left-px border-b-2 border-l-2 rounded-bl',
                        '-bottom-px -right-px border-b-2 border-r-2 rounded-br',
                      ].map((pos) => (
                        <span
                          key={pos}
                          className={`absolute h-4 w-4 ${pos}`}
                          style={{ borderColor: theme.glow }}
                        />
                      ))}

                      {/* face mesh badge */}
                      <div
                        className="absolute -top-7 left-1/2 -translate-x-1/2 whitespace-nowrap rounded-md border px-2 py-0.5 text-[10px] font-semibold tracking-wide backdrop-blur-md"
                        style={{
                          color: theme.glow,
                          backgroundColor: `${theme.glow}22`,
                          borderColor: `${theme.glow}66`,
                        }}
                      >
                        {state.hasMesh ? 'FACE MESH · 468 PTS' : 'YUNET · TRACKING'}
                      </div>

                      {/* left/right eye tags */}
                      <div className="absolute top-2 left-2 flex flex-wrap gap-1">
                        {eyeTag('L', state.leftEye, state.leftEyePct)}
                      </div>
                      <div className="absolute top-2 right-2 flex flex-wrap justify-end gap-1">
                        {eyeTag('R', state.rightEye, state.rightEyePct)}
                      </div>
                    </div>

                    {/* Live tracked eye landmark dots */}
                    {state.leftEyePos && (
                      <div
                        className="pointer-events-none absolute h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border border-black/50 transition-all duration-75"
                        style={{
                          left: `${state.leftEyePos.x * 100}%`,
                          top: `${state.leftEyePos.y * 100}%`,
                          backgroundColor: theme.glow,
                          boxShadow: `0 0 10px ${theme.glow}`,
                        }}
                      />
                    )}
                    {state.rightEyePos && (
                      <div
                        className="pointer-events-none absolute h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border border-black/50 transition-all duration-75"
                        style={{
                          left: `${state.rightEyePos.x * 100}%`,
                          top: `${state.rightEyePos.y * 100}%`,
                          backgroundColor: theme.glow,
                          boxShadow: `0 0 10px ${theme.glow}`,
                        }}
                      />
                    )}
                  </>
                )}

                {/* Floating HUD card (bottom-right of feed) */}
                {!(mode === 'SERVER_CAM' || (mode === 'BROWSER_CAM' && cvOverlay)) && (
                  <div className="glass pointer-events-none absolute bottom-3 right-3 rounded-xl px-3 py-2 text-[10px] leading-relaxed backdrop-blur-md">
                    <div className="mono text-slate-300">
                      EYE <span style={{ color: theme.glow }}>{state.eyeScore.toFixed(0)}%</span>
                      <span className="text-slate-600"> · </span>
                      FACE <span style={{ color: theme.glow }}>{state.faceScore.toFixed(0)}%</span>
                    </div>
                    <div className="mono text-slate-400">
                      PATTERN <span className="text-white">{state.eyePattern}</span>
                      <span className="text-slate-600"> · </span>
                      USE <span className="text-sky-300">{state.activeModel}</span>
                    </div>
                  </div>
                )}

                {/* Status pill when connecting or no face in frame */}
                {mode === 'BROWSER_CAM' && (!connected || state.faces === 0) && (
                  <div className="glass pointer-events-none absolute bottom-3 left-3 rounded-xl px-3 py-1.5 text-[10px] font-medium text-slate-300 backdrop-blur-md">
                    <span className="mono">
                      {!connected
                        ? 'CONNECTING TO PYTHON AI BACKEND...'
                        : 'NO FACE DETECTED — POSITION DRIVER IN VIEW'}
                    </span>
                  </div>
                )}
              </div>
            )}

            {/* scanline */}
            <div className="animate-scanline pointer-events-none absolute left-0 h-px w-full bg-gradient-to-r from-transparent via-white/30 to-transparent" />

            {/* vignette */}
            <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_center,transparent_60%,rgba(0,0,0,0.5))]" />
          </>
        ) : (
          <div className="flex h-full flex-col items-center justify-center gap-3">
            <div className="h-14 w-14 rounded-2xl border border-white/10 bg-white/[0.03] p-4">
              <ScanFace className="h-full w-full text-slate-600" />
            </div>
            <p className="text-sm text-slate-500">Camera feed is paused</p>
            <p className="mono text-[11px] text-slate-600">
              Click Start Feed in the top bar to resume monitoring
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
