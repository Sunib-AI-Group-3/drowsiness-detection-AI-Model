import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type {
  ActiveFusionModel,
  Alert,
  AlertType,
  BackendTelemetryPayload,
  EngineMode,
  EyeBoxGeometry,
  NormalizedBox,
  NormalizedPoint,
  TrackedFaceTelemetry,
} from '@/types';
import { apiUrl, wsUrl } from '@/lib/apiConfig';

export type DrowsinessStatus =
  | 'AWAKE'
  | 'LOW DROWSINESS'
  | 'HIGH DROWSINESS'
  | 'SUSPECTED MICROSLEEP'
  | 'LOOKING AWAY';

export type SimScenario = 'AWAKE' | 'LOW' | 'HIGH' | 'MICROSLEEP' | 'AWAY';

export type FailsafeState =
  | 'ACTIVE (NORMAL)'
  | 'FILTERING (TIMER)'
  | 'BLOCKED (1-MODEL)'
  | 'PAUSED (LOOKING AWAY)';

interface ScenarioSpec {
  eyeScore: number;
  faceScore: number;
  bilateralRate: number;
  unilateralRate: number;
  droopyRate: number;
  darkMode: boolean;
}

const SCENARIOS: Record<SimScenario, ScenarioSpec> = {
  AWAKE: { eyeScore: 6, faceScore: 4, bilateralRate: 0, unilateralRate: 0, droopyRate: 0, darkMode: false },
  LOW: { eyeScore: 42, faceScore: 30, bilateralRate: 0.5, unilateralRate: 0.4, droopyRate: 1.2, darkMode: false },
  HIGH: { eyeScore: 74, faceScore: 58, bilateralRate: 2.2, unilateralRate: 1.6, droopyRate: 3.4, darkMode: false },
  MICROSLEEP: { eyeScore: 96, faceScore: 88, bilateralRate: 4, unilateralRate: 0.2, droopyRate: 1.0, darkMode: false },
  AWAY: { eyeScore: 55, faceScore: 62, bilateralRate: 0, unilateralRate: 0, droopyRate: 0, darkMode: true },
};

const BILATERAL_THRESHOLD = 2.5;
const FUSION_EYE_WEIGHT = 0.55;
const FUSION_FACE_WEIGHT = 0.45;
const TARGET_CAPTURE_INTERVAL_MS = 62; // ~16 FPS matching base model

export interface DrowsinessState {
  status: DrowsinessStatus;
  rawStatus: string;
  combinedScore: number;
  eyeScore: number;
  faceScore: number;
  eyeAvailable: boolean;
  faceAvailable: boolean;
  activeModel: ActiveFusionModel;
  eyePattern: string;
  leftEye: string;
  leftEyePct: number;
  rightEye: string;
  rightEyePct: number;
  bilateralTimer: number;
  unilateralTimer: number;
  droopyTimer: number;
  episodes: number;
  failsafe: FailsafeState;
  recoveryProgress: number;
  fps: number;
  latencyMs: number;
  faces: number;
  darkMode: boolean;
  backendLabel: string;
  hasMesh: boolean;
  bbox: NormalizedBox | null;
  leftEyePos: NormalizedPoint | null;
  rightEyePos: NormalizedPoint | null;
  eyeBox: EyeBoxGeometry | null;
  annotatedFrame: string | null;
  allFaces: TrackedFaceTelemetry[];
}

function coerceStatus(raw: string | undefined): DrowsinessStatus {
  if (
    raw === 'AWAKE' ||
    raw === 'LOW DROWSINESS' ||
    raw === 'HIGH DROWSINESS' ||
    raw === 'SUSPECTED MICROSLEEP' ||
    raw === 'LOOKING AWAY'
  ) {
    return raw;
  }
  return 'AWAKE';
}

function coerceFailsafe(raw: string | undefined): FailsafeState {
  if (
    raw === 'ACTIVE (NORMAL)' ||
    raw === 'FILTERING (TIMER)' ||
    raw === 'BLOCKED (1-MODEL)' ||
    raw === 'PAUSED (LOOKING AWAY)'
  ) {
    return raw;
  }
  return 'ACTIVE (NORMAL)';
}

export function useDrowsinessEngine(
  running: boolean,
  onAlert: (alert: Omit<Alert, 'id' | 'created_at'>) => void
) {
  const [mode, setMode] = useState<EngineMode>('BROWSER_CAM');
  const [cvOverlay, setCvOverlay] = useState(false);
  const [wsConnected, setWsConnected] = useState(false);
  const [backendHealthLabel, setBackendHealthLabel] = useState('CONNECTING');
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [mediaStream, setMediaStream] = useState<MediaStream | null>(null);
  const [liveData, setLiveData] = useState<BackendTelemetryPayload | null>(null);

  // Simulation engine states
  const [scenario, setScenarioState] = useState<SimScenario>('AWAKE');
  const [simCombined, setSimCombined] = useState(5);
  const [simEye, setSimEye] = useState(6);
  const [simFace, setSimFace] = useState(4);
  const [simBilateral, setSimBilateral] = useState(0);
  const [simUnilateral, setSimUnilateral] = useState(0);
  const [simDroopy, setSimDroopy] = useState(0);
  const [simEpisodes, setSimEpisodes] = useState(0);
  const [simRecovery, setSimRecovery] = useState(0);
  const [simFps, setSimFps] = useState(16.0);
  const [simDark, setSimDark] = useState(false);

  const videoElRef = useRef<HTMLVideoElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const inFlightRef = useRef(false);
  const inFlightSinceRef = useRef(0);
  const cvOverlayRef = useRef(cvOverlay);
  cvOverlayRef.current = cvOverlay;

  const sceneRef = useRef<SimScenario>('AWAKE');
  sceneRef.current = scenario;
  const simBilateralRef = useRef(0);
  simBilateralRef.current = simBilateral;
  const episodeWindow = useRef<number[]>([]);
  const episodeFired = useRef(false);
  const inRecovery = useRef(false);
  const lastAlertType = useRef<AlertType | null>(null);
  const onAlertRef = useRef(onAlert);
  onAlertRef.current = onAlert;

  // Probe backend health once & periodically if disconnected
  useEffect(() => {
    let cancelled = false;
    const checkHealth = async () => {
      try {
        const res = await fetch(apiUrl('/api/health'));
        if (!res.ok) return;
        const json = (await res.json()) as { backend?: string; ready?: boolean };
        if (!cancelled && json.backend) {
          setBackendHealthLabel(json.backend);
        }
      } catch {
        if (!cancelled) setBackendHealthLabel('OFFLINE');
      }
    };
    void checkHealth();
    const id = window.setInterval(() => {
      if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
        void checkHealth();
      }
    }, 5000);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, []);

  // Select a simulation scenario (automatically switches to SIMULATION mode)
  const setScenario = useCallback((s: SimScenario) => {
    setScenarioState(s);
    setMode('SIMULATION');
  }, []);

  // Attach/manage browser getUserMedia stream in BROWSER_CAM mode
  const startBrowserCamera = useCallback(async () => {
    setCameraError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError('Browser webcam API unavailable (HTTPS or localhost required).');
      return null;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          frameRate: { ideal: 24, max: 30 },
          facingMode: 'user',
        },
        audio: false,
      });
      setMediaStream(stream);
      return stream;
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to access webcam';
      setCameraError(msg);
      setMediaStream(null);
      return null;
    }
  }, []);

  useEffect(() => {
    if (!running || mode !== 'BROWSER_CAM') {
      setMediaStream((prev) => {
        prev?.getTracks().forEach((t) => t.stop());
        return null;
      });
      return;
    }

    let activeStream: MediaStream | null = null;
    let cancelled = false;

    void (async () => {
      const s = await startBrowserCamera();
      if (cancelled) {
        s?.getTracks().forEach((t) => t.stop());
      } else {
        activeStream = s;
      }
    })();

    return () => {
      cancelled = true;
      activeStream?.getTracks().forEach((t) => t.stop());
      setMediaStream(null);
    };
  }, [running, mode, startBrowserCamera]);

  // WebSocket connection & frame streaming for BROWSER_CAM mode
  useEffect(() => {
    if (!running || mode !== 'BROWSER_CAM') {
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
      if (mode !== 'SERVER_CAM') {
        setWsConnected(false);
      }
      return;
    }

    let disposed = false;
    let reconnectTimer: number | undefined;
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d', { willReadFrequently: false });

    const connect = () => {
      if (disposed) return;
      const socket = new WebSocket(wsUrl('/api/ws/detect'));
      wsRef.current = socket;
      inFlightRef.current = false;

      socket.onopen = () => {
        if (disposed) {
          socket.close();
          return;
        }
        setWsConnected(true);
        socket.send(
          JSON.stringify({
            type: 'config',
            mirror: true,
            annotate: cvOverlayRef.current,
          })
        );
      };

      socket.onmessage = (ev) => {
        inFlightRef.current = false;
        try {
          const data = JSON.parse(String(ev.data)) as BackendTelemetryPayload & { type?: string };
          if (data.type === 'ack' || data.type === 'reset_ack' || data.type === 'pong') {
            if (data.backend) setBackendHealthLabel(data.backend);
            return;
          }
          if (data.backend) setBackendHealthLabel(data.backend);
          setLiveData(data);
        } catch {
          /* ignore malformed packet */
        }
      };

      socket.onerror = () => {
        inFlightRef.current = false;
      };

      socket.onclose = () => {
        inFlightRef.current = false;
        setWsConnected(false);
        if (!disposed) {
          reconnectTimer = window.setTimeout(connect, 1800);
        }
      };
    };

    connect();

    const captureInterval = window.setInterval(() => {
      const ws = wsRef.current;
      const video = videoElRef.current;
      if (!ws || ws.readyState !== WebSocket.OPEN || !video || !ctx) return;
      if (video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0) return;

      const now = performance.now();
      if (inFlightRef.current && now - inFlightSinceRef.current < 1500) {
        return;
      }

      const targetW = 640;
      const targetH = Math.round((video.videoHeight / video.videoWidth) * targetW) || 480;
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      ctx.drawImage(video, 0, 0, targetW, targetH);
      inFlightRef.current = true;
      inFlightSinceRef.current = now;

      canvas.toBlob(
        (blob) => {
          if (!blob || !wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
            inFlightRef.current = false;
            return;
          }
          wsRef.current.send(blob);
        },
        'image/jpeg',
        0.78
      );
    }, TARGET_CAPTURE_INTERVAL_MS);

    return () => {
      disposed = true;
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      window.clearInterval(captureInterval);
      wsRef.current?.close();
      wsRef.current = null;
      inFlightRef.current = false;
      setWsConnected(false);
    };
  }, [running, mode]);

  // Sync cvOverlay config dynamically over open WebSocket
  useEffect(() => {
    const ws = wsRef.current;
    if (mode === 'BROWSER_CAM' && ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: 'config', mirror: true, annotate: cvOverlay }));
    }
  }, [cvOverlay, mode]);

  // WebSocket telemetry subscription for SERVER_CAM mode
  useEffect(() => {
    if (!running || mode !== 'SERVER_CAM') return;

    let disposed = false;
    let reconnectTimer: number | undefined;
    let socket: WebSocket | null = null;
    setCameraError(null);

    const connect = () => {
      if (disposed) return;
      socket = new WebSocket(wsUrl('/api/ws/server-cam'));
      socket.onopen = () => {
        if (!disposed) setWsConnected(true);
      };
      socket.onmessage = (ev) => {
        try {
          const payload = JSON.parse(String(ev.data)) as BackendTelemetryPayload & {
            type?: string;
            message?: string;
          };
          if (payload.type === 'error') {
            setCameraError(payload.message || 'Server camera unavailable.');
            return;
          }
          if (payload.backend) setBackendHealthLabel(payload.backend);
          setLiveData(payload);
        } catch {
          /* ignore */
        }
      };
      socket.onclose = () => {
        setWsConnected(false);
        if (!disposed) {
          reconnectTimer = window.setTimeout(connect, 2000);
        }
      };
    };

    connect();

    return () => {
      disposed = true;
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      socket?.close();
      setWsConnected(false);
    };
  }, [running, mode]);

  // Simulation loop (~16 Hz) active ONLY in SIMULATION mode
  useEffect(() => {
    if (!running || mode !== 'SIMULATION') return;
    const tick = window.setInterval(() => {
      const spec = SCENARIOS[sceneRef.current];
      const ease = 0.14;

      setSimEye((prev) => {
        const next = prev + (spec.eyeScore + (Math.random() - 0.5) * 5 - prev) * ease;
        return Math.min(100, Math.max(0, next));
      });
      setSimFace((prev) => {
        const next = prev + (spec.faceScore + (Math.random() - 0.5) * 5 - prev) * ease;
        return Math.min(100, Math.max(0, next));
      });

      const advance = (t: number, rate: number) =>
        rate === 0 ? Math.max(0, t - 1.2) : Math.min(30, t + rate * 0.06);

      setSimBilateral((t) => advance(t, spec.bilateralRate));
      setSimUnilateral((t) => advance(t, spec.unilateralRate));
      setSimDroopy((t) => advance(t, spec.droopyRate));

      setSimDark(spec.darkMode);
      setSimFps(14.8 + Math.random() * 2.4);
    }, 60);
    return () => window.clearInterval(tick);
  }, [running, mode]);

  // Simulation slow loop (5 Hz)
  useEffect(() => {
    if (!running || mode !== 'SIMULATION') return;
    const tick = window.setInterval(() => {
      const spec = SCENARIOS[sceneRef.current];
      const target = spec.eyeScore * FUSION_EYE_WEIGHT + spec.faceScore * FUSION_FACE_WEIGHT;
      setSimCombined((prev) => {
        const next = prev + (target + (Math.random() - 0.5) * 4 - prev) * 0.2;
        return Math.min(100, Math.max(0, next));
      });

      const now = Date.now();
      episodeWindow.current = episodeWindow.current.filter((t) => now - t < 30_000);
      if (simBilateralRef.current > BILATERAL_THRESHOLD && !episodeFired.current) {
        episodeFired.current = true;
        episodeWindow.current.push(now);
        inRecovery.current = true;
        setSimRecovery(0);
      } else if (simBilateralRef.current < BILATERAL_THRESHOLD * 0.5) {
        episodeFired.current = false;
      }
      setSimEpisodes(Math.min(3, episodeWindow.current.length));

      if (inRecovery.current && sceneRef.current === 'AWAKE') {
        setSimRecovery((p) => {
          const next = Math.min(100, p + 5);
          if (next >= 100) inRecovery.current = false;
          return next;
        });
      }
    }, 200);
    return () => window.clearInterval(tick);
  }, [running, mode]);

  const simStatus: DrowsinessStatus =
    scenario === 'AWAY'
      ? 'LOOKING AWAY'
      : simCombined >= 92
        ? 'SUSPECTED MICROSLEEP'
        : simCombined >= 70
          ? 'HIGH DROWSINESS'
          : simCombined >= 30
            ? 'LOW DROWSINESS'
            : 'AWAKE';

  const simFailsafe: FailsafeState = useMemo(() => {
    if (simStatus === 'LOOKING AWAY') return 'PAUSED (LOOKING AWAY)';
    if (simRecovery > 0 && simRecovery < 100) return 'FILTERING (TIMER)';
    if (simEye > 60 && simFace < 30) return 'BLOCKED (1-MODEL)';
    return 'ACTIVE (NORMAL)';
  }, [simStatus, simRecovery, simEye, simFace]);

  const simPattern = useMemo(() => {
    const l = simEye > 80 ? 'C' : simEye > 35 ? 'D' : 'O';
    const r = simEye > 88 ? 'C' : simEye > 45 ? 'D' : 'O';
    return `${l}${r}`;
  }, [simEye]);

  const state: DrowsinessState = useMemo(() => {
    if (mode === 'SIMULATION') {
      const leftEye = simEye > 80 ? 'CLOSED' : simEye > 35 ? 'DROOPY' : 'OPEN';
      const rightEye = simEye > 88 ? 'CLOSED' : simEye > 45 ? 'DROOPY' : 'OPEN';
      return {
        status: simStatus,
        rawStatus: simStatus,
        combinedScore: simCombined,
        eyeScore: simEye,
        faceScore: simFace,
        eyeAvailable: true,
        faceAvailable: true,
        activeModel: simEye > 50 && simFace < 35 ? 'EYE' : 'BOTH',
        eyePattern: simPattern,
        leftEye,
        leftEyePct: Math.round(leftEye === 'CLOSED' ? simEye : 100 - simEye),
        rightEye,
        rightEyePct: Math.round(rightEye === 'CLOSED' ? simEye : 100 - Math.max(0, simEye - 8)),
        bilateralTimer: simBilateral,
        unilateralTimer: simUnilateral,
        droopyTimer: simDroopy,
        episodes: simEpisodes,
        failsafe: simFailsafe,
        recoveryProgress: simRecovery,
        fps: simFps,
        latencyMs: 12,
        faces: scenario === 'AWAY' ? 0 : 1,
        darkMode: simDark,
        backendLabel: 'SIMULATION',
        hasMesh: scenario !== 'AWAY',
        bbox: scenario === 'AWAY' ? null : { x: 0.31, y: 0.19, w: 0.38, h: 0.62 },
        leftEyePos: scenario === 'AWAY' ? null : { x: 0.42, y: 0.41 },
        rightEyePos: scenario === 'AWAY' ? null : { x: 0.58, y: 0.41 },
        eyeBox: null,
        annotatedFrame: null,
        allFaces: [],
      };
    }

    if (!liveData) {
      return {
        status: 'AWAKE',
        rawStatus: wsConnected ? 'SCANNING FOR FACE' : 'CONNECTING TO AI ENGINE',
        combinedScore: 0,
        eyeScore: 0,
        faceScore: 0,
        eyeAvailable: false,
        faceAvailable: false,
        activeModel: 'NONE',
        eyePattern: '--',
        leftEye: 'NOT_FOUND',
        leftEyePct: 0,
        rightEye: 'NOT_FOUND',
        rightEyePct: 0,
        bilateralTimer: 0,
        unilateralTimer: 0,
        droopyTimer: 0,
        episodes: 0,
        failsafe: 'ACTIVE (NORMAL)',
        recoveryProgress: 0,
        fps: 0,
        latencyMs: 0,
        faces: 0,
        darkMode: false,
        backendLabel: backendHealthLabel,
        hasMesh: false,
        bbox: null,
        leftEyePos: null,
        rightEyePos: null,
        eyeBox: null,
        annotatedFrame: null,
        allFaces: [],
      };
    }

    return {
      status: coerceStatus(liveData.status),
      rawStatus: liveData.rawStatus || liveData.status,
      combinedScore: liveData.combinedScore,
      eyeScore: liveData.eyeScore,
      faceScore: liveData.faceScore,
      eyeAvailable: liveData.eyeAvailable,
      faceAvailable: liveData.faceAvailable,
      activeModel: liveData.activeModel || 'BOTH',
      eyePattern: liveData.eyePattern || '--',
      leftEye: liveData.leftEye || 'NOT_FOUND',
      leftEyePct: liveData.leftEyePct ?? 0,
      rightEye: liveData.rightEye || 'NOT_FOUND',
      rightEyePct: liveData.rightEyePct ?? 0,
      bilateralTimer: liveData.bilateralTimer ?? 0,
      unilateralTimer: liveData.unilateralTimer ?? 0,
      droopyTimer: liveData.droopyTimer ?? 0,
      episodes: liveData.episodes ?? 0,
      failsafe: coerceFailsafe(liveData.failsafe),
      recoveryProgress: liveData.recoveryProgress ?? 0,
      fps: liveData.fps ?? 0,
      latencyMs: liveData.latencyMs ?? 0,
      faces: liveData.faces ?? 0,
      darkMode: Boolean(liveData.darkMode),
      backendLabel: liveData.backend || backendHealthLabel,
      hasMesh: Boolean(liveData.hasMesh),
      bbox: liveData.bbox ?? null,
      leftEyePos: liveData.leftEyePos ?? null,
      rightEyePos: liveData.rightEyePos ?? null,
      eyeBox: liveData.eyeBox ?? null,
      annotatedFrame: liveData.annotatedFrame ?? null,
      allFaces: liveData.allFaces ?? [],
    };
  }, [
    mode,
    simStatus,
    simCombined,
    simEye,
    simFace,
    simPattern,
    simBilateral,
    simUnilateral,
    simDroopy,
    simEpisodes,
    simFailsafe,
    simRecovery,
    simFps,
    scenario,
    simDark,
    liveData,
    wsConnected,
    backendHealthLabel,
  ]);

  // Unified alert firing for both live AI detections and simulation
  useEffect(() => {
    if (!running) return;
    if (state.status === 'SUSPECTED MICROSLEEP' && lastAlertType.current !== 'SUSPECTED MICROSLEEP') {
      lastAlertType.current = 'SUSPECTED MICROSLEEP';
      const dur = Math.max(state.bilateralTimer, 2.5);
      onAlertRef.current({
        type: 'SUSPECTED MICROSLEEP',
        score: Math.max(state.combinedScore, 85),
        duration_seconds: dur,
      });
    } else if (
      state.status === 'HIGH DROWSINESS' &&
      lastAlertType.current !== 'HIGH DROWSINESS' &&
      lastAlertType.current !== 'SUSPECTED MICROSLEEP'
    ) {
      lastAlertType.current = 'HIGH DROWSINESS';
      const dur = Math.max(state.bilateralTimer, state.unilateralTimer, state.droopyTimer, 0.9);
      onAlertRef.current({
        type: 'HIGH DROWSINESS',
        score: Math.max(state.combinedScore, 65),
        duration_seconds: dur,
      });
    } else if (state.status === 'AWAKE') {
      lastAlertType.current = null;
    }
  }, [
    running,
    state.status,
    state.combinedScore,
    state.bilateralTimer,
    state.unilateralTimer,
    state.droopyTimer,
  ]);

  const connected = mode === 'SIMULATION' ? running : running && wsConnected;

  return {
    state,
    mode,
    setMode,
    connected,
    cvOverlay,
    setCvOverlay,
    cameraError,
    retryCamera: startBrowserCamera,
    mediaStream,
    videoElRef,
    scenario,
    setScenario,
  };
}
