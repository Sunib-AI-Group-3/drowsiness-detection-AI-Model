import { useEffect, useMemo, useRef, useState } from 'react';
import type { Alert, AlertType } from '@/types';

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
const FUSION_EYE_WEIGHT = 0.6;
const FUSION_FACE_WEIGHT = 0.4;

export interface DrowsinessState {
  status: DrowsinessStatus;
  combinedScore: number;
  eyeScore: number;
  faceScore: number;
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
  faces: number;
  darkMode: boolean;
}

export function useDrowsinessEngine(
  running: boolean,
  onAlert: (alert: Omit<Alert, 'id' | 'created_at'>) => void
) {
  const [scenario, setScenario] = useState<SimScenario>('AWAKE');
  const [combinedScore, setCombinedScore] = useState(5);
  const [eyeScore, setEyeScore] = useState(6);
  const [faceScore, setFaceScore] = useState(4);
  const [bilateralTimer, setBilateralTimer] = useState(0);
  const [unilateralTimer, setUnilateralTimer] = useState(0);
  const [droopyTimer, setDroopyTimer] = useState(0);
  const [episodes, setEpisodes] = useState(0);
  const [recoveryProgress, setRecoveryProgress] = useState(0);
  const [fps, setFps] = useState(16.0);
  const [darkMode, setDarkMode] = useState(false);

  const sceneRef = useRef<SimScenario>('AWAKE');
  sceneRef.current = scenario;
  const bilateralRef = useRef(0);
  bilateralRef.current = bilateralTimer;
  const episodeWindow = useRef<number[]>([]);
  const episodeFired = useRef(false);
  const inRecovery = useRef(false);
  const lastAlertType = useRef<AlertType | null>(null);

  // Fast loop (~16 Hz): smooth telemetry toward the active scenario targets
  useEffect(() => {
    if (!running) return;
    const tick = window.setInterval(() => {
      const spec = SCENARIOS[sceneRef.current];
      const ease = 0.14;

      setEyeScore((prev) => {
        const next = prev + (spec.eyeScore + (Math.random() - 0.5) * 5 - prev) * ease;
        return Math.min(100, Math.max(0, next));
      });
      setFaceScore((prev) => {
        const next = prev + (spec.faceScore + (Math.random() - 0.5) * 5 - prev) * ease;
        return Math.min(100, Math.max(0, next));
      });

      const advance = (t: number, rate: number) =>
        rate === 0 ? Math.max(0, t - 1.2) : Math.min(30, t + rate * 0.06);

      setBilateralTimer((t) => advance(t, spec.bilateralRate));
      setUnilateralTimer((t) => advance(t, spec.unilateralRate));
      setDroopyTimer((t) => advance(t, spec.droopyRate));

      setDarkMode(spec.darkMode);
      setFps(14.5 + Math.random() * 3);
    }, 60);
    return () => window.clearInterval(tick);
  }, [running]);

  // Slow loop (5 Hz): fusion score, episode window, recovery ramp
  useEffect(() => {
    if (!running) return;
    const tick = window.setInterval(() => {
      const spec = SCENARIOS[sceneRef.current];
      const target = spec.eyeScore * FUSION_EYE_WEIGHT + spec.faceScore * FUSION_FACE_WEIGHT;
      setCombinedScore((prev) => {
        const next = prev + (target + (Math.random() - 0.5) * 4 - prev) * 0.2;
        return Math.min(100, Math.max(0, next));
      });

      const now = Date.now();
      episodeWindow.current = episodeWindow.current.filter((t) => now - t < 30_000);
      if (bilateralRef.current > BILATERAL_THRESHOLD && !episodeFired.current) {
        episodeFired.current = true;
        episodeWindow.current.push(now);
        inRecovery.current = true;
        setRecoveryProgress(0);
      } else if (bilateralRef.current < BILATERAL_THRESHOLD * 0.5) {
        episodeFired.current = false;
      }
      setEpisodes(Math.min(3, episodeWindow.current.length));

      if (inRecovery.current && sceneRef.current === 'AWAKE') {
        setRecoveryProgress((p) => {
          const next = Math.min(100, p + 5);
          if (next >= 100) inRecovery.current = false;
          return next;
        });
      }
    }, 200);
    return () => window.clearInterval(tick);
  }, [running]);

  // Fire alerts when the fused score crosses the gates (deduped per episode)
  const scoreRef = useRef(combinedScore);
  scoreRef.current = combinedScore;
  const onAlertRef = useRef(onAlert);
  onAlertRef.current = onAlert;

  useEffect(() => {
    if (!running) return;
    const tick = window.setInterval(() => {
      const s = scoreRef.current;
      if (s >= 92 && lastAlertType.current !== 'SUSPECTED MICROSLEEP') {
        lastAlertType.current = 'SUSPECTED MICROSLEEP';
        onAlertRef.current({ type: 'SUSPECTED MICROSLEEP', score: s, duration_seconds: bilateralRef.current });
      } else if (s >= 70 && s < 92 && lastAlertType.current !== 'HIGH DROWSINESS') {
        lastAlertType.current = 'HIGH DROWSINESS';
        onAlertRef.current({ type: 'HIGH DROWSINESS', score: s, duration_seconds: droopyRef.current });
      } else if (s < 40) {
        lastAlertType.current = null;
      }
    }, 300);
    return () => window.clearInterval(tick);
  }, [running]);

  const droopyRef = useRef(0);
  droopyRef.current = droopyTimer;

  const status: DrowsinessStatus =
    scenario === 'AWAY'
      ? 'LOOKING AWAY'
      : combinedScore >= 92
        ? 'SUSPECTED MICROSLEEP'
        : combinedScore >= 70
          ? 'HIGH DROWSINESS'
          : combinedScore >= 30
            ? 'LOW DROWSINESS'
            : 'AWAKE';

  const failsafe: FailsafeState = useMemo(() => {
    if (status === 'LOOKING AWAY') return 'PAUSED (LOOKING AWAY)';
    if (recoveryProgress > 0 && recoveryProgress < 100) return 'FILTERING (TIMER)';
    if (eyeScore > 60 && faceScore < 30) return 'BLOCKED (1-MODEL)';
    return 'ACTIVE (NORMAL)';
  }, [status, recoveryProgress, eyeScore, faceScore]);

  const eyePattern = useMemo(() => {
    const l = eyeScore > 80 ? 'C' : eyeScore > 35 ? 'D' : 'O';
    const r = eyeScore > 88 ? 'C' : eyeScore > 45 ? 'D' : 'O';
    return `${l}${r}`;
  }, [eyeScore]);

  const leftEye = eyeScore > 80 ? 'CLOSED' : eyeScore > 35 ? 'DROOPY' : 'OPEN';
  const rightEye = eyeScore > 88 ? 'CLOSED' : eyeScore > 45 ? 'DROOPY' : 'OPEN';

  const state: DrowsinessState = {
    status,
    combinedScore,
    eyeScore,
    faceScore,
    eyePattern,
    leftEye,
    leftEyePct: Math.round(100 - eyeScore),
    rightEye,
    rightEyePct: Math.round(100 - Math.max(0, eyeScore - 8)),
    bilateralTimer,
    unilateralTimer,
    droopyTimer,
    episodes,
    failsafe,
    recoveryProgress,
    fps,
    faces: scenario === 'AWAY' ? 0 : 1,
    darkMode,
  };

  return { state, scenario, setScenario };
}
