export type AlertType = 'HIGH DROWSINESS' | 'SUSPECTED MICROSLEEP';

export interface Alert {
  id: string;
  type: AlertType;
  score: number;
  duration_seconds: number;
  created_at: string;
}

export type EngineMode = 'BROWSER_CAM' | 'SERVER_CAM' | 'SIMULATION';

export type ActiveFusionModel = 'BOTH' | 'EYE' | 'FACE' | 'NONE';

export interface NormalizedBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface NormalizedPoint {
  x: number;
  y: number;
}

export interface EyeBoxGeometry {
  w: number;
  h: number;
  angle: number;
}

export interface TrackedFaceTelemetry {
  id: number;
  status: string;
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
  failsafe: string;
  recoveryProgress: number;
  hasMesh: boolean;
  bbox: NormalizedBox | null;
  leftEyePos: NormalizedPoint | null;
  rightEyePos: NormalizedPoint | null;
  eyeBox: EyeBoxGeometry | null;
}

export interface BackendTelemetryPayload extends TrackedFaceTelemetry {
  fps: number;
  latencyMs?: number;
  faces: number;
  darkMode: boolean;
  brightness?: number;
  backend?: string;
  annotatedFrame?: string;
  allFaces?: TrackedFaceTelemetry[];
}
