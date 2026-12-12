import { scheduleOnRN } from 'react-native-worklets';
import type { Frame } from 'react-native-vision-camera';
import type { TensorflowModel } from 'react-native-fast-tflite';
import {
  ALARM_TRIGGER_TIME,
  BRIGHTNESS_DARK_T,
  CLOSED_THRESHOLD_DARK,
  CLOSED_THRESHOLD_NORMAL,
  DARK_GAMMA,
  EYE_INPUT_SIZE,
  EYE_MIN_EDGE_DARK,
  EYE_MIN_EDGE_NORMAL,
  EYE_MIN_STD_DARK,
  EYE_MIN_STD_NORMAL,
  MIN_FRAME_INTERVAL_MS,
  OPEN_THRESHOLD_DARK,
  OPEN_THRESHOLD_NORMAL,
  RESIZER_HEIGHT,
  RESIZER_WIDTH,
  SMOOTHING_ALPHA,
  UI_THROTTLE_MS,
} from '../constants';
import {
  createMonitorState,
  EyeState,
  markFaceLost,
  MonitorState,
  updateMonitor,
} from '../logic/drowsiness';
import {
  blurCropInPlace,
  buildEyeCrop,
  buildGammaLut,
  computeEyeGeometry,
  eyePositionValid,
  Point,
  Rect,
} from './eyeCrop';

export interface UiPayload {
  level: number;
  alarm: boolean;
  drowsyPct: number;
  leftState: string;
  rightState: string;
  leftProb: number;
  rightProb: number;
  bilateral: number;
  faceFound: boolean;
  dark: boolean;
  fps: number;
  backend: string;
  lookingAway: boolean;
  /** Last raw (un-normalized) model P(open) per eye, NaN if the eye was not scored this frame. */
  leftRaw: number;
  rightRaw: number;
  calibrated: boolean;
  triggerDelaySec: number;
}

export interface EyeCalib {
  open: number;
  closed: number;
}

/** Per-user, per-eye calibration; null on one eye excludes that eye (e.g. lens glare). */
export interface Calib {
  left: EyeCalib | null;
  right: EyeCalib | null;
}

export interface FaceDetectorLike {
  detectFaces(frame: Frame): any[] | null;
}

export interface ResizedFrameLike {
  getPixelBuffer(): ArrayBuffer | Uint8Array;
  dispose(): void;
}

export interface ResizerLike {
  resize(frame: Frame): ResizedFrameLike | null;
}

interface PipelineState {
  session: number;
  monitor: MonitorState;
  firstRawTs: number | null;
  lastProcRawTs: number | null;
  lastUiRawTs: number | null;
  /** Divisor converting raw Frame timestamps to seconds (0 = not yet detected). */
  unitDiv: number;
  prevAlarm: boolean;
  prevWarning: boolean;
  gammaLut: Uint8Array | null;
  cropL: Float32Array;
  cropR: Float32Array;
  blurScratch: Float32Array;
  gray: Float64Array;
  fpsEma: number;
}

function getPipelineState(session: number): PipelineState {
  'worklet';
  const g = globalThis as any;
  let S: PipelineState | null = g.__drowsyPipeline as PipelineState | null;
  if (S == null || S.session !== session) {
    S = {
      session,
      monitor: createMonitorState(),
      firstRawTs: null,
      lastProcRawTs: null,
      lastUiRawTs: null,
      unitDiv: 0,
      prevAlarm: false,
      prevWarning: false,
      gammaLut: null,
      cropL: new Float32Array(EYE_INPUT_SIZE * EYE_INPUT_SIZE * 3),
      cropR: new Float32Array(EYE_INPUT_SIZE * EYE_INPUT_SIZE * 3),
      blurScratch: new Float32Array(EYE_INPUT_SIZE * EYE_INPUT_SIZE * 3),
      gray: new Float64Array(EYE_INPUT_SIZE * EYE_INPUT_SIZE),
      fpsEma: 0,
    };
    g.__drowsyPipeline = S;
  }
  return S;
}

function runEyeModel(model: TensorflowModel, input: Float32Array): number {
  'worklet';
  const outputs = model.runSync([input.buffer as ArrayBuffer]);
  if (outputs == null || outputs.length === 0) {
    return NaN;
  }
  const out = new Float32Array(outputs[0] as ArrayBuffer);
  return out[0];
}

interface FaceLike {
  landmarks?: {
    LEFT_EYE?: Point;
    RIGHT_EYE?: Point;
  } | null;
  contours?: {
    LEFT_EYE?: Point[];
    RIGHT_EYE?: Point[];
  } | null;
  bounds?: any;
  frameWidth: number;
  frameHeight: number;
}

function eyeCenterFrom(
  contours: FaceLike['contours'],
  landmarks: FaceLike['landmarks'],
  side: 'LEFT_EYE' | 'RIGHT_EYE',
): Point | null {
  'worklet';
  const contour = contours?.[side];
  if (contour != null && contour.length >= 6) {
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < contour.length; i += 1) {
      const p = contour[i];
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    return { x: (minX + maxX) * 0.5, y: (minY + maxY) * 0.5 };
  }
  return landmarks?.[side] ?? null;
}

function measureRoiBrightness(
  pixels: Uint8Array,
  bufW: number,
  bufH: number,
  roi: Rect | null,
): number {
  'worklet';
  const x0 = roi == null ? Math.floor(bufW * 0.2) : Math.max(0, Math.floor(roi.x));
  const y0 = roi == null ? Math.floor(bufH * 0.2) : Math.max(0, Math.floor(roi.y));
  const x1 = roi == null ? Math.ceil(bufW * 0.8) : Math.min(bufW, Math.ceil(roi.x + roi.width));
  const y1 = roi == null ? Math.ceil(bufH * 0.8) : Math.min(bufH, Math.ceil(roi.y + roi.height));
  let sum = 0;
  let samples = 0;
  for (let y = y0; y < y1; y += 4) {
    const row = y * bufW * 3;
    for (let x = x0; x < x1; x += 4) {
      const i = row + x * 3;
      sum += 0.299 * pixels[i] + 0.587 * pixels[i + 1] + 0.114 * pixels[i + 2];
      samples += 1;
    }
  }
  return samples > 0 ? sum / samples : 128;
}

function rectOf(bounds: any): Rect {
  'worklet';
  const b = bounds ?? {};
  const x = b.x ?? b.minX ?? 0;
  const y = b.y ?? b.minY ?? 0;
  const w = b.width ?? (b.maxX ?? 0) - x;
  const h = b.height ?? (b.maxY ?? 0) - y;
  return { x, y, width: w, height: h };
}

function pickMainFace(faces: any[] | null): FaceLike | null {
  'worklet';
  if (faces == null) {
    return null;
  }
  let best: FaceLike | null = null;
  let bestArea = 0;
  for (const f of faces) {
    const face = f as FaceLike;
    const lm = face?.landmarks;
    if (lm?.LEFT_EYE == null || lm?.RIGHT_EYE == null) {
      continue;
    }
    const r = rectOf(face.bounds);
    const area = r.width * r.height;
    if (area > bestArea) {
      bestArea = area;
      best = face;
    }
  }
  return best;
}

/**
 * The full per-frame pipeline. `onUi` / `onAlarmStart` / `onAlarmStop` are
 * plain JS-thread callbacks; they are invoked through Worklets.runOnJS.
 */
export function processFrame(
  frame: Frame,
  faceDetector: FaceDetectorLike,
  resizer: ResizerLike,
  model: TensorflowModel,
  session: number,
  backend: string,
  calib: Calib | null,
  triggerDelaySec: number,
  onUi: (payload: UiPayload) => void,
  onAlarmStart: () => void,
  onAlarmStop: () => void,
  onWarningStart: () => void,
  onWarningStop: () => void,
): void {
  'worklet';
  const rawTs = frame.timestamp;
  const S = getPipelineState(session);

  if (S.firstRawTs == null) {
    S.firstRawTs = rawTs;
  }
  if (S.unitDiv === 0) {
    // Detect the timestamp scale from the first frame interval.
    if (S.lastProcRawTs == null) {
      S.lastProcRawTs = rawTs;
    } else {
      const d = rawTs - (S.lastProcRawTs as number);
      if (d > 1e6) {
        S.unitDiv = 1e9;
      } else if (d > 5000) {
        S.unitDiv = 1e6;
      } else if (d > 5) {
        S.unitDiv = 1e3;
      } else {
        S.unitDiv = 1;
      }
    }
  }
  if (S.unitDiv === 0) {
    // Need one more frame to establish the time scale.
    frame.dispose();
    return;
  }

  const toSec = (raw: number): number => (raw - (S.firstRawTs as number)) / S.unitDiv;
  const dtMs = (rawTs - (S.lastProcRawTs as number)) / S.unitDiv * 1000;
  if (dtMs > 0 && dtMs < MIN_FRAME_INTERVAL_MS) {
    frame.dispose();
    return;
  }
  if (dtMs > 0) {
    const inst = 1000 / dtMs;
    S.fpsEma = S.fpsEma > 0 ? 0.85 * S.fpsEma + 0.15 * inst : inst;
  }
  S.lastProcRawTs = rawTs;
  const nowSec = toSec(rawTs);

  // 1. Face + eye landmarks (native ML Kit) + 2. RGB buffer (native GPU conversion).
  const isMirrored = frame.isMirrored;
  let faces: any[] | null = null;
  let resized: ResizedFrameLike | null = null;
  try {
    faces = faceDetector.detectFaces(frame);
    resized = resizer.resize(frame);
  } finally {
    frame.dispose();
  }
  if (resized == null) {
    return;
  }

  let dark = false;
  const m = S.monitor;
  let leftState: EyeState = 'NOT_FOUND';
  let rightState: EyeState = 'NOT_FOUND';
  const rawOut: [number, number] = [NaN, NaN];

  try {
    const pixels = new Uint8Array(resized.getPixelBuffer() as ArrayBuffer);

    const face = pickMainFace(faces);
    const contours = face != null ? face.contours : null;
    const landmarks = face != null ? face.landmarks : null;
    const leftEyePt = face != null ? eyeCenterFrom(contours, landmarks, 'LEFT_EYE') : null;
    const rightEyePt = face != null ? eyeCenterFrom(contours, landmarks, 'RIGHT_EYE') : null;

    if (face != null && leftEyePt != null && rightEyePt != null) {
      const geom = computeEyeGeometry(
        leftEyePt,
        rightEyePt,
        rectOf(face.bounds),
        face.frameWidth,
        face.frameHeight,
        RESIZER_WIDTH,
        RESIZER_HEIGHT,
        isMirrored,
      );

      // 3. Brightness / dark mode measured on the detected face ROI (not dark background walls).
      const brightness = measureRoiBrightness(pixels, RESIZER_WIDTH, RESIZER_HEIGHT, geom.faceBox);
      dark = brightness < BRIGHTNESS_DARK_T;
      if (dark && S.gammaLut == null) {
        S.gammaLut = buildGammaLut(DARK_GAMMA);
      } else if (!dark) {
        S.gammaLut = null;
      }

      // With a calibration, model output is rescaled to 0..1 for this user, so the
      // normal thresholds apply regardless of lighting.
      const openT = calib != null ? OPEN_THRESHOLD_NORMAL : dark ? OPEN_THRESHOLD_DARK : OPEN_THRESHOLD_NORMAL;
      const closedT = calib != null ? CLOSED_THRESHOLD_NORMAL : dark ? CLOSED_THRESHOLD_DARK : CLOSED_THRESHOLD_NORMAL;
      const minStd = dark ? EYE_MIN_STD_DARK : EYE_MIN_STD_NORMAL;
      const minEdge = dark ? EYE_MIN_EDGE_DARK : EYE_MIN_EDGE_NORMAL;

      const centers: Point[] = [geom.left, geom.right];
      const crops: Float32Array[] = [S.cropL, S.cropR];
      const valid: [boolean, boolean] = [false, false];

      for (let i = 0; i < 2; i += 1) {
        const eyeCalib = calib != null ? (i === 0 ? calib.left : calib.right) : null;
        if (calib != null && eyeCalib == null) {
          // This eye had no open/closed separation during calibration (e.g. lens glare); exclude it.
          continue;
        }
        const c = centers[i];
        if (!eyePositionValid(c.x, c.y, RESIZER_WIDTH, RESIZER_HEIGHT, geom.faceBox, geom.eyeDist)) {
          continue;
        }
        const stats = buildEyeCrop(
          pixels,
          RESIZER_WIDTH,
          RESIZER_HEIGHT,
          c.x,
          c.y,
          geom.angleDeg,
          geom.cropSize,
          S.gammaLut,
          crops[i],
          S.gray,
        );
        if (stats.std < minStd || stats.edge < minEdge) {
          // Too dark / blurred / occluded - do not trust the crop.
          continue;
        }
        if (dark) {
          blurCropInPlace(crops[i], S.blurScratch);
        }
        const raw = runEyeModel(model, crops[i]);
        if (Number.isNaN(raw)) {
          m.smoothPreds[i] = 0.5;
          continue;
        }
        valid[i] = true;
        rawOut[i] = raw;
        let used = raw;
        if (eyeCalib != null) {
          const gap = eyeCalib.open - eyeCalib.closed;
          used = gap > 1e-3 ? (raw - eyeCalib.closed) / gap : raw;
          used = used < 0 ? 0 : used > 1 ? 1 : used;
        }
        m.smoothPreds[i] = SMOOTHING_ALPHA * used + (1 - SMOOTHING_ALPHA) * m.smoothPreds[i];
        const p = m.smoothPreds[i];
        const state: EyeState = p >= openT ? 'OPEN' : p <= closedT ? 'CLOSED' : 'DROOPY';
        if (i === 0) {
          leftState = state;
        } else {
          rightState = state;
        }
      }

      updateMonitor(m, leftState, rightState, valid, geom.lookingAway, nowSec, triggerDelaySec, 0);
    } else {
      markFaceLost(m, nowSec);
    }
  } finally {
    resized.dispose();
  }

  // 6b. Alarm & High-Drowsiness warning edges -> JS thread.
  const warningActive = !m.alarmActive && m.level === 2;
  if (m.alarmActive && !S.prevAlarm) {
    scheduleOnRN(onAlarmStart);
  } else if (!m.alarmActive && S.prevAlarm) {
    scheduleOnRN(onAlarmStop);
  }
  S.prevAlarm = m.alarmActive;

  if (warningActive && !S.prevWarning) {
    scheduleOnRN(onWarningStart);
  } else if (!warningActive && S.prevWarning) {
    scheduleOnRN(onWarningStop);
  }
  S.prevWarning = warningActive;

  // 7. Throttled UI update.
  const uiDtMs = S.lastUiRawTs == null ? Infinity : (rawTs - S.lastUiRawTs) / S.unitDiv * 1000;
  if (uiDtMs >= UI_THROTTLE_MS) {
    S.lastUiRawTs = rawTs;
    const payload: UiPayload = {
      level: m.level,
      alarm: m.alarmActive,
      drowsyPct: Math.round(m.combined * 100),
      leftState,
      rightState,
      leftProb: m.smoothPreds[0],
      rightProb: m.smoothPreds[1],
      bilateral: m.bilateralDur,
      faceFound: m.faceFound,
      dark,
      fps: S.fpsEma,
      backend,
      lookingAway: m.lookingAway,
      leftRaw: rawOut[0],
      rightRaw: rawOut[1],
      calibrated: calib != null,
      triggerDelaySec,
    };
    scheduleOnRN(onUi, payload);
  }
}

/** Human-readable status for a level (0..3). */
export function statusForLevel(level: number, alarm: boolean): string {
  switch (level) {
    case 3:
      return alarm ? 'ASLEEP - WAKE UP' : 'SUSPECTED MICROSLEEP';
    case 2:
      return 'HIGH DROWSINESS';
    case 1:
      return 'LOW DROWSINESS';
    default:
      return 'AWAKE';
  }
}

export { ALARM_TRIGGER_TIME };
