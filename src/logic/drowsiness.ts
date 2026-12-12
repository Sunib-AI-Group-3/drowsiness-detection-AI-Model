'worklet';

import {
  ABNORMAL_LIMIT,
  ALARM_STOP_RECOVERY,
  ALARM_TRIGGER_TIME,
  BILATERAL_HIGH,
  BILATERAL_WARNING,
  DROOPY_HIGH,
  DROOPY_WARNING,
  EVENT_WINDOW,
  FACE_LOST_RESET_TIME,
  HIGH_DROWSY_T,
  LOW_DROWSY_T,
  RECOVERY_TIME,
  SCORE_HIGH_TIME,
  SCORE_WARNING_TIME,
  UNILATERAL_HIGH,
  UNILATERAL_WARNING,
} from '../constants';

export type EyeState = 'OPEN' | 'DROOPY' | 'CLOSED' | 'NOT_FOUND';
export type Level = 0 | 1 | 2 | 3;

export interface MonitorState {
  /** Smoothed P(open) per eye [left, right]. */
  smoothPreds: [number, number];
  /** Mean drowsiness of valid eyes = 1 - P(open), null when no valid eye. */
  eyeDrowsiness: number | null;
  /** Combined drowsiness score (eye-only path: equals eyeDrowsiness, else 0). */
  combined: number;

  bilateralStart: number | null;
  bilateralDur: number;
  unilateralStart: number | null;
  unilateralDur: number;
  droopyStart: number | null;
  droopyDur: number;
  scoreLowStart: number | null;
  scoreLowDur: number;
  scoreHighStart: number | null;
  scoreHighDur: number;
  recoveryStart: number | null;
  recoveryDur: number;

  /** Timestamps (s) of finished abnormal eye events, pruned to EVENT_WINDOW. */
  abnormalEvents: number[];

  alarmActive: boolean;
  alarmRecoveryStart: number | null;
  alarmRecoveryDur: number;

  level: Level;
  lookingAway: boolean;
  eyePattern: string;
  faceFound: boolean;
  faceLostStart: number | null;
}

export function createMonitorState(): MonitorState {
  'worklet';
  return {
    smoothPreds: [0.5, 0.5],
    eyeDrowsiness: null,
    combined: 0,
    bilateralStart: null,
    bilateralDur: 0,
    unilateralStart: null,
    unilateralDur: 0,
    droopyStart: null,
    droopyDur: 0,
    scoreLowStart: null,
    scoreLowDur: 0,
    scoreHighStart: null,
    scoreHighDur: 0,
    recoveryStart: null,
    recoveryDur: 0,
    abnormalEvents: [],
    alarmActive: false,
    alarmRecoveryStart: null,
    alarmRecoveryDur: 0,
    level: 0,
    lookingAway: false,
    eyePattern: '??',
    faceFound: false,
    faceLostStart: null,
  };
}

export function resetMonitor(S: MonitorState): void {
  'worklet';
  const fresh = createMonitorState();
  Object.assign(S, fresh);
}

function resetScoreTimers(S: MonitorState): void {
  'worklet';
  S.scoreLowStart = null;
  S.scoreHighStart = null;
  S.scoreLowDur = 0;
  S.scoreHighDur = 0;
}

function pauseAllTimers(S: MonitorState): void {
  'worklet';
  S.bilateralStart = null;
  S.unilateralStart = null;
  S.droopyStart = null;
  S.recoveryStart = null;
  S.alarmRecoveryStart = null;
  resetScoreTimers(S);
  S.bilateralDur = 0;
  S.unilateralDur = 0;
  S.droopyDur = 0;
  S.recoveryDur = 0;
  S.alarmRecoveryDur = 0;
}

const PATTERN_CODE: Record<EyeState, string> = {
  OPEN: 'O',
  DROOPY: 'D',
  CLOSED: 'C',
  NOT_FOUND: '?',
};

export function eyePatternOf(left: EyeState, right: EyeState): string {
  'worklet';
  return PATTERN_CODE[left] + PATTERN_CODE[right];
}

/**
 * One update per processed frame. `now` is seconds from a monotonic clock
 * (frame timestamp). Faithful port of PersonMonitor.update(), with the alarm
 * latch added for the mobile app.
 */
export function updateMonitor(
  S: MonitorState,
  left: EyeState,
  right: EyeState,
  eyeValid: [boolean, boolean],
  lookingAway: boolean,
  now: number,
  alarmTriggerTime: number = ALARM_TRIGGER_TIME,
  alarmStopRecovery: number = ALARM_STOP_RECOVERY,
): void {
  'worklet';
  S.faceFound = true;
  S.faceLostStart = null;
  S.eyePattern = eyePatternOf(left, right);

  if (lookingAway) {
    // Desktop `_pause_for_looking_away`: freeze everything, keep the level.
    S.lookingAway = true;
    pauseAllTimers(S);
    return;
  }
  S.lookingAway = false;

  const drowsy: number[] = [];
  if (eyeValid[0]) {
    drowsy.push(1 - S.smoothPreds[0]);
  }
  if (eyeValid[1]) {
    drowsy.push(1 - S.smoothPreds[1]);
  }
  S.eyeDrowsiness = drowsy.length > 0 ? drowsy.reduce((a, b) => a + b, 0) / drowsy.length : null;

  // Eye-only combined score (desktop: active model = EYE).
  S.combined = S.eyeDrowsiness ?? 0;

  if (left === 'NOT_FOUND' && right === 'NOT_FOUND') {
    S.recoveryStart = null;
    S.recoveryDur = 0;
    resetScoreTimers(S);
    return;
  }

  const leftClosed = left === 'CLOSED';
  const rightClosed = right === 'CLOSED';
  // If one eye is temporarily occluded/NOT_FOUND (e.g. glasses glare or head tilt),
  // rely on the visible eye rather than blocking alarm trigger/stop completely.
  const isBilateral =
    (leftClosed && rightClosed) ||
    (leftClosed && right === 'NOT_FOUND') ||
    (rightClosed && left === 'NOT_FOUND');
  const isUnilateral =
    (leftClosed && right !== 'CLOSED' && right !== 'NOT_FOUND') ||
    (rightClosed && left !== 'CLOSED' && left !== 'NOT_FOUND');
  const isDroopy = (left === 'DROOPY' || right === 'DROOPY') && !leftClosed && !rightClosed;
  const bothOpen =
    (left === 'OPEN' && right === 'OPEN') ||
    (left === 'OPEN' && right === 'NOT_FOUND') ||
    (right === 'OPEN' && left === 'NOT_FOUND');

  if (isBilateral) {
    if (S.bilateralStart == null) {
      S.bilateralStart = now;
    }
    S.bilateralDur = now - S.bilateralStart;
  } else {
    S.bilateralStart = null;
    S.bilateralDur = 0;
  }

  if (isUnilateral) {
    if (S.unilateralStart == null) {
      S.unilateralStart = now;
    }
    S.unilateralDur = now - S.unilateralStart;
  } else {
    if (S.unilateralStart != null && now - S.unilateralStart >= UNILATERAL_WARNING) {
      S.abnormalEvents.push(now);
    }
    S.unilateralStart = null;
    S.unilateralDur = 0;
  }

  if (isDroopy) {
    if (S.droopyStart == null) {
      S.droopyStart = now;
    }
    S.droopyDur = now - S.droopyStart;
  } else {
    if (S.droopyStart != null && now - S.droopyStart >= DROOPY_WARNING) {
      S.abnormalEvents.push(now);
    }
    S.droopyStart = null;
    S.droopyDur = 0;
  }

  while (S.abnormalEvents.length > 0 && now - S.abnormalEvents[0] > EVENT_WINDOW) {
    S.abnormalEvents.shift();
  }

  if (S.combined >= HIGH_DROWSY_T) {
    if (S.scoreHighStart == null) {
      S.scoreHighStart = now;
    }
    S.scoreHighDur = now - S.scoreHighStart;
  } else {
    S.scoreHighStart = null;
    S.scoreHighDur = 0;
  }

  if (S.combined >= LOW_DROWSY_T) {
    if (S.scoreLowStart == null) {
      S.scoreLowStart = now;
    }
    S.scoreLowDur = now - S.scoreLowStart;
  } else {
    S.scoreLowStart = null;
    S.scoreLowDur = 0;
  }

  let newLevel: Level = 0;
  if (isBilateral && S.bilateralDur >= alarmTriggerTime) {
    newLevel = 3;
  } else if (
    S.bilateralDur >= BILATERAL_HIGH ||
    S.unilateralDur >= UNILATERAL_HIGH ||
    S.droopyDur >= DROOPY_HIGH ||
    S.scoreHighDur >= SCORE_HIGH_TIME
  ) {
    newLevel = 2;
  } else if (
    S.bilateralDur >= BILATERAL_WARNING ||
    S.unilateralDur >= UNILATERAL_WARNING ||
    S.droopyDur >= DROOPY_WARNING ||
    S.abnormalEvents.length >= ABNORMAL_LIMIT ||
    S.scoreLowDur >= SCORE_WARNING_TIME
  ) {
    newLevel = 1;
  }

  if (bothOpen && S.combined < LOW_DROWSY_T) {
    if (S.recoveryStart == null) {
      S.recoveryStart = now;
    }
    S.recoveryDur = now - S.recoveryStart;
    if (S.recoveryDur >= RECOVERY_TIME || (alarmStopRecovery <= 0 && S.alarmActive)) {
      S.level = 0;
      S.abnormalEvents.length = 0;
      S.bilateralStart = null;
      S.unilateralStart = null;
      S.droopyStart = null;
      resetScoreTimers(S);
      S.bilateralDur = 0;
      S.unilateralDur = 0;
      S.droopyDur = 0;
    }
  } else {
    S.recoveryStart = null;
    S.recoveryDur = 0;
    if (newLevel > S.level) {
      S.level = newLevel;
    }
  }

  // ---- Alarm latch (mobile addition) -------------------------------------
  // Trigger: both eyes closed (or high drowsiness score when trigger delay > 0) for >= alarmTriggerTime.
  // Clear: both eyes open again for >= alarmStopRecovery seconds (0 = instant stop).
  const triggerByClosed = isBilateral && S.bilateralDur >= alarmTriggerTime;
  const triggerByScore =
    alarmTriggerTime > 0 && S.combined >= HIGH_DROWSY_T && S.scoreHighDur >= alarmTriggerTime;
  if (triggerByClosed || triggerByScore) {
    S.alarmActive = true;
    S.alarmRecoveryStart = null;
    S.alarmRecoveryDur = 0;
  } else if (S.alarmActive) {
    const recovered = alarmStopRecovery <= 0 ? bothOpen : bothOpen && S.combined < LOW_DROWSY_T;
    if (recovered) {
      if (S.alarmRecoveryStart == null) {
        S.alarmRecoveryStart = now;
      }
      S.alarmRecoveryDur = now - S.alarmRecoveryStart;
      if (S.alarmRecoveryDur >= alarmStopRecovery) {
        S.alarmActive = false;
        S.alarmRecoveryStart = null;
        S.alarmRecoveryDur = 0;
      }
    } else {
      S.alarmRecoveryStart = null;
      S.alarmRecoveryDur = 0;
    }
  }
}

/** No face in frame: freeze first, hard-reset after FACE_LOST_RESET_TIME. */
export function markFaceLost(S: MonitorState, now: number): void {
  'worklet';
  S.faceFound = false;
  if (S.faceLostStart == null) {
    S.faceLostStart = now;
  }
  if (now - S.faceLostStart >= FACE_LOST_RESET_TIME) {
    resetMonitor(S);
    S.faceFound = false;
    S.faceLostStart = now;
  } else {
    pauseAllTimers(S);
    S.eyeDrowsiness = null;
    S.combined = 0;
  }
}
