/**
 * Unit tests for the ported drowsiness state machine
 * (eye-only path of PersonMonitor from merged_drowsiness_universal_gpu.py).
 */
import { createMonitorState, markFaceLost, updateMonitor } from '../src/logic/drowsiness';

const VALID: [boolean, boolean] = [true, true];

/** Simulate `seconds` of both-eyes-closed frames at 10 fps (model says closed). */
function runClosed(
  S: ReturnType<typeof createMonitorState>,
  seconds: number,
  start = 0,
  triggerTime = 5.0,
  recoveryTime = 1.5,
): number {
  S.smoothPreds = [0.05, 0.05];
  const steps = Math.max(1, Math.round(seconds * 10));
  let t = start;
  for (let i = 0; i < steps; i += 1) {
    t = start + (i + 1) * 0.1;
    updateMonitor(S, 'CLOSED', 'CLOSED', VALID, false, t, triggerTime, recoveryTime);
  }
  return t;
}

/** Simulate `seconds` of both-eyes-open frames at 10 fps (model says open). */
function runOpen(
  S: ReturnType<typeof createMonitorState>,
  seconds: number,
  start = 0,
  triggerTime = 5.0,
  recoveryTime = 1.5,
): number {
  S.smoothPreds = [0.95, 0.95];
  const steps = Math.max(1, Math.round(seconds * 10));
  let t = start;
  for (let i = 0; i < steps; i += 1) {
    t = start + (i + 1) * 0.1;
    updateMonitor(S, 'OPEN', 'OPEN', VALID, false, t, triggerTime, recoveryTime);
  }
  return t;
}

describe('drowsiness monitor', () => {
  test('instant mode (0s/0s) triggers immediately on closed eyes and stops immediately on open eyes', () => {
    const S = createMonitorState();
    S.smoothPreds = [0.95, 0.95];
    updateMonitor(S, 'OPEN', 'OPEN', VALID, false, 0.1, 0, 0);
    expect(S.alarmActive).toBe(false);
    expect(S.level).toBe(0);

    S.smoothPreds = [0.1, 0.1];
    updateMonitor(S, 'CLOSED', 'CLOSED', VALID, false, 0.2, 0, 0);
    expect(S.alarmActive).toBe(true);
    expect(S.level).toBe(3);

    S.smoothPreds = [0.95, 0.95];
    updateMonitor(S, 'OPEN', 'OPEN', VALID, false, 0.3, 0, 0);
    expect(S.alarmActive).toBe(false);
    expect(S.level).toBe(0);
  });

  test('closed eyes for 5+ seconds triggers the alarm in delayed mode', () => {
    const S = createMonitorState();
    const t = runClosed(S, 5.2, 0, 5.0, 1.5);
    expect(S.alarmActive).toBe(true);
    expect(S.level).toBe(3);
    expect(S.bilateralDur).toBeCloseTo(t, 0);
  });

  test('4.9 seconds of closed eyes does not trigger the alarm in 5s mode', () => {
    const S = createMonitorState();
    runClosed(S, 4.9, 0, 5.0, 1.5);
    expect(S.alarmActive).toBe(false);
    expect(S.level).toBe(2); // bilateral > 1.0 s -> HIGH DROWSINESS
  });

  test('a short blink never raises the level and recovery resets it in delayed mode', () => {
    const S = createMonitorState();
    // 0.4 s closed is below the 0.5 s blink filter - stays AWAKE.
    let t = runClosed(S, 0.4, 0, 5.0, 1.5);
    expect(S.level).toBe(0);
    expect(S.alarmActive).toBe(false);
    // Longer drowsiness (0.7 s total) does raise LOW DROWSINESS.
    t = runClosed(S, 0.3, t, 5.0, 1.5);
    expect(S.level).toBe(1);
    runOpen(S, 1.0, t, 5.0, 1.5);
    expect(S.level).toBe(0);
    expect(S.bilateralDur).toBe(0);
  });

  test('alarm keeps ringing until the user is awake for recovery time in delayed mode', () => {
    const S = createMonitorState();
    let t = runClosed(S, 5.2, 0, 5.0, 1.5);
    expect(S.alarmActive).toBe(true);
    // Half-asleep flutter: 0.5 s open is not enough to clear the alarm.
    t = runOpen(S, 0.5, t, 5.0, 1.5);
    expect(S.alarmActive).toBe(true);
    // Fully awake 1.5+ s clears it.
    runOpen(S, 1.7, t, 5.0, 1.5);
    expect(S.alarmActive).toBe(false);
    expect(S.level).toBe(0);
  });

  test('looking away pauses the closed-eyes timer', () => {
    const S = createMonitorState();
    const t = runClosed(S, 1.0, 0, 5.0, 1.5);
    updateMonitor(S, 'CLOSED', 'CLOSED', VALID, true, t + 0.1, 5.0, 1.5);
    expect(S.bilateralDur).toBe(0);
    runClosed(S, 4.0, t + 0.1, 5.0, 1.5);
    // Only 4.0 s of closed time accumulated since the pause reset the timer.
    expect(S.alarmActive).toBe(false);
    expect(S.level).toBe(2);
  });

  test('face lost for 3+ seconds fully resets the state', () => {
    const S = createMonitorState();
    const t = runClosed(S, 2.0, 0, 5.0, 1.5);
    expect(S.level).toBe(2);
    markFaceLost(S, t + 0.1);
    markFaceLost(S, t + 3.2);
    expect(S.level).toBe(0);
    expect(S.bilateralDur).toBe(0);
    expect(S.faceFound).toBe(false);
  });

  test('one closed eye counts as unilateral, not bilateral', () => {
    const S = createMonitorState();
    let t = 0;
    for (let i = 0; i < 30; i += 1) {
      t += 0.1;
      updateMonitor(S, 'CLOSED', 'OPEN', VALID, false, t, 5.0, 1.5);
    }
    expect(S.bilateralDur).toBe(0);
    expect(S.unilateralDur).toBeCloseTo(3.0, 0);
    expect(S.level).toBe(2);
    expect(S.alarmActive).toBe(false);
  });

  test('one CLOSED eye with the other NOT_FOUND still triggers and clears alarm', () => {
    const S = createMonitorState();
    S.smoothPreds = [0.06, 0.91];
    updateMonitor(S, 'CLOSED', 'NOT_FOUND', [true, false], false, 0.2, 0, 0);
    expect(S.alarmActive).toBe(true);
    expect(S.level).toBe(3);

    S.smoothPreds = [0.92, 0.91];
    updateMonitor(S, 'OPEN', 'NOT_FOUND', [true, false], false, 0.4, 0, 0);
    expect(S.alarmActive).toBe(false);
    expect(S.level).toBe(0);
  });
});
