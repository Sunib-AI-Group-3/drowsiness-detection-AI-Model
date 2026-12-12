/**
 * Minimal fullscreen monitoring overlay: big status, per-eye state cards,
 * drowsiness bar, closed-eyes countdown, and the alarm banner.
 */
import React, { useEffect, useRef } from 'react';
import { Animated, StyleSheet, Text, View } from 'react-native';
import { UiPayload } from '../vision/pipeline';

const LEVEL_COLOR = ['#22c55e', '#eab308', '#f97316', '#ef4444'] as const;

const EYE_STATE_COLOR: Record<string, string> = {
  OPEN: '#22c55e',
  DROOPY: '#f59e0b',
  CLOSED: '#ef4444',
  NOT_FOUND: '#94a3b8',
};

function EyeCard({ label, state, prob }: { label: string; state: string; prob: number }) {
  const color = EYE_STATE_COLOR[state] ?? '#94a3b8';
  const pct = Math.round(prob * 100);
  return (
    <View style={styles.eyeCard}>
      <Text style={styles.eyeLabel}>{label}</Text>
      <Text style={[styles.eyeState, { color }]}>{state}</Text>
      <Text style={styles.eyeProb}>
        {state === 'NOT_FOUND' ? '--' : state === 'CLOSED' ? `${100 - pct}% closed` : `${pct}% open`}
      </Text>
    </View>
  );
}

export function StatusOverlay({ ui }: { ui: UiPayload | null }) {
  const pulse = useRef(new Animated.Value(0)).current;

  useEffect(() => {
    if (ui?.alarm !== true) {
      return;
    }
    const loop = Animated.loop(
      Animated.sequence([
        Animated.timing(pulse, { toValue: 1, duration: 450, useNativeDriver: false }),
        Animated.timing(pulse, { toValue: 0, duration: 450, useNativeDriver: false }),
      ]),
    );
    loop.start();
    return () => {
      loop.stop();
    };
  }, [ui?.alarm, pulse]);

  if (ui == null) {
    return (
      <View style={styles.centerWrap}>
        <Text style={styles.hint}>Starting camera...</Text>
      </View>
    );
  }

  const color = LEVEL_COLOR[ui.level] ?? '#22c55e';
  const status = ui.alarm ? 'WAKE UP!' : STATUS_TEXT[ui.level] ?? 'AWAKE';

  return (
    <View style={StyleSheet.absoluteFill} pointerEvents="none">
      <View style={styles.topPanel}>
        <View style={[styles.statusPill, { borderColor: color }]}>
          <Text style={[styles.statusText, { color }]}>{status}</Text>
        </View>
        <View style={styles.eyesRow}>
          <EyeCard label="LEFT EYE" state={ui.leftState} prob={ui.leftProb} />
          <EyeCard label="RIGHT EYE" state={ui.rightState} prob={ui.rightProb} />
        </View>
        <View style={styles.barWrap}>
          <View style={[styles.bar, { width: `${Math.min(ui.drowsyPct, 100)}%`, backgroundColor: color }]} />
        </View>
        <Text style={styles.barLabel}>Drowsiness score: {ui.drowsyPct}%</Text>
        {ui.bilateral > 0 && ui.triggerDelaySec > 0 && !ui.alarm ? (
          <Text style={styles.timerText}>
            Eyes closed: {ui.bilateral.toFixed(1)}s / {ui.triggerDelaySec.toFixed(0)}s to alarm
          </Text>
        ) : null}
      </View>

      {ui.alarm ? (
        <Animated.View style={[styles.alarmBanner, { opacity: pulse.interpolate({ inputRange: [0, 1], outputRange: [0.55, 1] }) }]}>
          <Text style={styles.alarmText}>ALARM - WAKE UP</Text>
        </Animated.View>
      ) : null}

      {!ui.faceFound ? (
        <View style={styles.centerWrap}>
          <Text style={styles.hint}>NO FACE DETECTED{'\n'}Keep your face visible to the camera</Text>
        </View>
      ) : null}

      <Text style={styles.debug}>
        {`FPS ${ui.fps.toFixed(1)}  |  ${ui.dark ? 'DARK' : 'NORMAL'} light  |  ${ui.backend}${ui.lookingAway ? '  |  paused (head turned)' : ''}`}
        {`\nRAW model L ${Number.isFinite(ui.leftRaw) ? (ui.leftRaw * 100).toFixed(0) + '%' : '--'}  R ${Number.isFinite(ui.rightRaw) ? (ui.rightRaw * 100).toFixed(0) + '%' : '--'}  |  ${ui.calibrated ? 'CALIBRATED' : 'NOT calibrated - tap KALIBRASI'}`}
      </Text>
    </View>
  );
}

const STATUS_TEXT = ['AWAKE', 'LOW DROWSINESS', 'HIGH DROWSINESS', 'ASLEEP'];

const styles = StyleSheet.create({
  topPanel: {
    position: 'absolute',
    top: 60,
    left: 16,
    right: 16,
    alignItems: 'center',
    gap: 10,
  },
  statusPill: {
    borderWidth: 2,
    borderRadius: 14,
    paddingHorizontal: 22,
    paddingVertical: 8,
    backgroundColor: 'rgba(0,0,0,0.55)',
  },
  statusText: {
    fontSize: 22,
    fontWeight: '800',
    letterSpacing: 1,
  },
  eyesRow: {
    flexDirection: 'row',
    gap: 12,
  },
  eyeCard: {
    alignItems: 'center',
    backgroundColor: 'rgba(0,0,0,0.55)',
    borderRadius: 12,
    paddingHorizontal: 18,
    paddingVertical: 8,
    minWidth: 110,
  },
  eyeLabel: {
    color: '#cbd5e1',
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 1,
  },
  eyeState: {
    fontSize: 16,
    fontWeight: '800',
    marginTop: 2,
  },
  eyeProb: {
    color: '#94a3b8',
    fontSize: 11,
    marginTop: 2,
  },
  barWrap: {
    width: '80%',
    height: 8,
    borderRadius: 4,
    backgroundColor: 'rgba(255,255,255,0.2)',
    overflow: 'hidden',
  },
  bar: {
    height: 8,
  },
  barLabel: {
    color: '#e2e8f0',
    fontSize: 12,
    fontWeight: '600',
  },
  timerText: {
    color: '#fca5a5',
    fontSize: 13,
    fontWeight: '700',
  },
  centerWrap: {
    position: 'absolute',
    left: 0,
    right: 0,
    top: 0,
    bottom: 0,
    alignItems: 'center',
    justifyContent: 'center',
  },
  hint: {
    color: '#ffffff',
    fontSize: 16,
    fontWeight: '700',
    textAlign: 'center',
    backgroundColor: 'rgba(0,0,0,0.55)',
    paddingHorizontal: 20,
    paddingVertical: 12,
    borderRadius: 10,
  },
  alarmBanner: {
    position: 'absolute',
    top: '40%',
    alignSelf: 'center',
    backgroundColor: '#dc2626',
    borderRadius: 10,
    paddingHorizontal: 28,
    paddingVertical: 14,
  },
  alarmText: {
    color: '#ffffff',
    fontSize: 28,
    fontWeight: '900',
    letterSpacing: 1,
  },
  debug: {
    position: 'absolute',
    bottom: 90,
    alignSelf: 'center',
    color: 'rgba(226,232,240,0.75)',
    fontSize: 11,
    textAlign: 'center',
    backgroundColor: 'rgba(0,0,0,0.4)',
    paddingHorizontal: 10,
    paddingVertical: 3,
    borderRadius: 6,
  },
});
