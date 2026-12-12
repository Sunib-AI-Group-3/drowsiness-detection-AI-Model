import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Pressable,
  StatusBar,
  StyleSheet,
  Text,
  Vibration,
  View,
} from 'react-native';
import { SafeAreaProvider, useSafeAreaInsets } from 'react-native-safe-area-context';
import { Camera, useCameraDevice, useCameraPermission, useFrameOutput } from 'react-native-vision-camera';
import { useResizer } from 'react-native-vision-camera-resizer';
import { useFaceDetector } from 'react-native-vision-camera-face-detector';
import type { TensorflowModel } from 'react-native-fast-tflite';
import KeepAwake from '@sayem314/react-native-keep-awake';

import { createSynchronizable } from 'react-native-worklets';
import { APP_VERSION, RESIZER_HEIGHT, RESIZER_WIDTH, TARGET_FPS, ALARM_TRIGGER_TIME } from './src/constants';
import { processFrame, UiPayload, Calib, EyeCalib } from './src/vision/pipeline';
import { loadEyeModel } from './src/ml/eyeModel';
import { AlarmManager } from './src/alarm/alarmManager';
import { StatusOverlay } from './src/ui/StatusOverlay';

const FACE_DETECTOR_OPTIONS = {
  performanceMode: 'accurate' as const,
  runLandmarks: true,
  runContours: true,
  runClassifications: false,
  minFaceSize: 0.15,
  trackingEnabled: false,
  cameraFacing: 'front' as const,
  // Must be false: autoMode=true returns opaque camera-sensor coords (for preview
  // view overlays) instead of upright ML Kit frameWidth x frameHeight pixel coords.
  autoMode: false,
};

const CAMERA_CONSTRAINTS = [{ fps: TARGET_FPS }];
const TRIGGER_DELAY_OPTIONS = [
  { label: 'Instant (0s)', value: 0 },
  { label: '1s', value: 1 },
  { label: '5s', value: 5 },
] as const;

type CalibPhase = 'idle' | 'open' | 'closed';

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 0 ? (s[mid - 1] + s[mid]) / 2 : s[mid];
}

const wait = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

function App() {
  return (
    <SafeAreaProvider>
      <StatusBar barStyle="light-content" />
      <AppBody />
    </SafeAreaProvider>
  );
}

function AppBody() {
  const insets = useSafeAreaInsets();

  const [model, setModel] = useState<TensorflowModel | null>(null);
  const [backend, setBackend] = useState('');
  const [modelError, setModelError] = useState<string | null>(null);
  const [monitoring, setMonitoring] = useState(false);
  const [testingAlarm, setTestingAlarm] = useState(false);
  const [permissionHint, setPermissionHint] = useState(false);
  const [ui, setUi] = useState<UiPayload | null>(null);
  const [calib, setCalib] = useState<Calib | null>(null);
  const [triggerDelaySec, setTriggerDelaySec] = useState<number>(ALARM_TRIGGER_TIME);
  const [calibPhase, setCalibPhase] = useState<CalibPhase>('idle');
  const [calibMsg, setCalibMsg] = useState<string | null>(null);
  const calibPhaseRef = useRef<CalibPhase>('idle');
  const calibSamplesRef = useRef<{ left: number[]; right: number[] }>({ left: [], right: [] });

  const calibSync = useMemo(() => createSynchronizable<Calib | null>(null), []);
  const delaySync = useMemo(() => createSynchronizable<number>(ALARM_TRIGGER_TIME), []);
  const sessionSync = useMemo(() => createSynchronizable<number>(0), []);

  const { hasPermission, requestPermission, canRequestPermission } = useCameraPermission();

  const sessionRef = useRef(0);
  const alarmRef = useRef<AlarmManager | null>(null);

  const device = useCameraDevice('front');

  // --- native frame-processing components ---------------------------------
  const faceDetector = useFaceDetector(FACE_DETECTOR_OPTIONS);

  const { resizer, error: resizerError } = useResizer({
    width: RESIZER_WIDTH,
    height: RESIZER_HEIGHT,
    channelOrder: 'rgb',
    dataType: 'uint8',
    scaleMode: 'contain',
    pixelLayout: 'interleaved',
  });

  // --- JS-thread callbacks, invoked from the worklet via runOnJS -------------
  const handleUi = useCallback((payload: UiPayload) => {
    setUi(payload);
    if (calibPhaseRef.current !== 'idle') {
      if (Number.isFinite(payload.leftRaw)) {
        calibSamplesRef.current.left.push(payload.leftRaw);
      }
      if (Number.isFinite(payload.rightRaw)) {
        calibSamplesRef.current.right.push(payload.rightRaw);
      }
    }
  }, []);
  const handleAlarmStart = useCallback(() => {
    if (calibPhaseRef.current !== 'idle') {
      return; // never ring while the user is deliberately closing eyes for calibration
    }
    alarmRef.current?.start();
  }, []);
  const handleAlarmStop = useCallback(() => {
    alarmRef.current?.stop();
  }, []);
  const handleWarningStart = useCallback(() => {
    if (calibPhaseRef.current !== 'idle') {
      return; // never play warning while calibrating
    }
    alarmRef.current?.startWarning();
  }, []);
  const handleWarningStop = useCallback(() => {
    alarmRef.current?.stopWarning();
  }, []);

  const onFrame = useCallback(
    (frame: any) => {
      'worklet';
      if (model == null || faceDetector == null || resizer == null) {
        frame.dispose();
        return;
      }
      processFrame(
        frame,
        faceDetector,
        resizer,
        model,
        sessionSync.getBlocking(),
        backend,
        calibSync.getBlocking(),
        delaySync.getBlocking(),
        handleUi,
        handleAlarmStart,
        handleAlarmStop,
        handleWarningStart,
        handleWarningStop,
      );
    },
    [
      model,
      faceDetector,
      resizer,
      sessionSync,
      backend,
      calibSync,
      delaySync,
      handleUi,
      handleAlarmStart,
      handleAlarmStop,
      handleWarningStart,
      handleWarningStop,
    ],
  );
  const frameOutput = useFrameOutput({
    pixelFormat: 'yuv',
    onFrame,
  });
  const cameraOutputs = useMemo(() => [frameOutput], [frameOutput]);

  // --- startup: model + alarm preload -------------------------------------
  useEffect(() => {
    let cancelled = false;
    const alarm = new AlarmManager();
    alarmRef.current = alarm;
    alarm.init().catch((e) => console.warn('[DrowsyGuard] alarm asset failed:', e));
    loadEyeModel()
      .then((r) => {
        if (cancelled) {
          return;
        }
        setModel(r.model);
        setBackend(r.backend);
      })
      .catch((e) => {
        if (!cancelled) {
          setModelError(String(e));
        }
      });
    return () => {
      cancelled = true;
      alarm.release();
    };
  }, []);

  const startMonitoring = useCallback(async () => {
    if (device == null || model == null) {
      return;
    }
    let granted = hasPermission;
    if (!granted) {
      granted = canRequestPermission ? await requestPermission() : false;
    }
    if (!granted) {
      setPermissionHint(true);
      return;
    }
    alarmRef.current?.stop();
    setTestingAlarm(false);
    setUi(null);
    sessionRef.current += 1;
    sessionSync.setBlocking(sessionRef.current);
    setMonitoring(true);
  }, [device, model, hasPermission, canRequestPermission, requestPermission, sessionSync]);

  const toggleTestAlarm = useCallback(() => {
    setTestingAlarm((prev) => {
      const next = !prev;
      if (next) {
        alarmRef.current?.start();
      } else {
        alarmRef.current?.stop();
      }
      return next;
    });
  }, []);

  const stopMonitoring = useCallback(() => {
    calibPhaseRef.current = 'idle';
    setCalibPhase('idle');
    setMonitoring(false);
    alarmRef.current?.stop();
    setUi(null);
  }, []);

  /**
   * Per-user, per-eye calibration: 3 s eyes open, then 3 s eyes closed. Each eye
   * gets its own [closed, open] rescaling; if one eye is stuck (e.g. glasses glare)
   * while the other separates cleanly, the stuck eye is excluded during monitoring.
   */
  const runCalibration = useCallback(async () => {
    if (calibPhaseRef.current !== 'idle') {
      return;
    }
    alarmRef.current?.stop();

    calibSamplesRef.current = { left: [], right: [] };
    calibPhaseRef.current = 'open';
    setCalibPhase('open');
    setCalibMsg('1/2  BUKA mata normal, lihat ke kamera (3 detik)...');
    await wait(3000);
    const openSamples = calibSamplesRef.current;

    Vibration.vibrate(300);
    calibPhaseRef.current = 'closed';
    setCalibPhase('closed');
    setCalibMsg('2/2  TUTUP mata sampai HP bergetar lagi...');
    await wait(1000); // give the user time to actually close the eyes
    calibSamplesRef.current = { left: [], right: [] };
    await wait(3000);
    const closedSamples = calibSamplesRef.current;

    calibPhaseRef.current = 'idle';
    setCalibPhase('idle');
    Vibration.vibrate([0, 200, 150, 200]);

    const fitEye = (
      opens: number[],
      closeds: number[],
    ): { calib: EyeCalib | null; openPct: string; closedPct: string } => {
      if (opens.length < 3 || closeds.length < 3) {
        return { calib: null, openPct: '--', closedPct: '--' };
      }
      const open = median(opens);
      const closed = median(closeds);
      const openPct = `${(open * 100).toFixed(0)}%`;
      const closedPct = `${(closed * 100).toFixed(0)}%`;
      return {
        calib: open - closed >= 0.08 ? { open, closed } : null,
        openPct,
        closedPct,
      };
    };

    const resL = fitEye(openSamples.left, closedSamples.left);
    const resR = fitEye(openSamples.right, closedSamples.right);

    if (resL.calib == null && resR.calib == null) {
      setCalibMsg(
        `Kalibrasi gagal (L: ${resL.openPct}→${resL.closedPct}, R: ${resR.openPct}→${resR.closedPct}). ` +
          'Tambah cahaya / kurangi pantulan kacamata, lalu coba lagi.',
      );
      return;
    }

    const nextCalib: Calib = { left: resL.calib, right: resR.calib };
    calibSync.setBlocking(nextCalib);
    setCalib(nextCalib);
    sessionRef.current += 1;
    sessionSync.setBlocking(sessionRef.current);

    const fmt = (label: string, r: ReturnType<typeof fitEye>) =>
      r.calib != null ? `${label}: ${r.openPct}→${r.closedPct}` : `${label}: diabaikan`;
    setCalibMsg(`Kalibrasi OK  (${fmt('L', resL)} | ${fmt('R', resR)})`);
  }, [calibSync, sessionSync]);

  // --- render ---------------------------------------------------------------
  if (!monitoring) {
    return (
      <View style={styles.startScreen}>
        <Text style={styles.title}>DrowsyGuard</Text>
        <Text style={styles.subtitle}>Real-time drowsiness detection and alarm</Text>

        <View style={styles.card}>
          <Text style={styles.cardText}>
            Mount your phone so the front camera can see your face. The app runs your
            group's eye-state AI model on every camera frame.{' '}
            {triggerDelaySec === 0
              ? 'The siren and vibration trigger as soon as closed eyes are detected, and turn off when your eyes open again.'
              : `If your eyes stay closed for more than ${triggerDelaySec}s, a loud siren and vibration will repeat until your eyes open again.`}
          </Text>
          <View style={styles.delayRow}>
            <Text style={styles.delayLabel}>Alarm trigger:</Text>
            {TRIGGER_DELAY_OPTIONS.map((opt) => {
              const selected = triggerDelaySec === opt.value;
              return (
                <Pressable
                  key={opt.value}
                  style={[styles.delayChip, selected && styles.delayChipSelected]}
                  onPress={() => {
                    delaySync.setBlocking(opt.value);
                    setTriggerDelaySec(opt.value);
                  }}>
                  <Text style={[styles.delayChipText, selected && styles.delayChipTextSelected]}>
                    {opt.label}
                  </Text>
                </Pressable>
              );
            })}
          </View>
          <Text style={styles.cardText}>
            Keep the app in the foreground - the screen stays awake while monitoring.
          </Text>
        </View>

        {modelError != null ? (
          <Text style={styles.errorText}>Model failed to load: {modelError}</Text>
        ) : resizerError != null ? (
          <Text style={styles.errorText}>GPU resizer failed: {String(resizerError)}</Text>
        ) : model == null ? (
          <View style={styles.loadingRow}>
            <ActivityIndicator color="#38bdf8" />
            <Text style={styles.loadingText}>Loading AI model...</Text>
          </View>
        ) : null}

        {permissionHint ? (
          <Text style={styles.errorText}>
            Camera permission denied. Enable it in Settings, then try again.
          </Text>
        ) : null}

        <Pressable
          style={[styles.button, (model == null || device == null) && styles.buttonDisabled]}
          disabled={model == null || device == null}
          onPress={startMonitoring}>
          <Text style={styles.buttonText}>START MONITORING</Text>
        </Pressable>

        <Pressable
          style={[styles.testButton, testingAlarm && styles.testButtonActive]}
          onPress={toggleTestAlarm}>
          <Text style={styles.testButtonText}>
            {testingAlarm ? 'STOP ALARM TEST' : 'TEST ALARM & VIBRATION'}
          </Text>
        </Pressable>

        {device == null ? <Text style={styles.smallNote}>No front camera found.</Text> : null}
        <Text style={styles.footer}>
          v{APP_VERSION} • Eye model: TFLite (fif_model_eyes.keras)
        </Text>
      </View>
    );
  }

  return (
    <View style={styles.cameraScreen}>
      {device != null ? (
        <Camera
          style={StyleSheet.absoluteFill}
          device={device}
          isActive={monitoring}
          outputs={cameraOutputs}
          constraints={CAMERA_CONSTRAINTS}
        />
      ) : null}
      <StatusOverlay ui={ui} />
      {calibMsg != null ? (
        <View style={styles.calibBanner} pointerEvents="none">
          <Text style={styles.calibText}>{calibMsg}</Text>
        </View>
      ) : null}
      <View style={[styles.bottomRow, { marginBottom: Math.max(insets.bottom, 16) + 8 }]}>
        <Pressable
          style={[styles.calibButton, calibPhase !== 'idle' && styles.buttonDisabled]}
          disabled={calibPhase !== 'idle'}
          onPress={runCalibration}>
          <Text style={styles.stopText}>{calib != null ? 'KALIBRASI ULANG' : 'KALIBRASI'}</Text>
        </Pressable>
        <Pressable style={styles.stopButtonInline} onPress={stopMonitoring}>
          <Text style={styles.stopText}>STOP</Text>
        </Pressable>
      </View>
      <KeepAwake />
    </View>
  );
}

const styles = StyleSheet.create({
  startScreen: {
    flex: 1,
    backgroundColor: '#0f172a',
    alignItems: 'center',
    justifyContent: 'center',
    padding: 24,
    gap: 18,
  },
  title: {
    color: '#f8fafc',
    fontSize: 34,
    fontWeight: '900',
    letterSpacing: 1,
  },
  subtitle: {
    color: '#94a3b8',
    fontSize: 14,
    fontWeight: '600',
  },
  card: {
    backgroundColor: '#1e293b',
    borderRadius: 14,
    padding: 18,
    gap: 10,
    maxWidth: 420,
  },
  cardText: {
    color: '#cbd5e1',
    fontSize: 14,
    lineHeight: 21,
  },
  delayRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: 8,
    marginTop: 4,
  },
  delayLabel: {
    color: '#94a3b8',
    fontSize: 13,
    fontWeight: '600',
  },
  delayChip: {
    borderRadius: 8,
    borderWidth: 1,
    borderColor: '#475569',
    backgroundColor: '#0f172a',
    paddingHorizontal: 10,
    paddingVertical: 5,
  },
  delayChipSelected: {
    borderColor: '#38bdf8',
    backgroundColor: '#0284c7',
  },
  delayChipText: {
    color: '#cbd5e1',
    fontSize: 12,
    fontWeight: '700',
  },
  delayChipTextSelected: {
    color: '#ffffff',
  },
  loadingRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
  },
  loadingText: {
    color: '#38bdf8',
    fontSize: 14,
    fontWeight: '600',
  },
  errorText: {
    color: '#f87171',
    fontSize: 13,
    textAlign: 'center',
    maxWidth: 360,
  },
  button: {
    backgroundColor: '#0ea5e9',
    borderRadius: 14,
    paddingHorizontal: 40,
    paddingVertical: 16,
  },
  buttonDisabled: {
    backgroundColor: '#334155',
  },
  buttonText: {
    color: '#ffffff',
    fontSize: 17,
    fontWeight: '800',
    letterSpacing: 1,
  },
  testButton: {
    borderRadius: 12,
    borderWidth: 1,
    borderColor: '#475569',
    backgroundColor: '#1e293b',
    paddingHorizontal: 24,
    paddingVertical: 11,
  },
  testButtonActive: {
    borderColor: '#ef4444',
    backgroundColor: '#dc2626',
  },
  testButtonText: {
    color: '#e2e8f0',
    fontSize: 13,
    fontWeight: '700',
    letterSpacing: 1,
  },
  smallNote: {
    color: '#f87171',
    fontSize: 12,
  },
  footer: {
    color: '#64748b',
    fontSize: 11,
  },
  cameraScreen: {
    flex: 1,
    backgroundColor: '#000000',
  },
  stopButton: {
    position: 'absolute',
    bottom: 24,
    alignSelf: 'center',
    backgroundColor: 'rgba(15,23,42,0.85)',
    borderRadius: 12,
    paddingHorizontal: 34,
    paddingVertical: 12,
    borderWidth: 1,
    borderColor: '#475569',
  },
  bottomRow: {
    position: 'absolute',
    bottom: 24,
    left: 0,
    right: 0,
    flexDirection: 'row',
    justifyContent: 'center',
    gap: 12,
  },
  calibButton: {
    backgroundColor: 'rgba(14,165,233,0.85)',
    borderRadius: 12,
    paddingHorizontal: 22,
    paddingVertical: 12,
  },
  stopButtonInline: {
    backgroundColor: 'rgba(15,23,42,0.85)',
    borderRadius: 12,
    paddingHorizontal: 30,
    paddingVertical: 12,
    borderWidth: 1,
    borderColor: '#475569',
  },
  calibBanner: {
    position: 'absolute',
    top: '55%',
    left: 20,
    right: 20,
    alignItems: 'center',
  },
  calibText: {
    color: '#ffffff',
    fontSize: 15,
    fontWeight: '700',
    textAlign: 'center',
    backgroundColor: 'rgba(2,132,199,0.85)',
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderRadius: 10,
  },
  stopText: {
    color: '#f1f5f9',
    fontSize: 15,
    fontWeight: '800',
    letterSpacing: 2,
  },
});

export default App;
